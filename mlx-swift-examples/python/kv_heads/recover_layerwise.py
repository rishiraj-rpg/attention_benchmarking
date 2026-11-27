"""Step 1: layer-wise K/V reconstruction for pooled KV heads (see README.md / results/kv_heads/LOG.md).

Mean-pooled GQA-n is unusable (step 0). Here, one layer at a time (0..27), only that layer's
pooled k_proj / v_proj are trained so its attention block output (after the frozen o_proj)
matches the original GQA-8 attention block on the same input:
  X  = layer input from the *recovered* model (earlier layers already fixed), packed chunks
  Y  = stock 8-head attention(input_layernorm(X))                        (target)
  student = attention with trainable fp32 k/v weights (n_kv heads), init = mean-pooled
  loss = MSE(student, Y); Adam; then quantize (group 64, 4 bit) and compute next X with the
  full layer (attention + MLP) using the quantized weights.
Nothing else is trained; q_proj, o_proj, norms, RoPE, MLP are stock.

Data: DailyDialog *train* split (validation is used for evaluation, test is the benchmark
workload). Train dialogs whose text equals any dialog used in the test workload are dropped
(DailyDialog has cross-split duplicates). Sequences = system prompt + 4 dialogs as chat turns,
concatenated and cut into chunks of --chunk tokens; the last --holdout chunks only measure MSE.

Then evaluates on the step 0 validation set (perplexity, KL vs GQA-8, top-1) for GQA-8, re-pack,
mean-pooled GQA-n and recovered GQA-n, plus greedy replies on two test-workload threads.

Outputs:
  results/kv_heads/recovery/<timestamp>/  layers.csv, data_ids.json, eval.json, replies.md, NOTES.md
  models/kv_heads/gqa<n>_layerwise/<timestamp>/kv_weights.safetensors   (gitignored)

Usage (repo root):
  python/.venv/bin/python python/kv_heads/recover_layerwise.py --trial      # layer 0 only, timing
  python/.venv/bin/python python/kv_heads/recover_layerwise.py              # all layers + eval
"""

import argparse
import csv
import json
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm

import convert  # sets sys.path to python/
from check_equivalence import git_info, prompt_ids
from diagnose import HEAD_DIM, make_sequences, score_all, set_kv
from make_workloads import flatten, load_dialogs, load_system_prompt
from validate import GEN_TOKENS, logits_and_greedy

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "kv_heads" / "recovery"
MODEL_BASE = ROOT / "models" / "kv_heads"
REPLY_THREADS = ["b128_00", "b1024_00"]


# ---------------- data ----------------
def train_chunks(tok, system_prompt, work, n_seqs, per_seq, chunk, seed=0):
    test = load_dialogs("test")
    used_test = {i for t in work["threads"] for i in t["source_dialog_ids"]}
    test_text = {"\n".join(test[i]) for i in used_test}
    train = load_dialogs("train")
    order = [i for i in range(len(train)) if "\n".join(train[i]) not in test_text]
    n_dropped = len(train) - len(order)
    random.Random(seed).shuffle(order)
    stream, seqs = [], []
    for s in range(n_seqs):
        used = order[s * per_seq:(s + 1) * per_seq]
        turns = flatten([train[j] for j in used])
        msgs = [{"role": "system", "content": system_prompt}] + [
            {"role": "assistant" if me else "user", "content": t} for me, t in turns]
        ids = tok.apply_chat_template(msgs, enable_thinking=False)
        stream += ids
        seqs.append({"train_dialog_ids": used, "tokens": len(ids)})
    n = len(stream) // chunk
    chunks = mx.array(stream[:n * chunk]).reshape(n, chunk)
    info = {"split": "train", "seed": seed, "dropped_as_test_duplicates": n_dropped,
            "test_dialogs_checked": len(used_test), "chunk": chunk, "n_chunks": n,
            "sequences": seqs}
    return chunks, info


# ---------------- per-layer pieces ----------------
def batched(fn, X, bs):
    out = [fn(X[i:i + bs]) for i in range(0, X.shape[0], bs)]
    for o in out:
        mx.eval(o)
    return mx.concatenate(out, axis=0)


def dense_pooled(q, n_kv):
    w = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits).astype(mx.float32)
    g = w.shape[0] // HEAD_DIM // n_kv
    return w.reshape(n_kv, g, HEAD_DIM, -1).mean(axis=1).reshape(n_kv * HEAD_DIM, -1)


def quantized(w, like):
    out = nn.QuantizedLinear(w.shape[1], w.shape[0], bias=False, group_size=like.group_size, bits=like.bits)
    out.weight, out.scales, out.biases = mx.quantize(w.astype(like.scales.dtype), like.group_size, like.bits)
    mx.eval(out.parameters())
    return out


def student_attn(a, p, xn, n_kv):
    """qwen3_own.Attention with dense fp32 k/v weights (no cache, causal)."""
    B, L, _ = xn.shape
    x32 = xn.astype(mx.float32)
    q = a.q_norm(a.q_proj(xn).reshape(B, L, a.n_heads, -1)).astype(mx.float32).transpose(0, 2, 1, 3)
    k = a.k_norm((x32 @ p["wk"].T).reshape(B, L, n_kv, -1)).astype(mx.float32).transpose(0, 2, 1, 3)
    v = (x32 @ p["wv"].T).reshape(B, L, n_kv, -1).transpose(0, 2, 1, 3)
    q, k = a.rope(q), a.rope(k)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale, mask="causal")
    o = o.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return a.o_proj(o.astype(xn.dtype))


def mse(a, b):
    return mx.mean((a.astype(mx.float32) - b.astype(mx.float32)) ** 2)


def recover_layer(layer, X, n_kv, args, log_every=0):
    a = layer.self_attn
    stock_k, stock_v = a.k_proj, a.v_proj
    xn = batched(layer.input_layernorm, X, args.batch)
    a.n_kv_heads = 8
    Y = batched(lambda x: a(x, mask="causal"), xn, args.batch)
    n_train = X.shape[0] - args.holdout
    xt, yt, xh, yh = xn[:n_train], Y[:n_train], xn[n_train:], Y[n_train:]
    y_pow = mx.mean(yh.astype(mx.float32) ** 2).item()

    def rel_holdout(fn):
        errs = [mse(fn(xh[i:i + 1]), yh[i:i + 1]).item() for i in range(xh.shape[0])]
        return sum(errs) / len(errs) / y_pow

    # mean-pooled (quantized) starting point
    p = {"wk": dense_pooled(stock_k, n_kv), "wv": dense_pooled(stock_v, n_kv)}
    init_q = {"wk": quantized(p["wk"], stock_k), "wv": quantized(p["wv"], stock_v)}
    a.k_proj, a.v_proj, a.n_kv_heads = init_q["wk"], init_q["wv"], n_kv
    rel_init = rel_holdout(lambda x: a(x, mask="causal"))

    opt = optim.Adam(learning_rate=args.lr)
    loss_grad = mx.value_and_grad(lambda p, x, y: mse(student_attn(a, p, x, n_kv), y))
    rng = random.Random(0)
    t0 = time.perf_counter()
    for step in range(args.steps):
        idx = mx.array(rng.sample(range(n_train), args.batch))
        loss, g = loss_grad(p, xt[idx], yt[idx])
        p = opt.apply_gradients(g, p)
        mx.eval(p, opt.state, loss)
        if log_every and (step + 1) % log_every == 0:
            print(f"    step {step + 1}: train rel-MSE {loss.item() / y_pow:.4f} "
                  f"({(time.perf_counter() - t0) / (step + 1) * 1000:.0f} ms/step)")
    train_s = time.perf_counter() - t0
    rel_fp = rel_holdout(lambda x: student_attn(a, p, x, n_kv))

    kq, vq = quantized(p["wk"], stock_k), quantized(p["wv"], stock_v)
    a.k_proj, a.v_proj, a.n_kv_heads = kq, vq, n_kv
    rel_q = rel_holdout(lambda x: a(x, mask="causal"))
    X_next = batched(lambda x: layer(x, mask="causal"), X, args.batch)
    stats = {"rel_mse_mean_pooled": rel_init, "rel_mse_trained_fp32": rel_fp,
             "rel_mse_trained_4bit": rel_q, "train_s": round(train_s, 1)}
    return X_next, (stock_k, stock_v), (init_q["wk"], init_q["wv"]), (kq, vq), stats


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kv", type=int, default=4, choices=[4, 2, 1])
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--dialogs-per-seq", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--holdout", type=int, default=8, help="chunks used only to measure MSE")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--trial", action="store_true", help="layer 0 only: timing + loss curve, no outputs")
    args = ap.parse_args()
    n = args.n_kv
    label = convert.LABELS[n]

    work = json.loads(WORKLOAD.read_text())
    model, tok, _ = convert.load_reduced(8)
    system_prompt = load_system_prompt()
    assert system_prompt == work["system_prompt"]
    chunks, data_info = train_chunks(tok, system_prompt, work, args.seqs, args.dialogs_per_seq, args.chunk)
    print(f"data: {chunks.shape[0]} chunks x {args.chunk} tokens "
          f"({chunks.shape[0] - args.holdout} train, {args.holdout} holdout); "
          f"{data_info['dropped_as_test_duplicates']} train dialogs dropped as test duplicates")
    X = batched(model.model.embed_tokens, chunks, args.batch)

    if args.trial:
        t = time.perf_counter()
        _, _, _, _, s = recover_layer(model.layers[0], X, n, args, log_every=25)
        total = time.perf_counter() - t
        print(f"layer 0: {s}\nlayer wall time {total:.0f} s -> projected 28 layers ~{total * 28 / 60:.0f} min "
              "(+ ~15-20 min eval)")
        return

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = OUT_BASE / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    model_dir = MODEL_BASE / f"gqa{n}_layerwise" / stamp
    model_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "data_ids.json").write_text(json.dumps(data_info, indent=1))

    t_start = time.perf_counter()
    stock, mean_q, recovered, rows = [], [], [], []
    for i, layer in enumerate(model.layers):
        X, s_kv, m_kv, r_kv, s = recover_layer(layer, X, n, args)
        stock.append(s_kv); mean_q.append(m_kv); recovered.append(r_kv)
        rows.append({"layer": i, **s})
        print(f"layer {i:2d}: rel-MSE mean-pooled {s['rel_mse_mean_pooled']:.4f} -> trained fp32 "
              f"{s['rel_mse_trained_fp32']:.4f} -> 4-bit {s['rel_mse_trained_4bit']:.4f} ({s['train_s']:.0f} s)")
    model.args.num_key_value_heads = n
    recover_min = (time.perf_counter() - t_start) / 60
    del X

    with open(out_dir / "layers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    weights = {}
    for i, (k, v) in enumerate(recovered):
        for name, q in (("k_proj", k), ("v_proj", v)):
            for t in ("weight", "scales", "biases"):
                weights[f"model.layers.{i}.self_attn.{name}.{t}"] = getattr(q, t)
    mx.save_safetensors(str(model_dir / "kv_weights.safetensors"), weights,
                        metadata={"num_key_value_heads": str(n), "group_size": "64", "bits": "4"})

    # ---- evaluation on the step 0 validation set ----
    print("eval")
    repack = [(convert.pool_linear(k, 8, 8, HEAD_DIM), convert.pool_linear(v, 8, 8, HEAD_DIM)) for k, v in stock]
    variants = {"GQA-8": (8, stock), "re-pack": (8, repack),
                f"{label} mean-pooled": (n, mean_q), f"{label} recovered": (n, recovered)}
    val = make_sequences(tok, system_prompt, 16, 4, None)
    res = score_all(model, val, variants, stock)
    for name, r in res.items():
        print(f"  {name:22s} ppl {r['ppl']:10.2f}  KL {r['kl']:.4f}  top1 {r['top1_agree']:.1%}")

    replies = [f"# Greedy replies ({stamp})", ""]
    by_id = {t["id"]: t for t in work["threads"]}
    for tid in REPLY_THREADS:
        ids = prompt_ids(tok, system_prompt, by_id[tid]["thread"])
        replies += [f"## {tid} ({len(ids)} tokens)", "", f"Reference (real next message): {by_id[tid]['reference']}", ""]
        for name in ("GQA-8", f"{label} recovered"):
            set_kv(model, *variants[name])
            _, toks, _, _, _ = logits_and_greedy(model, ids)
            text = tok.decode(toks).split("<|im_end|>")[0].strip()
            replies += [f"- **{name}**: {text}"]
        replies.append("")
    set_kv(model, 8, stock)
    (out_dir / "replies.md").write_text("\n".join(replies))
    (out_dir / "eval.json").write_text(json.dumps({"validation": res, "args": vars(args)}, indent=2))

    commit, dirty = git_info()
    first, last = rows[0], rows[-1]
    table = ["| Config | Perplexity | KL vs GQA-8 | Top-1 agree |", "|---|---|---|---|"]
    table += [f"| {k} | {r['ppl']:.2f} | {r['kl']:.3f} | {r['top1_agree']:.1%} |" for k, r in res.items()]
    notes = [
        f"# KV-head reduction: step 1 layer-wise recovery, {label} ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/kv_heads/recover_layerwise.py --n-kv {n} --seqs {args.seqs} "
        f"--steps {args.steps} --batch {args.batch} --lr {args.lr} --chunk {args.chunk} --holdout {args.holdout}`",
        f"- Model: `{work['model']}`, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Calibration: DailyDialog train, {args.seqs} seqs x {args.dialogs_per_seq} dialogs -> "
        f"{data_info['n_chunks']} chunks x {args.chunk} tokens ({args.holdout} holdout); "
        f"{data_info['dropped_as_test_duplicates']} train dialogs dropped as duplicates of test-workload dialogs "
        "(`data_ids.json`)",
        f"- Recovery wall time: {recover_min:.1f} min; weights: `{model_dir.relative_to(ROOT)}/kv_weights.safetensors`",
        "", "## Per-layer attention-output error (holdout, MSE / mean(Y^2)); full table `layers.csv`", "",
        f"- layer 0: mean-pooled {first['rel_mse_mean_pooled']:.4f} -> trained 4-bit {first['rel_mse_trained_4bit']:.4f}",
        f"- layer 27: mean-pooled {last['rel_mse_mean_pooled']:.4f} -> trained 4-bit {last['rel_mse_trained_4bit']:.4f}",
        "", "## Validation set (same as step 0: DailyDialog validation, 16 seqs x 4 dialogs)", "", *table, "",
        "Greedy replies on test-workload threads: `replies.md`.", "", "## Observations", "", "_(fill in)_", "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
