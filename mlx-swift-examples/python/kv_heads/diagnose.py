"""Step 0 diagnostic: which part of KV-head pooling breaks the model? (see README.md)

Held-out text: DailyDialog *validation* split (test = benchmark workload, train = reserved for
recovery training). Sequences = system prompt + N consecutive dialogs as Them/Me chat turns
(same chat template / speaker alternation as make_workloads.py), scored on the non-system tokens.

The model is loaded once; configs differ only in k_proj / v_proj, which are swapped in place,
so the GQA-8 teacher and every variant share all other weights exactly.

Configs:
  GQA-8            stock (reference)
  re-pack          k/v dequantize -> requantize, no pooling (requantization cost alone)
  GQA-4 / GQA-2 / MQA-1   K and V pooled (real reduced head count, convert.pool_linear)
  K-only-4 / V-only-4     pool only K (or only V) in groups of 2; kept at 8 heads by
  K-only-1 / V-only-1     repeating the pooled head (identical attention to a real reduced K or V,
                          see check_mapping.py); the other projection stays stock

Metrics per config: perplexity, mean KL(GQA-8 || config), top-1 agreement with GQA-8.

Writes results/kv_heads/diagnostic/<timestamp>/{results.json, data_ids.json, NOTES.md}.
Usage (repo root): python/.venv/bin/python python/kv_heads/diagnose.py [--seqs 16 --dialogs-per-seq 4]
"""

import argparse
import json
import math
import platform
import random
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_lm

import convert  # sets sys.path to python/
from check_equivalence import git_info
from make_workloads import flatten, load_dialogs, load_system_prompt

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "kv_heads" / "diagnostic"
HEAD_DIM, N_SRC = 128, 8


def quant_like(w, q):
    out = nn.QuantizedLinear(w.shape[1], w.shape[0], bias=False, group_size=q.group_size, bits=q.bits)
    out.weight, out.scales, out.biases = mx.quantize(w.astype(q.scales.dtype), q.group_size, q.bits)
    return out


def pooled_expanded(q, n_kv):
    """Pool to n_kv heads, then repeat each pooled head back to 8 heads (same projection shape)."""
    w = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits).astype(mx.float32)
    hidden = w.shape[-1]
    g = N_SRC // n_kv
    w = w.reshape(n_kv, g, HEAD_DIM, hidden).mean(axis=1, keepdims=True)
    w = mx.repeat(w, g, axis=1).reshape(N_SRC * HEAD_DIM, hidden)
    return quant_like(w, q)


def build_variants(stock):
    """stock: list of (k_proj, v_proj) per layer. Returns {name: (n_kv, [(k, v) per layer])}."""
    v = {"GQA-8": (8, stock)}
    v["re-pack"] = (8, [(convert.pool_linear(k, 8, 8, HEAD_DIM), convert.pool_linear(vv, 8, 8, HEAD_DIM))
                        for k, vv in stock])
    for n, name in ((4, "GQA-4"), (2, "GQA-2"), (1, "MQA-1")):
        v[name] = (n, [(convert.pool_linear(k, 8, n, HEAD_DIM), convert.pool_linear(vv, 8, n, HEAD_DIM))
                       for k, vv in stock])
    for n in (4, 1):
        v[f"K-only-{n}"] = (8, [(pooled_expanded(k, n), vv) for k, vv in stock])
        v[f"V-only-{n}"] = (8, [(k, pooled_expanded(vv, n)) for k, vv in stock])
    for _, layers in v.values():
        mx.eval([p.parameters() for kv in layers for p in kv])
    return v


def set_kv(model, n_kv, layers):
    for layer, (k, v) in zip(model.layers, layers):
        a = layer.self_attn
        a.k_proj, a.v_proj, a.n_kv_heads = k, v, n_kv


def make_sequences(tok, system_prompt, n_seqs, per_seq, test_ids, seed=0):
    dialogs = load_dialogs("validation")
    order = list(range(len(dialogs)))
    random.Random(seed).shuffle(order)
    sys_len = len(tok.apply_chat_template([{"role": "system", "content": system_prompt}],
                                          enable_thinking=False))
    seqs = []
    for i in range(n_seqs):
        used = order[i * per_seq:(i + 1) * per_seq]
        turns = flatten([dialogs[j] for j in used])
        msgs = [{"role": "system", "content": system_prompt}] + [
            {"role": "assistant" if me else "user", "content": t} for me, t in turns]
        ids = tok.apply_chat_template(msgs, enable_thinking=False)
        seqs.append({"validation_dialog_ids": used, "ids": ids, "score_from": sys_len})
    return seqs


def logprobs(model, s):
    ids = mx.array(s["ids"])
    lp = nn.log_softmax(model(ids[None, :-1])[0].astype(mx.float32), axis=-1)
    lp = lp[s["score_from"] - 1:]  # predictions for tokens score_from .. end
    mx.eval(lp)
    return lp, ids[s["score_from"]:]


def score_all(model, seqs, variants, stock):
    """One sequence at a time (teacher log-probs for all sequences would not fit in 8 GB):
    teacher pass with stock k/v, then every variant swapped in."""
    acc = {name: {"nll": 0.0, "kl": 0.0, "agree": 0.0} for name in variants}
    count = 0
    for i, s in enumerate(seqs):
        set_kv(model, 8, stock)
        t, tgt = logprobs(model, s)
        t_top = t.argmax(-1)
        for name, (n, layers) in variants.items():
            set_kv(model, n, layers)
            lp, _ = logprobs(model, s)
            a = acc[name]
            a["nll"] += -mx.take_along_axis(lp, tgt[:, None], axis=-1).sum().item()
            a["kl"] += (mx.exp(t) * (t - lp)).sum().item()
            a["agree"] += (t_top == lp.argmax(-1)).sum().item()
        count += tgt.size
        print(f"  seq {i + 1}/{len(seqs)} ({len(s['ids'])} tokens)")
    set_kv(model, 8, stock)
    return {name: {"ppl": math.exp(a["nll"] / count), "kl": a["kl"] / count,
                   "top1_agree": a["agree"] / count, "tokens": count} for name, a in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=16)
    ap.add_argument("--dialogs-per-seq", type=int, default=4)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = OUT_BASE / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    work = json.loads(WORKLOAD.read_text())
    model, tok, _ = convert.load_reduced(8)
    system_prompt = load_system_prompt()
    assert system_prompt == work["system_prompt"]
    seqs = make_sequences(tok, system_prompt, args.seqs, args.dialogs_per_seq, None)
    (out_dir / "data_ids.json").write_text(json.dumps(
        {"split": "validation", "seed": 0,
         "sequences": [{"validation_dialog_ids": s["validation_dialog_ids"], "tokens": len(s["ids"])}
                       for s in seqs]}, indent=1))

    stock = [(l.self_attn.k_proj, l.self_attn.v_proj) for l in model.layers]
    variants = build_variants(stock)

    res = score_all(model, seqs, variants, stock)
    for name, r in res.items():
        print(f"{name:10s} ppl {r['ppl']:10.2f}  KL {r['kl']:.4f}  top1 {r['top1_agree']:.1%}")
    # sanity: GQA-8 vs itself must give KL ~0 and full agreement
    assert res["GQA-8"]["kl"] < 1e-5 and res["GQA-8"]["top1_agree"] == 1.0, res["GQA-8"]

    out = {"configs": res, "seqs": args.seqs, "dialogs_per_seq": args.dialogs_per_seq}
    (out_dir / "results.json").write_text(json.dumps(out, indent=2))
    commit, dirty = git_info()
    rows = ["| Config | KV heads (K / V) | Perplexity | KL vs GQA-8 (nats/token) | Top-1 agree |",
            "|---|---|---|---|---|"]
    heads = {"GQA-8": "8 / 8", "re-pack": "8 / 8 (requantized)", "GQA-4": "4 / 4", "GQA-2": "2 / 2",
             "MQA-1": "1 / 1", "K-only-4": "4 / 8", "V-only-4": "8 / 4", "K-only-1": "1 / 8",
             "V-only-1": "8 / 1"}
    for name, r in res.items():
        rows.append(f"| {name} | {heads[name]} | {r['ppl']:.2f} | {r['kl']:.3f} | {r['top1_agree']:.1%} |")
    notes = [
        f"# KV-head reduction: step 0 diagnostic ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/kv_heads/diagnose.py --seqs {args.seqs} "
        f"--dialogs-per-seq {args.dialogs_per_seq}`",
        f"- Model: `{work['model']}`, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Data: DailyDialog validation split (not test, not train), {args.seqs} sequences x "
        f"{args.dialogs_per_seq} dialogs, {res['GQA-8']['tokens']} scored tokens (system prompt "
        "excluded); dialog ids in `data_ids.json`",
        "- K-only / V-only: pooled projection repeated back to 8 heads; other projection stock "
        "(not requantized)", "",
        *rows, "", "## Observations", "", "_(fill in)_", "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
