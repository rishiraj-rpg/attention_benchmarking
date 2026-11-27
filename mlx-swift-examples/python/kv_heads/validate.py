"""Step 1 validation for the KV-head reduction experiment (see README.md).

Checks, one model in memory at a time (8 GB Mac):
  A. Quantization roundtrip: dequantize -> requantize the original 8 heads (no pooling) and
     compare packed weights / scales / biases with the stock tensors, per layer.
  B. Logits on a short thread (full prefill + 60 greedy cached tokens, like check_equivalence):
       - stock owned model (reference)
       - GQA-8 via load_reduced(8): must be bit-exact (bypass)
       - GQA-8 roundtrip (force, no pooling): diff shows the cost of requantization alone
       - GQA-4 / GQA-2 / MQA-1: diff vs reference, greedy token agreement, finite logits
  C. Shapes: k_proj / v_proj output dims = n*128, KV cache keys (1, n, T, 128),
     KV bytes per token = 2 (K,V) * 28 layers * n * 128 * 2 bytes.
  D. App-style generation (bench_mac.generate: 3 replies x 60 tokens) on one thread per
     long bucket (4096): runs, finite, no <think>, KV bytes as expected. Replies saved.

Writes results/kv_heads/validation/<timestamp>/{results.json, replies.md, NOTES.md};
refuses to overwrite.

Usage: python/.venv/bin/python python/kv_heads/validate.py
"""

import gc
import json
import platform
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

import convert  # sets sys.path to python/
import load_own
from bench_mac import generate
from check_equivalence import git_info, prompt_ids

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "kv_heads" / "validation"
SHORT_BUCKET, LONG_BUCKET = 128, 4096
GEN_TOKENS = 60


def free():
    gc.collect()
    mx.clear_cache()


def eos_ids_for(tokenizer, config):
    eos = config.get("eos_token_id")
    ids = set(eos if isinstance(eos, list) else [eos])
    ids.add(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def logits_and_greedy(model, ids):
    """Full prefill logits [L, V] (fp32 numpy), 60 greedy cached tokens, per-step logits,
    and the prefilled cache's K shape / bytes."""
    prefill = model(mx.array([ids]))[0].astype(mx.float32)
    mx.eval(prefill)
    cache = make_prompt_cache(model)
    logits = model(mx.array([ids]), cache=cache)[:, -1, :]
    mx.eval(logits)
    k_shape = tuple(cache[0].state[0].shape)
    kv_bytes = sum(s.nbytes for c in cache for s in c.state)
    tokens, steps = [], []
    for _ in range(GEN_TOKENS):
        tok = mx.argmax(logits, axis=-1)
        mx.eval(tok, logits)
        tokens.append(tok.item())
        steps.append(logits[0].astype(mx.float32))
        logits = model(tok[:, None], cache=cache)[:, -1, :]
    steps = mx.stack(steps)
    mx.eval(steps)
    return np.array(prefill), tokens, np.array(steps), k_shape, kv_bytes


def proj_out_dims(q):
    return q.scales.shape[0]  # rows of the quantized matrix


def main():
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = OUT_BASE / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    work = json.loads(WORKLOAD.read_text())
    short_t = next(t for t in work["threads"] if t["bucket"] == SHORT_BUCKET)
    long_t = next(t for t in work["threads"] if t["bucket"] == LONG_BUCKET)
    res = {"short_thread": short_t["id"], "long_thread": long_t["id"], "configs": {}}

    # ---- reference: stock owned model ----
    print("reference (stock owned)")
    model, tok, config = load_own.load(return_config=True)
    eos_ids = eos_ids_for(tok, config)
    short_ids = prompt_ids(tok, work["system_prompt"], short_t["thread"])
    long_ids = prompt_ids(tok, work["system_prompt"], long_t["thread"])
    ref_prefill, ref_tokens, ref_steps, _, _ = logits_and_greedy(model, short_ids)
    ref_reply = tok.decode(ref_tokens)
    n_layers, head_dim = model.args.num_hidden_layers, model.args.head_dim
    kv_dtype_bytes = 2

    # ---- A. quantization roundtrip on the stock tensors ----
    print("A. roundtrip")
    worst = {"weight_mismatch_frac": 0.0, "scales_max_abs": 0.0, "biases_max_abs": 0.0,
             "dequant_max_abs": 0.0}
    for layer in model.layers:
        a = layer.self_attn
        for q in (a.k_proj, a.v_proj):
            r = convert.pool_linear(q, 8, 8, head_dim)
            mx.eval(r.parameters())
            mism = (r.weight != q.weight).astype(mx.float32).mean().item()
            ds = mx.abs(r.scales.astype(mx.float32) - q.scales.astype(mx.float32)).max().item()
            db = mx.abs(r.biases.astype(mx.float32) - q.biases.astype(mx.float32)).max().item()
            w0 = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits)
            w1 = mx.dequantize(r.weight, r.scales, r.biases, r.group_size, r.bits)
            dw = mx.abs(w0.astype(mx.float32) - w1.astype(mx.float32)).max().item()
            for k, v in zip(worst, (mism, ds, db, dw)):
                worst[k] = max(worst[k], v)
    res["roundtrip"] = worst
    res["quant"] = {"group_size": model.layers[0].self_attn.k_proj.group_size,
                    "bits": model.layers[0].self_attn.k_proj.bits,
                    "scales_dtype": str(model.layers[0].self_attn.k_proj.scales.dtype)}
    del model
    free()

    # ---- B/C/D per config ----
    runs = [("GQA-8 (bypass)", 8, False), ("GQA-8 (roundtrip)", 8, True),
            ("GQA-4", 4, False), ("GQA-2", 2, False), ("MQA-1", 1, False)]
    replies_md = [f"# Validation replies ({stamp})", "",
                  f"Short thread `{short_t['id']}` greedy 60 tokens; long thread `{long_t['id']}` "
                  "app-style sampled replies (seed 0).", "",
                  f"## Reference (stock owned), greedy short", "", ref_reply.strip(), ""]
    for name, n, force in runs:
        print(name)
        model, tok, cfg = convert.load_reduced(n, force=force)
        a0 = model.layers[0].self_attn
        prefill, tokens, steps, k_shape, kv_short = logits_and_greedy(model, short_ids)
        match = sum(x == y for x, y in zip(tokens, ref_tokens))
        first_div = next((i for i, (x, y) in enumerate(zip(tokens, ref_tokens)) if x != y), None)
        per_tok = n_layers * 2 * n * head_dim * kv_dtype_bytes
        s, replies = generate(model, tok, long_ids, eos_ids, 0)
        entry = {
            "n_kv": n,
            "config_num_key_value_heads": cfg["num_key_value_heads"],
            "k_proj_out": proj_out_dims(a0.k_proj), "v_proj_out": proj_out_dims(a0.v_proj),
            "cache_k_shape_short": list(k_shape),
            "kv_bytes_per_token_short": kv_short / len(short_ids),
            "kv_bytes_per_token_expected": per_tok,
            "prefill_max_abs_diff": float(np.abs(prefill - ref_prefill).max()),
            "decode_max_abs_diff": float(np.abs(steps - ref_steps).max()),
            "logits_finite": bool(np.isfinite(prefill).all() and np.isfinite(steps).all()),
            "greedy_tokens_match": match, "greedy_first_divergence": first_div,
            "long_prompt_tokens": s["prompt_tokens_app"],
            "long_kv_bytes": s["kv_bytes"],
            "long_kv_bytes_expected": per_tok * s["prompt_tokens_app"],
            "long_ttft_ms": round(s["ttft_ms"], 1), "long_itl_p50_ms": round(s["itl_p50_ms"], 2),
            "long_peak_bytes": s["peak_bytes"], "long_think_leaked": s["think_leaked"],
        }
        checks = {
            "shapes": entry["k_proj_out"] == entry["v_proj_out"] == n * head_dim
                      and k_shape[1] == n and k_shape[3] == head_dim,
            "kv_bytes": entry["kv_bytes_per_token_short"] == per_tok
                        and entry["long_kv_bytes"] == entry["long_kv_bytes_expected"],
            "finite": entry["logits_finite"],
            "no_think": not s["think_leaked"],
        }
        if name == "GQA-8 (bypass)":
            checks["bit_exact_vs_reference"] = (entry["prefill_max_abs_diff"] == 0.0
                                                and entry["decode_max_abs_diff"] == 0.0
                                                and match == GEN_TOKENS)
        entry["checks"] = checks
        entry["pass"] = all(checks.values())
        res["configs"][name] = entry
        print(f"  {'PASS' if entry['pass'] else 'FAIL'} {checks}  prefill diff "
              f"{entry['prefill_max_abs_diff']:.3g}, greedy match {match}/{GEN_TOKENS}")
        replies_md += [f"## {name}", "", "Greedy short:", "", tok.decode(tokens).strip(), "",
                       "Long (4096) sampled:", ""] + [f"{i + 1}. {r}" for i, r in enumerate(replies)] + [""]
        del model
        free()

    res["all_pass"] = all(e["pass"] for e in res["configs"].values())
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    (out_dir / "replies.md").write_text("\n".join(replies_md))

    commit, dirty = git_info()
    rows = ["| Config | k/v_proj out | cache K shape (short) | KV B/token | max Δlogit prefill | "
            "max Δlogit decode | greedy match | long KV MB | pass |", "|" + "---|" * 9]
    for name, e in res["configs"].items():
        rows.append(f"| {name} | {e['k_proj_out']} | {tuple(e['cache_k_shape_short'])} | "
                    f"{e['kv_bytes_per_token_short']:.0f} | {e['prefill_max_abs_diff']:.3g} | "
                    f"{e['decode_max_abs_diff']:.3g} | {e['greedy_tokens_match']}/{GEN_TOKENS} | "
                    f"{e['long_kv_bytes'] / 2**20:.1f} | {'PASS' if e['pass'] else 'FAIL'} |")
    rt = res["roundtrip"]
    notes = [
        f"# KV-head reduction: step 1 validation ({stamp})", "",
        "- Command: `python/.venv/bin/python python/kv_heads/validate.py`",
        f"- Model: `{work['model']}`, quant {res['quant']}, mlx {mx.__version__}, "
        f"mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Short thread `{short_t['id']}` ({len(short_ids)} tokens), long thread "
        f"`{long_t['id']}` ({len(long_ids)} tokens)",
        f"- **All checks pass: {res['all_pass']}**", "",
        "## A. Requantization roundtrip of stock k/v_proj (worst over 28 layers)", "",
        f"- packed weights differing: {rt['weight_mismatch_frac']:.2%}; max |Δscale| "
        f"{rt['scales_max_abs']:.3g}; max |Δbias| {rt['biases_max_abs']:.3g}; "
        f"max |Δ dequantized weight| {rt['dequant_max_abs']:.3g}", "",
        "## B-D. Per config", "", *rows, "",
        "Δlogit and greedy match are vs. the stock owned model (reference). Bypass must be "
        "bit-exact; roundtrip shows requantization cost alone; GQA-4/2/MQA-1 differences are the "
        "expected effect of pooling (quality is measured in step 3).", "",
        "Replies: `replies.md`.", "",
        "## Observations", "", "_(fill in)_", "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print(f"\nall pass: {res['all_pass']} -> {out_dir}")


if __name__ == "__main__":
    main()
