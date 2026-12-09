"""Step 1 check for the sliding-window + sinks method (sink_cache.SinkWindowCache), Mac.

Same model (owned qwen3_own.py, 4-bit), same prompts as the app (system prompt + chat turns,
thinking off), prefill in chunks of 512 like the app, then 60 greedy tokens (EOS ignored).
Threads: first thread of buckets 128 / 1024 / 4096.

Tests
  A. Budget >= all tokens (nothing evicted): logits and tokens must equal the baseline
     (mlx-lm KVCache) -- max |Δlogit| <= 1e-5 and identical tokens (CLAUDE.md rule).
     Run at budget 8192 for every thread, and for every (thread, budget) with
     prompt + 60 <= budget.
  B. Budget < tokens: compare against a REFERENCE that keeps the full KV cache and masks it with
     the same rule (query p sees positions < 4 and p-window+1..p). The reference is for testing
     only (masking saves nothing). Differences can only come from summation order (bf16), so we
     report max |Δlogit| (last position of every prefill chunk + every decode step) and the first
     greedy-token mismatch.
  C. Physical size: keys the attention actually receives -- prefill <= budget + 512 (retained
     sinks + window, plus the chunk), decode <= budget; cache holds min(tokens, budget) after
     prefill; KV bytes vs baseline.
  D. Copies (3 replies decode from copies of one prefilled cache): two greedy decodes from two
     copies must be identical, and the original cache must be unchanged by them.

Writes results/sliding/equivalence_mac/<timestamp>/{results.json, NOTES.md}; never overwrites.
Run from repo root: python/.venv/bin/python python/sliding/check_sliding.py
"""

import json
import platform
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # python/ (load_own, check_equivalence)
sys.path.insert(0, str(HERE))

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import KVCache

import load_own
from check_equivalence import git_info, prompt_ids
from sink_cache import SinkWindowCache

ROOT = HERE.parent.parent
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "sliding" / "equivalence_mac"
BUCKETS = [128, 1024, 4096]
BUDGETS = [256, 512, 1024]
FULL_BUDGET = 8192
SINKS = 4
GEN_TOKENS = 60
PREFILL_STEP = 512
TOL_EXACT = 1e-5


class MaskedReferenceCache(KVCache):
    """Full KV cache + mask with the sliding-window+sinks rule. Test reference only."""

    def __init__(self, budget, sinks):
        super().__init__()
        self.window, self.sinks = budget - sinks, sinks

    def make_mask(self, N, return_array=False, window_size=None):
        q = mx.arange(self.offset, self.offset + N)[:, None]
        k = mx.arange(self.offset + N)[None]
        return (k <= q) & ((k < self.sinks) | (k > q - self.window))


class Recorder:
    """Wraps a layer cache, records the number of keys handed to attention."""

    def __init__(self, inner):
        self.inner = inner
        self.max_prefill = 0
        self.max_decode = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def update_and_fetch(self, k, v):
        K, V = self.inner.update_and_fetch(k, v)
        if k.shape[2] == 1:
            self.max_decode = max(self.max_decode, K.shape[2])
        else:
            self.max_prefill = max(self.max_prefill, K.shape[2])
        return K, V

    def make_mask(self, *a, **kw):
        return self.inner.make_mask(*a, **kw)


def prefill(model, ids, cache):
    """Chunked prefill like the app. Returns last-position logits of every chunk [n_chunks, vocab]."""
    prompt = mx.array(ids)
    L, offset, lasts = len(ids), 0, []
    while offset < L:
        end = min(offset + PREFILL_STEP, L) if L - offset > PREFILL_STEP else L
        lg = model(prompt[None, offset:end], cache=cache)[0, -1].astype(mx.float32)
        mx.eval(lg, [s for c in cache for s in (c.keys, c.values)])
        lasts.append(lg)
        offset = end
    return mx.stack(lasts)


def greedy(model, first_logits, cache):
    """GEN_TOKENS greedy tokens; returns (tokens, step logits [GEN_TOKENS, vocab])."""
    logits, tokens, steps = first_logits[None], [], []
    for _ in range(GEN_TOKENS):
        tok = mx.argmax(logits, axis=-1)
        mx.eval(tok)
        tokens.append(tok.item())
        steps.append(logits[0])
        logits = model(tok[:, None], cache=cache)[:, -1, :].astype(mx.float32)
    steps = mx.stack(steps)
    mx.eval(steps)
    return tokens, steps


def maxdiff(a, b):
    return mx.abs(a - b).max().item()


def run(model, ids, make_layer_cache, copies=False):
    rec = [Recorder(make_layer_cache()) for _ in model.layers]
    lasts = prefill(model, ids, rec)
    stored = rec[0].inner.state[0].shape[2]  # tokens held after prefill (state is sliced to valid)
    kv_bytes = sum(a.nbytes for r in rec for a in r.inner.state)
    out = {"lasts": lasts, "stored": stored, "kv_bytes": kv_bytes}
    if copies:
        snap = [mx.array(r.inner.keys) for r in rec]
        c1 = [Recorder(r.inner.copy()) for r in rec]
        c2 = [Recorder(r.inner.copy()) for r in rec]
        t1, s1 = greedy(model, lasts[-1], c1)
        t2, s2 = greedy(model, lasts[-1], c2)
        out["copies_identical"] = t1 == t2 and maxdiff(s1, s2) == 0.0
        out["original_unchanged"] = all(
            mx.array_equal(a, r.inner.keys).item() for a, r in zip(snap, rec))
        out["tokens"], out["steps"] = t1, s1
        out["max_prefill_keys"] = max(r.max_prefill for r in rec)
        out["max_decode_keys"] = max(r.max_decode for r in c1)
    else:
        out["tokens"], out["steps"] = greedy(model, lasts[-1], rec)
        out["max_prefill_keys"] = max(r.max_prefill for r in rec)
        out["max_decode_keys"] = max(r.max_decode for r in rec)
    return out


def compare(a, b):
    first = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None)
    n = GEN_TOKENS if first is None else first + 1  # steps with identical inputs
    return {
        "prefill_max_abs_logit_diff": maxdiff(a["lasts"], b["lasts"]),
        # Only steps before the first token mismatch: afterwards the inputs differ
        "decode_max_abs_logit_diff": maxdiff(a["steps"][:n], b["steps"][:n]),
        "tokens_identical": a["tokens"] == b["tokens"],
        "first_token_mismatch": first,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", action="store_true",
                    help="diagnostic: fp32 activations (model.set_dtype) to separate bf16 noise from logic errors")
    ap.add_argument("--model", help="weights path/repo (default: the workload's model), e.g. the "
                    "pruned SFT folder b1-w5568-4bit-v69k-dwq")
    ap.add_argument("--sys-sinks", action="store_true",
                    help="Window+sys: sinks = whole system block (up to first <|im_end|> + newline)")
    ap.add_argument("--out-base", type=Path, default=OUT_BASE)
    args = ap.parse_args()
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = args.out_base.resolve() / (stamp + ("_fp32" if args.fp32 else ""))
    out_dir.mkdir(parents=True, exist_ok=False)

    work = json.loads(WORKLOAD.read_text())
    threads = [next(t for t in work["threads"] if t["bucket"] == b) for b in BUCKETS]
    model_id = args.model or work["model"]
    model, tokenizer = load_own.load(model_id)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert type(model).__module__ == "qwen3_own", type(model).__module__
    if args.fp32:
        model.set_dtype(mx.float32)  # norms, embeddings/linear scales+biases -> fp32 activations

    rows = []
    for t in threads:
        ids = prompt_ids(tokenizer, work["system_prompt"], t["thread"])
        total = len(ids) + GEN_TOKENS
        sinks = ids.index(im_end) + 2 if args.sys_sinks else SINKS
        base = run(model, ids, KVCache)
        print(f"{t['id']}: {len(ids)} prompt tokens, baseline reply "
              f"{tokenizer.decode(base['tokens']).split('<|im_end|>')[0].strip()!r}")

        for budget in [FULL_BUDGET] + BUDGETS:
            sw = run(model, ids, lambda: SinkWindowCache(budget, sinks), copies=True)
            evicts = total > budget
            row = {"thread": t["id"], "bucket": t["bucket"], "prompt_tokens": len(ids),
                   "budget": budget, "sinks": sinks, "evicts": evicts}
            if not evicts:
                row["test"] = "A (vs baseline)"
                row.update(compare(sw, base))
                row["pass_A"] = row["tokens_identical"] and max(
                    row["prefill_max_abs_logit_diff"], row["decode_max_abs_logit_diff"]) <= TOL_EXACT
            else:
                ref = run(model, ids, lambda: MaskedReferenceCache(budget, sinks))
                row["test"] = "B (vs masked reference)"
                row.update(compare(sw, ref))
                vs_base = compare(sw, base)
                row["vs_baseline_decode_max_abs_logit_diff"] = vs_base["decode_max_abs_logit_diff"]
                row["vs_baseline_tokens_identical"] = vs_base["tokens_identical"]
                del ref
            row.update({
                "max_prefill_keys": sw["max_prefill_keys"],
                "max_decode_keys": sw["max_decode_keys"],
                "stored_after_prefill": sw["stored"],
                "kv_bytes": sw["kv_bytes"], "baseline_kv_bytes": base["kv_bytes"],
                "pass_C": sw["max_prefill_keys"] <= budget + PREFILL_STEP
                and sw["max_decode_keys"] <= budget
                and sw["stored"] == min(len(ids), budget),
                "pass_D": sw["copies_identical"] and sw["original_unchanged"],
                "reply": tokenizer.decode(sw["tokens"]).split("<|im_end|>")[0].strip(),
            })
            rows.append(row)
            print(f"  budget {budget:>5} {row['test']:<24} "
                  f"prefill Δ {row['prefill_max_abs_logit_diff']:.2e} "
                  f"decode Δ {row['decode_max_abs_logit_diff']:.2e} "
                  f"tokens same {row['tokens_identical']} (first diff {row['first_token_mismatch']}) | "
                  f"keys prefill/decode {row['max_prefill_keys']}/{row['max_decode_keys']} "
                  f"stored {row['stored_after_prefill']} | C {row['pass_C']} D {row['pass_D']}")
            del sw
            mx.clear_cache()
        del base
        mx.clear_cache()

    pass_A = all(r["pass_A"] for r in rows if "pass_A" in r)
    pass_C = all(r["pass_C"] for r in rows)
    pass_D = all(r["pass_D"] for r in rows)
    commit, dirty = git_info()
    sinks_desc = "system block (Window+sys)" if args.sys_sinks else str(SINKS)
    cmd = "python/.venv/bin/python python/sliding/check_sliding.py " + " ".join(sys.argv[1:])
    meta = {"timestamp": stamp, "model": model_id, "buckets": BUCKETS, "budgets": BUDGETS,
            "full_budget": FULL_BUDGET, "fp32_activations": args.fp32, "sinks": sinks_desc, "gen_tokens": GEN_TOKENS,
            "prefill_step": PREFILL_STEP, "tol_exact": TOL_EXACT,
            "mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "machine": platform.platform(),
            "git_commit": commit, "git_dirty": dirty,
            "pass_A": pass_A, "pass_C": pass_C, "pass_D": pass_D}
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))

    L = [
        f"# Sliding window + sinks: step 1 check, Mac ({stamp})"
        f"{' -- fp32 activations (diagnostic)' if args.fp32 else ''}",
        "",
        f"- A (budget ≥ tokens → equals baseline, |Δlogit| ≤ {TOL_EXACT}, same tokens): "
        f"**{'PASS' if pass_A else 'FAIL'}**",
        "- B (evicting → vs masked full-cache reference, same rule): see table (summation-order noise "
        "expected; decode Δ is over steps before the first token mismatch only)",
        f"- C (physical size: prefill keys ≤ budget+{PREFILL_STEP}, decode keys ≤ budget, "
        f"stored = min(prompt, budget)): **{'PASS' if pass_C else 'FAIL'}**",
        f"- D (cache copies independent, original unchanged): **{'PASS' if pass_D else 'FAIL'}**",
        "",
        f"- Command: `{cmd.strip()}`",
        f"- Model `{model_id}`, owned qwen3_own.py, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}",
        f"- Git `{commit}`{' (uncommitted changes)' if dirty else ''}; {platform.platform()}",
        f"- Sinks {sinks_desc}; budget = sinks + window; prefill chunks {PREFILL_STEP}; "
        f"{GEN_TOKENS} greedy tokens, EOS ignored",
        "",
        "| thread | prompt | budget | test | prefill Δ | decode Δ | tokens same (first diff) | "
        "keys prefill / decode | stored | KV MB (base) | C | D |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        L.append(
            f"| {r['thread']} | {r['prompt_tokens']} | {r['budget']} | {r['test']} | "
            f"{r['prefill_max_abs_logit_diff']:.2e} | {r['decode_max_abs_logit_diff']:.2e} | "
            f"{r['tokens_identical']} ({r['first_token_mismatch']}) | "
            f"{r['max_prefill_keys']} / {r['max_decode_keys']} | {r['stored_after_prefill']} | "
            f"{r['kv_bytes'] / 2**20:.1f} ({r['baseline_kv_bytes'] / 2**20:.1f}) | "
            f"{r['pass_C']} | {r['pass_D']} |")
    L += ["", "Greedy replies:", ""]
    L += [f"- {r['thread']} @ {r['budget']}: {r['reply']!r}" for r in rows]
    L += ["", "## Observations", "", "_(fill in)_", ""]
    (out_dir / "NOTES.md").write_text("\n".join(L))
    print(f"\nA {pass_A} | C {pass_C} | D {pass_D} -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
