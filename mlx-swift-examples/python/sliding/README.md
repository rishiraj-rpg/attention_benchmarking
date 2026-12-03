# Sliding window + attention sinks (method 2, StreamingLLM-style)

Separate from the baseline code and the KV-head experiment: nothing in `python/qwen3_own.py`,
`bench_mac.py`, `check_equivalence.py` or `python/kv_heads/` is changed. The owned Qwen3
attention (GQA, 16 query / 8 KV heads) is used as is; only the per-layer KV cache differs.

Rule: a query at absolute position p attends to positions 0..3 (sinks) and p-W+1..p (window).
Budget = 4 + W keys per layer and KV head. Tokens outside are physically dropped (not masked).
RoPE positions stay absolute (threads ≤ 4096 tokens, far below Qwen3's trained 40K context).

| File | Purpose |
|---|---|
| `sink_cache.py` | `SinkWindowCache(budget, sinks=4)`, `make_cache(model, budget)`, `copy_cache(cache)` |
| `check_sliding.py` | step 1: budget ≥ tokens equals baseline bit-exactly; evicting vs masked full-cache reference; physical size; cache copies (`--fp32` diagnostic) |

Why not mlx-lm's `RotatingKVCache(max_size, keep=4)`: its multi-token (prefill) mask is a plain
window over cache slots, so inside a prefill chunk the sinks are masked out for every query after
the first. Sinks only count during single-token decode.

Variants: **Window** = 4 sinks (StreamingLLM); **Window+sys** (`eval_quality.py --sys-sinks`) = the whole
74-token system block as sinks, same total budget. Window+sys keeps the reply instruction and is much
closer to Baseline (results/sliding/quality_mac/2026-11-30T223325).

iPhone: Swift port in `Applications/LLMEval/Models/SinkWindowCache.swift` (`SinkWindowCache`, `CacheConfig`);
app methods "Window" / "Window+sys" + KV budget picker; CSV labels `Window-<budget>` / `Window+sys-<budget>`;
in-app "Check window" (budget 8192 must equal Baseline; budget 256 must physically evict).

Results: `results/sliding/<step>/<timestamp>/` (never overwritten).
Run from repo root: `python/.venv/bin/python python/sliding/check_sliding.py`
