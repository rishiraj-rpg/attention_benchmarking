# KV-head reduction experiment (GQA-8 → GQA-4 / GQA-2 / MQA-1)

Separate from the baseline and the 4 attention methods. Merges Qwen3-1.7B-4bit's 8 KV heads into
n ∈ {4, 2, 1} by mean-pooling adjacent heads' K/V projection weights (dequantize → pool →
requantize, group 64 / 4 bit), no retraining. GQA-8 = stock checkpoint (bypass). Reuses
`python/qwen3_own.py` / `load_own.py` unchanged; the model is modified in memory.

| File | Purpose |
|---|---|
| `convert.py` | `reduce_kv_heads(model, n)`, `load_reduced(kv_heads_override=n)` |
| `validate.py` | step 1: roundtrip, bypass bit-exactness, shapes, KV bytes, 4096 generation |
| `check_mapping.py` | exact head-mapping test (duplicate heads, pool, logits must be equal) |
| `diagnose.py` | step 0: K-only / V-only / both pooling, re-pack control; perplexity, KL, top-1 vs GQA-8 on DailyDialog validation |
| `recover_layerwise.py` | step 1: per-layer K/V reconstruction toward GQA-8 (`--trial` for timing), then validation eval + replies |
| `distill_lora.py` | step 3: LoRA (q/k/v/o) distillation toward GQA-8, KL loss; `--trial` for timing; use `--grad-checkpoint --chunk 256` on 8 GB |
| `nll_breakdown.py` | per-token NLL: where perplexity differences between GQA-8 and distilled GQA-4 come from |
| `eval_quality.py` | quality on the test workload: reference-reply PPL, KL/top-1 vs GQA-8 per bucket, app-style replies, `</think>` leaks |
| `distill_long.py` | step 3b: long-context LoRA distillation (app-format 512-4096-token threads, KL on last 128 + reply positions) |
| `export.py` | export a reduced-KV model as a standalone MLX folder (for the iPhone app) + bit-exact check vs the evaluated model |
| `llm_judge.py` | pairwise LLM-as-judge (OpenAI, both A/B orders) GQA-8 vs GQA-4 replies + blind human spot-check sheet |
| `bench.py` | step 4: Mac speed/memory benchmark, GQA-8 vs reduced config interleaved per thread (same per-run procedure/CSV as bench_mac.py) |
| `sdpa_micro.py` | decode-step attention kernel time vs KV heads |
| `decode_ab.py` | interleaved real-model decode timing GQA-8 vs GQA-4 |

Results: `results/kv_heads/<step>/<timestamp>/` (never overwritten).

Run from repo root: `python/.venv/bin/python python/kv_heads/validate.py`
