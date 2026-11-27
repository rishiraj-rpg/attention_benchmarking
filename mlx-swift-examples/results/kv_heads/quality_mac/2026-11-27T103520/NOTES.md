# KV-head reduction: quality on the test workload, GQA-8 vs GQA-4 distilled (2026-11-27T103520)

- Command: `python/.venv/bin/python python/kv_heads/eval_quality.py --n-kv 4 --weights models/kv_heads/gqa4_distill_long/2026-11-27T023336/attn_weights.safetensors`
- Note: the script crashed while writing this file (relative `--weights` path; fixed afterwards). NOTES.md was rebuilt from `summary.csv`; all data files are from the run itself.
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx / mlx-lm as in the previous quality run, macOS-26.7.1-arm64-arm-64bit
- Git: `3ea76b5` (uncommitted changes: distill_long.py)
- GQA-4 distilled weights: `models/kv_heads/gqa4_distill_long/2026-11-27T023336/attn_weights.safetensors`
- Workload: `workloads/dailydialog_buckets.json` (unchanged), 60 threads, buckets [128, 256, 512, 1024, 2048, 4096]
- Ref PPL: perplexity of the real next message (+ `<|im_end|>`) given the app prompt, pooled over tokens. KL / top-1 on the same positions. Replies: app procedure (3 sampled x 60 tokens, EOS ignored, cut at EOS); F1 = word-overlap with the reference (rough); distinct-2 = unique bigram ratio over the 3 replies.

| Config | Bucket | Ref PPL | KL vs GQA-8 (median) | Top-1 vs GQA-8 | F1 vs ref | distinct-2 | think leaks | KV MB |
|---|---|---|---|---|---|---|---|---|
| GQA-8 | 128 | 660.7 | 0.000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| GQA-8 | 256 | 528.0 | 0.000 | 100.0% | 0.100 | 0.62 | 0 | 27.7 |
| GQA-8 | 512 | 204.0 | 0.000 | 100.0% | 0.121 | 0.65 | 0 | 55.7 |
| GQA-8 | 1024 | 561.9 | 0.000 | 100.0% | 0.093 | 0.61 | 0 | 112.7 |
| GQA-8 | 2048 | 248.1 | 0.000 | 100.0% | 0.112 | 0.70 | 0 | 222.6 |
| GQA-8 | 4096 | 99.6 | 0.000 | 100.0% | 0.078 | 0.72 | 0 | 448.2 |
| GQA-8 | all | 313.9 | 0.000 | 100.0% | 0.099 | 0.65 | 0 | 84.3 |
| GQA-4 distilled | 128 | 32.6 | 0.825 | 64.4% | 0.077 | 0.85 | 0 | 7.2 |
| GQA-4 distilled | 256 | 35.0 | 0.976 | 58.4% | 0.105 | 0.81 | 0 | 13.8 |
| GQA-4 distilled | 512 | 27.6 | 1.002 | 59.5% | 0.133 | 0.90 | 0 | 27.8 |
| GQA-4 distilled | 1024 | 35.9 | 0.943 | 64.9% | 0.094 | 0.84 | 0 | 56.3 |
| GQA-4 distilled | 2048 | 28.6 | 0.995 | 60.6% | 0.100 | 0.90 | 0 | 111.3 |
| GQA-4 distilled | 4096 | 20.0 | 0.716 | 67.9% | 0.104 | 0.90 | 0 | 224.1 |
| GQA-4 distilled | all | 29.5 | 0.884 | 62.6% | 0.102 | 0.87 | 0 | 42.1 |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

- Weights: long-context distilled GQA-4 (`distill_long/2026-11-27T023336`, 400 steps of up to 4096-token threads on top of the 256-token distillation). Compared with `quality_mac/2026-11-27T005856` (256-token distillation only).
- Median KL vs GQA-8 by bucket (before -> now): 128: 0.93->0.82, 256: 1.24->0.98, 512: 1.25->1.00, 1024: 1.66->0.94, 2048: 2.42->0.99, 4096: 2.79->**0.72**; all: 1.49->0.88. Top-1 agreement: 52%->63% overall (4096: 42%->68%).
- `</think>` leaks: 30/60 -> **0/60**. The long-context failure is fixed.
- Quality no longer degrades with length; it is flat at ~0.7-1.0 nats in every bucket. Short buckets also improved, so there is no regression.
- Replies are fluent and on-topic at 1024-4096 (e.g. b4096_01: "I mean, you don't have to do everything." vs GQA-8 "...you don't need to do everything. Just the basics."). They are often worded differently from GQA-8 but are plausible.
- Ref PPL (29.5 vs GQA-8 313.9) is NOT evidence that GQA-4 is better: GQA-8 is confidently wrong on turn-boundary tokens (see LOG.md, step 3). The student is less peaked, which makes it lower. KL/top-1/leaks/replies are the evidence.
- Remaining gap: KL ~0.9 nats/token means GQA-4 still differs noticeably from GQA-8 token by token (top-1 63%). It is usable, but it is not equivalent.
