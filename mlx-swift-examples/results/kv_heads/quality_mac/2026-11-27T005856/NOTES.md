# KV-head reduction: quality on the test workload, GQA-8 vs GQA-4 distilled (2026-11-27T005856)

- Command: `python/.venv/bin/python python/kv_heads/eval_quality.py --n-kv 4`
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `d79210e` (uncommitted changes)
- GQA-4 distilled weights: `models/kv_heads/gqa4_distill/2026-11-26T202730/attn_weights.safetensors`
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
| GQA-4 distilled | 128 | 62.8 | 0.935 | 62.3% | 0.069 | 0.76 | 0 | 7.2 |
| GQA-4 distilled | 256 | 67.6 | 1.242 | 55.3% | 0.116 | 0.79 | 1 | 13.8 |
| GQA-4 distilled | 512 | 49.0 | 1.251 | 55.9% | 0.108 | 0.86 | 0 | 27.8 |
| GQA-4 distilled | 1024 | 68.6 | 1.657 | 58.7% | 0.072 | 0.70 | 10 | 56.3 |
| GQA-4 distilled | 2048 | 73.5 | 2.420 | 40.2% | 0.059 | 0.78 | 9 | 111.3 |
| GQA-4 distilled | 4096 | 54.2 | 2.795 | 41.6% | 0.079 | 0.61 | 10 | 224.1 |
| GQA-4 distilled | all | 61.6 | 1.492 | 52.3% | 0.084 | 0.75 | 30 | 42.1 |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

- **Quality degrades with thread length.** KL vs GQA-8 (median) rises from 0.94 at 128 tokens to 1.24-1.25 at 256-512, 1.66 at 1024, 2.42 at 2048 and 2.80 at 4096. Top-1 agreement falls from 62% to 41%. Likely cause: distillation used only 256-token chunks, so the student never learned to use 1k-4k-token contexts with 4 KV heads.
- **`</think>` leaks at long context.** 30 of 60 threads have a leak in at least one reply: 0/10 at 128, 1/10 at 256, 0/10 at 512, 10/10 at 1024, 9/10 at 2048, 10/10 at 4096. GQA-8 has none. The student emits an extra `</think>` after the template's empty think block. App replies at ≥1024 tokens would show it.
- **Short threads (≤512) are usable.** Replies are on-topic and natural, e.g. b256_03 "Thanks, but I'm fine. Just a little tired." vs GQA-8 "Thanks, Dr. Ford. I'll take it easy for a while." F1 vs. reference is similar (0.07-0.12 vs 0.09-0.12).
- **Reference-reply perplexity is not trustworthy for this comparison.** GQA-4 scores 61.6 vs GQA-8's 313.9, the same direction as the validation-set artifact (`distill/…/NOTES.md`): the smoother student is penalised less where GQA-8 is confidently wrong. It was not broken down per token here (unverified). KL / top-1 / leaks / replies are the reliable signals.
- **GQA-8 replies are often near-identical across the 3 samples** (distinct-2 0.65 vs 0.75). Higher student diversity partly reflects less confidence, not better replies.
- **KV memory halves as expected**, e.g. 448 → 224 MB at 4096 tokens (median).
- Eval wall time ~29 min.
