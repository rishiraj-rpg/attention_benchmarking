# KV-head reduction: quality on the test workload, GQA-8 vs GQA-4 distilled (2026-12-12T140638)

- **Note:** the rows labelled "GQA-4 distilled" in this run are the **GQA-4 recall fine-tune** (`recall_ft/2026-12-12T084708`, step 200); the label is fixed in `eval_quality.py`.
- Command: `python/.venv/bin/python python/kv_heads/eval_quality.py --n-kv 4 --weights models/kv_heads/gqa4_recall_ft/2026-12-12T084708/attn_weights.safetensors`
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `25eabbb` (uncommitted changes)
- GQA-4 distilled weights: `models/kv_heads/gqa4_recall_ft/2026-12-12T084708/attn_weights.safetensors`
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
| GQA-4 distilled | 128 | 35.2 | 0.854 | 65.0% | 0.077 | 0.82 | 0 | 7.2 |
| GQA-4 distilled | 256 | 34.8 | 0.992 | 63.1% | 0.076 | 0.81 | 0 | 13.8 |
| GQA-4 distilled | 512 | 25.0 | 0.974 | 63.6% | 0.123 | 0.79 | 0 | 27.8 |
| GQA-4 distilled | 1024 | 34.6 | 0.891 | 62.2% | 0.108 | 0.80 | 0 | 56.3 |
| GQA-4 distilled | 2048 | 31.1 | 1.034 | 59.8% | 0.106 | 0.83 | 0 | 111.3 |
| GQA-4 distilled | 4096 | 16.1 | 0.641 | 64.3% | 0.105 | 0.83 | 0 | 224.1 |
| GQA-4 distilled | all | 28.4 | 0.903 | 63.0% | 0.099 | 0.81 | 0 | 42.1 |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

_(fill in)_
