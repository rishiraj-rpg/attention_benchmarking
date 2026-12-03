# TransMLA step 7: quality on the test workload, GQA-8 vs MLA-r512 (2026-12-02T222354)

- Command: `python/.venv/bin/python python/transmla/eval_quality.py`
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `50b9b85` (uncommitted changes)
- MLA weights: `models/transmla/recovery/2026-12-02T171910/mla_weights.safetensors` (step 5a, rank 512; 8-bit, bfloat16, `fast` decode path, as in the step-6 benchmark)
- Workload: `workloads/dailydialog_buckets.json`, 60 threads, buckets [128, 256, 512, 1024, 2048, 4096]
- Metrics as kv_heads/eval_quality.py: Ref PPL = perplexity of the real next message (+ `<|im_end|>`), pooled; KL / top-1 on the same positions; replies = app procedure (3 sampled x 60 tokens, EOS ignored, cut at EOS); F1 = word overlap with the reference; distinct-2 = unique-bigram ratio over the 3 replies.
- GQA-4 rows: copied from `results/kv_heads/quality_mac/2026-11-27T103520/summary.csv` (long-distilled GQA-4, same workload/procedure, earlier run) for reference.

| Config | Bucket | Ref PPL | KL vs GQA-8 (median) | Top-1 vs GQA-8 | F1 vs ref | distinct-2 | think leaks | KV MB |
|---|---|---|---|---|---|---|---|---|
| GQA-8 | 128 | 660.7 | 0.000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| GQA-8 | 256 | 528.0 | 0.000 | 100.0% | 0.100 | 0.62 | 0 | 27.7 |
| GQA-8 | 512 | 204.0 | 0.000 | 100.0% | 0.121 | 0.65 | 0 | 55.7 |
| GQA-8 | 1024 | 561.9 | 0.000 | 100.0% | 0.093 | 0.61 | 0 | 112.7 |
| GQA-8 | 2048 | 248.1 | 0.000 | 100.0% | 0.112 | 0.70 | 0 | 222.6 |
| GQA-8 | 4096 | 99.6 | 0.000 | 100.0% | 0.078 | 0.72 | 0 | 448.2 |
| GQA-8 | all | 313.9 | 0.000 | 100.0% | 0.099 | 0.65 | 0 | 84.3 |
| MLA-r512 | 128 | 652.0 | 0.709 | 70.7% | 0.059 | 0.61 | 0 | 4.0 |
| MLA-r512 | 256 | 395.4 | 0.980 | 75.1% | 0.104 | 0.50 | 0 | 7.8 |
| MLA-r512 | 512 | 176.5 | 0.491 | 74.8% | 0.106 | 0.56 | 0 | 15.7 |
| MLA-r512 | 1024 | 613.9 | 0.630 | 79.6% | 0.093 | 0.60 | 0 | 31.7 |
| MLA-r512 | 2048 | 387.9 | 1.137 | 71.8% | 0.098 | 0.63 | 0 | 62.6 |
| MLA-r512 | 4096 | 145.6 | 0.775 | 74.6% | 0.128 | 0.76 | 0 | 126.1 |
| MLA-r512 | all | 334.4 | 0.693 | 74.4% | 0.098 | 0.61 | 0 | 23.7 |
| GQA-4 distilled (kv_heads run) | 128 | 32.6 | 0.825 | 64.4% | 0.077 | 0.85 | 0 | 7.2 |
| GQA-4 distilled (kv_heads run) | 256 | 35.0 | 0.976 | 58.4% | 0.105 | 0.81 | 0 | 13.8 |
| GQA-4 distilled (kv_heads run) | 512 | 27.6 | 1.002 | 59.5% | 0.133 | 0.90 | 0 | 27.8 |
| GQA-4 distilled (kv_heads run) | 1024 | 35.9 | 0.943 | 64.9% | 0.094 | 0.84 | 0 | 56.3 |
| GQA-4 distilled (kv_heads run) | 2048 | 28.6 | 0.995 | 60.6% | 0.100 | 0.90 | 0 | 111.3 |
| GQA-4 distilled (kv_heads run) | 4096 | 20.0 | 0.716 | 67.9% | 0.104 | 0.90 | 0 | 224.1 |
| GQA-4 distilled (kv_heads run) | all | 29.5 | 0.884 | 62.6% | 0.102 | 0.87 | 0 | 42.1 |

Replies: `replies.md`; per thread: `per_thread.csv`.
