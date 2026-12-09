# Sliding window + system-block sinks: quality on the test workload, Mac (2026-12-09T173748)

- Command: `python/.venv/bin/python python/sliding/eval_quality.py --budgets 1024 --sys-sinks --model b1-w5568-4bit-v69k-dwq --out-base results/pruned_sft/quality_mac`
- Model: `b1-w5568-4bit-v69k-dwq` (4-bit), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `affa549` (uncommitted changes)
- Configs: Baseline, Window+sys-1024 (76 sink tokens = the whole system block + window, budget = keys per layer/KV head, window = budget - 76)
- Workload: `workloads/dailydialog_buckets.json`, 60 threads, buckets [128, 256, 512, 1024, 2048, 4096]
- Ref PPL: perplexity of the real next message (+ `<|im_end|>`) given the app prompt, pooled over tokens, teacher-forced through each config's cache (prefill chunks of 512, then the reference as one chunk). KL / top-1 vs Baseline on the same positions. Replies: app procedure (3 sampled x 60 tokens, EOS ignored, cut at EOS); F1 = word overlap with the reference (rough); distinct-2 = unique-bigram ratio over the 3 replies. 'evicting' = threads with prompt + reference > budget.

| Config | Bucket | evicting | Ref PPL | KL vs Baseline (median / mean) | Top-1 vs Baseline | F1 vs ref | distinct-2 | think leaks | KV MB |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 128 | 0/10 | 134.87 | 0.0000 / 0.0000 | 100.0% | 0.107 | 0.74 | 0 | 14.7 |
| Baseline | 256 | 0/10 | 147.61 | 0.0000 / 0.0000 | 100.0% | 0.135 | 0.83 | 3 | 28.2 |
| Baseline | 512 | 0/10 | 96.39 | 0.0000 / 0.0000 | 100.0% | 0.138 | 0.78 | 4 | 56.3 |
| Baseline | 1024 | 0/10 | 140.12 | 0.0000 / 0.0000 | 100.0% | 0.118 | 0.87 | 5 | 113.6 |
| Baseline | 2048 | 0/10 | 103.76 | 0.0000 / 0.0000 | 100.0% | 0.174 | 0.86 | 9 | 224.9 |
| Baseline | 4096 | 0/10 | 105.36 | 0.0000 / 0.0000 | 100.0% | 0.164 | 0.87 | 9 | 451.3 |
| Baseline | all | 0/60 | 119.30 | 0.0000 / 0.0000 | 100.0% | 0.139 | 0.82 | 30 | 85.5 |
| Window+sys-1024 | 128 | 0/10 | 134.87 | 0.0000 / 0.0000 | 100.0% | 0.107 | 0.74 | 0 | 14.7 |
| Window+sys-1024 | 256 | 0/10 | 147.61 | 0.0000 / 0.0000 | 100.0% | 0.135 | 0.83 | 3 | 28.2 |
| Window+sys-1024 | 512 | 0/10 | 96.39 | 0.0000 / 0.0000 | 100.0% | 0.138 | 0.78 | 4 | 56.3 |
| Window+sys-1024 | 1024 | 10/10 | 140.31 | 0.0022 / 0.0037 | 96.9% | 0.102 | 0.85 | 4 | 112.0 |
| Window+sys-1024 | 2048 | 10/10 | 97.01 | 0.0380 / 0.0381 | 90.3% | 0.140 | 0.79 | 7 | 112.0 |
| Window+sys-1024 | 4096 | 10/10 | 110.52 | 0.0818 / 0.1083 | 86.5% | 0.154 | 0.86 | 7 | 112.0 |
| Window+sys-1024 | all | 30/60 | 118.95 | 0.0006 / 0.0250 | 95.6% | 0.129 | 0.81 | 25 | 85.1 |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

- Final-experiment step 4: Pruned SFT + Window+sys-1024 (76-token system block as sinks) vs **Pruned SFT's own
  Baseline**. KL is not comparable to the stock model's absolute quality, only to its own window run.
- Built-in check: 128–512 nothing evicted → KL 0, identical replies.
- KL median 0.002 / 0.038 / 0.082 at 1K / 2K / 4K; top-1 agreement 97 / 90 / 87%. Ref PPL 105 → 111 at 4K (+5%).
- Smaller than the window's cost on stock Qwen3-1.7B (`results/sliding/quality_mac/2026-11-30T223325`, slide value):
  KL median at 4K 0.24, ref PPL 101 → 162. Top-1 agreement is similar (85% stock vs 87% pruned), so the
  pruned SFT model's next-token distribution moves less when old context is evicted (it relies less on far
  context; recall test agrees: it uses early facts less often even when they are kept).
- think leaks (any `<think>`/`</think>` in the 3 replies): Baseline 30/60, window 25/60. Known Pruned SFT behaviour with
  the app prompt (iPhone: 29/60 and 27/60), stripped in the app; not caused by the window.
- First attempt (2026-12-09T154132) stalled when the Mac hibernated at 1% battery; killed, empty folder removed,
  rerun under `caffeinate -i`.
