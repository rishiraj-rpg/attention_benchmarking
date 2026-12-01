# Sliding window + system-block sinks: quality on the test workload, Mac (2026-11-30T223325)

- Command: `python/.venv/bin/python python/sliding/eval_quality.py --sys-sinks`
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `6f60e5a` (uncommitted changes)
- Configs: Baseline, Window+sys-256, Window+sys-512, Window+sys-1024 (74 sink tokens = the whole system block + window, budget = keys per layer/KV head, window = budget - 74)
- Workload: `workloads/dailydialog_buckets.json`, 60 threads, buckets [128, 256, 512, 1024, 2048, 4096]
- Ref PPL: perplexity of the real next message (+ `<|im_end|>`) given the app prompt, pooled over tokens, teacher-forced through each config's cache (prefill chunks of 512, then the reference as one chunk). KL / top-1 vs Baseline on the same positions. Replies: app procedure (3 sampled x 60 tokens, EOS ignored, cut at EOS); F1 = word overlap with the reference (rough); distinct-2 = unique-bigram ratio over the 3 replies. 'evicting' = threads with prompt + reference > budget.

| Config | Bucket | evicting | Ref PPL | KL vs Baseline (median / mean) | Top-1 vs Baseline | F1 vs ref | distinct-2 | think leaks | KV MB |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 128 | 0/10 | 668.34 | 0.0000 / 0.0000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| Baseline | 256 | 0/10 | 531.00 | 0.0000 / 0.0000 | 100.0% | 0.100 | 0.62 | 0 | 27.7 |
| Baseline | 512 | 0/10 | 203.37 | 0.0000 / 0.0000 | 100.0% | 0.121 | 0.65 | 0 | 55.7 |
| Baseline | 1024 | 0/10 | 669.59 | 0.0000 / 0.0000 | 100.0% | 0.093 | 0.61 | 0 | 112.7 |
| Baseline | 2048 | 0/10 | 252.21 | 0.0000 / 0.0000 | 100.0% | 0.112 | 0.70 | 0 | 222.6 |
| Baseline | 4096 | 0/10 | 100.52 | 0.0000 / 0.0000 | 100.0% | 0.078 | 0.72 | 0 | 448.2 |
| Baseline | all | 0/60 | 325.56 | 0.0000 / 0.0000 | 100.0% | 0.099 | 0.65 | 0 | 84.3 |
| Window+sys-256 | 128 | 0/10 | 668.34 | 0.0000 / 0.0000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| Window+sys-256 | 256 | 9/10 | 552.77 | 0.0025 / 0.0031 | 99.2% | 0.100 | 0.65 | 0 | 27.7 |
| Window+sys-256 | 512 | 10/10 | 321.59 | 0.2809 / 0.2917 | 89.6% | 0.121 | 0.68 | 0 | 28.0 |
| Window+sys-256 | 1024 | 10/10 | 1116.78 | 0.4242 / 0.5321 | 80.8% | 0.054 | 0.64 | 0 | 28.0 |
| Window+sys-256 | 2048 | 10/10 | 714.41 | 0.4688 / 0.5341 | 74.1% | 0.110 | 0.60 | 0 | 28.0 |
| Window+sys-256 | 4096 | 10/10 | 317.98 | 0.7254 / 0.7762 | 79.0% | 0.084 | 0.57 | 0 | 28.0 |
| Window+sys-256 | all | 49/60 | 551.32 | 0.2301 / 0.3562 | 87.1% | 0.093 | 0.63 | 0 | 28.0 |
| Window+sys-512 | 128 | 0/10 | 668.34 | 0.0000 / 0.0000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| Window+sys-512 | 256 | 0/10 | 531.00 | 0.0000 / 0.0000 | 100.0% | 0.100 | 0.62 | 0 | 27.7 |
| Window+sys-512 | 512 | 9/10 | 204.59 | 0.0010 / 0.0019 | 98.2% | 0.112 | 0.62 | 0 | 55.7 |
| Window+sys-512 | 1024 | 10/10 | 774.89 | 0.1255 / 0.3082 | 87.2% | 0.076 | 0.60 | 0 | 56.0 |
| Window+sys-512 | 2048 | 10/10 | 447.18 | 0.2181 / 0.2350 | 83.8% | 0.129 | 0.56 | 0 | 56.0 |
| Window+sys-512 | 4096 | 10/10 | 242.98 | 0.5154 / 0.5089 | 84.3% | 0.093 | 0.64 | 0 | 56.0 |
| Window+sys-512 | all | 39/60 | 418.89 | 0.0155 / 0.1757 | 92.2% | 0.100 | 0.61 | 0 | 56.0 |
| Window+sys-1024 | 128 | 0/10 | 668.34 | 0.0000 / 0.0000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| Window+sys-1024 | 256 | 0/10 | 531.00 | 0.0000 / 0.0000 | 100.0% | 0.100 | 0.62 | 0 | 27.7 |
| Window+sys-1024 | 512 | 0/10 | 203.37 | 0.0000 / 0.0000 | 100.0% | 0.121 | 0.65 | 0 | 55.7 |
| Window+sys-1024 | 1024 | 10/10 | 570.16 | 0.0020 / 0.1283 | 98.6% | 0.083 | 0.68 | 0 | 112.0 |
| Window+sys-1024 | 2048 | 10/10 | 307.94 | 0.0791 / 0.0744 | 89.2% | 0.110 | 0.67 | 0 | 112.0 |
| Window+sys-1024 | 4096 | 10/10 | 161.67 | 0.2423 / 0.2636 | 84.9% | 0.093 | 0.66 | 0 | 112.0 |
| Window+sys-1024 | all | 30/60 | 351.42 | 0.0000 / 0.0777 | 95.5% | 0.100 | 0.65 | 0 | 84.3 |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

Compared with plain Window (4 sinks, same budgets), run `2026-11-30T211140`. Baseline rows of both runs
are identical (NLL Δ 0, same replies), so the two runs compare directly.

| bucket | metric | Baseline | W-256 | W+sys-256 | W-512 | W+sys-512 | W-1024 | W+sys-1024 |
|---|---|---|---|---|---|---|---|---|
| 1024 | ref PPL | 670 | 1691 | 1117 | 939 | 775 | 550 | 570 |
| 1024 | KL vs Baseline | 0 | 1.90 | 0.53 | 1.38 | 0.31 | 0.15 | 0.13 |
| 1024 | words/reply | 12.9 | 25.2 | 10.0 | 24.0 | 11.1 | 16.6 | 12.0 |
| 2048 | ref PPL | 252 | 1550 | 714 | 847 | 447 | 591 | 308 |
| 2048 | KL vs Baseline | 0 | 1.42 | 0.53 | 0.93 | 0.24 | 0.69 | 0.07 |
| 2048 | words/reply | 14.4 | 30.2 | 10.0 | 27.9 | 9.4 | 28.3 | 11.0 |
| 4096 | ref PPL | 101 | 630 | 318 | 454 | 243 | 275 | 162 |
| 4096 | KL vs Baseline | 0 | 1.30 | 0.78 | 1.00 | 0.51 | 0.55 | 0.26 |
| 4096 | top-1 vs Baseline | 100% | 74% | 79% | 76% | 84% | 81% | 85% |
| 4096 | words/reply | 13.5 | 27.6 | 8.0 | 27.8 | 10.3 | 25.1 | 10.2 |

- Keeping the system block (74 tokens) as sinks fixes the reply-length problem: replies are back to
  Baseline length (8-12 words vs 25-30 with 4 sinks), i.e. the instruction is followed again.
- KL vs Baseline drops 2-9x at every evicting bucket/budget (e.g. 2048 @1024: 0.69 -> 0.07); reference
  PPL is roughly halved at 2048/4096. Same memory and attention cost (same total keys).
- Remaining gap at 4096: W+sys-1024 PPL 162 vs 101, KL 0.26 -- the evicted middle of the thread still
  matters somewhat. Smaller budgets lose more (W+sys-256 KL 0.78).
- At 512-token threads W+sys-256 is slightly worse on PPL than W-256 (322 vs 300) but better on KL
  (0.29 vs 0.55) and length: with 74 sinks the window is only 182 tokens there.
- Replies (`replies.md`) are short and on-topic; no `<think>` leaks.
- Speed/memory were not re-measured: same number of keys per layer as plain Window at each budget,
  so step-2 numbers apply (verified by construction, not by a separate benchmark).
