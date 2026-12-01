# Sliding window + sinks: quality on the test workload, Mac (2026-11-30T211140)

- Command: `python/.venv/bin/python python/sliding/eval_quality.py`
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `7b0ddc6` (uncommitted changes)
- Configs: Baseline, Window-256, Window-512, Window-1024 (4 sinks + window, budget = keys per layer/KV head)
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
| Window-256 | 128 | 0/10 | 668.34 | 0.0000 / 0.0000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| Window-256 | 256 | 9/10 | 552.03 | 0.0017 / 0.0067 | 98.5% | 0.102 | 0.64 | 0 | 27.7 |
| Window-256 | 512 | 10/10 | 300.10 | 0.3276 / 0.5540 | 83.0% | 0.136 | 0.71 | 0 | 28.0 |
| Window-256 | 1024 | 10/10 | 1690.62 | 2.1001 / 1.9018 | 70.9% | 0.105 | 0.63 | 0 | 28.0 |
| Window-256 | 2048 | 10/10 | 1550.39 | 1.2298 / 1.4204 | 71.4% | 0.133 | 0.69 | 0 | 28.0 |
| Window-256 | 4096 | 10/10 | 629.73 | 0.8559 / 1.3004 | 73.9% | 0.150 | 0.62 | 0 | 28.0 |
| Window-256 | all | 49/60 | 732.69 | 0.3286 / 0.8639 | 83.0% | 0.119 | 0.65 | 0 | 28.0 |
| Window-512 | 128 | 0/10 | 668.34 | 0.0000 / 0.0000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| Window-512 | 256 | 0/10 | 531.00 | 0.0000 / 0.0000 | 100.0% | 0.100 | 0.62 | 0 | 27.7 |
| Window-512 | 512 | 9/10 | 213.71 | 0.0010 / 0.0074 | 98.8% | 0.106 | 0.66 | 0 | 55.7 |
| Window-512 | 1024 | 10/10 | 938.68 | 1.4617 / 1.3817 | 74.6% | 0.107 | 0.63 | 0 | 56.0 |
| Window-512 | 2048 | 10/10 | 847.13 | 0.6786 / 0.9263 | 75.8% | 0.157 | 0.68 | 0 | 56.0 |
| Window-512 | 4096 | 10/10 | 453.84 | 0.7282 / 0.9978 | 76.4% | 0.157 | 0.65 | 0 | 56.0 |
| Window-512 | all | 39/60 | 531.43 | 0.0951 / 0.5522 | 87.6% | 0.120 | 0.64 | 0 | 56.0 |
| Window-1024 | 128 | 0/10 | 668.34 | 0.0000 / 0.0000 | 100.0% | 0.090 | 0.61 | 0 | 14.4 |
| Window-1024 | 256 | 0/10 | 531.00 | 0.0000 / 0.0000 | 100.0% | 0.100 | 0.62 | 0 | 27.7 |
| Window-1024 | 512 | 0/10 | 203.37 | 0.0000 / 0.0000 | 100.0% | 0.121 | 0.65 | 0 | 55.7 |
| Window-1024 | 1024 | 10/10 | 550.39 | 0.0051 / 0.1503 | 96.0% | 0.102 | 0.63 | 0 | 112.0 |
| Window-1024 | 2048 | 10/10 | 591.12 | 0.5116 / 0.6935 | 81.2% | 0.127 | 0.66 | 0 | 112.0 |
| Window-1024 | 4096 | 10/10 | 274.96 | 0.4590 / 0.5447 | 81.3% | 0.167 | 0.70 | 0 | 112.0 |
| Window-1024 | all | 30/60 | 419.60 | 0.0000 / 0.2314 | 93.1% | 0.118 | 0.65 | 0 | 84.3 |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

- Sanity: where prompt + reference fit in the budget (0 evicting threads), every metric and every reply is
  identical to Baseline (KL 0, top-1 100%), as required.
- Quality cost grows once the thread exceeds the budget. Reference-reply PPL (Baseline -> W1024 / W512 / W256):
  1024 tok: 670 -> 550 / 939 / 1691; 2048: 252 -> 591 / 847 / 1550; 4096: 101 -> 275 / 454 / 630.
  KL vs Baseline (mean) at 4096: 0.54 / 1.00 / 1.30; top-1 agreement 81% / 76% / 74%.
  Larger budget = closer to Baseline, monotonically, at every evicting bucket.
  (W1024 at the 1024 bucket: PPL 550 < 670 with KL 0.15 -- prompts are ~1024-1037 tokens, so only a
  few tokens are evicted; one-bucket noise on a PPL that is already very high for Baseline.)
- **Replies get ~2x longer** when evicting: mean words per reply at 4096: Baseline 13.5, W1024 25.1,
  W512 27.8, W256 27.6 (same pattern at 1024/2048). Cause: the system prompt (74 tokens: "Reply ... in
  one short, casual text message" + 2 short examples) sits at the start of the prompt; the 4 sinks are
  only `<|im_start|>system\nYou`, so the instruction and examples are evicted once the thread passes
  the budget. The model then writes longer replies (EOS later; benchmark decodes 60 tokens anyway).
- Word-F1 vs reference goes UP with the window (0.078 -> 0.15-0.17 at 4096). This is an artifact of the
  longer replies (more words -> more overlap), not better replies. Do not use F1 as a quality signal here.
- Reply content (replies.md) stays on-topic: the last turns are inside the window, and DailyDialog
  replies mostly depend on the last few turns. Replies drift in style (longer, add new content)
  rather than becoming wrong. No `<think>` leaks in any config.
- Not tested yet: recall of a fact planted early in the thread (no such threads in the workload) --
  the case where the window should fail outright.
- Suggested variant (not run): keep the whole system block as sinks (74 tokens + window) instead of
  4 tokens -- would preserve the instruction at the cost of 70 extra keys.
