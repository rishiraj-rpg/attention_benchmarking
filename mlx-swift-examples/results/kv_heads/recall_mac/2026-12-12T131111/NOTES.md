# Planted-fact recall: sliding window + sinks vs Baseline, Mac (2026-12-12T131111)

- Command: `python/.venv/bin/python python/sliding/eval_recall.py --model models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-recallft --label 'GQA-4 (recall-FT)' --configs Baseline Control --out-base results/kv_heads/recall_mac`
- Model: `models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-recallft` (4-bit, 4 KV heads), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Configs run: GQA-4 (recall-FT), Control (GQA-4 (recall-FT), no fact)
- Git: `25eabbb` (uncommitted changes)
- Workload: `workloads/planted_facts.json`, 60 threads, buckets [128, 256, 512, 1024, 2048, 4096]; fact at tokens 74..~118, question at the end
- Configs: Baseline; Window+sys-512/1024 (74 sinks = system block); Window-1024 (4 sinks); Control = Baseline on the same thread without the planted fact
- recall greedy: answer in the greedy reply (40 tokens max). recall sampled: share of the 3 app-style replies containing it. answer logprob: log P(reply starts with the answer), median. fact kept: share of the fact's tokens in the cache after prefill.

## Recall, greedy reply

| bucket | GQA-4 (recall-FT) | Control (GQA-4 (recall-FT), no fact) |
|---|---|---|
| 128 | 100% | 0% |
| 256 | 100% | 0% |
| 512 | 90% | 0% |
| 1024 | 90% | 0% |
| 2048 | 70% | 0% |
| 4096 | 70% | 0% |
| all | 87% | 0% |

## Recall, 3 sampled replies (app procedure)

| bucket | GQA-4 (recall-FT) | Control (GQA-4 (recall-FT), no fact) |
|---|---|---|
| 128 | 97% | 0% |
| 256 | 87% | 0% |
| 512 | 83% | 0% |
| 1024 | 80% | 0% |
| 2048 | 77% | 0% |
| 4096 | 50% | 0% |
| all | 79% | 0% |

## Answer log-prob (median)

| bucket | GQA-4 (recall-FT) | Control (GQA-4 (recall-FT), no fact) |
|---|---|---|
| 128 | -1.08 | -15.78 |
| 256 | -1.51 | -12.88 |
| 512 | -2.46 | -14.78 |
| 1024 | -2.58 | -14.76 |
| 2048 | -3.50 | -15.17 |
| 4096 | -5.99 | -16.01 |
| all | -2.46 | -15.38 |

## Fact tokens kept after prefill (mean)

| bucket | GQA-4 (recall-FT) | Control (GQA-4 (recall-FT), no fact) |
|---|---|---|
| 128 | 100% | 0% |
| 256 | 100% | 0% |
| 512 | 100% | 0% |
| 1024 | 100% | 0% |
| 2048 | 100% | 0% |
| 4096 | 100% | 0% |
| all | 100% | 0% |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

_(fill in)_
