# Planted-fact recall: sliding window + sinks vs Baseline, Mac (2026-12-01T165333)

- Command: `python/.venv/bin/python python/sliding/eval_recall.py --threads-per-bucket 1`
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `1a7f9e7` (uncommitted changes)
- Workload: `workloads/planted_facts.json`, 6 threads, buckets [128, 256, 512, 1024, 2048, 4096]; fact at tokens 74..~118, question at the end
- Configs: Baseline; Window+sys-512/1024 (74 sinks = system block); Window-1024 (4 sinks); Control = Baseline on the same thread without the planted fact
- recall greedy: answer in the greedy reply (40 tokens max). recall sampled: share of the 3 app-style replies containing it. answer logprob: log P(reply starts with the answer), median. fact kept: share of the fact's tokens in the cache after prefill.

## Recall, greedy reply

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 | Control (Baseline, no fact) |
|---|---|---|---|---|---|
| 128 | 100% | 100% | 100% | 100% | 0% |
| 256 | 100% | 100% | 100% | 100% | 0% |
| 512 | 100% | 0% | 100% | 100% | 0% |
| 1024 | 100% | 0% | 0% | 100% | 0% |
| 2048 | 100% | 0% | 0% | 0% | 0% |
| 4096 | 100% | 0% | 0% | 0% | 0% |
| all | 100% | 33% | 50% | 67% | 0% |

## Recall, 3 sampled replies (app procedure)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 | Control (Baseline, no fact) |
|---|---|---|---|---|---|
| 128 | 100% | 100% | 100% | 100% | 0% |
| 256 | 100% | 100% | 100% | 100% | 0% |
| 512 | 100% | 0% | 100% | 100% | 0% |
| 1024 | 100% | 0% | 0% | 100% | 0% |
| 2048 | 100% | 0% | 0% | 0% | 0% |
| 4096 | 100% | 0% | 0% | 0% | 0% |
| all | 100% | 33% | 50% | 67% | 0% |

## Answer log-prob (median)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 | Control (Baseline, no fact) |
|---|---|---|---|---|---|
| 128 | -0.07 | -0.07 | -0.07 | -0.07 | -25.73 |
| 256 | -0.04 | -0.04 | -0.04 | -0.04 | -25.43 |
| 512 | -0.00 | -24.08 | -0.00 | -0.00 | -24.09 |
| 1024 | -0.00 | -29.31 | -28.31 | -0.58 | -28.74 |
| 2048 | -0.00 | -25.32 | -23.55 | -24.69 | -24.80 |
| 4096 | -0.61 | -25.73 | -25.56 | -30.61 | -28.97 |
| all | -0.02 | -24.70 | -11.81 | -0.33 | -25.58 |

## Fact tokens kept after prefill (mean)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 | Control (Baseline, no fact) |
|---|---|---|---|---|---|
| 128 | 100% | 100% | 100% | 100% | 0% |
| 256 | 100% | 100% | 100% | 100% | 0% |
| 512 | 100% | 0% | 100% | 100% | 0% |
| 1024 | 100% | 0% | 18% | 100% | 0% |
| 2048 | 100% | 0% | 0% | 0% | 0% |
| 4096 | 100% | 0% | 0% | 0% | 0% |
| all | 100% | 33% | 53% | 67% | 0% |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

_(fill in)_
