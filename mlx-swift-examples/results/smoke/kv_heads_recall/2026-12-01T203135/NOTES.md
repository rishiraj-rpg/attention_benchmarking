# Planted-fact recall: sliding window + sinks vs Baseline, Mac (2026-12-01T203135)

- Command: `python/.venv/bin/python python/sliding/eval_recall.py --threads-per-bucket 1 --model models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled --label 'GQA-4 (distilled)' --configs Baseline Control --out-base results/smoke/kv_heads_recall`
- Model: `models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled` (4-bit, 4 KV heads), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Configs run: GQA-4 (distilled), Control (GQA-4 (distilled), no fact)
- Git: `934f29f` (uncommitted changes)
- Workload: `workloads/planted_facts.json`, 6 threads, buckets [128, 256, 512, 1024, 2048, 4096]; fact at tokens 74..~118, question at the end
- Configs: Baseline; Window+sys-512/1024 (74 sinks = system block); Window-1024 (4 sinks); Control = Baseline on the same thread without the planted fact
- recall greedy: answer in the greedy reply (40 tokens max). recall sampled: share of the 3 app-style replies containing it. answer logprob: log P(reply starts with the answer), median. fact kept: share of the fact's tokens in the cache after prefill.

## Recall, greedy reply

| bucket | GQA-4 (distilled) | Control (GQA-4 (distilled), no fact) |
|---|---|---|
| 128 | 0% | 0% |
| 256 | 0% | 0% |
| 512 | 0% | 0% |
| 1024 | 0% | 0% |
| 2048 | 0% | 0% |
| 4096 | 0% | 0% |
| all | 0% | 0% |

## Recall, 3 sampled replies (app procedure)

| bucket | GQA-4 (distilled) | Control (GQA-4 (distilled), no fact) |
|---|---|---|
| 128 | 33% | 0% |
| 256 | 67% | 0% |
| 512 | 0% | 0% |
| 1024 | 0% | 0% |
| 2048 | 0% | 0% |
| 4096 | 0% | 0% |
| all | 17% | 0% |

## Answer log-prob (median)

| bucket | GQA-4 (distilled) | Control (GQA-4 (distilled), no fact) |
|---|---|---|
| 128 | -6.04 | -19.06 |
| 256 | -7.36 | -15.62 |
| 512 | -12.07 | -17.81 |
| 1024 | -9.99 | -18.11 |
| 2048 | -9.78 | -15.13 |
| 4096 | -10.94 | -17.65 |
| all | -9.89 | -17.73 |

## Fact tokens kept after prefill (mean)

| bucket | GQA-4 (distilled) | Control (GQA-4 (distilled), no fact) |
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
