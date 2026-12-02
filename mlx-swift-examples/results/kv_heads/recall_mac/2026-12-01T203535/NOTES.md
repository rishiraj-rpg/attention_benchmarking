# Planted-fact recall: sliding window + sinks vs Baseline, Mac (2026-12-01T203535)

- Command: `python/.venv/bin/python python/sliding/eval_recall.py --model models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled --label 'GQA-4 (distilled)' --configs Baseline Control --out-base results/kv_heads/recall_mac`
- Model: `models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled` (4-bit, 4 KV heads), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Configs run: GQA-4 (distilled), Control (GQA-4 (distilled), no fact)
- Git: `934f29f` (uncommitted changes)
- Workload: `workloads/planted_facts.json`, 60 threads, buckets [128, 256, 512, 1024, 2048, 4096]; fact at tokens 74..~118, question at the end
- Configs: Baseline; Window+sys-512/1024 (74 sinks = system block); Window-1024 (4 sinks); Control = Baseline on the same thread without the planted fact
- recall greedy: answer in the greedy reply (40 tokens max). recall sampled: share of the 3 app-style replies containing it. answer logprob: log P(reply starts with the answer), median. fact kept: share of the fact's tokens in the cache after prefill.

## Recall, greedy reply

| bucket | GQA-4 (distilled) | Control (GQA-4 (distilled), no fact) |
|---|---|---|
| 128 | 40% | 0% |
| 256 | 10% | 0% |
| 512 | 10% | 0% |
| 1024 | 0% | 0% |
| 2048 | 0% | 0% |
| 4096 | 0% | 0% |
| all | 10% | 0% |

## Recall, 3 sampled replies (app procedure)

| bucket | GQA-4 (distilled) | Control (GQA-4 (distilled), no fact) |
|---|---|---|
| 128 | 30% | 0% |
| 256 | 13% | 0% |
| 512 | 3% | 0% |
| 1024 | 3% | 0% |
| 2048 | 0% | 0% |
| 4096 | 0% | 0% |
| all | 8% | 0% |

## Answer log-prob (median)

| bucket | GQA-4 (distilled) | Control (GQA-4 (distilled), no fact) |
|---|---|---|
| 128 | -6.76 | -18.55 |
| 256 | -9.61 | -15.68 |
| 512 | -12.65 | -17.08 |
| 1024 | -11.26 | -16.71 |
| 2048 | -11.66 | -15.73 |
| 4096 | -15.25 | -17.83 |
| all | -10.96 | -16.85 |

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

- Note: the title and the generic "Configs:" line come from the shared script (`python/sliding/eval_recall.py`); this run is GQA-4 (distilled) weights with the full cache + its no-fact control only ("Configs run"). GQA-8 Baseline reference: `results/sliding/recall_mac/2026-12-01T170802` (same workload, same script, same seeds).
- **GQA-4 has lost long-range recall although every token is in the cache.** Greedy recall 10% overall (GQA-8: 87%): 40% at 128 tokens (fact ~50 tokens back), 10% at 256-512, 0% from 1024 on. Sampled: 8% (GQA-8: 88%).
- At >=512 tokens its replies are mostly the same as its no-fact control replies (same text, invented codes like "1234"), i.e. the question is answered without attending to the fact.
- The answer log-prob is still above the control (-11 vs -17 median), so some trace of the fact reaches the output, but far from GQA-8 (-0.6 to -6.5) and not enough to produce it.
- Likely cause: pooling 8 -> 4 KV heads + distillation on DailyDialog matched GQA-8's next-token distribution on chat text (KL 0.88), which is dominated by local context; precise retrieval of an arbitrary token far back (an induction/copy behaviour) was not recovered. KL/top-1 and the LLM judge did not show this.
- Smoke run (1 thread/bucket): `results/smoke/kv_heads_recall/2026-12-01T203135`.
