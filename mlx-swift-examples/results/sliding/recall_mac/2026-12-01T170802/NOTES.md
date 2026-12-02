# Planted-fact recall: sliding window + sinks vs Baseline, Mac (2026-12-01T170802)

- Command: `python/.venv/bin/python python/sliding/eval_recall.py`
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `1a7f9e7` (uncommitted changes)
- Workload: `workloads/planted_facts.json`, 60 threads, buckets [128, 256, 512, 1024, 2048, 4096]; fact at tokens 74..~118, question at the end
- Configs: Baseline; Window+sys-512/1024 (74 sinks = system block); Window-1024 (4 sinks); Control = Baseline on the same thread without the planted fact
- recall greedy: answer in the greedy reply (40 tokens max). recall sampled: share of the 3 app-style replies containing it. answer logprob: log P(reply starts with the answer), median. fact kept: share of the fact's tokens in the cache after prefill.

## Recall, greedy reply

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 | Control (Baseline, no fact) |
|---|---|---|---|---|---|
| 128 | 100% | 100% | 100% | 100% | 0% |
| 256 | 80% | 80% | 80% | 80% | 0% |
| 512 | 100% | 10% | 100% | 100% | 10% |
| 1024 | 80% | 0% | 0% | 100% | 0% |
| 2048 | 90% | 0% | 0% | 0% | 0% |
| 4096 | 70% | 0% | 0% | 0% | 0% |
| all | 87% | 32% | 47% | 63% | 2% |

## Recall, 3 sampled replies (app procedure)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 | Control (Baseline, no fact) |
|---|---|---|---|---|---|
| 128 | 100% | 100% | 100% | 100% | 0% |
| 256 | 87% | 87% | 87% | 87% | 0% |
| 512 | 97% | 7% | 97% | 97% | 0% |
| 1024 | 87% | 0% | 0% | 93% | 0% |
| 2048 | 87% | 0% | 0% | 0% | 0% |
| 4096 | 73% | 0% | 0% | 0% | 0% |
| all | 88% | 32% | 47% | 63% | 0% |

## Answer log-prob (median)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 | Control (Baseline, no fact) |
|---|---|---|---|---|---|
| 128 | -6.51 | -6.51 | -6.51 | -6.51 | -29.89 |
| 256 | -5.34 | -5.34 | -5.34 | -5.34 | -26.27 |
| 512 | -2.75 | -23.20 | -2.75 | -2.75 | -25.71 |
| 1024 | -0.60 | -25.94 | -24.62 | -2.15 | -25.50 |
| 2048 | -1.43 | -27.28 | -25.12 | -28.81 | -24.46 |
| 4096 | -3.68 | -27.80 | -24.78 | -29.67 | -27.26 |
| all | -3.55 | -22.28 | -15.58 | -11.68 | -26.12 |

## Fact tokens kept after prefill (mean)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 | Control (Baseline, no fact) |
|---|---|---|---|---|---|
| 128 | 100% | 100% | 100% | 100% | 0% |
| 256 | 100% | 100% | 100% | 100% | 0% |
| 512 | 100% | 30% | 100% | 100% | 0% |
| 1024 | 100% | 0% | 11% | 100% | 0% |
| 2048 | 100% | 0% | 0% | 0% | 0% |
| 4096 | 100% | 0% | 0% | 0% | 0% |
| all | 100% | 38% | 52% | 67% | 0% |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

- **Recall is all-or-nothing on whether the fact is still in the cache.** Windows, greedy reply, all 180 window runs: fact fully kept -> 84/90 recalled (same misses as Baseline); fact (partly) evicted -> 1/90 recalled (Window+sys-512 at 512 tokens with 70% of the fact kept). With the fact fully evicted: 0/78. There is no partial "memory" of an evicted fact.
- **Where each config loses the fact** (fact sits at tokens 74..~118, right after the system block):
  - Window+sys-512 (window 438): from 512 tokens on.
  - Window+sys-1024 (window 950): from 1024 tokens on (prompts 1048-1070, window starts after the fact).
  - Window-1024 (window 1020): from 2048 on; at 1024 it still holds the fact (100% greedy recall).
  - So Window+sys trades ~70 window tokens for the system prompt: better reply quality (Mac quality run) but loses an early fact one bucket sooner than plain Window at the same budget.
- **Baseline: 87% greedy / 88% sampled**, 70-90% at 2048-4096 (1.7B model, fact ~4000 tokens back). Two of its 8 greedy misses are scoring artefacts ("Four hundred and seventeen" for 417, p256_02 and p1024_02) -> true greedy recall ~90%. Real misses: wrong value (Room 406 / 1205, Lily, David) or not answering (p256_09, p4096_09).
- **Control (no fact): 2% greedy, 0% sampled.** The one hit (p512_05, "Biscuit") comes from the model listing dog names; answers are otherwise not guessable. Control answer log-prob -24 to -30 = the same level as every evicted-fact case (-23 to -30), vs -0.6 to -6.5 when the fact is in the cache.
- **Implication for the comparison:** a sliding window cannot answer questions about anything before the window, by construction. Recall at 2048-4096 tokens: Baseline 70-90%, every window config 0%. This is the main quality cost of the window and the case score-based (H2O) / trained selection should be judged on: can they keep the fact tokens while still capping the cache?
