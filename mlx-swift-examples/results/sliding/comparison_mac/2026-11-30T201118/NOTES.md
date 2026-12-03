# Sliding window + sinks vs Baseline, Mac (run 2026-11-30T201118)

Medians over 10 threads per bucket, interleaved run (all 4 configs per thread, rotating order). Source CSVs: `results/sliding/bench_mac/<config>/2026-11-30T201118/`. M1 8 GB, owned qwen3_own.py, 4-bit.

Sanity: 240 rows, prompt tokens match the workload, 180 tokens per run, no `<think>` leaks, thermal nominal throughout (max cooling wait 1 s).

## Median ITL p50 (ms)
| bucket | Baseline | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|---|
| 128 | 23.4 | 23.2 | 23.4 | 23.5 |
| 256 | 26.1 | 26.0 | 26.0 | 26.0 |
| 512 | 27.0 | 26.1 | 26.6 | 26.8 |
| 1024 | 29.0 | 25.9 | 27.8 | 28.7 |
| 2048 | 35.5 | 30.1 | 28.5 | 32.6 |
| 4096 | 44.5 | 33.4 | 30.8 | 34.7 |

## Median TTFT (s)
| bucket | Baseline | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|---|
| 128 | 0.63 | 0.62 | 0.63 | 0.64 |
| 256 | 1.24 | 1.25 | 1.28 | 1.25 |
| 512 | 2.55 | 2.41 | 2.40 | 2.42 |
| 1024 | 6.02 | 4.69 | 4.65 | 5.15 |
| 2048 | 12.06 | 10.98 | 11.48 | 11.49 |
| 4096 | 25.28 | 22.69 | 21.70 | 22.97 |

## Median total, 3 replies (s)
| bucket | Baseline | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|---|
| 128 | 4.86 | 4.79 | 4.85 | 4.86 |
| 256 | 5.93 | 5.94 | 5.96 | 5.91 |
| 512 | 7.58 | 7.25 | 7.35 | 7.40 |
| 1024 | 11.44 | 9.47 | 9.87 | 10.58 |
| 2048 | 18.95 | 16.88 | 16.72 | 17.11 |
| 4096 | 35.62 | 29.51 | 26.94 | 30.40 |

## KV cache after prefill (MiB)
| bucket | Baseline | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|---|
| 128 | 14.4 | 14.4 | 14.4 | 14.4 |
| 256 | 27.7 | 27.7 | 27.7 | 27.7 |
| 512 | 55.7 | 28.0 | 55.7 | 55.7 |
| 1024 | 112.7 | 28.0 | 56.0 | 112.0 |
| 2048 | 222.6 | 28.0 | 56.0 | 112.0 |
| 4096 | 448.2 | 28.0 | 56.0 | 112.0 |

## Median peak memory (MiB)
| bucket | Baseline | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|---|
| 128 | 1161 | 1179 | 1179 | 1179 |
| 256 | 1354 | 1387 | 1414 | 1414 |
| 512 | 1674 | 1614 | 1638 | 1638 |
| 1024 | 1612 | 1608 | 1653 | 1650 |
| 2048 | 1812 | 1641 | 1702 | 1768 |
| 4096 | 1979 | 1629 | 1681 | 1707 |

## Paired ratio vs Baseline (median over threads of window / baseline, same thread)

ITL p50:

| bucket | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|
| 128 | 1.00 | 1.00 | 1.00 |
| 256 | 0.99 | 1.00 | 1.00 |
| 512 | 0.96 | 0.98 | 1.00 |
| 1024 | 0.91 | 0.94 | 0.99 |
| 2048 | 0.77 | 0.79 | 0.86 |
| 4096 | 0.75 | 0.68 | 0.78 |

TTFT:

| bucket | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|
| 128 | 1.00 | 1.00 | 1.01 |
| 256 | 1.00 | 1.00 | 0.99 |
| 512 | 0.99 | 0.99 | 0.99 |
| 1024 | 0.89 | 0.94 | 1.02 |
| 2048 | 0.96 | 0.97 | 0.94 |
| 4096 | 0.87 | 0.84 | 0.84 |

Total time:

| bucket | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|
| 128 | 1.00 | 1.00 | 1.00 |
| 256 | 0.99 | 1.00 | 1.00 |
| 512 | 0.97 | 0.98 | 0.99 |
| 1024 | 0.93 | 0.94 | 1.03 |
| 2048 | 0.86 | 0.89 | 0.93 |
| 4096 | 0.79 | 0.78 | 0.78 |

Peak memory:

| bucket | Window-256 | Window-512 | Window-1024 |
|---|---|---|---|
| 128 | 1.02 | 1.02 | 1.02 |
| 256 | 1.04 | 1.04 | 1.04 |
| 512 | 0.96 | 0.98 | 0.98 |
| 1024 | 1.00 | 1.03 | 1.02 |
| 2048 | 0.91 | 0.95 | 0.98 |
| 4096 | 0.83 | 0.85 | 0.86 |

## Observations

- Below the budget the window equals the baseline (ratios ~1.00 at 128/256 tokens), as expected: nothing is evicted and the attention computation is identical.
- KV cache is capped at the budget: 28 / 56 / 112 MiB vs 448 MiB baseline at 4096 tokens (4-16x smaller).
- Decode: ITL p50 at 4096 tokens drops from 44.5 ms to 31-35 ms (paired ratio 0.68-0.78); at 2048, 0.77-0.86. Gains start where the prompt exceeds the budget.
- Prefill (TTFT) gains are small: 0.84-0.87 at 4096, ~0.94-0.97 at 2048. Prefill cost is dominated by the projections/MLP over all prompt tokens, which the window does not reduce; only the attention part shrinks (each 512-token chunk reads ≤ budget + 512 keys).
- Total time for 3 replies: ~0.78-0.79x at 4096, 0.86-0.93x at 2048.
- Peak memory: -15 to -17% at 4096 (1979 -> 1628-1707 MiB). At 128-256 tokens the window configs are ~18-60 MiB higher: `SinkWindowCache.copy` materialises a full copy of the cache for each reply, while the baseline copy is a lazy slice. Negligible, but visible at short prompts.
- The three budgets are NOT separable on the Mac with 10 threads: per-run ITL noise (~25-37 ms for the same config) is larger than the expected difference between 256/512/1024 (attention over ≤1 K keys is a small part of a decode step next to the 4-bit weight reads). E.g. Window-512 medians are lower than Window-256 at 2048/4096, but the IQRs overlap and the smoke test (1 thread) showed the expected order 22.6 / 23.6 / 24.6 ms. No order/position effect (median ITL by position in the rotation: no trend).
- Quality is not measured here (step 3).
## Plots

`summary_combined*.png/csv` from `python/summarize.py` on the four CSVs (moved here from the Baseline
run folder, where summarize.py writes them). **The plot title says "iPhone 13 Pro" -- that string is
hard-coded in summarize.py; these are Mac (M1) numbers.**
