# Sliding window + sinks vs Baseline, iPhone 13 Pro (2026-12-01T164727)

Medians over 10 threads per bucket, one Full run per config (Own copy, GQA-8, Release, plugged in).
Source CSVs:

- Baseline: `results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv`
- Window+sys-512: `results/sliding/bench_iphone/Window+sys-512/2026-12-01T151529/bench_Qwen3-1.7B-4bit_window+sys-512_2026-12-01T151529.csv`
- Window+sys-1024: `results/sliding/bench_iphone/Window+sys-1024/2026-12-01T165209/bench_Qwen3-1.7B-4bit_window+sys-1024_2026-12-01T165209.csv`
- Window-1024: `results/sliding/bench_iphone/Window-1024/2026-12-01T054449/bench_Qwen3-1.7B-4bit_window-1024_2026-12-01T054449.csv`

Command: `python/.venv/bin/python python/sliding/compare_iphone.py`

## Sanity

- Baseline: 60 rows, prompt tokens match 60/60, gen tokens [np.int64(180)], think leaked 0, thermal_start {'nominal': 60}, thermal_end {'nominal': 34, 'fair': 26}, cooling wait total 41 min (max 124 s), 2026-12-01T18:27:45Z -> 2026-12-01T19:25:33Z
- Window+sys-512: 60 rows, prompt tokens match 60/60, gen tokens [np.int64(180)], think leaked 0, thermal_start {'nominal': 60}, thermal_end {'nominal': 33, 'fair': 26, 'serious': 1}, cooling wait total 75 min (max 295 s), 2026-12-01T15:15:46Z -> 2026-12-01T16:46:10Z
- Window+sys-1024: 60 rows, prompt tokens match 60/60, gen tokens [np.int64(180)], think leaked 0, thermal_start {'nominal': 60}, thermal_end {'nominal': 34, 'fair': 25, 'serious': 1}, cooling wait total 67 min (max 326 s), 2026-12-01T16:52:26Z -> 2026-12-01T18:15:13Z
- Window-1024: 60 rows, prompt tokens match 60/60, gen tokens [np.int64(180)], think leaked 0, thermal_start {'nominal': 58, 'fair': 2}, thermal_end {'nominal': 31, 'fair': 29}, cooling wait total 110 min (max 609 s), 2026-12-01T05:55:17Z -> 2026-12-01T07:50:57Z

## Median TTFT (s)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 |
|---|---|---|---|---|
| 128 | 0.78 | 0.77 | 0.77 | 0.77 |
| 256 | 1.25 | 1.37 | 1.25 | 1.32 |
| 512 | 2.45 | 2.44 | 2.44 | 2.44 |
| 1024 | 4.20 | 4.22 | 4.19 | 4.21 |
| 2048 | 8.75 | 8.64 | 8.76 | 8.82 |
| 4096 | 18.01 | 16.70 | 17.27 | 17.14 |

## Median ITL p50 (ms)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 |
|---|---|---|---|---|
| 128 | 40.4 | 40.5 | 40.7 | 41.4 |
| 256 | 40.8 | 40.9 | 41.1 | 41.0 |
| 512 | 42.1 | 41.4 | 41.9 | 42.0 |
| 1024 | 44.8 | 42.6 | 43.4 | 43.6 |
| 2048 | 48.2 | 41.9 | 43.5 | 43.5 |
| 4096 | 57.3 | 42.0 | 43.3 | 43.5 |

## Median ITL p95 (ms)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 |
|---|---|---|---|---|
| 128 | 41.5 | 41.6 | 42.1 | 42.9 |
| 256 | 41.7 | 42.0 | 42.5 | 42.2 |
| 512 | 43.2 | 42.5 | 43.1 | 43.1 |
| 1024 | 45.9 | 43.7 | 44.4 | 44.8 |
| 2048 | 49.3 | 43.1 | 44.7 | 44.7 |
| 4096 | 58.6 | 43.6 | 44.6 | 44.6 |

## Median Total, 3 replies (s)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 |
|---|---|---|---|---|
| 128 | 8.11 | 8.11 | 8.15 | 8.29 |
| 256 | 8.73 | 8.78 | 8.75 | 8.77 |
| 512 | 10.07 | 9.96 | 10.05 | 10.05 |
| 1024 | 12.36 | 11.96 | 12.09 | 12.12 |
| 2048 | 17.62 | 16.16 | 16.69 | 16.73 |
| 4096 | 28.38 | 24.36 | 25.14 | 25.03 |

## Median KV cache after prefill (MiB)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 |
|---|---|---|---|---|
| 128 | 14.38 | 14.38 | 14.38 | 14.38 |
| 256 | 27.67 | 27.67 | 27.67 | 27.67 |
| 512 | 55.67 | 55.67 | 55.67 | 55.67 |
| 1024 | 112.66 | 56.00 | 112.00 | 112.00 |
| 2048 | 222.63 | 56.00 | 112.00 | 112.00 |
| 4096 | 448.22 | 56.00 | 112.00 | 112.00 |

## Median Peak memory (MiB)

| bucket | Baseline | Window+sys-512 | Window+sys-1024 | Window-1024 |
|---|---|---|---|---|
| 128 | 1067.62 | 1059.80 | 1059.80 | 1059.80 |
| 256 | 1173.82 | 1185.09 | 1185.09 | 1185.10 |
| 512 | 1417.89 | 1439.23 | 1439.23 | 1439.24 |
| 1024 | 1331.18 | 1376.68 | 1378.18 | 1378.19 |
| 2048 | 1586.45 | 1418.61 | 1523.84 | 1523.84 |
| 4096 | 1956.70 | 1400.07 | 1491.83 | 1491.83 |

## Paired ratio vs Baseline (median over threads of config / Baseline, same thread)

iPhone runs are sequential (not interleaved), so ratios include run-to-run drift; see the drift table.

itl_p50_ms: iPhone, and Mac (interleaved run 2026-11-30T201118) for reference

| bucket | Window+sys-512 | Window+sys-1024 | Window-1024 | Mac Window-256 | Mac Window-512 | Mac Window-1024 |
|---|---|---|---|---|---|---|
| 128 | 1.00 | 1.01 | 1.02 | 1.00 | 1.00 | 1.00 |
| 256 | 1.00 | 1.01 | 1.01 | 0.99 | 1.00 | 1.00 |
| 512 | 0.98 | 0.99 | 1.00 | 0.96 | 0.98 | 1.00 |
| 1024 | 0.95 | 0.97 | 0.97 | 0.91 | 0.94 | 0.99 |
| 2048 | 0.87 | 0.90 | 0.91 | 0.77 | 0.79 | 0.86 |
| 4096 | 0.74 | 0.76 | 0.76 | 0.75 | 0.68 | 0.78 |

ttft_ms: iPhone, and Mac (interleaved run 2026-11-30T201118) for reference

| bucket | Window+sys-512 | Window+sys-1024 | Window-1024 | Mac Window-256 | Mac Window-512 | Mac Window-1024 |
|---|---|---|---|---|---|---|
| 128 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.01 |
| 256 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| 512 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.99 |
| 1024 | 1.01 | 1.00 | 1.00 | 0.89 | 0.94 | 1.02 |
| 2048 | 0.99 | 1.00 | 1.01 | 0.96 | 0.97 | 0.94 |
| 4096 | 0.93 | 0.95 | 0.96 | 0.87 | 0.84 | 0.84 |

total_ms: iPhone, and Mac (interleaved run 2026-11-30T201118) for reference

| bucket | Window+sys-512 | Window+sys-1024 | Window-1024 | Mac Window-256 | Mac Window-512 | Mac Window-1024 |
|---|---|---|---|---|---|---|
| 128 | 1.00 | 1.01 | 1.02 | 1.00 | 1.00 | 1.00 |
| 256 | 1.00 | 1.01 | 1.01 | 0.99 | 1.00 | 1.00 |
| 512 | 0.99 | 0.99 | 1.00 | 0.97 | 0.98 | 0.99 |
| 1024 | 0.97 | 0.98 | 0.98 | 0.93 | 0.94 | 1.03 |
| 2048 | 0.93 | 0.95 | 0.95 | 0.86 | 0.89 | 0.93 |
| 4096 | 0.86 | 0.88 | 0.88 | 0.79 | 0.78 | 0.78 |

peak_bytes: iPhone, and Mac (interleaved run 2026-11-30T201118) for reference

| bucket | Window+sys-512 | Window+sys-1024 | Window-1024 | Mac Window-256 | Mac Window-512 | Mac Window-1024 |
|---|---|---|---|---|---|---|
| 128 | 0.99 | 0.99 | 0.99 | 1.02 | 1.02 | 1.02 |
| 256 | 1.01 | 1.01 | 1.01 | 1.04 | 1.04 | 1.04 |
| 512 | 1.02 | 1.02 | 1.02 | 0.96 | 0.98 | 0.98 |
| 1024 | 1.03 | 1.04 | 1.04 | 1.00 | 1.03 | 1.02 |
| 2048 | 0.89 | 0.96 | 0.96 | 0.91 | 0.95 | 0.98 |
| 4096 | 0.72 | 0.76 | 0.76 | 0.83 | 0.85 | 0.86 |

## Baseline drift on the phone (same config, different days)


itl_p50_ms median

| bucket | 2026-12-01 (today) | 2026-11-22 | 2026-11-29 |
|---|---|---|---|
| 128 | 40.4 | 40.5 | 40.8 |
| 256 | 40.8 | 41.2 | 40.9 |
| 512 | 42.1 | 42.8 | 42.2 |
| 1024 | 44.8 | 44.8 | 44.8 |
| 2048 | 48.2 | 48.3 | 48.5 |
| 4096 | 57.3 | 57.3 | 57.2 |

ttft_ms median

| bucket | 2026-12-01 (today) | 2026-11-22 | 2026-11-29 |
|---|---|---|---|
| 128 | 775.9 | 775.5 | 775.3 |
| 256 | 1249.8 | 1248.7 | 1261.2 |
| 512 | 2450.6 | 2452.8 | 2451.1 |
| 1024 | 4196.6 | 4324.1 | 4195.2 |
| 2048 | 8753.2 | 8782.1 | 8755.7 |
| 4096 | 18014.5 | 18006.1 | 18004.1 |

total_ms median

| bucket | 2026-12-01 (today) | 2026-11-22 | 2026-11-29 |
|---|---|---|---|
| 128 | 8105.8 | 8106.1 | 8200.3 |
| 256 | 8730.8 | 8811.9 | 8778.2 |
| 512 | 10074.2 | 10152.2 | 10061.6 |
| 1024 | 12357.2 | 12425.0 | 12364.8 |
| 2048 | 17618.6 | 17596.8 | 17618.7 |
| 4096 | 28378.0 | 28368.5 | 28427.6 |

## Observations

- **Drift is negligible.** Same-config Baseline medians on 2026-11-22, 11-29 and 12-01 agree within ~1% at every bucket (ITL 57.2-57.3 ms, TTFT 18.0 s at 4096). So sequential (non-interleaved) runs are comparable, including Window-1024 which ran ~9 h before the others. Phone run-to-run noise is far smaller than the Mac's.
- **Below the budget the window equals Baseline** (ratios 0.98-1.02 at 128-512 tokens).
- **Decode becomes flat in context length.** ITL p50 stays at 42-43.5 ms from 128 to 4096 tokens with the window, vs 40.4 -> 57.3 ms for Baseline. Paired ratio at 4096: 0.74 (budget 512), 0.76 (1024); at 2048: 0.87-0.91. Same size of gain as the Mac at 4096 (0.68-0.78). The remaining ~41 ms is the fixed cost of reading the 4-bit weights.
- **Budgets are separable on the phone** (unlike the Mac): 512 vs 1024 = 41.9 vs 43.5 ms at 2048, 42.0 vs 43.3 ms at 4096. Small (~3%), as expected: attention over <=1 K keys is a small part of a decode step.
- **Window vs Window+sys at the same budget: same speed** (Window-1024 and Window+sys-1024 within 0.2 ms ITL, identical KV and peak). Window+sys's quality advantage (Mac quality runs) is free.
- **Prefill gain is small:** TTFT ratio 0.93-0.96 at 4096, ~1.00 below. Smaller than on the Mac (0.84-0.87): iPhone prefill is dominated by projections/MLP over all prompt tokens, which the window does not reduce.
- **Total time for 3 replies:** 0.86-0.88 at 4096 (28.4 s -> 24.4-25.1 s), 0.93-0.95 at 2048, ~0.97-0.98 at 1024.
- **Memory:** KV cache capped at 56 / 112 MiB vs 448 MiB at 4096 (4-8x smaller). Peak memory -24% (1024) / -28% (512) at 4096 (1957 -> 1492 / 1400 MiB), -4 to -11% at 2048. At 256-1024 tokens peak is +1-4% (SinkWindowCache.copy materialises a copy per reply; Baseline's copy is a lazy slice), same as on the Mac.
- **Recommendation for the comparison:** Window+sys-1024 (best quality on the Mac, ~0.76x ITL, 0.88x total, -24% peak at 4096). Window+sys-512 is ~3% faster and ~6% lighter on peak but costs quality.

## Plots

`summary_combined*.png/csv` from `python/summarize.py` on the four CSVs (moved here from the Baseline run folder, where summarize.py writes them).
