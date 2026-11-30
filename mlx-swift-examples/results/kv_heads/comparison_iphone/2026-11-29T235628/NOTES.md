# Comparison: GQA-8 vs GQA-4-distilled (2026-11-29T235628)

- GQA-8: `results/kv_heads/bench_iphone/GQA-8-own/2026-11-29T145403/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T145403.csv`
- GQA-4-distilled: `results/kv_heads/bench_iphone/GQA-4-distilled-own/2026-11-29T160327/bench_Qwen3-1.7B-4bit-GQA4-distilled_baseline_2026-11-29T160327.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/kv_heads/bench_iphone/GQA-8-own/2026-11-29T145403/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T145403.csv results/kv_heads/bench_iphone/GQA-4-distilled-own/2026-11-29T160327/bench_Qwen3-1.7B-4bit-GQA4-distilled_baseline_2026-11-29T160327.csv --labels GQA-8 GQA-4-distilled --out-base results/kv_heads/comparison_iphone`

Medians per bucket; diff = (GQA-4-distilled − GQA-8) / GQA-8.

| bucket | n | TTFT ms GQA-8 | TTFT ms GQA-4-distilled | diff | ITL p50 ms GQA-8 | ITL p50 ms GQA-4-distilled | diff | ITL p95 ms GQA-8 | ITL p95 ms GQA-4-distilled | diff | decode tok/s GQA-8 | decode tok/s GQA-4-distilled | diff | total ms GQA-8 | total ms GQA-4-distilled | diff | KV MB GQA-8 | KV MB GQA-4-distilled | diff | peak MB GQA-8 | peak MB GQA-4-distilled | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 775.3 | 750.4 | -3.2% | 40.8 | 39.4 | -3.4% | 42.3 | 40.4 | -4.5% | 23.9 | 24.8 | +3.9% | 8200.3 | 7882.5 | -3.9% | 15.1 | 7.5 | -50.0% | 1119.5 | 1066.2 | -4.8% |
| 256 | 10 | 1261.2 | 1211.8 | -3.9% | 40.9 | 39.5 | -3.5% | 42.4 | 40.4 | -4.8% | 23.8 | 24.7 | +4.0% | 8778.2 | 8369.2 | -4.7% | 29.0 | 14.5 | -50.0% | 1230.8 | 1172.9 | -4.7% |
| 512 | 10 | 2451.1 | 2367.2 | -3.4% | 42.2 | 40.4 | -4.1% | 43.3 | 41.6 | -3.9% | 23.0 | 24.1 | +4.5% | 10061.6 | 9677.2 | -3.8% | 58.4 | 29.2 | -50.0% | 1486.8 | 1404.6 | -5.5% |
| 1024 | 10 | 4195.2 | 4056.2 | -3.3% | 44.8 | 42.5 | -5.1% | 46.0 | 43.3 | -5.8% | 21.7 | 22.9 | +5.6% | 12364.8 | 11773.3 | -4.8% | 118.1 | 59.1 | -50.0% | 1395.8 | 1313.5 | -5.9% |
| 2048 | 10 | 8755.7 | 8403.2 | -4.0% | 48.5 | 43.6 | -10.0% | 49.5 | 44.7 | -9.7% | 20.0 | 22.3 | +11.5% | 17618.7 | 16348.5 | -7.2% | 233.4 | 116.7 | -50.0% | 1663.5 | 1464.0 | -12.0% |
| 4096 | 10 | 18004.1 | 17183.2 | -4.6% | 57.2 | 48.4 | -15.5% | 58.8 | 49.4 | -16.0% | 16.9 | 20.1 | +18.8% | 28427.6 | 25990.8 | -8.6% | 470.0 | 235.0 | -50.0% | 2051.7 | 1561.4 | -23.9% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 1/180

## Observations

- **GQA-4 is faster and lighter at every bucket, and the gain grows with context.** ITL p50 -3.4% (128) → -10.0% (2048) → **-15.5% (4096)**. Decode tok/s +18.8% at 4096. TTFT -3% to -5%. Total time for 3 replies -3.9% → **-8.6%**.
- **KV -50% exactly.** Peak memory -53 MB (128) → **-491 MB (2052 → 1561 MB, -24%) at 4096**. That is about 2× the 235 MB KV saving, likely because the prefilled cache plus the per-reply copy are both resident (app decodes each reply from a copy of the prefilled cache).
- **Drift is negligible.** GQA-8 own (run 1) vs GQA-8 stock (run 3) differ by ≤1.6% on every metric and bucket (`comparison_iphone_drift/2026-11-29T235629`), and their replies are identical (180/180). So the GQA-4 gains (3–16%) are real, not ordering effects.
- **Phone gains are slightly larger than on the Mac** (ITL -15.5% vs -13.3% at 4096; peak -491 vs -240 MB). The A15 has lower memory bandwidth, so the halved KV reads matter more.
- **Quality.** 0 `<think>` leaks in 180 phone replies. Replies differ from GQA-8 (1/180 identical) but are fluent (e.g. b4096_01: GQA-8 "…you don't need to do everything. Just the basics." / GQA-4 "I mean, you know, the basics. …"). This matches the Mac quality eval (`quality_mac/2026-11-27T103520`, KL 0.88).
