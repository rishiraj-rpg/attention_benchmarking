# KV-head reduction: step 0 diagnostic (2026-11-26T175505)

- Command: `python/.venv/bin/python python/kv_heads/diagnose.py --seqs 16 --dialogs-per-seq 4`
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `1fb26dc` (uncommitted changes)
- Data: DailyDialog validation split (not test, not train), 16 sequences x 4 dialogs, 9895 scored tokens (system prompt excluded); dialog ids in `data_ids.json`
- K-only / V-only: pooled projection repeated back to 8 heads; other projection stock (not requantized)

| Config | KV heads (K / V) | Perplexity | KL vs GQA-8 (nats/token) | Top-1 agree |
|---|---|---|---|---|
| GQA-8 | 8 / 8 | 124.76 | 0.000 | 100.0% |
| re-pack | 8 / 8 (requantized) | 124.00 | 0.012 | 96.3% |
| GQA-4 | 4 / 4 | 244176.71 | 10.844 | 1.6% |
| GQA-2 | 2 / 2 | 614978.64 | 11.799 | 0.6% |
| MQA-1 | 1 / 1 | 4708424.15 | 14.182 | 0.1% |
| K-only-4 | 4 / 8 | 232794.72 | 10.043 | 15.1% |
| V-only-4 | 8 / 4 | 1382.72 | 4.508 | 24.6% |
| K-only-1 | 1 / 8 | 3641680.38 | 12.990 | 0.9% |
| V-only-1 | 8 / 1 | 3313729.92 | 13.577 | 0.1% |

## Observations

- **Re-pack is almost free**: KL 0.012 nats/token, 96% top-1 agreement, same perplexity (124.0 vs 124.8). Requantization is not the problem; the step 1 greedy divergence after 28 tokens was a benign near-tie.
- **K pooling is what breaks the model.** K-only-4 (KL 10.0, 15% top-1) is nearly as bad as full GQA-4 (KL 10.8, 1.6%). Likely reason: each KV head's keys carry head-specific RoPE frequency usage and q·k patterns its two query heads were trained on; the average matches neither.
- **V pooling hurts much less but is still not usable**: V-only-4 KL 4.5, ppl 1383 (11x GQA-8). At 1 head, V-only is as bad as K-only.
- Damage grows with pooling factor (GQA-4 < GQA-2 < MQA-1) but all three are far from usable.
- Implication for step 1 (layer-wise recovery): both K and V must be trained; K is the critical one. Start with GQA-4; judge success by KL vs GQA-8 and perplexity on this same validation set.
- Absolute perplexity (~125) is high because every token of both speakers in DailyDialog chat format is scored; use it only relative to GQA-8.
- Wall time ~25 min (10 configs x 16 sequences), 2.5x the planned estimate; scale later estimates accordingly.
