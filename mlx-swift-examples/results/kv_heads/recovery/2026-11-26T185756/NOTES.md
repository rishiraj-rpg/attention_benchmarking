# KV-head reduction: step 1 layer-wise recovery, GQA-4 (2026-11-26T185756)

- Command: `python/.venv/bin/python python/kv_heads/recover_layerwise.py --n-kv 4 --seqs 64 --steps 300 --batch 4 --lr 0.0001 --chunk 512 --holdout 8`
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `1fb26dc` (uncommitted changes)
- Calibration: DailyDialog train, 64 seqs x 4 dialogs -> 84 chunks x 512 tokens (8 holdout); 47 train dialogs dropped as duplicates of test-workload dialogs (`data_ids.json`)
- Recovery wall time: 22.4 min; weights: `models/kv_heads/gqa4_layerwise/2026-11-26T185756/kv_weights.safetensors`

## Per-layer attention-output error (holdout, MSE / mean(Y^2)); full table `layers.csv`

- layer 0: mean-pooled 0.4831 -> trained 4-bit 0.1329
- layer 27: mean-pooled 0.5948 -> trained 4-bit 0.2348

## Validation set (same as step 0: DailyDialog validation, 16 seqs x 4 dialogs)

| Config | Perplexity | KL vs GQA-8 | Top-1 agree |
|---|---|---|---|
| GQA-8 | 124.76 | 0.000 | 100.0% |
| re-pack | 124.00 | 0.012 | 96.3% |
| GQA-4 mean-pooled | 244176.71 | 10.844 | 1.6% |
| GQA-4 recovered | 166.30 | 1.349 | 60.8% |

Greedy replies on test-workload threads: `replies.md`.

## Observations

- **Layer-wise recovery works partially.** Validation perplexity goes from 244,177 (mean-pooled) to 166.3, which is 1.33x GQA-8 (124.8). KL vs GQA-8 goes from 10.84 to 1.35 nats/token, and top-1 agreement from 1.6% to 60.8%.
- **Per-layer attention error:** mean-pooled 0.48-3.75 (rel. MSE) goes to 0.13-0.32 after training. 4-bit requantization adds only ~0.01-0.02. Holdout ≈ train, so there is no overfitting.
- **The ~0.13-0.30 floor is a capacity limit, not optimization.** On layer 0, lr 1e-4 and 3e-4 reach the same holdout error, and lr 1e-3 is worse. Each layer is fit on its own, so residual errors still add up over 28 layers.
- **Replies are fluent but not usable yet:**
  - b128_00 leaks `</think>` and drifts off-topic.
  - b1024_00 repeats ("I'm going to be in the city" ×2).
  - GQA-8 replies stay on-topic.
- **Below the success bar** (KL ≤ ~0.5, sensible replies). Next is end-to-end distillation (step 3), which can correct the accumulated error across layers. The recovered weights are its starting point.
- Recovery took 22.4 min (34-55 s/layer, slowing as the Mac warmed). The eval took ~12 min.
