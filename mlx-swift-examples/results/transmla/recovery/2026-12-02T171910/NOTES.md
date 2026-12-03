# Step 5a layer-wise recovery, rank 512 (2026-12-02T171910)

- git 50b9b85 (dirty), mlx 0.29.3, mlx-lm 0.29.1, arm64
- init: step-4 PCA from `models/transmla/mla/2026-12-02T162418`, rotations `models/transmla/rope/2026-12-02T124458/rotations_ff4.npz` (FreqFold 4)
- target: stock GQA-8 attention output; args {'mla': None, 'rank': 512, 'seqs': 64, 'dialogs_per_seq': 4, 'chunk': 512, 'holdout': 8, 'steps': 300, 'batch': 4, 'lr': 1e-05, 'trial': False}
- data: DailyDialog train, 84 chunks x 512 (8 holdout); 47 train dialogs dropped as test duplicates
- time: recovery 61.9 min, eval 14.0 min; weights `models/transmla/recovery/2026-12-02T171910/mla_weights.safetensors`

## Attention-output error (holdout, MSE / mean(Y^2)), `layers.csv`

- mean over layers: PCA 0.1446 -> recovered fp16 0.0496 (8-bit 0.0506)
- worst recovered: L27 0.132->0.092, L7 0.155->0.075, L9 0.131->0.068, L4 0.189->0.060, L12 0.146->0.059

## Validation (same set as steps 3-4)

| variant | PPL | KL vs GQA-8 | top-1 agree |
|---|---|---|---|
| gqa8 | 124.76 | 0 | 1.000 |
| step 4 PCA r512 fp16 (before recovery) | 726.72 | 1.4773 | 0.648 |
| recovered_fp16 | 114.89 | 0.3089 | 0.807 |
| recovered_q8 | 125.10 | 0.3267 | 0.802 |
