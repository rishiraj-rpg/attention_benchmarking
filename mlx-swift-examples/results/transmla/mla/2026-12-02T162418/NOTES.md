# Stage mla (2026-12-02T162418)

- git 50b9b85 (dirty), mlx 0.29.3, mlx-lm 0.29.1, arm64
- calibration: `models/transmla/calib/2026-12-02T115739`; model dtype float16 (native); args {'stage': 'mla', 'rope': None, 'ranks': [512, 960], 'bits': 4, 'chunks': 128, 'chunk': 256, 'seqs': 64, 'batch': 8, 'calib': None, 'freqfolds': [2, 4, 8]}
- eval: DailyDialog validation, 16 seqs x 4 dialogs, seed 0 (same set as kv_heads step 0); KL(GQA-8 || variant) per scored token. float16 noise floor ~1e-3 (exact/2026-12-02T121948/fp16_floor.md).

- rotations: `models/transmla/rope/2026-12-02T124458/rotations_ff4.npz` (FreqFold 4, 64 RoPE dims)
- pass B: 32768 tokens on the partial-RoPE model, 156 s (incl. PCA); covariances `models/transmla/mla/2026-12-02T162418/passB_kv_cov.npz`
- alpha (key/value balance) per layer: min 0.045, median 0.482, max 9.133

## Full-rank check (r = 1984, complete PCA basis, float16)

MLA vs the partial-RoPE model it was built from, 1321 tokens: max |logit diff| 3.778 (logit scale 54.5), KL 4.49e-03 (float16 noise floor ~1e-3).

## PCA (balanced [k_nope/alpha; v])

| rank | energy kept (mean / min layer) | key-NoPE rel. error (mean / max) | value rel. error (mean / max) |
|---|---|---|---|
| 512 | 0.967 / 0.925 | 0.022 / 0.056 | 0.050 / 0.097 |
| 960 | 0.993 / 0.980 | 0.005 / 0.016 | 0.010 / 0.024 |

## Quality vs GQA-8 (DailyDialog validation)

| variant | KV cache per token (28 layers) | new weights | PPL | KL vs GQA-8 | top-1 agree |
|---|---|---|---|---|---|
| gqa8 | 112.0 KiB | - | 124.76 | 0 | 1.000 |
| r512_fp16 | 31.5 KiB (-72%) | 206 MB | 726.72 | 1.4773 | 0.648 |
| r512_q4 | 31.5 KiB (-72%) | 58 MB | 5809.27 | 3.7406 | 0.488 |
| r960_fp16 | 56.0 KiB (-50%) | 378 MB | 763.78 | 1.1984 | 0.695 |
| r960_q4 | 56.0 KiB (-50%) | 106 MB | 1533.73 | 3.4139 | 0.451 |

Step 3 reference (partial RoPE only, no compression): FF4 KL 1.15, top-1 0.704 (`rope/2026-12-02T124458`).

Time: pass B + PCA 156 s, check + variants 706 s.
