# Stage rope (2026-12-02T124458)

- git 50b9b85 (dirty), mlx 0.29.3, mlx-lm 0.29.1, arm64
- calibration: `models/transmla/calib/2026-12-02T115739`; model dtype float16 (native); args {'stage': 'rope', 'calib': None, 'freqfolds': [2, 4, 8]}
- eval: DailyDialog validation, 16 seqs x 4 dialogs, seed 0 (same set as kv_heads step 0); KL(GQA-8 || variant) per scored token. float16 noise floor ~1e-3 (exact/2026-12-02T121948/fp16_floor.md).

| variant | RoPE dims | PPL | KL vs GQA-8 | top-1 agree |
|---|---|---|---|---|
| gqa8 | all (stock) | 124.76 | 0.0000 | 1.000 |
| rorope_ff1 | all (exact rewrite) | 123.56 | 0.0027 | 0.982 |
| naive64 | 64, no rotation | 9460582.70 | 12.9178 | 0.076 |
| ff2 | 64, RoRoPE + FreqFold 2 | 2453.36 | 1.9945 | 0.629 |
| ff4 | 64, RoRoPE + FreqFold 4 | 741.84 | 1.1457 | 0.704 |
| ff8 | 64, RoRoPE + FreqFold 8 | 380.98 | 1.5191 | 0.634 |

Best FreqFold by KL: **ff4**. Rotations saved to `models/transmla/rope/2026-12-02T124458/rotations_ff4.npz`.

Per-layer KL with only that layer converted (ff4), worst 6: L11 0.3824, L0 0.2994, L2 0.0890, L6 0.0617, L1 0.0528, L5 0.0289; sum over layers 1.2043.

Time: variants 1190 s, per-layer 7546 s.
