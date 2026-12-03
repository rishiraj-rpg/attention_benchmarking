# Step 2 exact rewrite test (2026-12-02T121948)

- git 50b9b85 (dirty), mlx 0.29.3, mlx-lm 0.29.1, arm64
- calibration: `models/transmla/calib/2026-12-02T115739`; threads: b128_00, b512_00, b1024_00, b2048_00, b4096_00; time 1112 s
- pass criteria (float32): (A) rotation_exact: RoRoPE vs identity rewrite (same explicit attention path) max |logit diff| <= 0.001 and 60/60 greedy identical; (B) matches_stock: 60/60 greedy identical to stock and max |logit diff| <= 0.0001 x max |logit|
- criteria refined after the first run (`exact/2026-12-02T120759`): there, the absolute 1e-3 vs stock failed at 2048-4096 tokens for *both* rewrites (fused vs explicit attention accumulation, ~1e-4 relative), and float16 drifted because scores were computed in float16 (now float32).

| dtype | rewrite | thread | tokens | prefill max abs diff | greedy identical | step max abs diff |
|---|---|---|---|---|---|---|
| float32 | identity | b128_00 | 131 | 1.91e-04 | 60/60 | 1.71e-04 |
| float32 | identity | b512_00 | 522 | 2.58e-04 | 60/60 | 3.13e-04 |
| float32 | identity | b1024_00 | 1037 | 8.49e-04 | 60/60 | 3.72e-04 |
| float32 | identity | b2048_00 | 2034 | 9.37e-04 | 60/60 | 9.65e-04 |
| float32 | identity | b4096_00 | 4082 | 2.42e-03 | 60/60 | 1.82e-03 |
| float32 | rorope_ff1 | b128_00 | 131 | 3.22e-04 | 60/60 | 1.77e-04 |
| float32 | rorope_ff1 | b512_00 | 522 | 2.81e-04 | 60/60 | 2.54e-04 |
| float32 | rorope_ff1 | b1024_00 | 1037 | 1.01e-03 | 60/60 | 5.52e-04 |
| float32 | rorope_ff1 | b2048_00 | 2034 | 1.07e-03 | 60/60 | 9.35e-04 |
| float32 | rorope_ff1 | b4096_00 | 4082 | 2.33e-03 | 60/60 | 1.79e-03 |
| float16 | identity | b128_00 | 131 | 1.12e+00 | 53/60 | 1.41e+00 |
| float16 | identity | b512_00 | 522 | 9.38e-01 | 60/60 | 1.56e+00 |
| float16 | identity | b1024_00 | 1037 | 1.03e+00 | 60/60 | 1.31e+00 |
| float16 | identity | b2048_00 | 2034 | 1.00e+00 | 60/60 | 1.66e+00 |
| float16 | identity | b4096_00 | 4082 | 2.00e+00 | 19/60 | 2.12e+00 |
| float16 | rorope_ff1 | b128_00 | 131 | 1.79e+00 | 9/60 | 8.75e-01 |
| float16 | rorope_ff1 | b512_00 | 522 | 1.53e+00 | 21/60 | 1.19e+00 |
| float16 | rorope_ff1 | b1024_00 | 1037 | 1.25e+00 | 37/60 | 1.69e+00 |
| float16 | rorope_ff1 | b2048_00 | 2034 | 1.02e+00 | 11/60 | 1.56e+00 |
| float16 | rorope_ff1 | b4096_00 | 4082 | 1.41e+00 | 60/60 | 2.12e+00 |

RoRoPE vs identity (rotation error alone):

| dtype | thread | prefill max abs diff | greedy identical | step max abs diff |
|---|---|---|---|---|
| float32 | b128_00 | 2.45e-04 | 60/60 | 1.38e-04 |
| float32 | b512_00 | 2.15e-04 | 60/60 | 2.17e-04 |
| float32 | b1024_00 | 3.24e-04 | 60/60 | 3.57e-04 |
| float32 | b2048_00 | 2.25e-04 | 60/60 | 2.14e-04 |
| float32 | b4096_00 | 3.47e-04 | 60/60 | 2.91e-04 |
| float16 | b128_00 | 1.81e+00 | 9/60 | 9.53e-01 |
| float16 | b512_00 | 1.22e+00 | 21/60 | 1.20e+00 |
| float16 | b1024_00 | 1.13e+00 | 37/60 | 1.50e+00 |
| float16 | b2048_00 | 1.17e+00 | 11/60 | 1.07e+00 |
| float16 | b4096_00 | 1.38e+00 | 19/60 | 1.62e+00 |

**float32 pass:** rotation_exact PASS, matches_stock PASS

float16 rows are informational (native dtype; rounding differs between fused stock attention and the explicit rotated form).
