# Step 2 exact rewrite test (2026-12-02T120759)

- git 50b9b85 (dirty), mlx 0.29.3, mlx-lm 0.29.1, arm64
- calibration: `models/transmla/calib/2026-12-02T115739`; threads: b128_00, b512_00, b1024_00, b2048_00, b4096_00; time 664 s
- pass criterion (float32): max |logit diff| <= 0.001 at prefill positions and greedy steps, and 60/60 greedy tokens identical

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
| float16 | identity | b128_00 | 131 | 1.22e+00 | 5/60 | 9.38e-01 |
| float16 | identity | b512_00 | 522 | 1.25e+00 | 60/60 | 1.62e+00 |
| float16 | identity | b1024_00 | 1037 | 1.50e+00 | 37/60 | 1.28e+00 |
| float16 | identity | b2048_00 | 2034 | 1.09e+00 | 60/60 | 1.88e+00 |
| float16 | identity | b4096_00 | 4082 | 1.75e+00 | 22/60 | 1.73e+00 |
| float16 | rorope_ff1 | b128_00 | 131 | 1.30e+00 | 5/60 | 8.75e-01 |
| float16 | rorope_ff1 | b512_00 | 522 | 1.50e+00 | 16/60 | 1.19e+00 |
| float16 | rorope_ff1 | b1024_00 | 1037 | 1.43e+00 | 37/60 | 1.44e+00 |
| float16 | rorope_ff1 | b2048_00 | 2034 | 1.28e+00 | 11/60 | 1.62e+00 |
| float16 | rorope_ff1 | b4096_00 | 4082 | 2.00e+00 | 60/60 | 2.00e+00 |

**float32 pass:** identity FAIL, rorope_ff1 FAIL

float16 rows are informational (native dtype; rounding differs between fused stock attention and the explicit rotated form).
