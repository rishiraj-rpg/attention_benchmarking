# Step 6 absorbed vs decompressed check (2026-12-02T213929)

- git 50b9b85 (dirty), mlx 0.29.3, mlx-lm 0.29.1, arm64
- weights `models/transmla/recovery/2026-12-02T171910/mla_weights.safetensors` (step 5a, rank 512)

## A. float32: absorbed vs decompressed, cached (512-token chunks) vs one-shot; pass = both <= 0.001 x max |logit|

| thread | tokens | absorbed vs decompressed max abs | logit scale | argmax agree | cached vs one-shot (last pos) | pass |
|---|---|---|---|---|---|---|
| b128_00 | 131 | 3.36e-04 | 57.1 | 1.0000 | 0.00e+00 | PASS |
| b1024_00 | 1037 | 3.81e-04 | 57.1 | 1.0000 | 1.07e-04 | PASS |
| b2048_00 | 2034 | 4.11e-04 | 57.1 | 1.0000 | 0.00e+00 | PASS |

## B. bfloat16 (model dtype), 8-bit MLA matrices, validation set

| decode path | PPL | KL vs GQA-8 | top-1 |
|---|---|---|---|
| q8_f32scores | 120.44 | 0.3226 | 0.805 |
| q8_fast | 119.71 | 0.3233 | 0.806 |
| q8_sdpa | 120.94 | 0.3233 | 0.805 |
