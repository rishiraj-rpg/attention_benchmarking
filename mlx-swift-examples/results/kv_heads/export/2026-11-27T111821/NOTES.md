# KV-head reduction: export of Qwen3-1.7B-4bit-GQA4-distilled (2026-11-27T111821)

- Command: `python/.venv/bin/python python/kv_heads/export.py --n-kv 4`
- Output folder (gitignored): `models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled` (907 MB)
- Source: stock `mlx-community/Qwen3-1.7B-4bit` snapshot + attention weights `models/kv_heads/gqa4_distill_long/2026-11-27T023336/attn_weights.safetensors`; 336 tensors replaced (q/k/v/o weight/scales/biases x 28 layers); config num_key_value_heads 8 -> 4; tokenizer and all other weights copied unchanged
- mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `4992ee6` (uncommitted changes)

## Check: exported folder vs the evaluated model (stock + attention swap)

Last-position logits on test-workload threads.

| Loader | Thread | Prompt tokens | n_kv_heads | max abs logit diff |
|---|---|---|---|---|
| mlx_lm.load (stock) | b128_00 | 131 | 4 | 0.00e+00 |
| mlx_lm.load (stock) | b512_00 | 522 | 4 | 0.00e+00 |
| mlx_lm.load (stock) | b1024_00 | 1037 | 4 | 0.00e+00 |
| mlx_lm.load (stock) | b2048_00 | 2034 | 4 | 0.00e+00 |
| mlx_lm.load (stock) | b4096_00 | 4082 | 4 | 0.00e+00 |
| load_own.load (owned) | b128_00 | 131 | 4 | 0.00e+00 |
| load_own.load (owned) | b512_00 | 522 | 4 | 0.00e+00 |
| load_own.load (owned) | b1024_00 | 1037 | 4 | 0.00e+00 |
| load_own.load (owned) | b2048_00 | 2034 | 4 | 0.00e+00 |
| load_own.load (owned) | b4096_00 | 4082 | 4 | 0.00e+00 |

Identical: **True**. Greedy replies (40 tokens, mlx_lm.load), think leaks: none:

- b128_00: "Yeah, but he's not the only one who feels that way."
- b512_00: "Yeah, and I can't even get a decent haircut."
- b1024_00: 'He said that it is important to know the job before you start. You need to know the job before you start.'
- b2048_00: "I'll take the insurance."
- b4096_00: "That's a good idea. Let's go to the park and have some fun."
