# KV-head reduction: step 1 validation (2026-11-26T171304)

- Command: `python/.venv/bin/python python/kv_heads/validate.py`
- Model: `mlx-community/Qwen3-1.7B-4bit`, quant {'group_size': 64, 'bits': 4, 'scales_dtype': 'mlx.core.bfloat16'}, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `1fb26dc` (uncommitted changes)
- Short thread `b128_00` (131 tokens), long thread `b4096_00` (4082 tokens)
- **All checks pass: True**

## A. Requantization roundtrip of stock k/v_proj (worst over 28 layers)

- packed weights differing: 16.00%; max |Δscale| 0.0454; max |Δbias| 0.339; max |Δ dequantized weight| 0.0488

## B-D. Per config

| Config | k/v_proj out | cache K shape (short) | KV B/token | max Δlogit prefill | max Δlogit decode | greedy match | long KV MB | pass |
|---|---|---|---|---|---|---|---|---|
| GQA-8 (bypass) | 1024 | (1, 8, 131, 128) | 114688 | 0 | 0 | 60/60 | 446.5 | PASS |
| GQA-8 (roundtrip) | 1024 | (1, 8, 131, 128) | 114688 | 3.3 | 53.2 | 28/60 | 446.5 | PASS |
| GQA-4 | 512 | (1, 4, 131, 128) | 57344 | 48.4 | 51.4 | 0/60 | 223.2 | PASS |
| GQA-2 | 256 | (1, 2, 131, 128) | 28672 | 55.3 | 50.6 | 0/60 | 111.6 | PASS |
| MQA-1 | 128 | (1, 1, 131, 128) | 14336 | 50.4 | 50.2 | 0/60 | 55.8 | PASS |

Δlogit and greedy match are vs. the stock owned model (reference). Bypass must be bit-exact; roundtrip shows requantization cost alone; GQA-4/2/MQA-1 differences are the expected effect of pooling (quality is measured in step 3).

Replies: `replies.md`.

## Observations

- **Mechanics correct.** Shapes, cache shape (1, n, T, 128), and KV bytes/token (112/56/28/14 KiB) all as expected. GQA-8 bypass is bit-exact vs. stock (60/60 greedy tokens). Separate exact head-mapping test (`python/kv_heads/check_mapping.py`: duplicate heads within each group, then pool) gives max |Δlogit| = 0 for n = 4, 2, 1, so grouping and query→KV mapping are right.
- **Requantization alone is not lossless.** Dequantize→requantize of the stock tensors changes 16% of packed 4-bit values (MLX's `mx.quantize` picks a different scale/bias than the one the checkpoint was made with), max |Δweight| 0.049. Effect: max |Δlogit| 3.3 on prefill, greedy diverges after 28 tokens, replies still fluent and similar. So "GQA-8 (roundtrip)" is the fair control for pooling's requantization cost.
- **Training-free pooling breaks the model.** GQA-4, GQA-2 and MQA-1 all output gibberish (0/60 greedy tokens match, max |Δlogit| ~50), on both the short and the 4096 thread. Not a bug (see mapping test); averaging K/V weights of heads trained independently (with per-head q/k RMSNorm and RoPE) gives keys/values the query heads were never trained on, and errors compound over 28 layers. Even GQA-4 (merging only pairs) fails, so this is worse than "degraded quality": without uptraining these checkpoints are unusable for replies.
- Implication for steps 2-3: speed/memory numbers remain valid (they depend only on shapes), but quality metrics will just confirm collapse; perplexity will be large.
