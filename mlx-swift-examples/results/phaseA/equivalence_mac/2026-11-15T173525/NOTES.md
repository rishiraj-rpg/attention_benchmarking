# Mac equivalence check: stock mlx-lm vs owned qwen3_own.py (2026-11-15T173525)

**Result: PASS** (tolerance max |Δlogit| ≤ 1e-05 at every prefill position and decode step, 60 greedy tokens identical, no `<think>`)

- Command: `python/.venv/bin/python python/check_equivalence.py`
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit, group 64), mlx 0.29.3, mlx-lm 0.29.1
- Git: `1fc669d` (uncommitted changes); machine: macOS-26.7.1-arm64-arm-64bit
- Threads: first thread of buckets [128, 1024, 4096], prompt built like the app, thinking off
- Models run one at a time (stock outputs saved to a temp dir, then compared with the owned model in chunks of 512 positions). A first attempt with both models and full fp32 logits in memory at once ran out of GPU memory on the 4096-token thread (8 GB Mac).

| thread | prompt tok | prefill max Δ (all positions) | last-pos max Δ | decode max Δ | tokens identical | `<think>` |
|---|---|---|---|---|---|---|
| b128_00 | 131 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True | False |
| b1024_00 | 1037 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True | False |
| b4096_00 | 4082 | 0.00e+00 | 0.00e+00 | 0.00e+00 | True | False |

Greedy replies (owned model, 60 tokens, EOS ignored; text up to first `<|im_end|>`):

- b128_00: "Yeah, but he's also got a lot on his plate these days."
- b1024_00: "I think it's good if we know enough about career planning. We will make wiser choices. What else did he tell you about it?"
- b4096_00: "That's far away. Do you want to go to the park or the beach?"

## Observations

- Owned copy is bit-identical to stock on the Mac: max |Δlogit| = 0 at every prefill position and
  every decode step on 131 / 1037 / 4082-token threads; greedy tokens identical; no `<think>`.
- Prompt token counts match the workload JSON, so the Python prompt construction matches the app.
