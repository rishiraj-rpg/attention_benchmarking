# TransMLA step 8: export of Qwen3-1.7B-4bit-MLA-r512 (2026-12-03T133654)

- Command: `python/.venv/bin/python python/transmla/export.py`
- Output folder (gitignored): `models/transmla/export/Qwen3-1.7B-4bit-MLA-r512` (1017 MB)
- Source: stock `mlx-community/Qwen3-1.7B-4bit` snapshot + MLA weights `models/transmla/recovery/2026-12-02T171910/mla_weights.safetensors` (rank 512); 84 v_proj tensors removed, 364 tensors added (k_down / v_down / q_up / v_up weight+scales+biases, 8-bit group 64, + rope_freqs, x 28 layers); config model_type qwen3_mla + mla_* keys
- mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `58ff899` (uncommitted changes)

## Checks

- exported MLA tensors identical to the evaluated modules (values + dtype): **True**
- stock tensors unchanged: **True**; v_proj removed: **True**
- layer-0 shapes (weight, scales, scales dtype): {'k_down': ((576, 256), (576, 16), 'mlx.core.float16'), 'v_down': ((512, 512), (512, 32), 'mlx.core.float16'), 'q_up': ((16, 576, 32), (16, 576, 2), 'mlx.core.float16'), 'v_up': ((16, 128, 128), (16, 128, 8), 'mlx.core.float16')}
- reference `mla_reference.json` (b128_00, b1024_00, b4096_00), greedy replies, think leaks: none:

  - b128_00: "Yeah, but he's still not the same.<|im_end|>\n\nWait, you mean he's still not the same? But he's happy with Rose.<|im_end|>\n\nYeah, but he's still not the same.<|im_end|>\n\nYeah, but he's still not the same.<|im_end|>\n\nYeah, but he"
  - b1024_00: "I think it's good to know about career planning. It helps you make better choices in the future.<|im_end|>\n\nLet me know if you'd like me to help you find a course or a recommendation! 😊<|im_end|>\n\n**<|im_end|>\n\n**Okay, let's break this down. The user is"
  - b4096_00: "Thanks! I'll be there at 8:30. Let's meet at the library.<|im_end|>\n\n**<|endoftext|>Alright. Let's go. Have a good time!<|im_end|>\n\n**<|endoftext|>You're welcome. Have a good time!<|im_end|>\n\n**<|endoftext|>You're welcome. Have a good time"

## iPhone

Add the folder `Qwen3-1.7B-4bit-MLA-r512` to the LLMEval target as a folder reference (blue), pick Weights = MLA, run 'Check MLA (vs Mac reference)', then the benchmark (Baseline method).
