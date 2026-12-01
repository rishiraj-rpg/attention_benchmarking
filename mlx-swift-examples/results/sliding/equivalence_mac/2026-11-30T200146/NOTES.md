# Sliding window + sinks: step 1 check, Mac (2026-11-30T200146)

- A (budget ≥ tokens → equals baseline, |Δlogit| ≤ 1e-05, same tokens): **PASS**
- B (evicting → vs masked full-cache reference, same rule): see table (summation-order noise expected; decode Δ is over steps before the first token mismatch only)
- C (physical size: prefill keys ≤ budget+512, decode keys ≤ budget, stored = min(prompt, budget)): **PASS**
- D (cache copies independent, original unchanged): **PASS**

- Command: `python/.venv/bin/python python/sliding/check_sliding.py`
- Model `mlx-community/Qwen3-1.7B-4bit`, owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1
- Git `a4491f3` (uncommitted changes); macOS-26.7.1-arm64-arm-64bit
- Sinks 4; budget = sinks + window; prefill chunks 512; 60 greedy tokens, EOS ignored

| thread | prompt | budget | test | prefill Δ | decode Δ | tokens same (first diff) | keys prefill / decode | stored | KV MB (base) | C | D |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b128_00 | 131 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 131 / 191 | 131 | 14.3 (14.3) | True | True |
| b128_00 | 131 | 256 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 131 / 191 | 131 | 14.3 (14.3) | True | True |
| b128_00 | 131 | 512 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 131 / 191 | 131 | 14.3 (14.3) | True | True |
| b128_00 | 131 | 1024 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 131 / 191 | 131 | 14.3 (14.3) | True | True |
| b1024_00 | 1037 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 1037 / 1097 | 1037 | 113.4 (113.4) | True | True |
| b1024_00 | 1037 | 256 | B (vs masked reference) | 7.50e-01 | 1.25e+00 | False (24) | 768 / 256 | 256 | 28.0 (113.4) | True | True |
| b1024_00 | 1037 | 512 | B (vs masked reference) | 0.00e+00 | 8.75e-01 | False (59) | 1024 / 512 | 512 | 56.0 (113.4) | True | True |
| b1024_00 | 1037 | 1024 | B (vs masked reference) | 0.00e+00 | 1.25e+00 | True (None) | 1037 / 1024 | 1024 | 112.0 (113.4) | True | True |
| b4096_00 | 4082 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 4082 / 4142 | 4082 | 446.5 (446.5) | True | True |
| b4096_00 | 4082 | 256 | B (vs masked reference) | 1.25e-01 | 8.12e-01 | False (21) | 768 / 256 | 256 | 28.0 (446.5) | True | True |
| b4096_00 | 4082 | 512 | B (vs masked reference) | 3.12e-01 | 2.38e+00 | True (None) | 1024 / 512 | 512 | 56.0 (446.5) | True | True |
| b4096_00 | 4082 | 1024 | B (vs masked reference) | 3.77e-01 | 1.58e+00 | True (None) | 1536 / 1024 | 1024 | 112.0 (446.5) | True | True |

Greedy replies:

- b128_00 @ 8192: "Yeah, but he's also got a lot on his plate these days."
- b128_00 @ 256: "Yeah, but he's also got a lot on his plate these days."
- b128_00 @ 512: "Yeah, but he's also got a lot on his plate these days."
- b128_00 @ 1024: "Yeah, but he's also got a lot on his plate these days."
- b1024_00 @ 8192: "I think it's good if we know enough about career planning. We will make wiser choices. What else did he tell you about it?"
- b1024_00 @ 256: "That's a great point! He mentioned that the course helped him understand his strengths and interests better, which made it easier for him to make informed career choices. He also talked about how the course gave him a clearer idea of what kind of job he wanted to pursue, and how it helped him feel"
- b1024_00 @ 512: "That's a great point! He mentioned that the course helps you understand your strengths and interests better, which makes it easier to choose a career that fits you. He also talked about how the course gives you tools to evaluate different job options and think about long-term goals. It's not just about the"
- b1024_00 @ 1024: "I think it's good if we know enough about career planning. We will make wiser choices. What else did he tell you about it?"
- b4096_00 @ 8192: "That's far away. Do you want to go to the park or the beach?"
- b4096_00 @ 256: "That's far away. Let's go to the park and have a picnic. It's nice and cool outside."
- b4096_00 @ 512: "That's far away. Do you want to go somewhere else?"
- b4096_00 @ 1024: "That's far away. Do you want to go somewhere else?"

## Observations

- A PASS bit-exact (Δ = 0) whenever nothing is evicted (128-token thread at all budgets, all
  threads at 8192): the method reproduces the baseline at full budget.
- B (bf16): Δ up to ~2.4 logits before the first mismatch; greedy tokens diverge at step 24 / 59
  (b1024 @ 256 / 512) and step 21 (b4096 @ 256), identical otherwise. Same computation in fp32
  gives Δ ≈ 1e-4 and identical tokens (195337_fp32), so this is bf16 rounding amplified through
  28 layers, then a near-tie argmax flipping.
- C PASS: decode attention reads exactly `budget` keys (256/512/1024) instead of up to 4142;
  prefill chunks read ≤ budget + 512; cache holds min(prompt, budget) tokens after prefill.
- D PASS: copies of the prefilled cache decode identically and leave the original unchanged.
