# Sliding window + sinks: step 1 check, Mac (2026-11-30T195337) -- fp32 activations (diagnostic)

- A (budget ≥ tokens → equals baseline, |Δlogit| ≤ 1e-05, same tokens): **PASS**
- B (evicting → vs masked full-cache reference, same rule): see table (summation-order noise expected; decode Δ is over steps before the first token mismatch only)
- C (physical size: prefill keys ≤ budget+512, decode keys ≤ budget, stored = min(prompt, budget)): **PASS**
- D (cache copies independent, original unchanged): **PASS**

- Command: `python/.venv/bin/python python/sliding/check_sliding.py --fp32`
- Model `mlx-community/Qwen3-1.7B-4bit`, owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1
- Git `a4491f3` (uncommitted changes); macOS-26.7.1-arm64-arm-64bit
- Sinks 4; budget = sinks + window; prefill chunks 512; 60 greedy tokens, EOS ignored

| thread | prompt | budget | test | prefill Δ | decode Δ | tokens same (first diff) | keys prefill / decode | stored | KV MB (base) | C | D |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b128_00 | 131 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 131 / 191 | 131 | 28.7 (28.7) | True | True |
| b128_00 | 131 | 256 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 131 / 191 | 131 | 28.7 (28.7) | True | True |
| b128_00 | 131 | 512 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 131 / 191 | 131 | 28.7 (28.7) | True | True |
| b128_00 | 131 | 1024 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 131 / 191 | 131 | 28.7 (28.7) | True | True |
| b1024_00 | 1037 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 1037 / 1097 | 1037 | 226.8 (226.8) | True | True |
| b1024_00 | 1037 | 256 | B (vs masked reference) | 1.07e-04 | 1.07e-04 | True (None) | 768 / 256 | 256 | 56.0 (226.8) | True | True |
| b1024_00 | 1037 | 512 | B (vs masked reference) | 1.22e-04 | 1.22e-04 | True (None) | 1024 / 512 | 512 | 112.0 (226.8) | True | True |
| b1024_00 | 1037 | 1024 | B (vs masked reference) | 0.00e+00 | 1.03e-04 | True (None) | 1037 / 1024 | 1024 | 224.0 (226.8) | True | True |
| b4096_00 | 4082 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 4082 / 4142 | 4082 | 892.9 (892.9) | True | True |
| b4096_00 | 4082 | 256 | B (vs masked reference) | 1.51e-04 | 1.51e-04 | True (None) | 768 / 256 | 256 | 56.0 (892.9) | True | True |
| b4096_00 | 4082 | 512 | B (vs masked reference) | 1.07e-04 | 1.72e-04 | True (None) | 1024 / 512 | 512 | 112.0 (892.9) | True | True |
| b4096_00 | 4082 | 1024 | B (vs masked reference) | 1.48e-04 | 1.48e-04 | True (None) | 1536 / 1024 | 1024 | 224.0 (892.9) | True | True |

Greedy replies:

- b128_00 @ 8192: "Yeah, but he's also got a lot on his plate these days."
- b128_00 @ 256: "Yeah, but he's also got a lot on his plate these days."
- b128_00 @ 512: "Yeah, but he's also got a lot on his plate these days."
- b128_00 @ 1024: "Yeah, but he's also got a lot on his plate these days."
- b1024_00 @ 8192: "I think it's good if we know enough about career planning. We will make wiser choices. What else did he tell you about it?"
- b1024_00 @ 256: "That's a great point! He mentioned that the course helped him understand his strengths and interests better, which made it easier to make informed career choices. He also talked about how the course gave him a clearer sense of direction and helped him feel more confident about his future path.\n\nIn summary, he said"
- b1024_00 @ 512: "That's a great point! He mentioned that the course helps you understand your strengths and interests better, which makes it easier to choose a career that fits you. He also talked about how the course gives you tools to evaluate different job options and think about long-term goals. It's not just about finding"
- b1024_00 @ 1024: "I think it's good if we know enough about career planning. We will make wiser choices. What else did he tell you about it?"
- b4096_00 @ 8192: "That's far away. Do you want to go to the park or the beach?"
- b4096_00 @ 256: "That's far away. Let's go to the park and have a picnic. It's nice and cool."
- b4096_00 @ 512: "That's far away. Do you want to go somewhere else?"
- b4096_00 @ 1024: "That's far away. Do you want to go somewhere else?"

## Observations

- Diagnostic with fp32 activations. A: bit-exact (Δ = 0). B: max |Δlogit| 1.0e-4 to 1.7e-4 vs
  the masked full-cache reference at every budget and thread, all 60 greedy tokens identical.
  => The sliding cache computes exactly the sink+window rule; remaining differences are
  summation order (fewer keys, ring order in decode). The bf16 differences in 200146 are
  bf16 rounding of the same computation, not a logic error.
