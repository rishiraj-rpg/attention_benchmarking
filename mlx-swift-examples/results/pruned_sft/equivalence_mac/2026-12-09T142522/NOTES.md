# Sliding window + sinks: step 1 check, Mac (2026-12-09T142522)

- A (budget ≥ tokens → equals baseline, |Δlogit| ≤ 1e-05, same tokens): **PASS**
- B (evicting → vs masked full-cache reference, same rule): see table (summation-order noise expected; decode Δ is over steps before the first token mismatch only)
- C (physical size: prefill keys ≤ budget+512, decode keys ≤ budget, stored = min(prompt, budget)): **PASS**
- D (cache copies independent, original unchanged): **PASS**

- Command: `python/.venv/bin/python python/sliding/check_sliding.py --model b1-w5568-4bit-v69k-dwq --sys-sinks --out-base results/pruned_sft/equivalence_mac`
- Model `b1-w5568-4bit-v69k-dwq`, owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1
- Git `affa549` (uncommitted changes); macOS-26.7.1-arm64-arm-64bit
- Sinks system block (Window+sys); budget = sinks + window; prefill chunks 512; 60 greedy tokens, EOS ignored

| thread | prompt | budget | test | prefill Δ | decode Δ | tokens same (first diff) | keys prefill / decode | stored | KV MB (base) | C | D |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b128_00 | 135 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 135 / 195 | 135 | 14.8 (14.8) | True | True |
| b128_00 | 135 | 256 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 135 / 195 | 135 | 14.8 (14.8) | True | True |
| b128_00 | 135 | 512 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 135 / 195 | 135 | 14.8 (14.8) | True | True |
| b128_00 | 135 | 1024 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 135 / 195 | 135 | 14.8 (14.8) | True | True |
| b1024_00 | 1047 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 1047 / 1107 | 1047 | 114.5 (114.5) | True | True |
| b1024_00 | 1047 | 256 | B (vs masked reference) | 1.25e-01 | 1.00e+00 | True (None) | 768 / 256 | 256 | 28.0 (114.5) | True | True |
| b1024_00 | 1047 | 512 | B (vs masked reference) | 0.00e+00 | 6.88e-01 | False (28) | 1024 / 512 | 512 | 56.0 (114.5) | True | True |
| b1024_00 | 1047 | 1024 | B (vs masked reference) | 0.00e+00 | 6.56e-01 | False (12) | 1047 / 1024 | 1024 | 112.0 (114.5) | True | True |
| b4096_00 | 4122 | 8192 | A (vs baseline) | 0.00e+00 | 0.00e+00 | True (None) | 4122 / 4182 | 4122 | 450.8 (450.8) | True | True |
| b4096_00 | 4122 | 256 | B (vs masked reference) | 4.06e-01 | 6.25e-01 | False (23) | 768 / 256 | 256 | 28.0 (450.8) | True | True |
| b4096_00 | 4122 | 512 | B (vs masked reference) | 4.53e-01 | 1.54e+00 | True (None) | 1024 / 512 | 512 | 56.0 (450.8) | True | True |
| b4096_00 | 4122 | 1024 | B (vs masked reference) | 1.35e-01 | 1.36e+00 | True (None) | 1536 / 1024 | 1024 | 112.0 (450.8) | True | True |

Greedy replies:

- b128_00 @ 8192: "I guess that depends a lot on what you mean by happy. He may be content now, but I don't think that makes it any better that he married her when she was still a child."
- b128_00 @ 256: "I guess that depends a lot on what you mean by happy. He may be content now, but I don't think that makes it any better that he married her when she was still a child."
- b128_00 @ 512: "I guess that depends a lot on what you mean by happy. He may be content now, but I don't think that makes it any better that he married her when she was still a child."
- b128_00 @ 1024: "I guess that depends a lot on what you mean by happy. He may be content now, but I don't think that makes it any better that he married her when she was still a child."
- b1024_00 @ 8192: "</think>\n\nI think it's great. He said it would help us understand what we want to do and how to get there. It's a good resource to have."
- b1024_00 @ 256: 'I think it’s good if we know enough about career planning. We will make wiser choices. What else did he tell you about it?'
- b1024_00 @ 512: "I think it's great. He said it could help us understand what we want to do and how to get there. It's a good resource to have."
- b1024_00 @ 1024: "I think it's helpful to understand what you want from your career. He said something about using your strengths and thinking about what you enjoy doing. Would you like me to tell you more?"
- b4096_00 @ 8192: "</think>\n\nOkay, let's go out to dinner. I'm looking forward to it! Have you had any good food in the past few days?"
- b4096_00 @ 256: "I'm not sure how far away she is, but it sounds like a nice plan. Let's take a walk and enjoy the half an hour first."
- b4096_00 @ 512: "</think>\n\nOkay, let's go for a walk and then have dinner together. I'm looking forward to it!"
- b4096_00 @ 1024: "</think>\n\nOkay, let's go out to dinner tomorrow morning. I'm looking forward to it!"

## Observations

- Final-experiment step 3: Pruned SFT (`b1-w5568-4bit-v69k-dwq`) + Window+sys. Sinks = system block =
  76 tokens with the trimmed tokenizer (74 on stock Qwen3-1.7B).
- A PASS: with nothing evicted the window cache equals Pruned Baseline exactly (Δlogit 0, same 60 tokens)
  at 128 / 1K / 4K. C PASS (decode ≤ budget keys, 1024 stored at 4K), D PASS.
- B (evicting vs masked full-cache reference): Δ 0.1–1.5, same size as the stock-model run
  (`results/sliding/equivalence_mac/2026-11-30T200146`), whose fp32 rerun showed ~1e-4, i.e. bf16
  summation-order noise, not a logic difference.
- Greedy replies at 1K/4K start with a stray `</think>` (known Pruned SFT behaviour with the app prompt; the
  app strips it). Same for Baseline and window, so not caused by the window.
- The script crashed after writing these files, on its final print (relative `--out-base`); fixed
  (`args.out_base.resolve()`), results unaffected.
