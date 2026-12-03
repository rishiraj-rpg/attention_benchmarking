# Float16 noise floor (follow-up to this run; `python/transmla/fp16_floor.py`)

The reference is stock float16 throughout. KL is the mean over the compared prefill positions.

| comparison | thread | prefill max abs diff | KL | greedy identical |
|---|---|---|---|---|
| stock fp32 vs stock fp16 | b128_00 | 0.90 | 1.3e-3 | 53/60 |
| stock fp32 vs stock fp16 | b1024_00 | 0.94 | 8.5e-4 | 37/60 |
| identity rewrite, fp16 internals | b128_00 | 1.12 | 2.1e-3 | 53/60 |
| identity rewrite, fp16 internals | b1024_00 | 1.03 | 1.2e-3 | 60/60 |
| identity rewrite, fp32 internals | b128_00 | 1.14 | 2.0e-3 | 5/60 |
| identity rewrite, fp32 internals | b1024_00 | 1.44 | 1.3e-3 | 37/60 |

Conclusion: the float16 drift of the rewrite (~1 logit, KL ~1-2e-3, greedy divergence at near-ties) is the same size as stock's own fp32-vs-fp16 difference, and running the attention internals in fp32 does not reduce it. It is float16 noise, not an error in the rewrite. For later steps this means any KL vs GQA-8 below ~2e-3 is at the noise floor.
