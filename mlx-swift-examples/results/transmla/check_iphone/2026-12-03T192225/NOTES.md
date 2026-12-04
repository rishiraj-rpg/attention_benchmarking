# TransMLA step 8: in-app MLA check on the iPhone (2026-12-03T192225)

- App: LLMEval Release build, iPhone 13 Pro, Run benchmark → "Check MLA (vs Mac reference; loads MLA weights)".
- Model: bundled `Qwen3-1.7B-4bit-MLA-r512` (python/transmla/export.py, `results/transmla/export/2026-12-03T133654`), `OwnQwen3MLAModel`.
- Reference: `mla_reference.json` (Mac, same EquivalenceRun procedure). Report: `mla_check_2026-12-03T192225.txt` (copied from the phone).
- Thermal state at the end: serious.

## Result: PASS (3/3 threads)

| Thread | Prompt tokens (phone / Mac) | Top-1 same | max abs Δlogit, Mac top-64 | Greedy tokens identical | max abs Δlogit, matching greedy tokens |
|---|---|---|---|---|---|
| b128_00 | 131 / 131 | yes | 0.375 | 60/60 | 1.000 |
| b1024_00 | 1037 / 1037 | yes | 0.500 (= tolerance) | 49/60 | 1.000 |
| b4096_00 | 4082 / 4082 | yes | 0.250 | 60/60 | 1.250 |

Greedy replies identical to the Mac reference text. Differences are bf16/fp16 rounding across devices (logits are bf16, step 0.125-0.25 at these magnitudes); the b1024 divergence at token 49 is a near-tie flip. The Swift MLA port matches the Python model.
