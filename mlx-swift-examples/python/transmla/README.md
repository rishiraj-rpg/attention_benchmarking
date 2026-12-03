# TransMLA experiment (GQA-8 → MLA), Mac-only

This is a side experiment. It is not one of the 4 attention methods and it is not run on the iPhone (see CLAUDE.md).

It converts stock Qwen3-1.7B-4bit (GQA-8) to Multi-head Latent Attention, following TransMLA (`papers/3063_TransMLA_Migrating_GQA_Mo.pdf`) and the authors' code (github.com/MuLabPKU/TransMLA @ aca2fb3). Quality is recovered by distillation toward GQA-8. Speed, memory and quality are then measured against GQA-8.

- Full plan: `results/transmla/PLAN.md`
- Running log: `results/transmla/LOG.md`

## Target
| | per token per layer |
|---|---|
| GQA-8 cache | 8×128 K + 8×128 V = 2048 |
| MLA cache | latent c 512 + k_rope 64 = 576 (-71.9%) |

The settings come from the authors' code: qk_mqa_dim 64, collapse 2, FreqFold 4, kv_lora_rank 512.

## Our adaptations (not in the paper or the authors' code)
- **Qwen3 q_norm/k_norm** sit between the projections and RoPE, so the rotation and PCA can't be folded into k_proj/q_proj. Instead they become runtime matrices:
  - `k_down` (576×1024) acts on the normed key.
  - `q_up` (per head 576×128) acts on the normed query.
  - `v_down` (512×2048) replaces v_proj, folded as usual.
  - `v_up` (per head 128×512) expands the attended latent.
- **Calibration** uses DailyDialog train (test-workload duplicates removed) instead of WikiText-2.
- **4-bit storage:** the new matrices are converted and trained in fp32, then stored in 4-bit (group 64).
- **Recovery:** layer-wise MSE, then KL distillation toward GQA-8. The authors' repo has no distillation code.
- **iPhone-ready design:** only ops that exist in MLX Swift, and all MLA settings in config.json, so a later Swift port is mechanical. Deploying needs separate approval.

## Files (added step by step)
| File | Step | Purpose |
|---|---|---|
| `calib.py` | 1 | calibration covariances (pass A: RoRoPE groups; pass B: [k_nope/α ; v]) |
| `rorope.py` | 1–3 | per-group PCA rotation, collapse/FreqFold index logic (ported from `partial_rope.py`) |
| `mla.py` | 2– | `MLAAttention` (decompressed + absorbed), `MLACache`, model conversion, save/load |
| `convert.py` | 2–4 | `--stage exact|rope|mla`, writes weights + eval |
| `check_exact.py` | 2 | exact rewrite vs stock (logits + greedy) |
| `quant_diag.py` | 4 | which new MLA matrix breaks under 4-bit; q_norm/k_norm output outliers |
| `recover_layerwise.py` | 5a | per-layer MSE recovery |
| `distill.py` | 5b | long-context KL distillation toward GQA-8 (direct training of the MLA matrices diverged; see LOG) |
| `check_absorb.py`, `bench.py`, `attn_micro.py` | 6 | absorbed vs decompressed check + decode-path quality, Mac A/B benchmark vs GQA-8, decode attention timing |
| `eval_quality.py` | 7 | quality on the test workload (GQA-8 vs MLA, GQA-4 reference rows) |

Results go in `results/transmla/<step>/<timestamp>/` (never overwritten). Weights go in `models/transmla/<stage>/<timestamp>/` (gitignored).

Run from the repo root with `python/.venv/bin/python python/transmla/<script>.py`.
