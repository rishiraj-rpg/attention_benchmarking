# TransMLA experiment: final implementation plan (Qwen3-1.7B-4bit, GQA-8 → MLA, Mac-only)

## Context
Side experiment, separate from the 4 attention methods and not run on the iPhone (CLAUDE.md, decided 2026-12-01). Convert the stock GQA-8 model to MLA following TransMLA (`papers/3063_TransMLA_Migrating_GQA_Mo.pdf`) and the authors' code (github.com/MuLabPKU/TransMLA @ aca2fb3: `partial_rope.py`, `lora_qkv.py`). Recover quality by distillation toward GQA-8, then measure KV size, speed and quality against GQA-8 on the Mac.

- The authors' code does not support Qwen3's q_norm/k_norm. Our runtime-matrix workaround is our own adaptation.
- The only reference model is stock GQA-8; GQA-4 is not involved.
- Steps are implemented one per turn, each with the user's OK. Results go in `results/transmla/<step>/<timestamp>/NOTES.md` (never overwritten), and key observations are appended to `results/transmla/LOG.md`.

## Fixed choices
| Item | Value | Source |
|---|---|---|
| RoPE dims (`qk_mqa_dim`) | 64 | authors' code |
| collapse | 2 (= 128/64) | authors' code |
| FreqFold | 4 (step 3 also tries 2 and 8, like their "auto" mode) | authors' scripts |
| Latent rank r | 512 → cache 576 per token per layer (-71.9%) | authors' code |
| PCA | eigh of Σ XᵀX + 0.01·mean(diag) damping, no centering | authors' code |
| KV balance α | mean per-dim L2 norm of k_nope ÷ that of v | authors' code (we include all v dims; their dropping of v's first 64 is a quirk) |
| Calibration | DailyDialog train (test duplicates removed), 128 × 256 tokens (~33k tokens, same size as the authors) | **user decision** (authors: WikiText-2) |
| New matrices | converted/trained in fp32, stored as **4-bit** (group 64) | **user decision** |
| Attention scale | keep 1/√128, since we don't export to DeepSeek format | simplification; no effect on outputs |

## MLA layer for Qwen3 (`python/transmla/mla.py`)
Per layer (U = RoRoPE rotation, R = [R_k; R_v] PCA basis, α = balance, S_i = query head i's KV-group selector):

- **Unchanged (stock 4-bit):** q_proj, q_norm, k_proj, k_norm, o_proj.
- **Key path:** kn = k_norm(k_proj x) (1024 dims) → **k_down** (576×1024) = [R_kᵀ·(1/α)·P_nope·U ; P_rope·U] → [c_k ; k_rope].
- **Value path:** c_v = **v_down** x, where v_down = R_vᵀ W_V (512×2048, replacing v_proj).
- **Cached latent:** c = c_k + c_v (512 dims).
- **Query path:** qn_i = q_norm(q_proj x)_i (128 dims) → **q_up_i** (576×128) = [α·R_kᵀ·P_nope·U·S_iᵀ ; P_rope·U·S_iᵀ] → [q̂_i ; q_rope_i].
- **RoPE:** applied only to q_rope and k_rope, using collapsed frequencies (θ[::2], half-split layout).
- **Scores:** q̂_i·c + RoPE(q_rope_i)·RoPE(k_rope), computed as two matmuls so no concatenated copy of the cache is made. Then softmax.
- **Output:** o_i = **v_up_i** (128×512) · Σ p·c → o_proj. v_up_i comes from the R_v rows of head i's group. All 16 heads are stored separately, so recovery can make them differ.
- **Cache (`MLACache`):** stores c (512) and RoPE'd k_rope (64) = 576 per token, fp16.
- **Two forward modes:**
  - `decompressed`: rebuild per-head K/V from c (reference, used for training).
  - `absorbed`: the scores above (used for decode and the benchmark).
- New weights: ~3.9M params per layer, ~55 MB in 4-bit over 28 layers.

## Steps

| # | Step | Details | Check | Code | Mac time |
|---|---|---|---|---|---|
| 0 | Setup | `python/transmla/` + README; add `models/transmla/` to `.gitignore` | — | 10 min | — |
| 1 | Calibration (`calib.py`) | **Pass A** on stock GQA-8: per layer, per FreqFold group, accumulate a 32×32 covariance over the 8 heads × 4 frequencies of the normed keys, using both halves of each RoPE pair as samples. Data via `train_chunks()` from `kv_heads/recover_layerwise.py` (dedup included). Store covariances only, not activations | Shapes; energy captured per group | 30 min | ~5 min |
| 2 | Exact rewrite (`convert.py --stage exact`, `check_exact.py`) | Merge heads + U, no RoPE removal and no PCA. Port the authors' index permutation from `partial_rope.py` | fp32 logits vs stock: max diff ≤1e-3, and greedy 60 tokens identical on 5 workload threads (128–4096). Unit test: U is orthogonal and the rotation is exact | 60–90 min | ~5 min |
| 3 | Partial RoPE (`--stage rope`) | Keep 64 RoPE dims (collapse 2); try FreqFold 2/4/8 and keep the best by KL | KL / top-1 / PPL vs GQA-8 on DailyDialog validation (reuse `make_sequences` / `score_all` from `kv_heads/diagnose.py`) | 30 min | ~15 min |
| 4 | Compression (`--stage mla`) | **Pass B** on the partial-RoPE model (the authors also recalibrate here): covariance of [k_nope/α ; v] (1984×1984 per layer), PCA to r = 512, build k_down / v_down / q_up / v_up. Evaluate fp16 **and** 4-bit. Optional: r = 960 (cache 1024) as a gentler point | Same eval; greedy replies on 2 threads | 45 min | ~20 min |
| 5a | Layer-wise repair (`recover_layerwise.py`) | Per layer 0..27, train k_down, v_down, q_up and v_up in fp32 (decompressed mode) so the attention block output matches GQA-8 (MSE) on the converted model's own inputs. 300 Adam steps, lr 1e-4 (first a `--trial` on layer 0). Same structure as `kv_heads/recover_layerwise.py` | Per-layer relative MSE; validation KL / top-1 | 30 min | ~30–40 min |
| 5b | Distillation (`distill.py`) | Full-vocab KL(GQA-8 ‖ MLA) on app-format threads of 512–4096 tokens, scored on the last 128 + reply positions. Threads via `build_threads()` from `kv_heads/distill_long.py`; the teacher is stock attention in the same model. 200 steps, lr 2e-5, gradient checkpointing; `--trial` first to check peak memory. If memory > ~5 GB, switch to LoRA r = 16 on the MLA matrices. Hold-out eval every 50 steps; `--resume` supported. Then quantise to 4-bit and re-check KL | Hold-out KL, first-reply-token agreement | 30 min | ~2 h (+2 h optional for 400 steps, overnight) |
| 6 | Absorb + benchmark (`check_absorb.py`, `bench.py`, `attn_micro.py`) | Absorbed decode with `MLACache`. Benchmark = `kv_heads/bench.py` procedure: GQA-8 vs MLA interleaved per thread, 6 buckets × 10 threads, 3 replies × 60 tokens (ignoreEOS), 1 warmup, medians. Micro-benchmark of attention kernel time per length (as in `sdpa_micro.py`) to explain the results | Absorbed vs decompressed logits ≤1e-3 (fp32); TTFT, ITL p50/p95, decode tok/s, total for 3 replies, KV MB (112 → 31.5 KiB/token), peak memory | 60–90 min | ~1–1.5 h |
| 7 | Quality + write-up (`eval_quality.py`) | Adapt `kv_heads/eval_quality.py`: per bucket KL / top-1 vs GQA-8, reference-reply PPL, 3 sampled replies, `<think>` leaks. Optional `llm_judge.py` (OpenAI key from env). Write `results/transmla/SUMMARY.md` | — | 30 min | ~20–30 min |

**Totals:** ~5–7 h coding and debugging, ~5–7 h Mac compute (+2 h for 400 distillation steps), plus review time between steps. Suggested split: day 1 = steps 0–5a, start 5b overnight; day 2 = steps 6–7.

## iPhone provision (build for it now, deploy later)
CLAUDE.md currently says "Mac-only". Actually running MLA on the iPhone needs the user's go-ahead later, plus a CLAUDE.md update at that time. Until then, the Python side is built so that a Swift port is mechanical.

**Design rules from step 0 on:**
- Use only ops that exist in MLX Swift: quantizedMatmul, RoPE, softmax, matmul, RMSNorm. No Python-only tricks and no custom kernels.
- k_down and v_down are standard 4-bit `QuantizedLinear` (group 64), so MLX Swift's QuantizedLinear loads them unchanged.
- q_up and v_up are per-head (16 × 576×128 and 16 × 128×512). Store them in the same quantized per-expert format that MLX's MoE layers use (`gather_qmm`; Swift's SwitchLayers use the same op). Verify the Swift op exists in step 4. Fallback: fp16 (~4 MB/layer).
- All MLA settings go in config.json: `mla_kv_rank: 512`, `mla_rope_dim: 64`, `mla_collapse: 2`, plus the RoPE frequency layout. The Swift side reads config only and hard-codes nothing.
- Cache = latent c (512) + k_rope (64) at batch 1, so per-reply cache copies work like the existing caches.

**Step 8 (optional, after step 7, needs user approval):**
| Sub-step | Who | Time |
|---|---|---|
| `python/transmla/export.py`: standalone MLX folder (stock snapshot + MLA tensors + config), like `kv_heads/export.py`; bit-exact check vs the evaluated model | Claude | 30 min + minutes compute |
| `Models/OwnQwen3MLA.swift` (MLA attention + `MLACache`, mirroring `mla.py`); new `ModelWeights` case "MLA (TransMLA)" in `ViewModels/LLMEvaluator.swift`; an in-app logit check vs the bundled reference, like the window check | Claude | 2–3 h |
| Add the exported folder to the LLMEval target in Xcode (folder reference, as was done for GQA-4); build a Release build to the phone | User | ~15 min |
| iPhone benchmark: GQA-8 → MLA → GQA-8 drift check; compare with `compare_runs.py` | User runs, Claude analyses | ~1.5 h per run |

Existing app pieces to reuse: `Models/OwnQwen3.swift` (attention structure, config decoding), `Models/SinkWindowCache.swift` (custom `KVCache` conformance, `copy()`), and `ModelWeights` / `gqa4Directory()` in `ViewModels/LLMEvaluator.swift` (bundled-weights picker).

## Decision points (stop and report to the user)
- **Step 2** fails the exact test → fix before going on (likely causes: RoPE pairing or index permutation).
- **Step 4** quality is poor → expected; continue to recovery, but report the numbers.
- **After 5b**, hold-out KL is still high or `<think>` leaks appear → user decides: longer distillation, r = 960, or stop.
- **Step 6** shows no speed gain → report it as a result (weight reads dominate); no custom kernels.

## Files
- **New:** `python/transmla/{README.md, calib.py, rorope.py, mla.py, convert.py, check_exact.py, recover_layerwise.py, distill.py, check_absorb.py, bench.py, attn_micro.py, eval_quality.py}`
- **Results:** `results/transmla/{LOG.md, SUMMARY.md, <step>/<ts>/}`
- **Weights:** `models/transmla/<stage>/<ts>/mla_weights.safetensors` (gitignored)
- **Reused without edits:** `python/qwen3_own.py`, `python/load_own.py`, `python/make_workloads.py`, `python/check_equivalence.py` (git_info, prompt_ids), and helpers in `python/kv_heads/` (`diagnose.py`, `recover_layerwise.py`, `distill_long.py`, `bench.py`, `eval_quality.py`)
- **Edited:** `.gitignore` (add `models/transmla/`)
- **Environment:** `python/.venv`, MLX 0.29.3, mlx-lm 0.29.1

## Verification
1. Step 2 exact test passes (logits + greedy).
2. Absorbed and decompressed forwards agree (step 6).
3. Every stage reports KL / top-1 vs GQA-8 on the same validation set, so stages are directly comparable.
4. The benchmark follows the CLAUDE.md rules (Release-equivalent Python, warmup, ≥10 runs, `mx.eval` before timers stop, same prompts and thread set).
5. Every run writes NOTES.md with the git commit, args and timings.
