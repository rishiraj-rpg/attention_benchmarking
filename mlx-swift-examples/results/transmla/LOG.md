# TransMLA experiment: running log

Separate Mac-only side experiment, not one of the 4 attention methods and not run on the iPhone. It converts Qwen3-1.7B-4bit (GQA-8) to MLA following TransMLA (Meng et al., NeurIPS 2025; `papers/3063_TransMLA_Migrating_GQA_Mo.pdf`). Code: `python/transmla/`. Each run has its own folder with a full NOTES.md; this file collects the key observations and decisions in order.

## 2026-12-01: Decision
- The user approved MLA via TransMLA as a Mac-only experiment. CLAUDE.md was updated (it previously said "MLA out of scope").
- KV cache per token per layer: GQA-8 2048 dims (8 heads × 128 × K,V); GQA-4 distilled 1024 (-50%); paper default MLA 576 = 64 RoPE + 512 latent (-71.9%).

## 2026-12-01: How Qwen3 differs from the paper's models
- **q_norm / k_norm** (per-head RMSNorm before RoPE) is nonlinear. The RoRoPE rotation and the PCA down-projection therefore cannot be folded into `k_proj`. They have to act on the normed key: c = Rᵀ[k_norm(W_K x)_nope ; W_V x]. The cache still shrinks; the cost is one small extra matmul per token.
- **RoPE layout is half-split** (`traditional=False`: dims i and i+64 form a pair), not interleaved. The paper's "real/imag" pairs map to (i, i+64).

## 2026-12-01: Authors' repo checked (github.com/MuLabPKU/TransMLA @ aca2fb3, `TransMLA_NeurIPS_2025/transmla/`)
- **No Qwen3 / k_norm support.** The converter only accepts model_type llama/qwen2/mistral/mimo, and the code never mentions q_norm/k_norm. All rotations and PCA are folded into the k_proj/q_proj weights, which only works without a per-head norm between them. `--use-qkv-norm` is something else: a DeepSeek-style RMSNorm on the *latent*, off by default. Our post-norm runtime projection is therefore our own adaptation.
  - Same issue on the query side: they fold q_rope = W_Q · k_up_rope into q_proj. For Qwen3 this has to be a runtime matmul on the normed query.
- **How the 64 RoPE dims arise:** `qk_mqa_dim=64`, `collapse = head_dim/qk_mqa_dim = 2`.
  - The RoPE part uses every other frequency (`cos[::2]`), so adjacent frequency pairs share one angle. This is a built-in 2× fold.
  - FreqFold must be a multiple of `collapse`. `auto` starts at 2 and doubles while WikiText PPL improves; the scripts use `--freqfold 4`.
  - With freqfold 4: 16 PCA groups, each over 32 channels (8 heads × 4 freqs), each keeping its top 2 components → 64 RoPE dims.
- **RoPE layout:** the PCA works on the HF half-split layout (dim i pairs with i+64), the same as Qwen3/MLX `traditional=False`. The final MLA uses DeepSeek's interleaved RoPE via a weight permutation. In MLX we can keep half-split.
- **Other details that differ from the paper text:**
  - Calibration default is WikiText-2, 128 samples × 256 tokens (~33k tokens).
  - PCA is eigh of Σ XᵀX with damping 0.01·mean(diag), no mean-centering.
  - BKV ratio = mean over dims of the per-dim L2 norm across tokens, excluding the first 64 dims of both k and v. Excluding them for v looks like a quirk.
  - Attention scale changes to (128+64)^-0.5, compensated by scaling the q weights.
  - Default kv_lora_rank 512 → cache 512 + 64 = 576.
- **Recovery:** the repo has pretraining-style fine-tuning (`training/train.py`) but no App. K distillation code. Our recovery recipe stays our own.

## 2026-12-02: Plan approved, step 0 (setup)
- Final plan saved as `results/transmla/PLAN.md` (steps 0–7, plus an optional step 8 for the iPhone).
- User decisions:
  - Calibration on **DailyDialog** train (test duplicates removed) instead of WikiText-2.
  - New MLA matrices are stored in **4-bit** (group 64). They are converted and trained in fp32; step 4 is evaluated in both fp16 and 4-bit to separate the conversion error from the quantisation error.
- iPhone provision: the user wants to be able to deploy later. The Python side uses only ops available in MLX Swift and puts all settings in config.json. Deploying (step 8) needs separate approval and a CLAUDE.md update.
- Step 0 done:
  - `python/transmla/README.md` added.
  - `models/transmla/` added to `.gitignore`.

## 2026-12-02: Step 1 calibration pass A (`calib/2026-12-02T115739/`)
- `calib.py` + `rorope.py`.
  - Keys are normed and taken before RoPE (k_norm(k_proj(·)), our Qwen3 adaptation).
  - The 8 heads × 64 frequencies form 512 channels. The real and imag halves count as separate samples, as in the authors' `joint_complex_pca`.
  - Only the 512×512 covariance per layer is stored (37 MB, `models/transmla/calib/2026-12-02T115739/`).
  - Data: DailyDialog train, 128 × 256 = 32,768 tokens (47 test duplicates dropped). Collection took 105 s.
- Checks pass: the covariance is symmetric; eigenvectors are orthonormal (1e-15); eigenvalues sum to the trace (2e-16).
- Fraction of key energy that lands in the 64 RoPE dims (collapse 2), mean over layers / worst layer:
  - no rotation (top-32 channels): 0.70 / 0.38
  - RoRoPE FreqFold 2: 0.73 / 0.43
  - RoRoPE FreqFold 4: 0.80 / 0.54
  - RoRoPE FreqFold 8: 0.84 / 0.65
- Observations:
  - RoRoPE + FreqFold concentrates the positional energy as the paper describes.
  - Early layers (0–7) and layer 27 are easy: ≥0.87 at FreqFold 4.
  - Middle and late layers (11, 13, 16, 18, 22–26) are hard: 0.54–0.69 at FreqFold 4. Their keys are spread across heads and frequencies, so more positional signal will be lost there.
  - The remaining energy is not thrown away. It stays in the key without RoPE and goes into the latent PCA. Only its position rotation is lost.
  - Higher FreqFold always looks better on this proxy because it ignores the frequency-merging error. Step 3 picks FreqFold by KL.

## 2026-12-02: Step 2 exact rewrite (`exact/2026-12-02T121948/`; first attempt `exact/2026-12-02T120759/`)
- `mla.py` (`RotatedAttention`, `MLACache`, `convert_rotated`) + `check_exact.py`.
  - The 8 KV heads are merged into one key space and the RoRoPE rotation is applied after `k_norm` / `q_norm` (runtime matrices, our Qwen3 adaptation).
  - RoPE uses per-component frequencies via `mx.fast.rope(freqs=1/θ)`.
  - Values are unchanged (GQA).
  - Exactness needs **FreqFold 1** (each group is a single frequency, U_l is 8×8 per frequency). FreqFold > 1 mixes frequencies, which is the paper's approximation and belongs to step 3.
- Test: 5 workload threads (131–4082 tokens), chunked prefill, logits at ~100 positions, 60 greedy tokens with cache, in fp32 and fp16.
- **fp32: PASS.**
  - RoRoPE vs the identity rewrite (same explicit path, no mixing): max |Δlogit| 2.2–3.5e-4; greedy 60/60 on every thread. The rotation is exact.
  - vs stock GQA-8: greedy 60/60 everywhere; max |Δlogit| 1.9e-4 (131 tokens) to 2.4e-3 (4082 tokens), ≤1e-4 of the logit scale.
  - The growth with length is the same for the identity rewrite. It comes from explicit vs fused attention accumulation, not from the rotation.
- First attempt: failed the pre-set absolute 1e-3 vs stock at 2048–4096 tokens for both rewrites (cause above). Its fp16 scores were computed in fp16; now they are computed in fp32 like fused SDPA. The criteria were then refined to (A) rotation vs identity ≤1e-3 and (B) vs stock: greedy identical and ≤1e-4 relative. Both runs are kept.
- **fp16 is at the noise floor** (`fp16_floor.md`): stock fp32 vs stock fp16 already differs by ~0.9 logits (KL ~1e-3, greedy diverges at 37–53/60). The rewrite's fp16 drift (~1 logit, KL 1–2e-3) is the same size, and fp32 internals don't reduce it.
  - Consequence: in later steps, KL vs GQA-8 below ~2e-3 is noise.
- Run time ~19 min, mostly fp16 stock references. A memory/order effect made the fp16 stock run slow (680 s vs 78 s in fp32); timing is irrelevant here.

## 2026-12-02: Step 3 partial RoPE (`rope/2026-12-02T124458/`)
- `convert.py --stage rope` + `mla.partial_rope_rotation` / `naive_partial_rope`.
  - RoPE is kept on 64 dims (32 pairs, collapse 2). Per FreqFold group, the top M/2 components keep RoPE, and component j of group a gets θ[a·M + 2j] (the authors' `cos[::2]` assignment). The other 960 dims lose RoPE (θ = 0).
  - Nothing is compressed yet.
- Eval set: the same DailyDialog validation set as kv_heads step 0 (16 × 4 dialogs, 9.9k scored tokens), fp16.

| variant | PPL | KL vs GQA-8 | top-1 |
|---|---|---|---|
| GQA-8 | 124.8 | 0 | 100% |
| exact rewrite (FF1, all RoPE) | 123.6 | 0.003 | 98.2% |
| no rotation, top-32 channels keep RoPE | 9.5M | 12.92 | 7.6% |
| RoRoPE FF2 | 2453 | 1.99 | 62.9% |
| **RoRoPE FF4** | 742 | **1.15** | **70.4%** |
| RoRoPE FF8 | 381 | 1.52 | 63.4% |

- Observations:
  - **FreqFold 4 is best by KL**, the same choice as the authors' scripts. FF8 has lower PPL but higher KL; as noted for kv_heads, PPL on this set is misleading, so KL decides.
  - **RoRoPE is essential.** Without rotation, the same 64-dim budget gives gibberish (KL 12.9), matching the paper's ablation (−RoRoPE is the largest drop).
  - The exact rewrite sits at the fp16 noise floor (KL 0.003), which confirms step 2.
  - Dropping RoPE alone already costs KL 1.15 / top-1 70%, before any compression.
  - **The damage is concentrated in two layers.** Converting a single layer at a time (FF4): L11 0.38, L0 0.30, L2 0.09, L6 0.06, L1 0.05; all others < 0.03. The single-layer KLs sum to 1.20 ≈ the total 1.15, so the effects are roughly additive.
  - Layer 0 kept 95% of its key energy in the 64 RoPE dims (step 1) and still hurts a lot. The energy proxy does not predict the damage.
  - Greedy replies (FF4): the 128-token thread is fluent but rambles. The 1037-token thread starts with a `</think>` leak, the same failure mode as GQA-4 before recovery. The no-rotation variant outputs garbage.
- Option noted, not taken (would deviate from the paper; decide after recovery): leave layers 0 and 11 unconverted (stock GQA-8). That would remove ~0.6 of the 1.15 KL. Those 2 of 28 layers would keep the 2048-dim cache, raising the average cache from 576 to ~682 dims per layer (−67% instead of −72%).
- Run time 2.4 h instead of the estimated 15–20 min. Holding 5 variants × 28 layers of attention modules pushed the 8 GB Mac into heavy swap (7.8 GB). The per-layer scan alone took 2.1 h. Later steps keep one variant in memory at a time.

## 2026-12-02: Step 4 compression (`mla/2026-12-02T162418/`, diagnostic `quant/2026-12-02T164002/`)
- `convert.py --stage mla`, `calib.pass_b`, `mla.MLAAttention` (absorbed form).
  - Pass B ran on the FF4 partial-RoPE model, with the same 128 × 256 DailyDialog train chunks as pass A. Per layer it accumulates the covariance of [k_nope (960 rotated NoPE dims); v (1024)].
  - Balanced joint PCA as the authors: α = mean per-dim L2 norm of k_nope ÷ that of v, 0.01·mean(diag) damping.
  - Matrices: k_down (r+64 × 1024, on the k_norm output), v_down (r × 2048, replaces v_proj), per-head q_up (r+64 × 128, on the q_norm output), per-head v_up (128 × r). The cache holds c (r) + RoPE'd k_rope (64).
  - Pass B + 28 eighs: 156 s.
- **Full-rank check** (r = 1984, complete basis, fp16): vs the partial-RoPE model, KL 4.5e-3, max |Δlogit| 3.8 at logit scale 54.
  - This is a little above the fp16 floor (~1e-3). α spans 0.045–9.1 across layers, so the fp16 latent mixes very differently scaled key and value parts.
  - Negligible next to the compression error. The construction is exact, and a unit test confirms the cached decode matches the one-shot forward.
- α per layer: 9.1 at L0, falling to ~0.05 at L24–27 (median 0.48). Keys dominate the early layers, values the late ones.
- PCA at r = 512 keeps 96.7% of the balanced energy (worst layer 27: 92.5%). Relative error: key-NoPE 2.2%, value 5.0% (means). At r = 960: 99.3%, 0.5% / 1.0%.

| variant | KV/token (28 layers) | new weights | PPL | KL vs GQA-8 | top-1 |
|---|---|---|---|---|---|
| GQA-8 | 112 KiB | – | 124.8 | 0 | 100% |
| step 3 FF4 (no compression) | 112 KiB | – | 742 | 1.15 | 70.4% |
| r512 fp16 | 31.5 KiB (−72%) | 206 MB | 727 | 1.48 | 64.8% |
| r960 fp16 | 56 KiB (−50%) | 378 MB | 764 | 1.20 | 69.5% |
| r512 4-bit | 31.5 KiB | 58 MB | 5809 | 3.74 | 48.8% |
| r960 4-bit | 56 KiB | 106 MB | 1534 | 3.41 | 45.1% |

- Compression to r = 512 adds ~0.33 KL on top of partial RoPE; r = 960 adds ~0.05. Partial RoPE is still the larger loss.
- **4-bit storage of the new matrices breaks the model** (KL +2.3). Diagnostic at r = 512, 4-bit on one matrix at a time (fp16 1.48):
  - k_down 2.55 (+1.08), q_up 2.02 (+0.54), v_down 1.63 (+0.15), v_up 1.55 (+0.07).
  - All four at **8-bit: 1.47** (no loss).
  - Cause: k_down and q_up take the q_norm / k_norm outputs as input, and those have outlier dims. Per-dim RMS max/median: k median 17.8 over layers (max 141), q 5.2 (max 13.2). Group-64 4-bit along such an input axis loses the small dims.
  - The paper does not hit this: its models have no q/k norm, so its down-projections act on x.
- Replies (greedy): every MLA variant starts with `</think>` leaks except r960 fp16 on the short thread. r512 fp16 is fluent after the leak; 4-bit is degraded.
- Run time: stage 15 min, diagnostic 30 min (all 28 layers' float64 matrices kept for rebuilding, ~2 GB; some swap).

## 2026-12-02: Step 5a layer-wise recovery (`recovery/2026-12-02T171910/`)
- `recover_layerwise.py` uses the kv_heads procedure. Per layer 0..27, it trains k_down / v_down / q_up / v_up (fp32, init = step-4 PCA at r = 512) so the attention block output matches **stock GQA-8** on the recovered model's own inputs.
  - Training: MSE loss, 300 Adam steps, batch 4 × 512 tokens. Data: 84 DailyDialog train chunks, 8 held out.
  - The RoPE assignment from step 3 stays fixed.
- **lr:** the trial with lr 1e-4 (the kv_heads value) diverged; layer 0 went 0.082 → 0.169 and the loss jumped to 0.95 in the first 25 steps. lr 1e-5 gave 0.033 and 2e-6 gave 0.035, so the default is now 1e-5. The PCA start is already close, unlike the kv_heads mean-pool start.
- **Attention-output rel-MSE (holdout)**, mean over layers: PCA 0.145 → recovered 0.050; 8-bit 0.051.
  - Layer 11 (the worst in step 3) went 0.905 → 0.044.
  - Worst after recovery: L27 0.092, L7 0.075.

| variant | PPL | KL vs GQA-8 | top-1 |
|---|---|---|---|
| GQA-8 | 124.8 | 0 | 100% |
| step 3 partial RoPE only | 742 | 1.15 | 70.4% |
| step 4 PCA r512 fp16 | 727 | 1.48 | 64.8% |
| **recovered fp16** | 114.9 | **0.309** | **80.7%** |
| recovered 8-bit | 125.1 | 0.327 | 80.2% |

- Recovery more than undoes the compression loss. The result is also well below the uncompressed partial-RoPE model (1.15), because the projections re-fit around the dropped RoPE dims.
- 8-bit costs +0.02 KL.
- Replies: **no `</think>` leaks** on either thread. Both are coherent and on topic. The 1037-token reply is close to GQA-8's ("I think it's good to know about career planning… What else did he tell you?"). After `<|im_end|>` the text rambles, as GQA-8's does (fixed 60 tokens, EOS ignored).
- Time: recovery 62 min (estimate 30–40; 75–155 s per layer, some layers slowed by memory pressure), eval 14 min. Weights (fp16): `models/transmla/recovery/2026-12-02T171910/mla_weights.safetensors`.

## 2026-12-02: Step 5b distillation: direct training of the MLA matrices makes the model worse (stopped)
- `distill.py`: the kv_heads/distill_long recipe applied to MLA.
  - Same app-format DailyDialog-train threads (512–4096 tokens), KL(GQA-8 ‖ MLA) on the last 128 thread positions + the reply, 1 thread per step, gradient checkpointing, 10 hold-out threads.
  - Trainable: all four MLA matrices directly (108.3M params, fp32), init = step 5a.
- **Speed and memory fix:** the first trial with the absorbed fp32 attention took 31 s/step at 499 tokens and 272 s at 4080, peaking at 8.2 GB.
  - Backward cost: the stock backbone alone needs 24 s at 1000 tokens (4-bit matmul backward on the M1).
  - The new `mla.decompressed_train` computes the same attention per head (DeepSeek's training layout: q = [qn_i; q_rope_i], k = [c·W_i; k_rope], 192 dims; v = c·v_upᵢᵀ) with the fused SDPA. It matches the absorbed form to KL 4e-4.
  - Result: peak 5.3 GB at 4080 tokens, 15 s fwd+bwd at 1000 tokens (was 61 s). Step times in the trial were still erratic (20–175 s), because the Mac had ~7.8 GB in swap.
- **Run 1** (`distill/2026-12-02T192125`, lr 1e-5): hold-out KL 0.39 / first-reply-token agreement 80% at step 0 → **1.84 / 0%** at step 50 (train KL avg 2.26). Stopped.
- **Probe** (`distill/2026-12-02T203611`, lr 1e-6, 512/1024 tokens, 6 hold-out threads): 0.228 / 83% → 0.303 / 50% (step 10) → 0.311 / 50% (step 20). Still getting worse. Stopped.
- Likely cause (not verified):
  - Adam moves every weight by ~lr per step, regardless of gradient size. With a noisy 1-thread gradient, that is a coherent change across all 108M weights.
  - k_down and q_up act on the q_norm/k_norm outputs, whose outlier dims (up to 141× the median, step 4) amplify any weight change.
  - Layer-wise MSE (5a) at the same lr worked: a cleaner target, batch 4. The GQA-4 distillation trained LoRA adapters, not full matrices.
- **Reference point:** the hold-out construction is the same as kv_heads distill_long (same seed, lengths and first 10 threads).
  - MLA after 5a only: **0.39 / 80%**.
  - GQA-4 after its full 400-step long distillation: 0.48 / 80%.
  - So MLA without 5b is already better on long threads than distilled GQA-4.

## 2026-12-02: Step 5b skipped (user decision); step 5a weights are the final MLA model
- Final: `models/transmla/recovery/2026-12-02T171910/mla_weights.safetensors` (rank 512), new matrices stored 8-bit for speed and quality runs.

## 2026-12-02: Step 6 absorbed decode + Mac benchmark (`absorb/2026-12-02T213929/`, `bench_mac/*/2026-12-02T215053/`, `comparison/2026-12-02T222156/`)
- **Absorbed vs decompressed (fp32):** max |Δlogit| 3.4–4.1e-4 at logit scale 57 on 131/1037/2034-token threads, argmax identical. Cached prefill (512-token chunks) vs one-shot: ≤1.1e-4. PASS.
- **dtype bug found and fixed:** the checkpoint runs in **bfloat16**, not float16.
  - Through step 5a, the MLA matrices were built in float16. With bf16 activations that promotes the whole MLA path to fp32, so the cache was stored in fp32.
  - The first benchmark (`2026-12-02T210321`) therefore showed KV only −44% and MLA up to 80% slower. That run is marked INVALID in its NOTES.
  - Fix: `MLAAttention` defaults to the model dtype. The cache is now bf16, 1152 B/token/layer (vs 4096 for GQA-8).
  - Earlier quality numbers (steps 4–5a) used the fp32-promoted path. In bf16 the step-5a 8-bit model scores KL 0.3226 (was 0.3267), so the conclusions are unchanged.
- **Decode paths (bf16, 8-bit):** validation KL of fp32 scores 0.3226, bf16 score matmuls (`fast`) 0.3233, fused SDPA over one [c | k_rope] buffer 0.3233. All are equal, so the benchmark uses `fast`.
- **Attention microbenchmark** (decode step, 28 layers, attention only, bf16):

| context | GQA-8 fused SDPA | MLA fast | MLA SDPA | KV read GQA-8 / MLA |
|---|---|---|---|---|
| 1024 | 2.8 ms | 4.0 ms | 4.3 ms | 112 / 32 MB |
| 2048 | 6.2 ms | 6.9 ms | 7.1 ms | 224 / 63 MB |
| 4096 | 9.5 ms | 24.6 ms | 31.4 ms | 448 / 126 MB |

  - The absorbed form reads 3.5× less cache but does 4.5× more arithmetic per cached token (16 heads × 576 dims vs 128), so it is compute-bound on the M1 at batch 1. bf16 matmuls are also slower than fp16 on the M1: in fp16 at 4096, MLA took 10.1 ms.
- **Mac A/B benchmark** (interleaved, 60 threads, 3 replies × 60 tokens, same procedure as kv_heads), medians:

| bucket | TTFT GQA-8 → MLA | ITL p50 | decode tok/s | total 3 replies | KV MB | peak MB |
|---|---|---|---|---|---|---|
| 128 | 896 → 965 ms (+8%) | 31.2 → 36.9 ms (+18%) | 32.2 → 27.6 | 6.4 → 7.4 s (+15%) | 15.1 → 4.2 | 1334 → 1309 |
| 512 | 2392 → 2810 (+17%) | 26.4 → 31.2 (+18%) | 36.9 → 31.4 | 7.1 → 8.4 s (+19%) | 58.4 → 16.4 | 1871 → 2001 |
| 1024 | 4669 → 5613 (+20%) | 27.1 → 32.1 (+18%) | 35.6 → 30.6 | 9.5 → 11.3 s (+19%) | 118 → 33 | 1807 → 1933 |
| 2048 | 9542 → 12210 (+28%) | 28.6 → 35.4 (+24%) | 34.1 → 26.7 | 14.7 → 18.9 s (+28%) | 233 → 66 | 2016 → 2090 |
| 4096 | 20.8 → 33.7 s (+62%) | 37.5 → 52.5 (+40%) | 24.6 → 18.4 | 28.2 → 43.5 s (+54%) | 470 → 132 | 2192 → 2220 |

- **KV cache −71.9% at every length**, as designed (576 vs 2048 values per token per layer).
- **But MLA is slower everywhere** (+15% to +54% total time) and **peak memory does not drop** (−2% to +7%).
  - The per-token projections (q_up, v_up and k_down per layer) add work, and the absorbed attention is compute-bound (see the microbenchmark).
  - At 4096 the 338 MB KV saving is cancelled by the explicit attention's prefill score buffers (16 × 512 × T fp32 per chunk) and the extra MLA weights (~110 MB).
  - This is the plan's decision-point case ("no speed gain → report as a result; no custom kernels"). MLA's gain needs batched decode or a fused MLA kernel (as in FlashMLA); neither fits this project's batch-1 M1 setup.
- Replies identical to GQA-8 in 7/180 (sampled; differences expected).

## 2026-12-02: Step 7 quality on the test workload (`quality_mac/2026-12-02T222354/`)
- `eval_quality.py` uses the kv_heads procedure on the 60 test threads. MLA = the benchmark configuration (step 5a weights, 8-bit, bf16, `fast`).
- All buckets:
  - MLA: KL vs GQA-8 (median per thread) 0.69, top-1 74.4%, word-F1 vs reference 0.098 (GQA-8 0.099), distinct-2 0.61 (GQA-8 0.65), **0 `<think>` leaks**.
  - Long-distilled GQA-4 on the same workload (`kv_heads/quality_mac/2026-11-27T103520`): KL 0.88, top-1 62.6%, F1 0.102, 0 leaks.
- By bucket: MLA KL 0.49–1.14 (worst at 2048) and top-1 72–80%, with no trend to collapse at long lengths. Distillation was skipped, yet MLA is not worse at 4096 (KL 0.78, top-1 74.6%).
- Ref PPL (MLA 334 vs GQA-8 314 overall) is noisy on this set (single threads reach 1e5). GQA-4's ref PPL (29.5) is not comparable, as kv_heads noted; it is not used as evidence.
- Replies: fluent and on topic at every length (e.g. 4096: "That's far. But I guess it's okay. Let's go."). They differ in wording from GQA-8, as KL ~0.7 implies.
- Test-workload KL (0.69) is higher than the validation-set KL (0.32). The test threads are scored on reply positions only, after app-format prompts; validation scores whole dialogs.

## 2026-12-03: Step 6 follow-up: MLA part in float16 (`bench_mac/*/2026-12-02T234222/`, `comparison/2026-12-03T001012/`)
- `MLAAttention(dtype=mx.float16)`: q_up / k_down / v_down, the latent cache, the scores and v_up run in fp16, with casts at the boundaries to the stock bf16 projections. `bench.py --attn-dtype float16`.
- Quality: validation KL 0.3266 / top-1 0.803 (bf16: 0.3233 / 0.806). Same; no overflow.
- A/B vs GQA-8, medians (this run's GQA-8 was faster than the previous run's; the Mac was less loaded):

| bucket | ITL p50 GQA-8 → MLA-fp16 | decode tok/s | TTFT | total 3 replies | previous bf16 MLA, total |
|---|---|---|---|---|---|
| 128 | 22.7 → 27.1 ms (+19%) | 43.5 → 36.4 | +3% | 4.7 → 5.5 s (+17%) | +15% |
| 512 | 23.7 → 28.4 (+20%) | 41.5 → 34.8 | +10% | 6.1 → 7.2 s (+17%) | +19% |
| 1024 | 25.1 → 29.6 (+18%) | 39.2 → 33.3 | +18% | 7.8 → 9.1 s (+18%) | +19% |
| 2048 | 28.3 → 32.1 (+14%) | 34.8 → 30.0 | +21% | 13.0 → 15.5 s (+19%) | +28% |
| 4096 | 36.3 → 53.6 (+48%) | 25.7 → 18.3 | +48% | 28.2 → 41.1 s (+46%) | +54% |

- fp16 trims the gap at 2048–4096 (total +28% → +19% at 2048, +54% → +46% at 4096). MLA is still slower at every length.
- **Diagnosis:** decode ITL is a nearly constant +4.5 ms at 128–2048 tokens, regardless of length. That is a per-token fixed cost of the MLA layer, not attention over the cache:
  - ~10 extra small ops per layer × 28 layers (q_up / v_up per-head gathers, k_down, v_down, casts, two score matmuls), where batch-1 decode on the M1 is dominated by kernel launches and weight reads;
  - ~110 MB of extra 8-bit weights read per token.
  - The KV saving at ≤2048 tokens is worth under ~1 ms per token, so it cannot offset this.
- At 4096 the explicit prefill attention (score buffers instead of fused SDPA) makes TTFT +48%. Decode +17 ms is more than the microbenchmark's attention-only gap (10.1 vs 9.5 ms in fp16), so the remaining cost is the decode-time cache handling around attention (two score matmuls, separate c / k_rope buffers).
- **Ceiling estimate** (from the GQA-8 profile): even a perfect MLA attention, with cache reads 3.5× cheaper and zero extra ops, would cut ITL at 4096 by at most ~18% (attention ≈ 9.5 of 37 ms) and by a few % at ≤1024. Batch-1 decode here is bound by weight reads.

## 2026-12-03 — Step 8 (iPhone side benchmark), part 1: export + Swift port

- `python/transmla/export.py` → `models/transmla/export/Qwen3-1.7B-4bit-MLA-r512/` (1017 MB, gitignored), notes `export/2026-12-03T133654/NOTES.md`. Stock snapshot, 84 v_proj tensors removed, 364 added (k_down/v_down/q_up/v_up 8-bit g64 weight+scales+biases, rope_freqs; ×28). config `model_type: qwen3_mla` + `mla_kv_rank 512, mla_rope_dim 64, mla_bits 8, mla_group_size 64, mla_compute_dtype float16` (= Mac fp16 benchmark config). Checks: MLA tensors identical to the evaluated modules, stock tensors unchanged, no `<think>`.
- Mac reference for the in-app check (`mla_reference.json` in the folder): b128_00 / b1024_00 / b4096_00, app EquivalenceRun procedure (prefill 512-chunks, 60 greedy), top-64 last-position logits + greedy tokens.
- Swift: `Models/OwnQwen3MLA.swift` (port of `MLAAttention` fast path; cache = KVCacheSimple with keys = latent c (512), values = k_rope (64)); `ModelWeights.mla` ("MLA (TransMLA)", `bundledDirectory()` generalised from `gqa4Directory()`); `qwen3_mla` registered; menu "Check MLA (vs Mac reference)" → `mla_check_<ts>.txt` (not bit-exact across devices: same prompt tokens, same top-1, max |Δlogit| top-64 ≤ 0.5, first 20 greedy tokens identical).
- Not compiled here (user builds in Xcode). Pending: user build + check + iPhone benchmark GQA-8 vs MLA (Baseline method only).
- UI change (user decision): MLA moved from the Weights picker to the attention-method picker (`AttentionMethod.mla`, label "MLA"; CSV method = `MLA`). Selecting it loads the bundled MLA model (`activeWeights`); Weights picker = GQA-8 / GQA-4 only and disabled while MLA is selected. Still a side experiment, not one of the 4 main methods. Xcode: MLA folder added as a folder reference to LLMEval resources and `OwnQwen3MLA.swift` added to the LLMEval target (pbxproj edited directly, user-approved one-off). Build OK; first install failed for lack of iPhone storage.
- iPhone MLA check PASS (`check_iphone/2026-12-03T192225`): 3/3 threads, same prompt tokens and top-1, max |Δlogit| top-64 ≤ 0.5, greedy 60/60, 49/60, 60/60 identical. Swift port matches Python. Phone was thermal "serious" at the end. Next: iPhone benchmark Baseline(GQA-8) → MLA → Baseline, CSVs to `results/transmla/bench_iphone/`.
- iPhone benchmark MLA full run (`bench_iphone/MLA/2026-12-03T221504`) vs GQA-8 Baseline 12-01 (`comparison_iphone/2026-12-03T210406`; baselines 11-29 vs 12-01 within 2%, `comparison_iphone_drift/2026-12-03T210407`). KV −71.9%. ITL +20% at 128 → +2.7% at 4096 (gap shrinking). TTFT +5% → +55% (absorbed-form prefill, no fused SDPA). Total +14–36%. Peak memory +5–25% at 128–2048, −1% at 4096. Same conclusion as Mac: memory win in KV only, no speed win.
