# TransMLA side experiment: Qwen3-1.7B-4bit GQA-8 → MLA (Mac only), summary

Converted the stock GQA-8 checkpoint to Multi-head Latent Attention post-training, following TransMLA (`papers/3063_TransMLA_Migrating_GQA_Mo.pdf`, code MuLabPKU/TransMLA @ aca2fb3). Recovered quality layer by layer, then measured quality, speed and memory against GQA-8 on the M1 Mac (8 GB). Full step-by-step log: `LOG.md`; code: `python/transmla/`.

## What was built
- **MLA layer** per Qwen3 layer:
  - The cache holds a latent c (512) + a RoPE key k_rope (64) = **576 values per token per layer, vs 2048 for GQA-8 (−71.9%)**.
  - New matrices: k_down (576×1024), v_down (512×2048, replaces v_proj), per-head q_up (576×128) and v_up (128×512). 3.9M params per layer, ~110 MB at 8-bit.
  - Stock q_proj / q_norm / k_proj / k_norm / o_proj are kept.
  - Decoded in the absorbed form. Training used DeepSeek's per-head decompressed layout, identical in fp32 (max |Δlogit| 4e-4).
- **Following the paper:**
  - merged KV heads;
  - RoRoPE (per-frequency PCA rotation of the heads);
  - FreqFold 4;
  - partial RoPE on 64 dims (collapse 2);
  - balanced key/value joint PCA to rank 512;
  - authors' damping and α.
- **Our adaptations:**
  - Qwen3's q_norm / k_norm sit before RoPE, so the rotation and PCA act on the norm outputs at runtime instead of being folded into the weights. The authors' code does not support per-head norms.
  - DailyDialog calibration instead of WikiText-2.
  - Recovery by layer-wise MSE toward GQA-8 instead of the paper's fine-tuning.
  - New matrices stored at 8-bit, because 4-bit failed (below).

## Results along the pipeline (DailyDialog validation, KL vs GQA-8 per token)

| stage | KL | top-1 | note |
|---|---|---|---|
| exact rewrite (merged heads + RoRoPE, all RoPE kept) | 0.003 | 98% | fp16 noise floor; fp32 test passes |
| partial RoPE, no rotation (64 dims) | 12.9 | 8% | garbage: RoRoPE is essential |
| partial RoPE + RoRoPE, FreqFold 4 | 1.15 | 70% | best of FreqFold 2/4/8 (same as the authors) |
| + PCA to rank 512 (fp16) | 1.48 | 65% | compression adds only 0.33 |
| same, new matrices 4-bit | 3.74 | 49% | k_down / q_up read q/k-norm outputs with outlier dims (up to 141× the median) |
| **+ layer-wise recovery (final, 8-bit, bf16)** | **0.32** | **80%** | layer 11: 0.91 → 0.04 rel-MSE |
| long-context KL distillation (step 5b) | — | — | made it worse (hold-out 0.39 → 1.84 in 50 steps); stopped, skipped |

## Final model vs GQA-8 and vs GQA-4 (60 test threads, 128–4096 tokens)

| | KV cache | KL vs GQA-8 (median) | top-1 | `<think>` leaks | total time for 3 replies (Mac) |
|---|---|---|---|---|---|
| GQA-8 | 112 KiB/token | 0 | 100% | 0 | 6.4 s (128) … 28.2 s (4096) |
| **MLA r512** | **31.5 KiB/token (−72%)** | **0.69** | **74%** | 0 | 7.4 s (+15%) … 43.5 s (+54%) |
| GQA-4 distilled (kv_heads) | 56 KiB/token (−50%) | 0.88 | 63% | 0 | see kv_heads (decode −13% ITL at 4096) |

- On a long-thread hold-out (same 10 threads as kv_heads), MLA without distillation scores KL 0.39 / 80% first-reply-token agreement, vs GQA-4 after 400 distillation steps at 0.48 / 80%.
- **Quality: MLA keeps more of GQA-8 than GQA-4 does while storing 44% less cache than GQA-4.** Replies are fluent at every length.

## Speed and memory on the M1 (interleaved A/B, `comparison/2026-12-02T222156`)
- **KV cache −71.9% at every length** (470 → 132 MB at 4096 tokens).
- **Slower everywhere:** decode 32 → 28 tok/s (128) and 25 → 18 tok/s (4096); TTFT +8% to +62%; total +15% to +54%.
- **Peak memory not reduced** (−2% to +7%). The 338 MB KV saving at 4096 is used up by the explicit attention's prefill score buffers and the ~110 MB of MLA weights.
- **Why:** the absorbed form reads 3.5× less cache but does 4.5× more arithmetic per cached token (16 heads × 576 dims vs 128 dims). At batch 1 on the M1 that is compute-bound. At 4096 tokens the attention step alone takes 24.6 ms vs 9.5 ms for GQA-8's fused SDPA (`attn_micro.py`). bf16 matmuls are also slow on the M1: 10 ms in fp16.
- **Follow-up: MLA part in fp16** (`comparison/2026-12-03T001012`): same quality, but only a slightly smaller gap. Total time for 3 replies is +16–19% at 128–2048 and +46% at 4096. Decode ITL carries a constant ~+4.5 ms per token at every length: the fixed cost of the extra per-layer ops and weights, which the KV saving (<1 ms per token at ≤2048) cannot offset. Ceiling: even a perfect MLA attention would gain at most ~18% ITL at 4096, because batch-1 decode is bound by weight reads.
- MLA's speed gains in DeepSeek / the paper come from batched decode and fused MLA kernels (FlashMLA), neither of which applies here (batch-1 replies, no custom kernels).

## Conclusions
1. TransMLA works on Qwen3, with a runtime adaptation for q/k-norm. RoRoPE is the essential piece, FreqFold 4 is the best fold, and layer-wise recovery is enough. Distillation was unnecessary and, with full-matrix training, harmful.
2. MLA cuts the KV cache 3.6×, more than GQA-4's 2×, at better quality than GQA-4.
3. On this hardware at batch 1, that memory saving does **not** turn into speed or lower peak memory. Cache size is not the bottleneck at these lengths: weight reads and attention arithmetic are.
4. 4-bit storage of the new matrices fails because the q/k-norm outputs have outlier dims, a Qwen3-specific issue the paper does not hit. 8-bit is lossless. An outlier rescale into the norm weights could allow 4-bit (not tried).

## Not done / open
- 4-bit fix via outlier rescaling (option 3 in LOG step 4).
- LoRA-based distillation (instead of full-matrix) for the long-context gap.
- A fused or fp16 decode path (a custom kernel is out of scope).
- iPhone port (plan step 8; needs approval and a CLAUDE.md update). On the A15 the same compute-bound behaviour is expected.

## Key result folders
`calib/2026-12-02T115739`, `exact/2026-12-02T121948`, `rope/2026-12-02T124458`, `mla/2026-12-02T162418`, `quant/2026-12-02T164002`, `recovery/2026-12-02T171910` (final weights in `models/transmla/recovery/2026-12-02T171910/`), `distill/` (2 stopped runs), `absorb/2026-12-02T213929`, `bench_mac/*/2026-12-02T215053`, `comparison/2026-12-02T222156`, `bench_mac/*/2026-12-02T234222` + `comparison/2026-12-03T001012` (fp16 MLA), `quality_mac/2026-12-02T222354`. Superseded: `bench_mac/*/2026-12-02T210321` and `comparison/2026-12-02T213746` (dtype bug), `absorb/2026-12-02T205726` (float16 matrices).

## iPhone side benchmark (step 8, 2026-12-03)

iPhone 13 Pro, Release build, MLA model exported by `python/transmla/export.py` (8-bit MLA matrices, MLA part float16), Swift port `Applications/LLMEval/Models/OwnQwen3MLA.swift` (attention-method picker entry "MLA"). In-app check vs the Mac reference: PASS (`check_iphone/2026-12-03T192225`). Benchmark: 60 threads, 3 replies × 60 tokens, vs the existing GQA-8 Baseline iPhone run (`comparison_iphone/2026-12-03T210406`).

| Bucket | KV MB GQA-8 → MLA | ITL p50 ms | TTFT ms | Total ms (3 replies) | Peak MB |
|---|---|---|---|---|---|
| 128 | 15.1 → 4.2 | 40.4 → 48.5 (+20%) | 776 → 818 (+5%) | 8106 → 9645 (+19%) | +5.5% |
| 512 | 58.4 → 16.4 | 42.1 → 49.4 (+17%) | 2451 → 2700 (+10%) | 10074 → 11626 (+15%) | +12.6% |
| 1024 | 118.1 → 33.2 | 44.8 → 50.2 (+12%) | 4197 → 5004 (+19%) | 12357 → 14063 (+14%) | +24.8% |
| 2048 | 233.4 → 65.7 | 48.2 → 52.9 (+10%) | 8753 → 11412 (+30%) | 17619 → 20974 (+19%) | +18.1% |
| 4096 | 470.0 → 132.2 | 57.3 → 58.8 (+3%) | 18015 → 27911 (+55%) | 28378 → 38496 (+36%) | −1.0% |

KV −71.9% everywhere; decode overhead shrinks with length (crossover just past 4096); prefill is the main cost (absorbed form, no fused SDPA); peak memory not reduced. Same conclusion as the Mac.
