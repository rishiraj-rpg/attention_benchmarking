# KV-head reduction experiment: running log

Separate experiment (not one of the 4 attention methods). Code: `python/kv_heads/`. Each run has
its own folder with full NOTES.md; this file collects the key observations and decisions in order.

## 2026-11-26: Step 1 validation (`validation/2026-11-26T171304/`)
- Mean-pooling conversion is mechanically correct:
  - Shapes, cache (1, n, T, 128) and KV bytes/token (112 / 56 / 28 / 14 KiB) all as expected.
  - GQA-8 bypass is bit-exact vs. stock.
  - Exact head-mapping test (`check_mapping.py`) gives Δlogit 0.
- Training-free GQA-4 / GQA-2 / MQA-1 output gibberish (0/60 greedy tokens match).
- Re-pack (dequantize → requantize, no pooling) changes 16% of packed 4-bit values. Greedy decoding diverges after 28 tokens, but replies stay fluent.

## 2026-11-26: Decision
- Quality metrics on gibberish are meaningless, so recover quality first.
- Use distillation toward GQA-8 (the teacher), not LoRA SFT on DailyDialog. This keeps the baseline untouched and the comparison fair.
- Order: layer-wise K/V reconstruction first, LoRA distillation only if needed.
- All compute stays on the M1 Mac in MLX; no Unity/PyTorch port.

## 2026-11-26: Step 0 diagnostic (`diagnostic/2026-11-26T175505/`)
Held-out DailyDialog **validation** split, 16 seqs × 4 dialogs, 9,895 tokens.

| Config | K / V heads | PPL | KL vs GQA-8 | top-1 agree |
|---|---|---|---|---|
| GQA-8 | 8 / 8 | 124.8 | 0 | 100% |
| re-pack | 8 / 8 | 124.0 | 0.012 | 96.3% |
| V-only-4 | 8 / 4 | 1,383 | 4.5 | 24.6% |
| K-only-4 | 4 / 8 | 232,795 | 10.0 | 15.1% |
| GQA-4 | 4 / 4 | 244,177 | 10.8 | 1.6% |
| GQA-2 | 2 / 2 | 614,979 | 11.8 | 0.6% |
| MQA-1 | 1 / 1 | 4.7M | 14.2 | 0.1% |
| K-only-1 / V-only-1 | 1/8, 8/1 | 3.6M / 3.3M | 13.0 / 13.6 | 0.9% / 0.1% |

- Re-pack is nearly free, so requantization is not the problem. The step 1 greedy divergence was a harmless near-tie.
- **K pooling is the main break.** K-only-4 is almost as bad as full GQA-4. V pooling hurts less but is still unusable (11× perplexity at 4 heads, as bad as K at 1 head).
- Damage grows with the pooling factor. Recovery must train both K and V. Start with GQA-4.
- Absolute PPL is high because all DailyDialog chat tokens are scored. Compare only relative to GQA-8.
- Runtime was ~25 min, 2.5× the estimate. Later estimates are scaled accordingly.

## 2026-11-26: Step 1 layer-wise K/V recovery, GQA-4 (`recovery/2026-11-26T185756/`)
- Calibration: DailyDialog train, 84 × 512-token chunks (8 holdout). **47 train dialogs dropped as exact duplicates of test-workload dialogs.**
- Per layer: train pooled k/v (fp32, mean init) to match the GQA-8 attention-block output on the recovered model's own inputs. 300 Adam steps, lr 1e-4 (1e-4 ≈ 3e-4 > 1e-3 on layer 0). Then 4-bit requantization.

| Config | PPL (val) | KL vs GQA-8 | top-1 |
|---|---|---|---|
| GQA-8 | 124.8 | 0 | 100% |
| re-pack | 124.0 | 0.012 | 96.3% |
| GQA-4 mean-pooled | 244,177 | 10.84 | 1.6% |
| **GQA-4 layer-wise recovered** | **166.3** | **1.35** | **60.8%** |

- Huge recovery, but not usable yet: replies are fluent but off-topic or repetitive, and one leaks `</think>`.
- The per-layer error floor (0.13-0.32 rel. MSE) is a capacity limit, and errors add up across layers.
- Next candidate: step 3, end-to-end distillation (KL to GQA-8) starting from these weights.
- Weights: `models/kv_heads/gqa4_layerwise/2026-11-26T185756/` (gitignored). Recovery 22 min + eval 12 min.

## 2026-11-26: Step 3 LoRA distillation, GQA-4: setup and timing trials
- Script `python/kv_heads/distill_lora.py`:
  - Student: step 1 k/v + LoRA r=16 (scale 20) on q/k/v/o, 5.96M params.
  - Teacher: stock GQA-8 in the same model (projections swapped per pass).
  - Loss: full-vocab KL(teacher‖student).
  - Data: all DailyDialog train minus the 47 test duplicates, 1.88M tokens.
- Timing trials (lr 2e-5):

| Setting | s/step | tok/s | peak mem | note |
|---|---|---|---|---|
| chunk 512 | 42.8 | 12 | 4.98 GB | swapping on 8 GB, 1 epoch ≈ 44 h |
| chunk 512 + grad checkpoint | 24.9 | 21 | 3.53 GB | still swapping |
| **chunk 256 + grad checkpoint** | **4.0** | **64** | **2.26 GB** | no swap, chosen |

- Early signal: holdout KL 1.26 → 0.65 after just 31 steps (chunk 512). Distillation corrects the accumulated layer-wise error quickly.
- Launched: 3000 steps × 256 tokens (0.77M tokens, ~0.4 epoch), eval every 250 steps, ~3.5 h + ~15 min eval.

## 2026-11-27: Step 3 result, GQA-4 distilled (`distill/2026-11-26T202730/`)

| Config | KL vs GQA-8 (val) | top-1 | PPL (val, all tokens) | NLL on regular tokens* |
|---|---|---|---|---|
| GQA-8 | 0 | 100% | 124.8 | 1.985 |
| GQA-4 layer-wise (step 1) | 1.35 | 60.8% | 166.3 | n/a |
| **GQA-4 distilled** | **0.67** | **70.5%** | 53.5 (artifact) | **2.100** (≈ +12% PPL) |

\*Tokens where GQA-8's NLL ≤ 8 (79%), from `python/kv_heads/nll_breakdown.py`.
- Replies are now sensible and on-topic but blander than GQA-8's. No `</think>` leak, no repetition.
- Holdout KL flattens at ~0.47 after ~2000 steps. Training took 247 min, thermal nominal.
- **Whole-sequence perplexity is misleading on this set.** GQA-8 is confidently wrong on turn-boundary tokens (`user`/`assistant`/`<|im_end|>`), which carry 48% of its NLL, and the smoother student scores better there. Use KL/top-1 and reference-reply perplexity instead.
- Next: step 2-style evaluation on the test workload (reference-reply perplexity, KL, app-style replies), then the speed/memory benchmark.

## 2026-11-27: Quality on the test workload, GQA-8 vs GQA-4 distilled (`quality_mac/2026-11-27T005856/`)

| Bucket | KL vs GQA-8 (median) | top-1 | threads with `</think>` leak | KV MB (8 → 4 heads) |
|---|---|---|---|---|
| 128 | 0.94 | 62% | 0/10 | 14.4 → 7.2 |
| 256 | 1.24 | 55% | 1/10 | 27.7 → 13.8 |
| 512 | 1.25 | 56% | 0/10 | 55.7 → 27.8 |
| 1024 | 1.66 | 59% | 10/10 | 113 → 56 |
| 2048 | 2.42 | 40% | 9/10 | 223 → 111 |
| 4096 | 2.80 | 42% | 10/10 | 448 → 224 |

- **Usable at ≤512 tokens, not at ≥1024**, where `</think>` leaks appear in almost every thread and KL more than doubles. The likely cause is distillation on 256-token chunks only, so long context was never trained.
- Reference-reply perplexity (GQA-4 61.6 vs GQA-8 313.9) shows the same smoothing artifact as before (unverified per token). Not used as evidence.
- Next candidate: distill on long app-format sequences (1k-4k tokens, system prompt + thread + generation prompt), computing KL only on a subset of positions (e.g. the last ~256) so full-vocab logits fit in 8 GB.

## 2026-11-27: Step 4 Mac benchmark, GQA-8 vs GQA-4 distilled (`bench_mac/`, `comparison/2026-11-27T015812/`)
- Sequential sweeps (GQA-8 first, then GQA-4, 60 threads each, same procedure as `bench_mac.py`):
  - KV is -50% everywhere.
  - ITL / decode / TTFT changes are within ±10% with no consistent sign. This is confounded by run order/thermal.
  - Peak memory is confounded by lazy weight loading (+140 MB for GQA-4 at small buckets).
- Controlled checks:

| Measurement | 8 KV heads | 4 KV heads | 1 KV head |
|---|---|---|---|
| SDPA kernel, 28 layers, 4096 tok (`sdpa_micro.py`) | 10.9 ms | 6.6 ms | 6.2 ms |
| SDPA kernel, 28 layers, 1024 tok | 3.1 ms | 2.4 ms | 2.0 ms |
| Real model decode, 4096 tok, interleaved (`decode_ab.py`) | 36.2 ms | **31.4 ms (-13%)** | n/a |
| Real model decode, 128 tok, interleaved | 25.1 ms | 24.1 ms (-4%) | n/a |

- **Real but small decode gain at long context.** Halving KV heads saves ~4-5 ms of ~36 ms per token at 4096. Weight reads (~1 GB) dominate the rest. Going to MQA-1 would barely help further: kernel 6.6 → 6.2 ms.
- **Method lesson:** for A/B speed comparisons, materialise weights first and interleave configs per thread. Sequential sweeps drift by ~10% on this Mac.

## 2026-11-27: Step 4 rerun, interleaved A/B benchmark (`bench_mac/*/2026-11-27T020624/`, `comparison/2026-11-27T022738/`)
- `bench.py` was changed: weights of both configs are materialised before timing, and each thread runs both configs back to back in alternating order.

| Bucket | ITL p50 ms | Decode tok/s | TTFT ms | Total 3 replies ms | KV MB | Peak MB |
|---|---|---|---|---|---|---|
| 128 | 22.8 → 22.1 (-3.0%) | 43.2 → 44.6 (+3.3%) | 598 → 576 (-3.6%) | 4695 → 4546 (-3.2%) | 15.1 → 7.5 | 1383 → 1361 |
| 256 | 23.1 → 22.3 (-3.4%) | 42.5 → 44.2 (+4.1%) | 967 → 931 (-3.7%) | 5131 → 4937 (-3.8%) | 29.0 → 14.5 | 1585 → 1555 |
| 512 | 23.7 → 22.7 (-4.3%) | 41.1 → 43.1 (+5.0%) | 1889 → 1828 (-3.2%) | 6201 → 5934 (-4.3%) | 58.4 → 29.2 | 1920 → 1873 |
| 1024 | 25.2 → 23.6 (-6.2%) | 38.8 → 41.4 (+6.8%) | 3228 → 3097 (-4.1%) | 7799 → 7373 (-5.5%) | 118 → 59 | 1856 → 1775 |
| 2048 | 28.2 → 25.5 (-9.6%) | 34.5 → 38.2 (+10.7%) | 6728 → 6463 (-3.9%) | 11880 → 11080 (-6.8%) | 233 → 117 | 2065 → 1936 |
| 4096 | 32.1 → 27.9 (-13.3%) | 28.8 → 34.9 (+21.0%) | 14400 → 13530 (-6.1%) | 20190 → 18520 (-8.3%) | 470 → 235 | 2240 → 2000 |

- **Halving KV heads gives:**
  - -50% KV memory.
  - Up to -13% ITL / +21% decode tok/s and -8% total reply time at 4096 tokens.
  - Only -3-4% at ≤512 tokens.
  - -240 MB peak memory at 4096.
- Decode stays dominated by ~1 GB of 4-bit weight reads. MQA-1 would add little speed (kernel 6.6 → 6.2 ms).
- **Trade-off today:** the context lengths where GQA-4 is clearly faster (≥2048) are exactly where distilled GQA-4's quality fails. Long-context distillation would be needed to make the speed gain usable.

## 2026-11-27: Step 3b long-context distillation, GQA-4: setup and trial
- `python/kv_heads/distill_long.py` continues from the 256-token run (layer-wise k/v + `adapters_3000`).
- Data: app-format DailyDialog-train threads (system prompt + Them/Me turns ending on Them + generation prompt + real next message + `<|im_end|>`). Prompt lengths ≤ 512/1024/2048/3072/4096 in rotation. Test duplicates dropped (47).
- Loss: KL to GQA-8 on the last 128 thread positions + all reply positions. Logits are computed only there. Gradient checkpointing.
- Trial (1 step each):

| Tokens | s/step | peak memory | KL at start |
|---|---|---|---|
| 499 | 8.1 | 2.95 GB | 0.36 |
| 1010 | 13.4 | 2.10 GB | 0.61 |
| 2038 | 27.8 | 2.29 GB | 1.01 |
| 3058 | 44.9 | 3.12 GB | 0.62 |
| 4080 | 64.5 | 4.24 GB | 1.52 |

- Launched 400 steps (80 per length), holdout 10 threads (2 per length) every 50 steps. Holdout tracks KL and first-reply-token agreement. ~3.5-4 h.

## 2026-11-27: Step 3b run stopped at step 200 of 400 (system memory pressure)
- Run `distill_long/2026-11-27T023336`. Claude Code stopped the background job because the Mac was critically low on memory while idle. This is not a script error. It was killed after step 200 (~164 min); no fused `attn_weights.safetensors` and no NOTES.md were written.
- Saved: `models/kv_heads/gqa4_distill_long/2026-11-27T023336/adapters_{50,100,150,200}.safetensors`, `train_log.csv`, `data_ids.json`.
- Holdout (10 long threads, 512-4096 tokens):

| step | train KL | holdout KL | first-reply-token agree |
|---|---|---|---|
| 0 (start = 256-token distilled) | – | 0.941 | 20% |
| 50 | 0.724 | 0.578 | 60% |
| 100 | 0.610 | 0.527 | 70% |
| 150 | 0.564 | 0.513 | 60% |
| 200 | 0.547 | 0.485 | 70% |

- Observation: long-thread holdout KL dropped 48% (0.94 to 0.49) in 200 steps and is still falling slowly. First-reply-token agreement went from 2/10 to 7/10, so the reply-start (`</think>` leak) failure is mostly addressed. Gains per 50 steps are shrinking (0.36, 0.05, 0.01, 0.03).

## 2026-11-27: Step 3b resumed and finished (steps 201-400)
- Added `distill_long.py --resume <timestamp>`. It continues in the same folders from the last `adapters_<step>`, checks that the data order is identical, and appends to `train_log.csv`. The Adam state was not saved, so it restarts.
- Holdout: 250: 0.528 / 60%; 300: 0.502 / 80%; 350: 0.494 / 70%; 400: **0.480 / 80%** (KL / first-reply-token agreement). Took 125 min.
- Observation: the fresh optimizer caused a temporary bump; the final value is only about 1% below step 200. Long-context distillation has plateaued at holdout KL ~0.48. Most of the gain (0.94 -> 0.58) came in the first 50 steps.
- Fused weights: `models/kv_heads/gqa4_distill_long/2026-11-27T023336/attn_weights.safetensors`. Next: `eval_quality.py` on the test workload, compared with `quality_mac/2026-11-27T005856`.

## 2026-11-27: Quality of long-context distilled GQA-4 on the test workload (`quality_mac/2026-11-27T103520`)

| Bucket | KL median, 256-token distill | KL median, + long distill | top-1, long | `</think>` leaks before -> after |
|---|---|---|---|---|
| 128 | 0.93 | 0.82 | 64% | 0 -> 0 |
| 256 | 1.24 | 0.98 | 58% | 1 -> 0 |
| 512 | 1.25 | 1.00 | 60% | 0 -> 0 |
| 1024 | 1.66 | 0.94 | 65% | 10 -> 0 |
| 2048 | 2.42 | 0.99 | 61% | 9 -> 0 |
| 4096 | 2.79 | 0.72 | 68% | 10 -> 0 |
| all | 1.49 | 0.88 | 63% | 30 -> 0 |

- Observation: long-context distillation fixes the length failure. There are no leaks, KL is flat across lengths, and replies are fluent at 4096. GQA-4 is now usable at every bucket, including 2048-4096 where the speed and memory gains are (decode -13% ITL, KV -50% at 4096; `comparison/2026-11-27T022738`). Speed and memory depend only on shapes, so that benchmark still applies to these weights.
- It is still not equivalent to GQA-8: KL ~0.9 nats and 63% top-1 agreement. Ref PPL remains misleading (see step 3) and is not used as evidence.
- Fix: `eval_quality.py` / `bench.py` crashed on a relative `--weights` path when writing NOTES.md (now `.resolve()`). The 2026-11-27T103520 NOTES.md was rebuilt from its summary.csv.

## 2026-11-27: Experiment closed
- Decision: stop at GQA-4. GQA-2 / MQA-1 are not pursued: <0.5 ms/token extra kernel gain, at most ~170 MB more KV saved, ~7-8 h each, worse expected quality. Final write-up: `SUMMARY.md`.

## 2026-11-27: iPhone prep, step 1: export GQA-4 as a standalone model folder (`export/2026-11-27T111821`)
- `export.py` copies the stock snapshot, replaces 336 tensors (q/k/v/o weight/scales/biases × 28 layers) with the final long-distilled weights, and sets `num_key_value_heads: 4`. Output: `models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled/` (907 MB on disk, ~25 MB smaller than stock; gitignored).
- Check: the folder loads with stock `mlx_lm.load` and our `load_own.load` (n_kv_heads 4). Last-position logits are **bit-identical** (diff 0) to the evaluated model on 5 test threads (131–4082 tokens). Greedy replies are fluent with no `<think>` leak.
- Plan for the app: an additive "Weights" picker labelled **GQA-8** (stock download, default) / **GQA-4 (distilled)** (bundled folder). The Stock/Own and attention-method pickers stay unchanged. `OwnQwen3.swift` reads `num_key_value_heads` from config.json, so it needs no change.

## 2026-11-27: iPhone prep, step 2: app Weights picker (not yet built)
- `LLMEvaluator.swift`: new `ModelWeights` enum, **GQA-8** (default; stock Hub download, unchanged path) / **GQA-4 (distilled)** (loads the bundled folder `Qwen3-1.7B-4bit-GQA4-distilled`, no download). Switching weights drops the loaded model first, so one model is in memory at a time.
- The model info line shows e.g. `GQA-4 (distilled) (4 KV heads) • Qwen3-1.7B-4bit-GQA4-distilled • … • OwnQwen3Model`. The KV-head count is read from the loaded model.
- The benchmark CSV `model` column and file name use the loaded weights' name (`Qwen3-1.7B-4bit` / `Qwen3-1.7B-4bit-GQA4-distilled`). CSV columns are unchanged.
- `ContentView.swift`: a segmented "Weights" picker under "Model code". The Attention and Model-code pickers and `OwnQwen3.swift` are unchanged.
- To bundle: add `models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled` to the LLMEval target in Xcode as a folder reference (manual step; pbxproj is not edited from the command line).
- Bundling as done in Xcode: Xcode copied the folder to the repo root (`/Qwen3-1.7B-4bit-GQA4-distilled/`, now gitignored) as a yellow group, with its 9 files in LLMEval > Copy Bundle Resources. So the files land flat in the bundle root. `ModelWeights.gqa4Directory()` accepts either a bundled subfolder or the flat bundle root, provided config.json has num_key_value_heads 4.
- iPhone benchmark plan: Own copy + Baseline attention. Run GQA-8, then GQA-4 (distilled), optionally GQA-8 again as a drift check (~1.5 h per run). Compare with `compare_runs.py`.

## 2026-11-29: iPhone benchmark, GQA-8 vs GQA-4 distilled (`comparison_iphone/2026-11-29T235628`)
- Run by the user on the iPhone 13 Pro (Release build `9a791ab`). Order: GQA-8 own → GQA-4 own → GQA-8 stock. The third run used Stock code instead of Own, which still works as a drift check because stock == own. CSVs are in `bench_iphone/<config>/<ts>/`.
- GQA-4 vs GQA-8 at 4096: ITL p50 57.2 → 48.4 ms (-15.5%), decode tok/s +18.8%, total for 3 replies -8.6%, KV -50%, peak 2052 → 1561 MB (-24%). At 128 tokens: -3% to -5%.
- Drift between the two GQA-8 runs is ≤1.6%, with replies 180/180 identical. 0 think leaks on the phone.
- Observation: the phone gains slightly more than the Mac. GQA-4 is a real ~15% decode / ~24% peak-memory win at long context on the phone, at a quality cost of KL 0.88 vs GQA-8.

## 2026-11-30: LLM-as-judge, GQA-8 vs final GQA-4 (`llm_judge/2026-11-30T002041`)
- `llm_judge.py`: gpt-4o, temperature 0, pairwise on the 180 reply pairs (60 test threads × 3 seeds) from `quality_mac/2026-11-27T103520`. Each pair is judged in both A/B orders; win/loss counts only when both orders agree. Trial run: `2026-11-30T001815`.
- Result: GQA-4 win 34 / tie 46 / loss 100 (win-or-tie 44%; 25% of decided pairs). No length trend (30–63% win-or-tie per bucket). Reply lengths are equal (12.7 vs 12.5 words). Orders agree 81%.
- Observation: GQA-4 replies are fluent but judged less specific/relevant than GQA-8 more than half the time. This is a clear but moderate quality cost, consistent with KL 0.88 / top-1 63%. A judge noise floor (GQA-8 vs GQA-8) and the human spot check are still open.
- API key: read from the OPENAI_API_KEY env var (user's ~/.zshrc); not stored in the repo.
- Human blind spot check (12 pairs, 2 per bucket; user's ratings): GQA-4 win 5 / tie 5 / loss 2. The judge on the same pairs gave 5 / 1 / 6; they agree on 5/12. The human calls ties where the judge prefers GQA-8. Indicative only, but it suggests the judge overstates the gap a user would notice.

## 2026-12-01: Planted-fact recall, GQA-4 distilled (`recall_mac/2026-12-01T203535`)
- Workload `workloads/planted_facts.json` (fact right after the system block, question at the end; `python/make_planted.py`). Script: `python/sliding/eval_recall.py --model models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled --label "GQA-4 (distilled)" --configs Baseline Control` (full cache + no-fact control). GQA-8 reference: `results/sliding/recall_mac/2026-12-01T170802` (same threads and seeds).
- Greedy recall GQA-8 -> GQA-4: 128: 100 -> 40%, 256: 80 -> 10%, 512: 100 -> 10%, 1024-4096: 70-90% -> 0%. Overall 87% -> 10% (sampled 88% -> 8%). No-fact control 0%.
- Answer log-prob (median) -11 vs -17 for the control and -0.6 to -6.5 for GQA-8: a trace of the fact remains, not enough to produce it. At >=512 tokens GQA-4's replies are mostly the same as its no-fact replies.
- Observation: **GQA-4 has lost long-range recall even though every token is in its cache.** Distillation on chat text (KL to GQA-8) recovered local next-token behaviour, not exact retrieval of a token far back. KL/top-1 and the LLM judge did not reveal this. It is worse than the sliding window (Window+sys-1024 keeps recall up to ~950 tokens back, 0% beyond).

## 2026-12-12: GQA-4 recall fine-tune (`recall_ft/2026-12-12T084708`)
- Plan: `recall_ft/PLAN.md`. Data: `recall_ft_data/2026-12-12T083152` (`make_recall_train.py`: 200 planted-fact + 200 normal threads, 256-4096 tokens, fact templates disjoint from `make_planted.py`; held-out 20 planted on unseen templates + 10 normal). Script `recall_ft.py`: continues the GQA-4 distill LoRA (`gqa4_distill_long/2026-11-27T023336/adapters_400`), same KL-to-GQA-8 loss on the last 128 thread positions + reply, lr 2e-5, 1 thread/step, 200 steps (3 h 55 min, 8 GB Mac).
- Held-out recall 5% -> 40/45/85/75% at steps 50/100/150/200 (GQA-8 teacher 75%); held-out normal KL 0.569 -> 0.563. Stopped at 200 per the stopping rule.
- Export: `models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-recallft` (`export/2026-12-12T130729`, logits identical to the evaluated model).
- Test recall (`recall_mac/2026-12-12T131111`, same threads/seeds as GQA-8 `sliding/recall_mac/2026-12-01T170802`): greedy **87%** (GQA-8 87%, GQA-4 distilled 10%); per bucket 100/100/90/90/70/70%. Sampled 79% (GQA-8 88%, distilled 8%). No-fact control 0%.
- Test quality (`quality_mac/2026-12-12T140638`, label in the file says "GQA-4 distilled"): KL vs GQA-8 0.90 (distilled 0.88), top-1 63.0% (62.6%), F1 0.099 (0.102), distinct-2 0.81 (0.87), 0 think leaks. General quality unchanged.
- Observation: **the recall loss of GQA-4 was a training-data gap, not a capacity limit of 4 KV heads.** 200 steps on threads that require exact retrieval restore GQA-8-level greedy recall without changing next-token quality. Speed/memory are unchanged (same shapes as GQA-4 distilled).
