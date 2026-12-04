# On-Device Reply Suggestions: Attention Method Comparison (COMPSCI 690D)

## Project in one paragraph
A simple iPhone app (iPhone 13 Pro, A15, 6 GB RAM) where the user pastes a message or chat thread and gets three suggested replies, generated entirely on the phone by a small language model. The research question: **which attention method makes reply generation fastest and lightest on the phone without hurting reply quality?** The contribution is the measured comparison on a real phone, not a new algorithm and not the app.

## Decisions already made (do not revisit without asking)
- **Pretrained open-source model, not trained from scratch.** Attention methods change which tokens are attended to, not the weights, so pretrained weights stay valid.
- **Model:** `mlx-community/Qwen3-1.7B-4bit` (Qwen3 architecture: RoPE, grouped-query attention, q/k RMSNorm). Same checkpoint for every method. (Switched from 0.6B; see ISSUES_LOG #8 for 0.6B reply quality.)
- **Qwen3 thinking mode must be off** for replies: apply the chat template with `enable_thinking=False` (Python) / the equivalent template context in Swift, and verify no `<think>` block appears in outputs.
- **Weights are 4-bit for every method; KV cache stays fp16.** Attention methods change only which keys/values are kept, not the weights. Do not quantize the KV cache unless it becomes its own labeled experiment.
- **Standalone app, input by paste.** No keyboard extension, no screenshot/OCR, no chat UI. iOS sandboxing prevents reading other apps' messages.
- **Three replies = one prompt for a single short reply, sampled 3 times** (temperature 0.7, top-p 0.8, top-k 20), reusing one prefilled cache. The replies are decoded **sequentially** (batch 1, each from a copy of the prefilled cache; `batchReplies: false`). Do not prompt the model for a list of three.
- **Benchmark workload:** `workloads/dailydialog_buckets.json` from `python/make_workloads.py`: 10 DailyDialog test threads per prompt-length bucket (128, 256, 512, 1024, 2048, 4096 tokens, ±10%). Benchmark decodes a fixed 60 tokens per reply (`ignoreEOS`).
- **No fine-tuning before the midpoint.** Decide afterwards (see below).
- **No custom Metal kernels.** Everything is built from existing MLX ops. Fused kernels are a stretch goal only.
- **MLA via TransMLA is a separate side experiment (Mac; plus an iPhone side benchmark)** (decided 2026-12-01; reverses the earlier "MLA out of scope"). Convert the GQA-8 checkpoint post-training (RoRoPE + FreqFold + balanced-KV PCA, `papers/3063_TransMLA_Migrating_GQA_Mo.pdf`), recover toward GQA-8 (final: layer-wise; distillation was tried and dropped). Not one of the 4 attention methods. iPhone run approved 2026-12-03 as a side benchmark (plan step 8: exported model folder + `Models/OwnQwen3MLA.swift`, GQA-8 vs MLA only). Code `python/transmla/`, results `results/transmla/` (log in `LOG.md`, findings in `SUMMARY.md`).

## Attention methods to compare (same model, same weights)
1. **Baseline:** the model's own attention (GQA: 16 query heads share 8 KV heads) over the full KV cache. Called "Baseline" in the app, CSVs and plots, not "Dense" (which reads as full MHA). Older results call it "Dense".
2. **Sliding window:** last N tokens plus the first 4 sink tokens (StreamingLLM-style).
3. **Score-based selection (H2O-style):** evict tokens with lowest accumulated attention score; keep sinks.
4. **Trained selection (DeepSeek Sparse Attention style):** small "lightning indexer" scores earlier tokens, keep top-k (k ~128-512), attend only to those. Base model frozen; train only the indexer to match the baseline's full attention (KL loss). Indexer weights go in a separate small weights file.

Implementation rule: sparsity must **physically reduce** the keys/values used (slice, gather, or evict). Masking full attention saves no compute and does not count.

## Metrics
- Speed: time to first token (TTFT, includes prefill of the thread); inter-token latency (ITL, ms/token, median and p95); decode throughput (total tokens across the 3 batched replies / decode time); total time for three replies (TTFT + decode). Optional: prefill throughput (thread tokens / TTFT).
- Memory: KV cache size, peak memory.
- Overhead: time spent selecting tokens (methods 3 and 4).
- Quality: reply quality; recall of a fact planted early in the thread.
- Every metric at three thread lengths: short, medium, long.

## The app (one screen)
- Paste box, "Suggest replies" button, three reply chips (tap to copy).
- Stats line (TTFT, tokens/sec, memory) and an attention-method picker.
- "Run benchmark" button: runs every method on bundled test threads (JSON) and writes results to CSV.
- Built by forking **LLMEval** from `ml-explore/mlx-swift-examples`. Architecture lives in Swift source (copy the model's `Qwen3.swift` from MLXLLM into the app); changing attention = editing that file and rebuilding. Weights (`.safetensors`) load unchanged as long as parameter names and shapes match.

## Repo layout
The repo root is our fork of `ml-explore/mlx-swift-examples` (remote `upstream` = original, `origin` = ours, work on branch `project`).
```
Applications/LLMEval/   the app we modify (paste screen, replies, stats, benchmark)
python/                 model copy, attention methods, Mac benchmarks, quality eval
workloads/              test threads JSON (short/medium/long, some with planted facts)
results/                CSVs and plots
```
Other example apps in the repo are untouched; ignore them. Do not edit `*.xcodeproj/project.pbxproj` from the command line; project settings are changed in Xcode.

## Steps
1. Model: Qwen3-0.6B-4bit, thinking mode off.
2. Test threads from DailyDialog at three lengths; plant an early fact in some; save as JSON.
3. Mac baseline: full attention in Python/MLX (`mlx-lm`); measure everything at each length.
4. App: fork LLMEval; add paste screen, three replies, stats, benchmark button.
5. iPhone baseline: run the benchmark on the phone with the baseline (full KV cache).
6. Own the attention code: copy the model file (`mlx_lm/models/qwen3.py` and MLXLLM `Qwen3.swift`); verify outputs match stock (max abs logit diff ~1e-5) before any change.
7. Add methods one at a time: sliding window, then H2O, then trained selection. Mac first, then iPhone.
8. Fine-tune (optional, after midpoint): check 20-30 threads by hand. If poor, LoRA (`mlx_lm.lora`, works on the 4-bit model as QLoRA) on 3,000-5,000 DailyDialog examples (thread -> real next message). Freeze and use for all methods. Keep test threads out of training data.
9. Full comparison: all methods x all lengths on the iPhone.
10. Analysis: which method wins at what length, quality cost, and whether theoretical savings became real speed on the phone.

## Midpoint deliverables (next week)
- App running on the iPhone: paste, three replies, live stats.
- Baseline numbers on Mac and iPhone at short/medium/long threads.
- A few example replies for a slide.
- Sliding window as a first comparison, only if time allows.

## Measurement rules
- MLX is lazy: call `mx.eval` (Python) / `eval` (Swift) before stopping any timer.
- One warmup run, then report medians over at least 10 runs.
- iPhone: **Release build**, phone plugged in, log `ProcessInfo.processInfo.thermalState`, pause between sweeps.
- Same model, dtype, prompts, and thread set for every method.
- Every method with budget = full context must reproduce baseline output (automated test).

## Working style
- Be direct and concise. Short explanations, no filler.
- Prefer the simplest implementation that answers the research question; app and engineering polish are secondary.
- Ask before changing any decision listed above.
