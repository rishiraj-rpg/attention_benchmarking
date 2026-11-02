# Issues Log

Problems hit while building the reply-suggestion app (LLMEval fork), what we did about them, and where each one stands.

Status key: **Resolved** · **Pending** (fix applied, waiting on a test) · **Open**

---

## 1. CLAUDE.md location
- **Issue:** `CLAUDE.md` was in `690D/`, one level above the git repo. Its paths (`Applications/LLMEval/`, `python/`, `workloads/`) assume it sits at the repo root.
- **Fix:** Moved to `690D/mlx-swift-examples/CLAUDE.md`. Start Claude Code from inside `mlx-swift-examples/`.
- **Status:** Resolved.
- **Note:** Git remotes and branch still don't match CLAUDE.md (`origin` points to `ml-explore`, there's no `upstream` remote, and we're on `main`, not `project`). This is deferred on purpose.

## 2. Getting the app onto the iPhone
- **Issue:** Before changing any code, we needed to confirm that signing, the Release build and the model download all work on the iPhone 13 Pro.
- **Fix:** Built and ran stock LLMEval from Xcode on the phone. It already loads `Qwen3-0.6B-4bit` and passes `enable_thinking` to the chat template.
- **Status:** Resolved.

## 3. Three replies from one prefilled cache
- **Issue:** Stock LLMEval generates one response. CLAUDE.md asks for one prompt, prefilled once and sampled 3 times.
- **Fix:** Added `ReplyGenerator` in `ViewModels/LLMEvaluator.swift`. It prefills once with batch size 1 (in 512-token chunks), copies the KV cache 3 times along the batch dimension, and decodes the 3 replies together as one batch of 3 (up to 60 tokens each). It collects the following stats:
  - TTFT
  - ITL p50/p95
  - decode tok/s
  - total time
  - KV cache size
  - peak memory
  - a check for any `<think>` text in the output
- **Status:** Resolved. Batching correctness is being checked in #9.

## 4. New Swift files and the Xcode project
- **Issue:** The LLMEval target lists its source files explicitly in `project.pbxproj`, so a new `.swift` file might not be compiled. CLAUDE.md forbids editing `project.pbxproj` from the command line.
- **Fix:** Put all new code in existing files (`LLMEvaluator.swift`, `ContentView.swift`).
- **Status:** Resolved.

## 5. Build errors after the first code drop
- **Issue:** The new code didn't compile. It couldn't be built from the terminal, because `xcodebuild` needs full Xcode and the active developer directory pointed at Command Line Tools.
- **Fix:** Fixed by hand in Xcode. Two of the fixes are visible in the code:
  - The cache loop now sets `cache[i].state` on a `var cache`, instead of assigning through a `for layer in cache` constant.
  - The tokenizer call is now `decode(tokenIds:)`.
- **Status:** Resolved.

## 6. One-screen UI
- **Issue:** The stock UI is a general prompt/output screen.
- **Fix:** Replaced `ContentView` with:
  - an attention-method picker (Dense only for now)
  - a paste box
  - Clear and Suggest replies buttons
  - three tap-to-copy reply chips
  - a stats line, which turns red if `<think>` leaks into a reply
- **Status:** Resolved.

## 7. Keyboard covers the replies
- **Issue:** On the phone, the keyboard stayed open after generating and hid the reply chips.
- **Fix:** The text box now tracks focus with `@FocusState`. The keyboard closes in three ways:
  - on tapping **Suggest replies**
  - on tapping anywhere outside the box
  - on tapping a **Done** button above the keyboard
- **Status:** Resolved.
- **Note:** SwiftUI may not show the Done bar without a NavigationStack. The other two methods still work.

## 8. Poor replies and role confusion (Me vs Them)
- **Issue:** Replies often didn't make sense, and the model mixed up whether it was replying as Me or Them. Three fixes were tried, in order.

| Step | Change | Status |
|---|---|---|
| 8a | **Thread format.** Paste lines as `Me:` / `Them:`. The last line should be from Them. | Done |
| 8b | **Real chat turns.** `chatTurns(from:)` turns `Them:` lines into user messages and `Me:` lines into assistant messages. Unlabeled lines continue the current turn (or start a Them turn), and consecutive same-speaker lines are merged. The whole thread is still sent; nothing is truncated. | Done |
| 8c | **Qwen's recommended sampling for non-thinking mode.** Changed temperature 0.8 / top-p 0.95 to temperature 0.7 / top-p 0.8 / top-k 20. The Python Mac baseline must use the same settings: `make_sampler(temp=0.7, top_p=0.8, top_k=20)`. | Done |
| 8d | **Example conversations.** Added two short examples (a plan and an emotional message) to the system prompt as plain text, using Friend/You labels so they aren't confused with the pasted thread. Costs about 60 extra tokens, the same for every method. | Done |
| 8e | **Prompt check.** Added a `print` of the exact decoded prompt to the Xcode console (`=== PROMPT ... === END PROMPT ===`). | Debug code still in place |

- **Status:** Open. Replies are still poor with 0.6B. See #9 and #10.

## 9. Replies 2 and 3 fall apart ("I. I. I.")
- **Issue:** For the hiking thread, reply 1 was fine but replies 2 and 3 turned into repeated nonsense. That pattern suggests a bug in the batched generation, not just a weak model.
- **Investigation:** Reviewed prefill, cache copying, RoPE offsets, the cache update path and the sampler for batch size 3. No bug was found.
- **Test set up:** Temperature 0 now switches to greedy decoding (`ArgMaxSampler`).
  1. Run with temperature 0 and 3 replies. All 3 replies must be identical.
  2. Run with temperature 0 and 1 reply. The reply must match step 1.
  - If they differ, there's a batching bug. If they're identical and sensible, sampling or the model is the cause.
- **New evidence (1.7B, 7 threads):** In every thread, reply 1 is coherent (it even recalls 4721), while replies 2 and 3 fall apart and echo reply 1's words. A weak model wouldn't hit only rows 2 and 3 every time, so the bug is almost certainly in the batched path.
- **Workaround / check:** Added `batchReplies` (default `false`). When off, each reply is generated separately (batch size 1) from its own `copy()` of the prefilled cache, so the thread is still processed only once.
- **Result:** With `batchReplies = false`, all 3 replies make sense. The bug is confirmed to be in the batched path: copying the cache across the batch with `repeated(..., axis: 0)` and/or the batch-3 decode.
- **Status:** Workaround in place: replies are generated one at a time, which is fine for the midpoint. The batched path is still broken; root cause not found yet. Decode in this mode is about 3× slower than a working batch, and the "3 batched replies" decode-throughput metric needs the batched path fixed.

## 10. Trying Qwen3-1.7B-4bit
- **Issue:** 0.6B may simply be too small for coherent replies.
- **Fix:** Switched the app to `LLMRegistry.qwen3_1_7b_4bit` (`LLMEvaluator.swift:59`). The 0.6B line is kept, commented out.
  - The app downloads about 1 GB on first launch.
  - Each model is stored in its own folder, so the 0.6B files are kept.
  - Deleting the app removes both models. After a reinstall, only the model currently selected in code is downloaded.
- **Status:** Pending. Replies and stats haven't been compared with 0.6B yet.
- **Decision needed:** Making 1.7B the main model changes the model decision in CLAUDE.md. Expect roughly 2–3× slower generation and about 1 GB more peak memory.

## 11. Dense baseline run on the iPhone (run conditions)
- **Run:** `results/bench_Qwen3-1.7B-4bit_dense_2026-11-02T215645.csv`, 2026-11-02 21:57–23:13 UTC (76 min, of which 59 min was cooling waits).
- **Setup:** iPhone 13 Pro, Qwen3-1.7B-4bit, dense attention, fp16 KV cache. Replies decoded sequentially, 3 × 60 tokens with `ignoreEOS`, seeded sampler (seed 1000 + thread index), temperature 0.7 / top-p 0.8 / top-k 20. 10 DailyDialog test threads per bucket (128–4096), one warmup run first.
- **Conditions:** phone plugged in, started at 58% battery. Before each thread, the app waited for nominal thermal state (10 s polls, 600 s cap), plus a 30 s pause between buckets. Build configuration was not recorded in the CSV.
- **Checks:** all 60 rows passed (`tokens_match`, `gen_tokens` = 180, no `<think>`, all started at nominal, no cap hit). 27 rows ended at fair, none at serious.
- **Thermal caveat:** at 256–1024, rows that ended at fair have 7–13% higher TTFT than rows that ended at nominal, even when their prompts are no longer. At 2048/4096 there is no gap. Reported per bucket in `summary_*_thermal.csv`.
- **Summary:** `python/summarize.py` writes `results/summary_<run>.csv`, `results/summary_<run>_thermal.csv` and `results/summary_<run>.png`.

---

## Temporary or debug items to clean up
- Prompt `print` in `ReplyGenerator.generate` (#8e).
- If the greedy test (#9) was run, set `temperature` back to `0.7` and `numReplies` back to `3`.
- Model choice (#10): keep 1.7B or revert to 0.6B, then update CLAUDE.md to match.
