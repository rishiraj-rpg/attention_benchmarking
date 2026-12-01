# Sliding window: in-app "Check window" on the iPhone (2026-12-01T053755)

**Result: PASS**

- Device: iPhone 13 Pro, Release build, model code "Own copy" (`OwnQwen3Model`), weights GQA-8
  (`mlx-community/Qwen3-1.7B-4bit`). Thermal state at the end: serious (correctness check, not a timing run).
- App code: `Applications/LLMEval/Models/SinkWindowCache.swift` + `LLMEvaluator.windowCheck()`
  (uncommitted at the time of the run; first commit of the Swift port follows this check).
- Threads: first thread of buckets 128 / 1024 / 4096 (131 / 1037 / 4082 prompt tokens), greedy, 60 tokens.
- Report: `window_check_2026-12-01T053755.txt` (copied unchanged from the app).

## Observations

- A (budget 8192, nothing evicted): Window and Window+sys equal Baseline on all 3 threads,
  max |Δlogit| = 0 at the last prompt position and all 60 greedy steps, identical tokens. Same as on the
  Mac (results/sliding/equivalence_mac/2026-11-30T200146).
- B (budget 256): the cache physically holds 256 tokens after prefill and after decoding (1037- and
  4082-token threads); the 131-token thread fits (191 tokens at the end, nothing evicted, = Baseline).
- Sinks: 4 (Window) and 74 (Window+sys) -- the system block is detected on-device exactly as on the Mac.
- Same qualitative effect as the Mac quality eval: on the 1024-token thread Window-256 produces a long,
  rambling reply ("That's a great point! ... In summary, he said"), while Window+sys-256 reproduces the
  Baseline reply (greedy tokens identical up to step 32).
