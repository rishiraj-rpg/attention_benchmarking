# Planted-fact recall: sliding window + sinks vs Baseline, Mac (2026-12-09T142914)

- Command: `python/.venv/bin/python python/sliding/eval_recall.py --model b1-w5568-4bit-v69k-dwq --label 'Pruned SFT' --configs Baseline Window+sys-1024 Control --out-base results/pruned_sft/recall_mac`
- Model: `b1-w5568-4bit-v69k-dwq` (4-bit, 8 KV heads), owned qwen3_own.py, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Configs run: Pruned SFT, Window+sys-1024, Control (Pruned SFT, no fact)
- Git: `affa549` (uncommitted changes)
- Workload: `workloads/planted_facts.json`, 60 threads, buckets [128, 256, 512, 1024, 2048, 4096]; fact at tokens 74..~118, question at the end
- Configs: Baseline; Window+sys-512/1024 (76 sinks = system block); Window-1024 (4 sinks); Control = Baseline on the same thread without the planted fact
- recall greedy: answer in the greedy reply (40 tokens max). recall sampled: share of the 3 app-style replies containing it. answer logprob: log P(reply starts with the answer), median. fact kept: share of the fact's tokens in the cache after prefill.

## Recall, greedy reply

| bucket | Pruned SFT | Window+sys-1024 | Control (Pruned SFT, no fact) |
|---|---|---|---|
| 128 | 40% | 40% | 0% |
| 256 | 10% | 10% | 0% |
| 512 | 20% | 20% | 0% |
| 1024 | 50% | 0% | 0% |
| 2048 | 30% | 0% | 0% |
| 4096 | 30% | 0% | 0% |
| all | 30% | 12% | 0% |

## Recall, 3 sampled replies (app procedure)

| bucket | Pruned SFT | Window+sys-1024 | Control (Pruned SFT, no fact) |
|---|---|---|---|
| 128 | 53% | 53% | 0% |
| 256 | 33% | 33% | 0% |
| 512 | 50% | 50% | 0% |
| 1024 | 50% | 0% | 0% |
| 2048 | 37% | 0% | 0% |
| 4096 | 20% | 0% | 0% |
| all | 41% | 23% | 0% |

## Answer log-prob (median)

| bucket | Pruned SFT | Window+sys-1024 | Control (Pruned SFT, no fact) |
|---|---|---|---|
| 128 | -3.33 | -3.33 | -22.16 |
| 256 | -6.35 | -6.35 | -23.03 |
| 512 | -7.82 | -7.82 | -24.44 |
| 1024 | -10.09 | -23.18 | -23.48 |
| 2048 | -9.23 | -22.85 | -23.78 |
| 4096 | -15.09 | -22.66 | -26.70 |
| all | -8.09 | -17.11 | -23.96 |

## Fact tokens kept after prefill (mean)

| bucket | Pruned SFT | Window+sys-1024 | Control (Pruned SFT, no fact) |
|---|---|---|---|
| 128 | 100% | 100% | 0% |
| 256 | 100% | 100% | 0% |
| 512 | 100% | 100% | 0% |
| 1024 | 100% | 0% | 0% |
| 2048 | 100% | 0% | 0% |
| 4096 | 100% | 0% | 0% |
| all | 100% | 50% | 0% |

Replies: `replies.md`; per thread: `per_thread.csv`.

## Observations

- Final-experiment step 4: Pruned SFT (`b1-w5568-4bit-v69k-dwq`) Baseline vs Window+sys-1024 (76 sinks), plus no-fact
  control. Fact span recomputed with the pruned tokenizer (`eval_recall.fact_span`).
- Window: same all-or-nothing pattern as on stock Qwen3-1.7B. 128–512: identical to Baseline (fact in cache);
  1K–4K: fact evicted (fact_kept 0) → greedy recall 0%, answer log-prob at the no-fact control level.
- Pruned SFT Baseline recalls much less than stock Qwen3-1.7B Baseline (greedy 30% vs 87%), even at 128 tokens
  (40%) where the fact is certainly in the cache. Replies show hedging rather than forgetting ("I'm sorry, I can't
  recall your cousin's name", "I'm not sure what the code is anymore"); when it does answer it is usually right.
  This is SFT behaviour with the app prompt (not its SFT prompt): the keyboard repo's own test (slide 17) gives
  73% on short threads with its prompt. Not a memory loss from pruning; not measured with the SFT prompt here.
- Stray `</think>` at the start of some greedy replies (as in the iPhone runs); `has_answer` searches the whole text,
  so it does not affect recall scoring.
