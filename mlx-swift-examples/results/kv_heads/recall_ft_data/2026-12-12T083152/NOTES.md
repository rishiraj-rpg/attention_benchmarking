# GQA-4 recall fine-tune, step 1: training data (2026-12-12T083152)

- Command: `python/.venv/bin/python python/kv_heads/make_recall_train.py`
- Plan: `results/kv_heads/recall_ft/PLAN.md`; tokenizer `mlx-community/Qwen3-1.7B-4bit`; app system prompt (from LLMEvaluator.swift)
- Git `25eabbb` (uncommitted changes); macOS-26.7.1-arm64-arm-64bit
- Train: 200 planted + 200 normal = 400 threads (shuffled). Held-out: 20 planted (templates H1-H10 only) + 10 normal.
- Planted, by length target: 1024: 37, 2048: 37, 256: 20, 3072: 37, 4096: 35, 512: 34
- Planted, by placement: early: 64, mid: 56, start: 80; with distractor: 47
- Planted, by answer type: CODE: 11, N3: 26, N4: 29, NAME: 18, NAME_F: 13, NAME_M: 11, PET: 10, PLACE: 29, ROOM: 6, STREET: 10, TIME: 37; templates used: 48/48
- Fact-to-question distance (tokens): min 103, median 1124, max 3971
- Prompt tokens: planted 220-4095, normal 176-4096

## Checks

- test values in planted threads: 0
- held-out templates in training: 0
- dialogs shared: train planted vs held-out planted: 0
- dialogs shared: planted vs normal: 0
- test-duplicate dialogs dropped: 47
- answer outside fact/ack turns: 0

Samples: `samples.md`. Data: `data.json` (token ids incl. reply + `<|im_end|>`, `prompt_len`, answer, positions).

## Observations

- All leakage checks pass: no test value or test fact category in any planted thread, held-out templates
  (H1-H10) never in training, no dialog shared between train-planted / held-out / normal threads, 47 test
  duplicates excluded (same rule as distill_long.py).
- Every thread uses the app's exact format: app system prompt, Them/Me chat turns, thinking off; replies are
  short casual texts ("It's 5449!", "You said Red Fern."), as the app prompt asks.
- 256-token target is under-filled (20 vs ~35): the fact must sit >= 0.4 x target tokens before the question,
  which rejects most mid-thread placements at 256. Accepted: the test's weak lengths (128-512) still get 54 threads.
- Names follow the template's gender (sister/aunt/coworker "she" -> female pool; nephew/plumber/landlord -> male);
  0 mismatches. Supersedes `2026-12-12T083104` (mixed-gender pool: "My sister Casimir").
- DailyDialog's own tokenization artifacts ("you ' Ve") remain, as in every other workload of the project.
