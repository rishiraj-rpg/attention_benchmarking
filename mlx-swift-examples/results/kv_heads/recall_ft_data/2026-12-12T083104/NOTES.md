# GQA-4 recall fine-tune, step 1: training data (2026-12-12T083104)

- Command: `python/.venv/bin/python python/kv_heads/make_recall_train.py`
- Plan: `results/kv_heads/recall_ft/PLAN.md`; tokenizer `mlx-community/Qwen3-1.7B-4bit`; app system prompt (from LLMEvaluator.swift)
- Git `('25eabbb', True)`; macOS-26.7.1-arm64-arm-64bit
- Train: 200 planted + 200 normal = 400 threads (shuffled). Held-out: 20 planted (templates H1-H10 only) + 10 normal.
- Planted, by length target: 1024: 37, 2048: 37, 256: 19, 3072: 37, 4096: 36, 512: 34
- Planted, by placement: early: 64, mid: 56, start: 80; with distractor: 47
- Planted, by answer type: CODE: 11, N3: 26, N4: 29, NAME: 41, PET: 10, PLACE: 29, ROOM: 6, STREET: 11, TIME: 37; templates used: 48/48
- Fact-to-question distance (tokens): min 103, median 1212, max 3971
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

- **Superseded by `2026-12-12T083152`**: names were drawn from one mixed-gender pool, giving e.g. "My sister Casimir". Not used for training.
