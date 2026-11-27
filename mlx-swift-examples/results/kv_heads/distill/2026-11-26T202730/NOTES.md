# KV-head reduction: step 3 LoRA distillation, GQA-4 (2026-11-26T202730)

- Command: `python/.venv/bin/python python/kv_heads/distill_lora.py --n-kv 4 --rank 16 --scale 20.0 --lr 2e-05 --steps 3000 --chunk 256 --holdout 16 --grad-checkpoint`
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `6a1bc68` (uncommitted changes)
- Init: `models/kv_heads/gqa4_layerwise/2026-11-26T185756/kv_weights.safetensors` (step 1 layer-wise k/v); LoRA rank 16 on q/k/v/o, 5.96M trainable params; loss KL(GQA-8 || student), batch 1 x 256 tokens
- Data: DailyDialog train, 7349 chunks (1.88M tokens, 3000 steps = 0.41 epochs), 16 holdout chunks; 47 test duplicates dropped (`data_ids.json`)
- Training wall time 247 min; holdout KL curve `train_log.csv`; weights `models/kv_heads/gqa4_distill/2026-11-26T202730/attn_weights.safetensors` (LoRA fused, 4-bit)

## Validation set (same as steps 0-1)

| Config | Perplexity | KL vs GQA-8 | Top-1 agree |
|---|---|---|---|
| GQA-8 | 124.76 | 0.000 | 100.0% |
| GQA-4 layer-wise (step 1) | 166.30 | 1.349 | 60.8% |
| GQA-4 distilled | 53.54 | 0.669 | 70.5% |

Greedy replies on test-workload threads: `replies.md`.

## Observations

- **Distillation works.** Validation KL vs GQA-8 drops from 1.35 (step 1) to 0.67, and top-1 agreement rises from 60.8% to 70.5%. Holdout KL (256-token chunks) goes 2.21 → 0.57 by step 250, then flattens at ~0.47 from step 2000. More steps on this data would give little.
- **Replies are now sensible, on-topic and short.** There is no `</think>` leak and no repetition (`replies.md`). They are blander than GQA-8's, e.g. "I'm glad to hear that. I think it's a good idea." vs. GQA-8's specific follow-up question.
- **The perplexity of 53.5 vs. GQA-8's 124.8 is an artifact, not better modelling.** Breakdown from `python/kv_heads/nll_breakdown.py`:
  - On 11.7% of tokens, GQA-8 is confidently wrong (NLL > 12, mean 19.9 nats). These are mostly role tokens `user`/`assistant`, `<|im_end|>` and turn-initial words, i.e. DailyDialog turn boundaries in chat format.
  - Those tokens carry 48% of GQA-8's total NLL. The distilled model is less confident there (14.0 nats).
  - On the remaining 79% of tokens (teacher NLL ≤ 8), distilled GQA-4 is **worse**: 2.100 vs. 1.985 nats/token, about +12% perplexity.
  - Whole-sequence perplexity on this set is therefore misleading, also for steps 0-1, though the gaps there were orders of magnitude. Use KL/top-1, and next the reference-reply perplexity on the test workload.
- Training took 247 min (3000 steps × 256 tokens, 0.77M tokens, 0.42 epoch). Thermal stayed nominal throughout. Peak memory ~2.3 GB.
