# KV-head reduction: step 3b long-context LoRA distillation, GQA-4 (2026-11-27T023336)

- Command: `python/.venv/bin/python python/kv_heads/distill_long.py --n-kv 4 --steps 400 --lr 2e-05 --tail 128 --lengths 512 1024 2048 3072 4096`
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `3ea76b5` (uncommitted changes)
- Start: k/v `models/kv_heads/gqa4_layerwise/2026-11-26T185756/kv_weights.safetensors` + LoRA `models/kv_heads/gqa4_distill/2026-11-26T202730/adapters_3000.safetensors` (rank 16)
- Data: 405 train + 10 holdout app-format DailyDialog-train threads (prompt length <= [512, 1024, 2048, 3072, 4096], real next message as reply), 47 test duplicates dropped (`data_ids.json`); 1 thread per step, gradient checkpointing
- Loss: KL(GQA-8 || student) on the last 128 thread positions + all reply positions
- Stopped by system memory pressure after step 200; resumed from `models/kv_heads/gqa4_distill_long/2026-11-27T023336/adapters_200.safetensors` with a fresh Adam state (`--resume 2026-11-27T023336`)
- Training wall time 125 min (resumed part only); curve `train_log.csv`; weights `models/kv_heads/gqa4_distill_long/2026-11-27T023336/attn_weights.safetensors`
- Evaluate: `python/.venv/bin/python python/kv_heads/eval_quality.py --weights models/kv_heads/gqa4_distill_long/2026-11-27T023336/attn_weights.safetensors`

## Observations

- Steps 1-200 ran on 2026-11-27 from 02:33; the job was stopped by Claude Code under system memory pressure after step 200. Steps 201-400 were resumed from `adapters_200` with a fresh Adam state. The train-log elapsed times restart at 0 for the resumed part.
- Holdout (10 long threads): KL 0.941 -> 0.485 (step 200) -> 0.480 (step 400). First-reply-token agreement 2/10 -> 8/10.
- The resume cost about 100 steps: the fresh Adam state bumped holdout KL to 0.528 at step 250. Net gain over steps 200-400 is small (0.485 -> 0.480), so the curve has plateaued at about 0.48.
- Test-workload evaluation follows in `quality_mac/` (see LOG.md).
