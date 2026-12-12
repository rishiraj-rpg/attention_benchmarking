# GQA-4 recall fine-tune (2026-12-12T084708)

- Command: `python/.venv/bin/python python/kv_heads/recall_ft.py --data ../../results/kv_heads/recall_ft_data/2026-12-12T083152 --steps 200 --lr 2e-05 --tail 128`
- Model: `mlx-community/Qwen3-1.7B-4bit`, mlx 0.29.3, mlx-lm 0.29.1, macOS-26.7.1-arm64-arm-64bit
- Git: `25eabbb` (uncommitted changes)
- Start: k/v `models/kv_heads/gqa4_layerwise/2026-11-26T185756/kv_weights.safetensors` + LoRA `models/kv_heads/gqa4_distill_long/2026-11-27T023336/adapters_400.safetensors` (rank 16)
- Data: `../../results/kv_heads/recall_ft_data/2026-12-12T083152` (400 train threads; held-out 20 planted on unseen templates + 10 normal); 1 thread per step, gradient checkpointing
- Loss: KL(GQA-8 || student) on the last 128 thread positions + all reply positions
- Training wall time 235 min; curve `train_log.csv`; held-out replies `holdout_<step>.md` (teacher: `holdout_teacher.md`); weights `models/kv_heads/gqa4_recall_ft/2026-12-12T084708/attn_weights.safetensors`

## Observations

- Held-out planted recall (20 threads, templates never seen in training): 5% (step 0) -> 40% (50) -> 45% (100) -> 85% (150) -> **75% (200)**. GQA-8 teacher on the same threads: 75%.
- Held-out KL on normal threads: 0.569 -> 0.619 -> 0.583 -> 0.582 -> **0.563**, i.e. no drift in general behaviour (ends slightly below the start).
- 150 -> 200: two time answers slipped to the round hour ('7:00' for 7:05, '10:00 AM' for 10:05). With n=20 the 85% vs 75% difference is 2 threads, within noise.
- Remaining misses are near-copies of the fact ('Puddles' for Pudding, 'Crocodile Spoon' for Crooked Spoon, 'Prrose' for Primrose, round-hour times): the model attends to the right place but loses detail. 'Alders Street' is scored a hit for Alder (substring match).
- Stopping rule (PLAN.md): continue to 400 only if recall is clearly rising and held-out KL <= 0.55. Recall is at the teacher's level and KL is 0.563, so **stop at 200**. The final weights are the pre-planned step 200 (fused in `attn_weights.safetensors`); step 150 is not picked on held-out recall, to avoid selecting on the held-out set.
- Caveat: these held-out threads share the training format, and the student was trained on the task while the teacher was not. The fair comparison is the unseen test set (step 5: `eval_recall.py`, same threads for GQA-8 / GQA-4 / GQA-4 recall-FT).
- Run on the 8 GB Mac with Chrome open: swap peaked near 8 GB, about 57 min per 50 steps; thermal state stayed nominal.
