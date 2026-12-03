# Step 5b distillation, lr 1e-5, 200 steps planned (2026-12-02T192125). STOPPED at step 50 (diverging)

- `python/transmla/distill.py --steps 200` (lr 1e-5, lengths 512-4096, tail 128, holdout 10). Init: step 5a `models/transmla/recovery/2026-12-02T171910/mla_weights.safetensors`.
- Holdout KL 0.3945 / first-reply-token agree 80% at step 0, then 1.8405 / 0% at step 50 (train KL avg 2.26). Stopped by hand.
- `models/transmla/distill/2026-12-02T192125/mla_50.safetensors` is the degraded step-50 checkpoint. Do not use it.
- See results/transmla/LOG.md (step 5b).
