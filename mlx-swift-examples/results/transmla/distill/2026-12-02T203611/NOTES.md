# Step 5b probe, lr 1e-6, lengths 512/1024 (2026-12-02T203611). STOPPED at step 20

- `python/transmla/distill.py --lr 1e-6 --steps 30 --eval-every 10 --holdout 6 --lengths 512 1024`
- Holdout (6 threads): KL 0.228 / 83% at step 0, 0.303 / 50% at step 10, 0.311 / 50% at step 20. Still getting worse. Stopped by hand.
- See results/transmla/LOG.md (step 5b).
