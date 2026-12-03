# Calibration pass A (2026-12-02T115739)

- git 50b9b85 (dirty), mlx 0.29.3, mlx-lm 0.29.1, arm64
- args: {'chunks': 128, 'chunk': 256, 'seqs': 64, 'dialogs_per_seq': 4, 'batch': 8, 'seed': 0}
- data: DailyDialog train, 128 x 256 = 32768 tokens; 47 train dialogs dropped as test-workload duplicates
- keys: k_norm(k_proj(input_layernorm(x))), pre-RoPE (Qwen3 adaptation; authors use raw k_proj)
- covariance: 28 layers x 512x512 float64 -> `models/transmla/calib/2026-12-02T115739/passA_key_cov.npz`
- time: load+data 4 s, collect 105 s

## Checks
- max relative asymmetry |H-Hᵀ|/|H|: 0.00e+00
- layer 0, FreqFold 4 group 0: eigvec orthonormality err 1.33e-15, eigval-sum vs trace rel err 1.81e-16

## Key energy kept by 64 RoPE dims (collapse 2), fraction of total key energy

| | mean over layers | min layer |
|---|---|---|
| no rotation, top-32 (head, freq) channels | 0.702 | 0.384 |
| RoRoPE FreqFold 2 | 0.725 | 0.434 |
| RoRoPE FreqFold 4 | 0.795 | 0.542 |
| RoRoPE FreqFold 8 | 0.840 | 0.654 |

Per layer: `energy.csv`. Energy ignores FreqFold's frequency-approximation error (nearby frequencies treated as equal), so a higher FreqFold always looks better here; step 3 decides by KL vs GQA-8.
