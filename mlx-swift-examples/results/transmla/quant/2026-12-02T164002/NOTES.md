# 4-bit diagnostic, rank 512 (2026-12-02T164002)

- git 50b9b85 (dirty), mlx 0.29.3, mlx-lm 0.29.1, arm64
- MLA built from `models/transmla/mla/2026-12-02T162418` (same as `--stage mla`); eval as in convert.py (16 seqs, KL vs GQA-8); 4-bit/8-bit = MLX affine, group 64
- time 1774 s

| new matrices | KL vs GQA-8 | top-1 agree | PPL |
|---|---|---|---|
| fp16 | 1.4773 | 0.648 | 726.7 |
| q4_k_down_only | 2.5531 | 0.549 | 1734.4 |
| q4_v_down_only | 1.6297 | 0.636 | 1001.6 |
| q4_q_up_only | 2.0150 | 0.599 | 1326.6 |
| q4_v_up_only | 1.5508 | 0.631 | 671.1 |
| q8_all | 1.4672 | 0.649 | 716.6 |

Inputs of q_up / k_down (q_norm / k_norm outputs), per-dim RMS max/median over 128 dims: q median over layers 5.2 (max 13.2), k median 17.8 (max 141.2).
