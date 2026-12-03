"""RoRoPE / FreqFold helpers (TransMLA §4.2, App. C-D), ported from the authors' `partial_rope.py`
(github.com/MuLabPKU/TransMLA @ aca2fb3, `PartialRope.joint_complex_pca`).

Key layout (Qwen3, MLX `traditional=False` = HF rotate_half): each 128-dim KV head has 64 RoPE
frequencies; frequency l rotates the pair (dim l, dim l+64), i.e. "real" = first half,
"imag" = second half. RoRoPE mixes the 8 KV heads with one orthogonal matrix per frequency
group, applied identically to the real and imag halves (and to q and k), which leaves every
RoPE'd q.k product unchanged. The rotation is the eigenbasis of the key covariance, with real
and imag halves treated as separate samples, so the positional energy concentrates in the
first components.

Channel indexing used here: a key head-half is flattened to 512 "channels" c = h*64 + l
(h = KV head 0..7, l = frequency 0..63). The pass-A covariance H (512x512, per layer) sums
x x^T over both halves of every token, so any FreqFold group covariance is a sub-block of H.

FreqFold M (must be a multiple of collapse): group a covers frequencies a*M .. a*M+M-1. Its
channels are ordered exactly as in the authors' code, (c, head, b) with l = a*M + b*collapse + c,
so ported index logic later lines up. Per group, the top M/collapse components keep RoPE;
over 64/M groups that is 64/collapse pairs = 64 RoPE dims for collapse 2.
"""

import numpy as np

N_KV = 8
HEAD_DIM = 128
N_FREQ = HEAD_DIM // 2  # 64


def group_channels(a: int, freqfold: int, collapse: int) -> np.ndarray:
    """Channel indices (h*64 + l) of FreqFold group a, in the authors' (c, head, b) order."""
    assert freqfold % collapse == 0 and N_FREQ % freqfold == 0
    idx = []
    for c in range(collapse):
        for h in range(N_KV):
            for b in range(freqfold // collapse):
                l = a * freqfold + b * collapse + c
                idx.append(h * N_FREQ + l)
    return np.array(idx)


def group_pca(H: np.ndarray, freqfold: int, collapse: int, damp: float = 0.01):
    """Per-group eigendecomposition of the key covariance, as in the authors' joint_complex_pca:
    H_g + damp*mean(diag(H_g))*I, eigh, sorted by descending eigenvalue. Damping does not change
    the eigenvectors; the returned eigenvalues are the undamped ones (for energy reporting).
    Returns a list over groups of (channels, eigvals_desc, eigvecs_cols_desc)."""
    out = []
    for a in range(N_FREQ // freqfold):
        ch = group_channels(a, freqfold, collapse)
        Hg = H[np.ix_(ch, ch)]
        d = damp * np.mean(np.diag(Hg))
        w, V = np.linalg.eigh(Hg + d * np.eye(len(ch)))
        order = np.argsort(w)[::-1]
        out.append((ch, w[order] - d, V[:, order]))
    return out


def rope_energy(H: np.ndarray, freqfold: int, collapse: int) -> float:
    """Fraction of total key energy (trace of H) captured by the components that keep RoPE:
    the top freqfold/collapse components of each group."""
    k = freqfold // collapse
    kept = sum(w[:k].sum() for _, w, _ in group_pca(H, freqfold, collapse))
    return float(kept / np.trace(H))


def naive_energy(H: np.ndarray, n_keep: int = N_FREQ // 2) -> float:
    """No rotation: keep the n_keep highest-energy (head, frequency) channels as RoPE.
    Same RoPE budget as RoRoPE with collapse 2 (32 pairs = 64 dims); reference only."""
    d = np.sort(np.diag(H))[::-1]
    return float(d[:n_keep].sum() / np.trace(H))
