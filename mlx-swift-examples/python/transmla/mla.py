"""TransMLA attention for the owned Qwen3 (see README.md / results/transmla/PLAN.md).

Steps 2-3 (RotatedAttention): the exact rewrite and partial RoPE. Step 4 (MLAAttention, bottom of
the file): the joint key/value latent. Step 2 detail: the 8 KV heads are merged into one latent key and RoRoPE is
applied: per RoPE frequency, an orthogonal 8x8 mix of the heads, identical for the real and imag
halves and for q and k. No RoPE dims are dropped and nothing is compressed, so outputs must equal
stock GQA-8 up to float rounding. Later steps (partial RoPE, PCA to the 512 latent, absorbed
decode) extend this file.

Layout (rorope.py): the normed pre-RoPE key of KV head h is split into real = dims 0..63 and
imag = dims 64..127 (frequency l pairs dim l with l+64, MLX `traditional=False`). Real halves of
all 8 heads form 512 channels c = h*64 + l, and the same for imag. The rotation `rot` (512x512)
maps channels to components o. Component o carries RoPE frequency theta[o]. Exactness needs all
channels mixed into a component to share one frequency, i.e. FreqFold 1 (groups = single
frequencies); FreqFold > 1 is the paper's approximation (step 3).

Query head i (group g = i // 2, as in GQA) lives in the merged space through its group's slot,
so its rotated query is q_re_i @ rot[g*64:(g+1)*64] (64 -> 512), likewise for imag. Scores are
RoPE(q).RoPE(k) over the 1024 rotated dims (512 re + 512 im), scaled by 1/sqrt(128) as in stock.
Values are untouched in step 2 (8 GQA heads).

q_norm / k_norm (Qwen3) sit between the projections and RoPE, so the rotation is applied at
runtime after the norms instead of being folded into k_proj/q_proj (our adaptation; the authors'
code folds it, which only works without per-head norms).
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import rorope

N_HEADS, N_KV, HEAD_DIM = 16, 8, 128
HALF = HEAD_DIM // 2           # 64 frequencies per head
CH = N_KV * HALF               # 512 channels per half


def qwen3_theta(base: float = 1_000_000.0) -> np.ndarray:
    """Angular frequency of each of the 64 RoPE pairs (MLX nn.RoPE, traditional=False)."""
    return base ** (-np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM)


# ---------------- rotation builders ----------------
def identity_rotation():
    """rot = I, theta per channel: the merged-head form with no mixing (pure layout test)."""
    th = qwen3_theta()
    theta = np.array([th[c % HALF] for c in range(CH)])
    return np.eye(CH), theta


def rorope_rotation(H: np.ndarray):
    """Exact RoRoPE (FreqFold 1, collapse 1): per frequency l, the 8x8 eigenbasis of the key
    covariance over the 8 heads. Component o = l*8 + j (j-th principal component of frequency l)
    carries theta_l. Returns rot (512x512, orthogonal) and theta (512,)."""
    th = qwen3_theta()
    rot = np.zeros((CH, CH))
    theta = np.zeros(CH)
    for a, (ch, _, V) in enumerate(rorope.group_pca(H, freqfold=1, collapse=1)):
        cols = np.arange(a * N_KV, (a + 1) * N_KV)
        rot[np.ix_(ch, cols)] = V
        theta[cols] = th[a]
    return rot, theta


N_ROPE_PAIRS = 32  # 64 RoPE dims = 32 (re, im) pairs (qk_mqa_dim 64, collapse 2)


def partial_rope_rotation(H: np.ndarray, freqfold: int, collapse: int = 2):
    """Step 3: RoRoPE + FreqFold + partial RoPE, as in the authors' PartialRope / LoraQKV.

    Per FreqFold group a (frequencies a*M .. a*M+M-1, 8*M channels), the eigenbasis of the key
    covariance mixes all channels. The top M/collapse components keep RoPE; component j of
    group a gets frequency theta[a*M + collapse*j]. That is the authors' `cos[::collapse]`
    assignment after their DeepSeek permutation (pair p = a*M/collapse + j -> theta[collapse*p]).
    All other components lose RoPE (theta = 0, i.e. no rotation).

    Output order: the 32 RoPE components first (o = a*M/collapse + j), then the 480 NoPE
    components. Returns rot (512x512 orthogonal), theta (512,), and n_rope (= 32)."""
    th = qwen3_theta()
    k = freqfold // collapse
    rot, theta = np.zeros((CH, CH)), np.zeros(CH)
    nope_at = N_ROPE_PAIRS
    for a, (ch, _, V) in enumerate(rorope.group_pca(H, freqfold, collapse)):
        for j in range(V.shape[1]):
            if j < k:
                o = a * k + j
                theta[o] = th[a * freqfold + collapse * j]
            else:
                o = nope_at
                nope_at += 1
            rot[ch, o] = V[:, j]
    assert nope_at == CH and a * k + k == N_ROPE_PAIRS
    return rot, theta, N_ROPE_PAIRS


def naive_partial_rope(H: np.ndarray):
    """Reference without RoRoPE (MHA2MLA-style selection): no mixing; keep RoPE on the 32
    (head, frequency) channels with the highest key energy, drop it elsewhere. Same 64-dim budget."""
    th = qwen3_theta()
    keep = np.argsort(np.diag(H))[::-1][:N_ROPE_PAIRS]
    order = list(keep) + [c for c in range(CH) if c not in set(keep)]
    rot, theta = np.zeros((CH, CH)), np.zeros(CH)
    for o, c in enumerate(order):
        rot[c, o] = 1.0
        if o < N_ROPE_PAIRS:
            theta[o] = th[c % HALF]
    return rot, theta, N_ROPE_PAIRS


# ---------------- cache ----------------
class MLACache:
    """Batch-1-friendly cache whose keys and values may have different head counts / dims
    (mlx-lm's KVCache sizes values by the keys' head count). Same growth policy as KVCache."""
    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def _grow(self, buf, new, prev):
        B, H, _, D = new.shape
        n = ((prev + new.shape[2] + self.step - 1) // self.step) * self.step
        if buf is None:
            return mx.zeros((B, H, n, D), new.dtype)
        if n > buf.shape[2]:
            pad = mx.zeros((B, H, n - buf.shape[2], D), new.dtype)
            return mx.concatenate([buf[..., :prev, :], pad], axis=2)
        return buf

    def update_and_fetch(self, keys, values):
        prev = self.offset
        self.keys = self._grow(self.keys, keys, prev)
        self.values = self._grow(self.values, values, prev)
        self.offset += keys.shape[2]
        self.keys[..., prev:self.offset, :] = keys
        self.values[..., prev:self.offset, :] = values
        return self.keys[..., :self.offset, :], self.values[..., :self.offset, :]

    @property
    def state(self):
        return self.keys[..., :self.offset, :], self.values[..., :self.offset, :]

    @property
    def nbytes(self):
        return sum(s.nbytes for s in self.state)


def make_cache(model):
    return [MLACache() for _ in model.layers]


# ---------------- attention ----------------
def causal_scores_mask(L, T, offset):
    """Additive-free boolean mask: query row i (absolute offset+i) may see key j <= offset+i."""
    qi = mx.arange(offset, offset + L)[:, None]
    kj = mx.arange(T)[None, :]
    return kj <= qi


class RotatedAttention(nn.Module):
    """Stock Qwen3 attention rewritten in the merged, RoRoPE-rotated key space (exact)."""

    def __init__(self, attn, rot: np.ndarray, theta: np.ndarray, compute_dtype=None):
        super().__init__()
        self.compute_dtype = compute_dtype  # e.g. mx.float32: run the attention internals in fp32
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
        self.q_norm, self.k_norm = attn.q_norm, attn.k_norm
        self.scale = attn.scale
        groups = np.arange(N_HEADS) // (N_HEADS // N_KV)
        rot_h = rot.reshape(N_KV, HALF, CH)                       # per KV slot: 64 -> 512
        self._rot_k = mx.array(rot, dtype=mx.float32)              # (512, 512)
        self._rot_q = mx.array(rot_h[groups], dtype=mx.float32)    # (16, 64, 512)
        # mx.fast.rope takes 1/theta; theta = 0 (NoPE component) -> inf -> angle 0, no rotation
        inv = np.full(theta.shape, np.inf)
        np.divide(1.0, theta, out=inv, where=theta > 0)
        self._freqs = mx.array(inv, dtype=mx.float32)

    def _rope(self, x, offset):
        # x: (..., T, 1024) = [re 512 | im 512]; traditional=False pairs dim o with o+512.
        return mx.fast.rope(x, 2 * CH, traditional=False, base=None, scale=1.0, offset=offset,
                            freqs=self._freqs)

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        dt = x.dtype
        q = self.q_norm(self.q_proj(x).reshape(B, L, N_HEADS, HEAD_DIM)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, L, N_KV, HEAD_DIM))
        v = self.v_proj(x).reshape(B, L, N_KV, HEAD_DIM).transpose(0, 2, 1, 3)
        if self.compute_dtype is not None:
            q, k, v, dt = q.astype(self.compute_dtype), k.astype(self.compute_dtype), v.astype(self.compute_dtype), self.compute_dtype

        rq = self._rot_q.astype(dt)
        q_rot = mx.concatenate([q[..., :HALF] @ rq, q[..., HALF:] @ rq], axis=-1)      # (B,16,L,1024)
        rk = self._rot_k.astype(dt)
        k_re = k[..., :HALF].reshape(B, L, CH) @ rk
        k_im = k[..., HALF:].reshape(B, L, CH) @ rk
        k_rot = mx.concatenate([k_re, k_im], axis=-1)[:, None]                        # (B,1,L,1024)

        offset = cache.offset if cache is not None else 0
        q_rot, k_rot = self._rope(q_rot, offset), self._rope(k_rot, offset)
        if cache is not None:
            k_rot, v = cache.update_and_fetch(k_rot, v)
        T = k_rot.shape[2]

        # Scores and softmax in float32, like MLX's fused SDPA (float16 scores of magnitude ~50
        # round by ~0.03 and shift the softmax visibly; see results/transmla/LOG.md, step 2).
        f32 = mx.float32
        s = (q_rot.astype(f32) * self.scale) @ k_rot.astype(f32).swapaxes(-1, -2)     # (B,16,L,T)
        if isinstance(mask, str) or (mask is None and L > 1):
            s = mx.where(causal_scores_mask(L, T, offset), s, mx.array(-mx.inf, f32))
        elif mask is not None:
            s = s + mask
        p = mx.softmax(s, axis=-1).astype(dt)
        g = N_HEADS // N_KV
        o = p.reshape(B, N_KV, g, L, T) @ v[:, :, None]                               # (B,8,2,L,128)
        o = o.reshape(B, N_HEADS, L, HEAD_DIM).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(o.astype(x.dtype))


def convert_rotated(model, rotations, compute_dtype=None):
    """Replace every layer's attention with RotatedAttention. rotations: list of (rot, theta)."""
    for layer, (rot, theta) in zip(model.layers, rotations):
        layer.self_attn = RotatedAttention(layer.self_attn, rot, theta, compute_dtype)
    return model


def load_key_cov(path):
    d = np.load(path)
    n = sum(1 for k in d.files if k.startswith("layer"))
    return [d[f"layer{i}"] for i in range(n)]


assert math.isclose(qwen3_theta()[0], 1.0)


# ================= step 4: MLA (joint key/value latent) =================
# Rotated key layout k_rot (1024) = [re components 0..511 | im components 0..511]. After
# partial_rope_rotation the first 32 components of each half keep RoPE, the rest are NoPE.
ROPE_IDX = np.r_[0:N_ROPE_PAIRS, CH:CH + N_ROPE_PAIRS]                 # 64 RoPE dims
NOPE_IDX = np.r_[N_ROPE_PAIRS:CH, CH + N_ROPE_PAIRS:2 * CH]           # 960 NoPE dims
N_NOPE = len(NOPE_IDX)
KV_DIM = N_KV * HEAD_DIM                                               # 1024 value dims


def rot_full(rot: np.ndarray) -> np.ndarray:
    """(1024, 1024) map from the flattened normed key kn (index h*128 + d) to k_rot, i.e.
    k_rot = kn @ A. Rows h*128 + l (real, l < 64) and h*128 + 64 + l (imag) of head h."""
    A = np.zeros((KV_DIM, 2 * CH))
    for h in range(N_KV):
        A[h * HEAD_DIM:h * HEAD_DIM + HALF, :CH] = rot[h * HALF:(h + 1) * HALF]
        A[h * HEAD_DIM + HALF:(h + 1) * HEAD_DIM, CH:] = rot[h * HALF:(h + 1) * HALF]
    return A


def kv_pca(G: np.ndarray, damp: float = 0.01):
    """Balanced joint PCA (authors' BKV + PCA). G: (1984, 1984) sum over tokens of x x^T with
    x = [k_nope (960); v (1024)]. alpha = mean per-dim L2 norm of k_nope / that of v. Covariance of
    [k_nope/alpha; v], damped by damp*mean(diag), eigh, descending. Returns alpha, eigvals
    (undamped, desc), eigvecs (columns, desc), and per-component share of key / value energy."""
    d = np.sqrt(np.diag(G))
    alpha = float(d[:N_NOPE].mean() / d[N_NOPE:].mean())
    s = np.r_[np.full(N_NOPE, 1.0 / alpha), np.ones(KV_DIM)]
    C = G * s[:, None] * s[None, :]
    dd = damp * np.mean(np.diag(C))
    w, V = np.linalg.eigh(C + dd * np.eye(len(C)))
    o = np.argsort(w)[::-1]
    w, V = w[o] - dd, V[:, o]
    return alpha, w, V, C


def kv_residual(C, w, V, r):
    """Relative reconstruction error of the (balanced) key-NoPE and value parts at rank r."""
    tail_w, tail_V = w[r:], V[:, r:]
    k_err = float((tail_w * (tail_V[:N_NOPE] ** 2).sum(0)).sum() / np.trace(C[:N_NOPE, :N_NOPE]))
    v_err = float((tail_w * (tail_V[N_NOPE:] ** 2).sum(0)).sum() / np.trace(C[N_NOPE:, N_NOPE:]))
    return k_err, v_err, float(w[:r].sum() / w.sum())


def build_mla(rot, theta, R, alpha, W_V, r):
    """MLA matrices for one layer (float64 numpy, Linear convention (out, in)).
    c = kn @ (A_nope R_k)/alpha + x @ W_V^T R_v  (latent, r);  k_rope = kn @ A_rope (64).
    Query head i (KV group g): q_rot_i = qn_i @ A[g rows]; scores
      q_rope.k_rope + q_nope.k_nope ~= q_rope.k_rope + (alpha q_nope R_k).c
    Values: v_g ~= c R_v[g rows]^T.  With r = 1984 (full basis) all of this is exact."""
    A = rot_full(rot)
    Rk, Rv = R[:N_NOPE, :r], R[N_NOPE:, :r]
    k_down = np.concatenate([A[:, NOPE_IDX] @ Rk / alpha, A[:, ROPE_IDX]], axis=1).T     # (r+64, 1024)
    v_down = Rv.T @ W_V                                                                   # (r, 2048)
    q_up, v_up = [], []
    for i in range(N_HEADS):
        g = i // (N_HEADS // N_KV)
        Ag = A[g * HEAD_DIM:(g + 1) * HEAD_DIM]                                           # (128, 1024)
        q_up.append(np.concatenate([alpha * Ag[:, NOPE_IDX] @ Rk, Ag[:, ROPE_IDX]], axis=1).T)  # (r+64, 128)
        v_up.append(Rv[g * HEAD_DIM:(g + 1) * HEAD_DIM])                                  # (128, r)
    assert np.all(theta[:N_ROPE_PAIRS] > 0) and np.all(theta[N_ROPE_PAIRS:] == 0)
    return {"k_down": k_down, "v_down": v_down, "q_up": np.stack(q_up), "v_up": np.stack(v_up),
            "theta_rope": theta[:N_ROPE_PAIRS], "rank": r}


class Lin:
    """y = x @ W^T for W (out, in) or a stack of per-head W (heads, out, in) applied to x's head
    axis (-3). Dense float16, or 4-bit (group 64): quantized_matmul / gather_qmm (MLX Swift has
    both: quantizedMatmul, gatherQuantizedMM)."""

    def __init__(self, W: np.ndarray, bits=None, group_size=64, dtype=mx.float16):
        w = mx.array(W.astype(np.float32)).astype(dtype)
        self.bits, self.gs, self.heads = bits, group_size, (W.shape[0] if W.ndim == 3 else None)
        if bits is None:
            self.wT = w.swapaxes(-1, -2)
        else:
            self.wq, self.s, self.b = mx.quantize(w, group_size=group_size, bits=bits)
            self.idx = mx.arange(self.heads) if self.heads else None
        mx.eval(*self.arrays())

    def arrays(self):
        return [self.wT] if self.bits is None else [self.wq, self.s, self.b]

    def __call__(self, x):
        if self.bits is None:
            return x @ self.wT
        if self.heads is None:
            return mx.quantized_matmul(x, self.wq, self.s, self.b, transpose=True, group_size=self.gs, bits=self.bits)
        return mx.gather_qmm(x, self.wq, self.s, self.b, rhs_indices=self.idx, transpose=True,
                             group_size=self.gs, bits=self.bits)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.arrays())


class MLAAttention(nn.Module):
    """Qwen3 attention as MLA (absorbed form). Stock q_proj/q_norm/k_proj/k_norm/o_proj are kept;
    v_proj is replaced by v_down. Cache per token: latent c (r) + RoPE'd k_rope (64).
    bits: None (float16), an int for all four new matrices, or a dict per matrix name."""

    def __init__(self, attn, mats, bits=None, fast=False, dtype=None):
        super().__init__()
        # fast: False = scores in float32 (cache cast each step; reference); True = score matmuls in the
        # cache dtype, softmax float32; "sdpa" = one [c | k_rope] cache buffer (576) + mx.fast SDPA
        # (values = its first r dims). dtype: default = the stock model's dtype (bfloat16 for this
        # checkpoint; float16 matrices with bfloat16 activations would promote everything to float32).
        # dtype != model dtype (e.g. float16 on this bfloat16 model): the MLA part (q_up, k_down, v_down,
        # latent cache, scores, v_up) runs in `dtype`; casts at the boundaries to/from the stock projections.
        self.fast = fast
        dtype = dtype or attn.q_proj.scales.dtype
        self.cdt = dtype
        self.q_proj, self.k_proj, self.o_proj = attn.q_proj, attn.k_proj, attn.o_proj
        self.q_norm, self.k_norm = attn.q_norm, attn.k_norm
        self.scale, self.r = attn.scale, mats["rank"]
        b = bits if isinstance(bits, dict) else {n: bits for n in ("k_down", "v_down", "q_up", "v_up")}
        self.k_down, self.v_down = Lin(mats["k_down"], b.get("k_down"), dtype=dtype), Lin(mats["v_down"], b.get("v_down"), dtype=dtype)
        self.q_up, self.v_up = Lin(mats["q_up"], b.get("q_up"), dtype=dtype), Lin(mats["v_up"], b.get("v_up"), dtype=dtype)
        self._freqs = mx.array(1.0 / mats["theta_rope"], dtype=mx.float32)

    @property
    def new_nbytes(self):
        return sum(m.nbytes for m in (self.k_down, self.v_down, self.q_up, self.v_up))

    def _rope(self, x, offset):  # x (..., 64) = [re 32 | im 32]; dim j pairs with j+32
        return mx.fast.rope(x, 2 * N_ROPE_PAIRS, traditional=False, base=None, scale=1.0, offset=offset,
                            freqs=self._freqs)

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        dt, r = x.dtype, self.r
        cd = self.cdt
        q = self.q_norm(self.q_proj(x).reshape(B, L, N_HEADS, HEAD_DIM)).transpose(0, 2, 1, 3).astype(cd)
        kn = self.k_norm(self.k_proj(x).reshape(B, L, N_KV, HEAD_DIM)).reshape(B, L, KV_DIM).astype(cd)
        ql = self.q_up(q)                                       # (B,16,L,r+64)
        kl = self.k_down(kn)                                    # (B,L,r+64)
        c = (kl[..., :r] + self.v_down(x.astype(cd)))[:, None]  # (B,1,L,r)
        offset = cache.offset if cache is not None else 0
        k_r = self._rope(kl[..., r:][:, None], offset)          # (B,1,L,64)
        q_c, q_r = ql[..., :r], self._rope(ql[..., r:], offset)
        if self.fast == "sdpa":
            kv = mx.concatenate([c, k_r], axis=-1)              # (B,1,L,r+64): the whole MLA cache entry
            if cache is not None:
                kv, _ = cache.update_and_fetch(kv, kv[..., :0])
            m = "causal" if (isinstance(mask, str) or (mask is None and L > 1)) else mask
            o = mx.fast.scaled_dot_product_attention(mx.concatenate([q_c, q_r], axis=-1), kv, kv[..., :r],
                                                     scale=self.scale, mask=m)
            o = self.v_up(o)
            return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1).astype(dt))
        if cache is not None:
            c, k_r = cache.update_and_fetch(c, k_r)
        T = c.shape[2]
        f32 = mx.float32
        if self.fast:
            s = (q_c @ c.swapaxes(-1, -2) + q_r @ k_r.swapaxes(-1, -2)).astype(f32) * self.scale
        else:
            s = (q_c.astype(f32) @ c.astype(f32).swapaxes(-1, -2) + q_r.astype(f32) @ k_r.astype(f32).swapaxes(-1, -2)) * self.scale
        if isinstance(mask, str) or (mask is None and L > 1):
            s = mx.where(causal_scores_mask(L, T, offset), s, mx.array(-mx.inf, f32))
        elif mask is not None:
            s = s + mask
        p = mx.softmax(s, axis=-1).astype(c.dtype)
        o = self.v_up(p @ c)                                    # (B,16,L,r) -> (B,16,L,128)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1).astype(dt))


def absorbed_f32(a, p, xn, r, freqs):
    """Absorbed MLA attention in float32 with trainable matrices p (no cache, causal).
    a = stock attention (frozen q_proj/q_norm/k_proj/k_norm/o_proj)."""
    B, L, _ = xn.shape
    f32 = mx.float32
    q = a.q_norm(a.q_proj(xn).reshape(B, L, N_HEADS, HEAD_DIM)).astype(f32).transpose(0, 2, 1, 3)
    kn = a.k_norm(a.k_proj(xn).reshape(B, L, N_KV, HEAD_DIM)).astype(f32).reshape(B, L, KV_DIM)
    ql = q @ p["q_up"].swapaxes(-1, -2)                                   # (B,16,L,r+64)
    kl = kn @ p["k_down"].T                                               # (B,L,r+64)
    c = (kl[..., :r] + xn.astype(f32) @ p["v_down"].T)[:, None]           # (B,1,L,r)

    def rope(x):
        return mx.fast.rope(x, 2 * N_ROPE_PAIRS, traditional=False, base=None, scale=1.0, offset=0, freqs=freqs)

    k_r, q_r = rope(kl[..., r:][:, None]), rope(ql[..., r:])
    s = (ql[..., :r] @ c.swapaxes(-1, -2) + q_r @ k_r.swapaxes(-1, -2)) * a.scale
    s = mx.where(causal_scores_mask(L, L, 0), s, mx.array(-mx.inf, f32))
    o = (mx.softmax(s, axis=-1) @ c) @ p["v_up"].swapaxes(-1, -2)          # (B,16,L,128)
    return a.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))



def decompressed_train(a, p, x, r, freqs, dtype=mx.float16):
    """Same attention as the absorbed form, computed per head (DeepSeek's training layout) so the
    fused SDPA can be used: key_i = [c @ q_up_i[:r] (128) ; k_rope (64)], query_i = [qn_i ; q_rope_i],
    value_i = c @ v_up_i^T (128). Uses qn_i . (c W_i) = (W_i^T qn_i) . c. Params float32, attention
    in `dtype`; returns x.dtype."""
    B, L, _ = x.shape
    f32 = mx.float32
    qn = a.q_norm(a.q_proj(x).reshape(B, L, N_HEADS, HEAD_DIM)).transpose(0, 2, 1, 3)       # (B,16,L,128)
    kn = a.k_norm(a.k_proj(x).reshape(B, L, N_KV, HEAD_DIM)).reshape(B, L, KV_DIM)
    kl = kn.astype(f32) @ p["k_down"].T                                                       # (B,L,r+64)
    c = (kl[..., :r] + x.astype(f32) @ p["v_down"].T)[:, None]                               # (B,1,L,r)

    def rope(z):
        return mx.fast.rope(z, 2 * N_ROPE_PAIRS, traditional=False, base=None, scale=1.0, offset=0, freqs=freqs)

    k_r = rope(kl[..., r:][:, None])                                                          # (B,1,L,64)
    q_r = rope(qn.astype(f32) @ p["q_up"][:, r:, :].swapaxes(-1, -2))                         # (B,16,L,64)
    k_h = c @ p["q_up"][:, :r, :]                                                             # (B,16,L,128)
    v_h = c @ p["v_up"].swapaxes(-1, -2)                                                      # (B,16,L,128)
    q = mx.concatenate([qn.astype(dtype), q_r.astype(dtype)], axis=-1)
    k = mx.concatenate([k_h, mx.broadcast_to(k_r, (B, N_HEADS, L, 2 * N_ROPE_PAIRS))], axis=-1).astype(dtype)
    o = mx.fast.scaled_dot_product_attention(q, k, v_h.astype(dtype), scale=a.scale, mask="causal")
    return a.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1).astype(x.dtype))


class MLATrain(nn.Module):
    """Training form of MLAAttention (step 5b): float32 trainable k_down / v_down / q_up / v_up,
    frozen stock projections, causal, no cache; decompressed per-head layout (decompressed_train)."""

    NAMES = ("k_down", "v_down", "q_up", "v_up")

    def __init__(self, attn, mats, dtype=mx.float16):
        super().__init__()
        self.q_proj, self.k_proj, self.o_proj = attn.q_proj, attn.k_proj, attn.o_proj
        self.q_norm, self.k_norm = attn.q_norm, attn.k_norm
        self.scale, self.r, self._dtype = attn.scale, int(mats["rank"]), dtype
        for n in self.NAMES:
            setattr(self, n, mx.array(np.asarray(mats[n], dtype=np.float32)))
        self._theta = np.asarray(mats["theta_rope"], dtype=np.float64)
        self._freqs = mx.array(1.0 / self._theta, dtype=mx.float32)

    def __call__(self, x, mask=None, cache=None):
        assert cache is None
        p = {n: getattr(self, n) for n in self.NAMES}
        return decompressed_train(self, p, x, self.r, self._freqs, self._dtype)

    def mats(self):
        """numpy float64 matrices for MLAAttention (eval / storage)."""
        out = {n: np.array(getattr(self, n), dtype=np.float64) for n in self.NAMES}
        return dict(out, theta_rope=self._theta, rank=self.r)


def load_mla_weights(path):
    """mla_weights.safetensors (recover_layerwise / distill) -> per-layer mats dicts, metadata."""
    w, meta = mx.load(str(path), return_metadata=True)
    r = int(meta["rank"])
    n = 1 + max(int(k.split(".")[2]) for k in w)
    pre = "model.layers.{}.self_attn."
    mats = [{**{k: np.array(w[pre.format(i) + k].astype(mx.float32), dtype=np.float64) for k in MLATrain.NAMES},
             "theta_rope": np.array(w[pre.format(i) + "theta_rope"], dtype=np.float64), "rank": r} for i in range(n)]
    return mats, meta


def save_mla_weights(path, mats, meta, dtype=mx.float16):
    w = {}
    for i, m in enumerate(mats):
        for k in MLATrain.NAMES:
            w[f"model.layers.{i}.self_attn.{k}"] = mx.array(np.asarray(m[k], dtype=np.float32)).astype(dtype)
        w[f"model.layers.{i}.self_attn.theta_rope"] = mx.array(np.asarray(m["theta_rope"], dtype=np.float32))
    mx.save_safetensors(str(path), w, metadata={k: str(v) for k, v in meta.items()})


def dense_weight(lin) -> np.ndarray:
    """Float64 weight (out, in) of a (possibly quantized) mlx Linear."""
    if hasattr(lin, "scales"):
        w = mx.dequantize(lin.weight, lin.scales, lin.biases, group_size=lin.group_size, bits=lin.bits)
    else:
        w = lin.weight
    return np.array(w.astype(mx.float32), dtype=np.float64)


def load_rotations(path):
    d = np.load(path)
    n = sum(1 for k in d.files if k.startswith("rot"))
    return [(d[f"rot{i}"], d[f"theta{i}"]) for i in range(n)], int(d["freqfold"])
