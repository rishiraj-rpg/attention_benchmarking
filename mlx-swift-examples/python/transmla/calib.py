"""Step 1: calibration pass A for TransMLA (see README.md / results/transmla/PLAN.md).

Runs stock GQA-8 (owned Qwen3 copy, 4-bit) over DailyDialog *train* chunks and, for every layer,
accumulates the covariance of the **normed, pre-RoPE keys** k_norm(k_proj(input_layernorm(x))).
That is our Qwen3 adaptation: the authors hook the raw k_proj output, since their models have no
k_norm. The 8 heads x 64 frequencies give 512 channels (c = h*64 + l). Real (dims 0..63) and
imag (64..127) halves count as separate samples, as in the authors' joint_complex_pca. So
H = sum over tokens and halves of x x^T, a 512x512 matrix per layer. Every FreqFold group
covariance used later (rorope.group_pca) is a sub-block. Only covariances are stored, never
activations.

Data: the same DailyDialog train construction as kv_heads (`train_chunks`: system prompt +
dialogs as chat turns, with train dialogs identical to test-workload dialogs dropped), cut into
--chunk-token chunks. The first --chunks chunks are used (default 128 x 256 = 32,768 tokens,
the same size as the authors' default 128 x 256 WikiText-2).

Checks reported: tokens seen, covariance symmetry, and per layer the fraction of key energy
that 64 RoPE dims (collapse 2) capture with RoRoPE at FreqFold 2/4/8, vs no rotation (top 32
(head, freq) channels). Energy is only a proxy; step 3 measures KL vs GQA-8.

Outputs:
  results/transmla/calib/<timestamp>/  NOTES.md, energy.csv, data_ids.json
  models/transmla/calib/<timestamp>/passA_key_cov.npz   (28 x 512x512 float64, gitignored)

Usage (repo root):
  python/.venv/bin/python python/transmla/calib.py
"""

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kv_heads"))
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402

import load_own  # noqa: E402
from check_equivalence import git_info  # noqa: E402
from make_workloads import load_system_prompt  # noqa: E402
from recover_layerwise import train_chunks  # noqa: E402
import rorope  # noqa: E402

ROOT = HERE.parents[1]
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "transmla" / "calib"
MODEL_BASE = ROOT / "models" / "transmla" / "calib"
FREQFOLDS = (2, 4, 8)
COLLAPSE = 2


def normed_keys(attn, xn):
    """k_norm(k_proj(xn)) per head, pre-RoPE: (B, L, 8, 128), float32."""
    B, L, _ = xn.shape
    k = attn.k_proj(xn).reshape(B, L, attn.n_kv_heads, -1)
    return attn.k_norm(k).astype(mx.float32)


def half_samples(k):
    """(B, L, 8, 128) -> (2*B*L, 512): real half and imag half as separate samples,
    channel index h*64 + l."""
    B, L, H, D = k.shape
    re, im = k[..., : D // 2], k[..., D // 2:]
    return mx.concatenate([re.reshape(B * L, H * D // 2), im.reshape(B * L, H * D // 2)], axis=0)


def collect(model, chunks, batch):
    """Run the stock model batch by batch, layer by layer; accumulate per-layer key covariance."""
    n_layers = len(model.layers)
    H = [np.zeros((512, 512), dtype=np.float64) for _ in range(n_layers)]
    n_tok = 0
    for i in range(0, chunks.shape[0], batch):
        x = model.model.embed_tokens(chunks[i:i + batch])
        for li, layer in enumerate(model.layers):
            xn = layer.input_layernorm(x)
            S = half_samples(normed_keys(layer.self_attn, xn))
            G = S.T @ S  # float32 on GPU; summed in float64 on CPU across batches
            x = layer(x, mask="causal")
            mx.eval(G, x)
            H[li] += np.array(G, dtype=np.float64)
        n_tok += chunks[i:i + batch].size
    return H, n_tok


def pass_b(model, stock_attns, rotations, chunks, batch):
    """Step 4 calibration pass B, on the partial-RoPE model (the attention modules installed in
    `model` are used for the forward). Layer-outer: all chunks' hidden states are kept (128 x 256 x
    2048 float16 = 134 MB), so only one layer's statistics live at a time. Yields (layer, G) with
    G = sum over tokens of x x^T, x = [k_nope (960 rotated NoPE key dims); v (1024)], float64.
    Keys: rotated normed pre-RoPE keys (NoPE components get no RoPE anyway); values: v_proj."""
    import mla
    xs = [model.model.embed_tokens(chunks[i:i + batch]) for i in range(0, chunks.shape[0], batch)]
    mx.eval(xs)
    nope = mx.array(mla.NOPE_IDX)
    for li, layer in enumerate(model.layers):
        attn = stock_attns[li]
        A = mx.array(mla.rot_full(rotations[li][0]), dtype=mx.float32)
        G, new = np.zeros((mla.N_NOPE + mla.KV_DIM,) * 2), []
        for xb in xs:
            xn = layer.input_layernorm(xb)
            k = (normed_keys(attn, xn).reshape(-1, mla.KV_DIM) @ A)[:, nope]
            v = attn.v_proj(xn).reshape(-1, mla.KV_DIM).astype(mx.float32)
            X = mx.concatenate([k, v], axis=1)
            g = X.T @ X
            y = layer(xb, mask="causal")
            mx.eval(g, y)
            G += np.array(g, dtype=np.float64)
            new.append(y)
        xs = new
        yield li, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seqs", type=int, default=64, help="DailyDialog sequences to build (enough for --chunks)")
    ap.add_argument("--dialogs-per-seq", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir, model_dir = OUT_BASE / stamp, MODEL_BASE / stamp
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
    model_dir.mkdir(parents=True, exist_ok=False)

    t0 = time.time()
    model, tok = load_own.load()
    work = json.loads(WORKLOAD.read_text())
    chunks, info = train_chunks(tok, load_system_prompt(), work, args.seqs, args.dialogs_per_seq,
                                args.chunk, seed=args.seed)
    if chunks.shape[0] < args.chunks:
        raise SystemExit(f"only {chunks.shape[0]} chunks of {args.chunk}; raise --seqs")
    chunks = chunks[: args.chunks]
    info["n_chunks_used"] = args.chunks
    (out_dir / "data_ids.json").write_text(json.dumps(info, indent=1))
    t_load = time.time() - t0

    t1 = time.time()
    H, n_tok = collect(model, chunks, args.batch)
    t_collect = time.time() - t1

    np.savez_compressed(model_dir / "passA_key_cov.npz", **{f"layer{i}": h for i, h in enumerate(H)},
                        n_tokens=n_tok, chunk=args.chunk, n_chunks=args.chunks, collapse=COLLAPSE)

    # ---------- checks ----------
    rows, asym = [], 0.0
    for li, h in enumerate(H):
        asym = max(asym, float(np.abs(h - h.T).max() / np.abs(h).max()))
        row = {"layer": li, "trace_per_sample": float(np.trace(h) / (2 * n_tok)),
               "naive_top32": rorope.naive_energy(h)}
        for M in FREQFOLDS:
            row[f"rorope_ff{M}"] = rorope.rope_energy(h, M, COLLAPSE)
        rows.append(row)
    # eigenvector sanity on one group: orthonormal and trace-preserving
    ch, w, V = rorope.group_pca(H[0], 4, COLLAPSE)[0]
    ortho_err = float(np.abs(V.T @ V - np.eye(V.shape[0])).max())
    trace_err = float(abs(w.sum() - np.trace(H[0][np.ix_(ch, ch)])) / np.trace(H[0][np.ix_(ch, ch)]))

    with open(out_dir / "energy.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})

    def mean(k):
        return float(np.mean([r[k] for r in rows]))

    def mn(k):
        return float(np.min([r[k] for r in rows]))

    commit, dirty = git_info()
    lines = [
        f"# Calibration pass A ({stamp})", "",
        f"- git {commit}{' (dirty)' if dirty else ''}, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, "
        f"{platform.machine()}",
        f"- args: {vars(args)}",
        f"- data: DailyDialog train, {args.chunks} x {args.chunk} = {n_tok} tokens; "
        f"{info['dropped_as_test_duplicates']} train dialogs dropped as test-workload duplicates",
        f"- keys: k_norm(k_proj(input_layernorm(x))), pre-RoPE (Qwen3 adaptation; authors use raw k_proj)",
        f"- covariance: {len(H)} layers x 512x512 float64 -> `{model_dir.relative_to(ROOT)}/passA_key_cov.npz`",
        f"- time: load+data {t_load:.0f} s, collect {t_collect:.0f} s", "",
        "## Checks",
        f"- max relative asymmetry |H-Hᵀ|/|H|: {asym:.2e}",
        f"- layer 0, FreqFold 4 group 0: eigvec orthonormality err {ortho_err:.2e}, eigval-sum vs trace rel err {trace_err:.2e}",
        "", "## Key energy kept by 64 RoPE dims (collapse 2), fraction of total key energy", "",
        "| | mean over layers | min layer |", "|---|---|---|",
        f"| no rotation, top-32 (head, freq) channels | {mean('naive_top32'):.3f} | {mn('naive_top32'):.3f} |",
    ]
    for M in FREQFOLDS:
        lines.append(f"| RoRoPE FreqFold {M} | {mean(f'rorope_ff{M}'):.3f} | {mn(f'rorope_ff{M}'):.3f} |")
    lines += ["", "Per layer: `energy.csv`. Energy ignores FreqFold's frequency-approximation error "
              "(nearby frequencies treated as equal), so a higher FreqFold always looks better here; "
              "step 3 decides by KL vs GQA-8."]
    (out_dir / "NOTES.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nresults: {out_dir}")


if __name__ == "__main__":
    main()
