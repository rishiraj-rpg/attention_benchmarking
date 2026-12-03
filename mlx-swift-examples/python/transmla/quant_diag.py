"""Step 4 diagnostic: which new MLA matrix breaks under 4-bit storage (see results/transmla/LOG.md).

Rebuilds the rank-r MLA model from a `--stage mla` run (pass-B covariances + step-3 rotations) and
scores variants vs GQA-8 on the same validation set: all float16; 4-bit on exactly one of
k_down / v_down / q_up / v_up; all four at 8-bit. Also reports how outlier-heavy the inputs of
q_up / k_down are (per-dim RMS of q_norm / k_norm outputs on the validation set, max / median).

Outputs: results/transmla/quant/<timestamp>/  eval.json, NOTES.md
Usage: python/.venv/bin/python python/transmla/quant_diag.py [--mla models/transmla/mla/<ts>] [--rank 512]
"""

import argparse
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
from diagnose import make_sequences  # noqa: E402
import mla  # noqa: E402
import importlib.util  # noqa: E402

# transmla/convert.py under another name: `convert` is kv_heads/convert.py (imported by diagnose)
_spec = importlib.util.spec_from_file_location("transmla_convert", HERE / "convert.py")
tconv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tconv)
ROOT, WORKLOAD, Swapper, score = tconv.ROOT, tconv.WORKLOAD, tconv.Swapper, tconv.score

NAMES = ("k_down", "v_down", "q_up", "v_up")


def input_outliers(model, seqs):
    """Per-dim RMS over tokens of q_norm / k_norm outputs, per layer: max/median ratio."""
    acc = [[np.zeros(128), np.zeros(128)] for _ in model.layers]
    n = 0
    for s in seqs[:4]:
        x = model.model.embed_tokens(mx.array(s["ids"])[None])
        for li, layer in enumerate(model.layers):
            a = layer.self_attn
            xn = layer.input_layernorm(x)
            B, L, _ = xn.shape
            q = a.q_norm(a.q_proj(xn).reshape(B, L, 16, 128)).astype(mx.float32)
            k = a.k_norm(a.k_proj(xn).reshape(B, L, 8, 128)).astype(mx.float32)
            qs, ks = (q * q).sum((0, 1, 2)), (k * k).sum((0, 1, 2))
            x = layer(x, mask="causal")
            mx.eval(qs, ks, x)
            acc[li][0] += np.array(qs)
            acc[li][1] += np.array(ks)
        n += len(s["ids"])
    out = []
    for qs, ks in acc:
        qr, kr = np.sqrt(qs / n), np.sqrt(ks / n)
        out.append({"q_max_over_median": float(qr.max() / np.median(qr)), "k_max_over_median": float(kr.max() / np.median(kr))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mla", type=Path, help="models/transmla/mla/<ts> (default: latest)")
    ap.add_argument("--rank", type=int, default=512)
    args = ap.parse_args()
    mdir = args.mla or sorted((ROOT / "models" / "transmla" / "mla").iterdir())[-1]
    cov = np.load(mdir / "passB_kv_cov.npz")
    rots, M = mla.load_rotations(ROOT / str(cov["rotations"]))

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = ROOT / "results" / "transmla" / "quant" / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    t0 = time.time()
    model, tok = load_own.load()
    sw = Swapper(model)
    work = json.loads(WORKLOAD.read_text())
    seqs = make_sequences(tok, work["system_prompt"], 16, 4, None)
    outl = input_outliers(model, seqs)

    basis = []
    for li in range(len(rots)):
        alpha, w, V, _ = mla.kv_pca(cov[f"layer{li}"].astype(np.float64))
        basis.append((alpha, V[:, :args.rank].copy()))
    W_V = [mla.dense_weight(a.v_proj) for a in sw.stock]
    mats = [mla.build_mla(rot, th, V, al, wv, args.rank) for (rot, th), (al, V), wv in zip(rots, basis, W_V)]
    del W_V, basis

    variants = {"fp16": None, **{f"q4_{n}_only": {n: 4} for n in NAMES}, "q8_all": 8}
    res = {}
    for name, bits in variants.items():
        tv = time.time()
        attns = [mla.MLAAttention(a, m, bits) for a, m in zip(sw.stock, mats)]
        out = score(sw, seqs, {name: (attns, None)})
        res["gqa8"], res[name] = out["gqa8"], out[name]
        del attns
        mx.clear_cache()
        print(f"{name:14s} KL {res[name]['kl']:.4f}  top1 {res[name]['top1_agree']:.3f}  ppl {res[name]['ppl']:.1f}  ({time.time() - tv:.0f} s)", flush=True)

    (out_dir / "eval.json").write_text(json.dumps({"mla_run": str(mdir.relative_to(ROOT)), "rank": args.rank,
                                                   "configs": res, "input_outliers": outl}, indent=1))
    commit, dirty = git_info()
    qm = [o["q_max_over_median"] for o in outl]
    km = [o["k_max_over_median"] for o in outl]
    lines = [f"# 4-bit diagnostic, rank {args.rank} ({stamp})", "",
             f"- git {commit}{' (dirty)' if dirty else ''}, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.machine()}",
             f"- MLA built from `{mdir.relative_to(ROOT)}` (same as `--stage mla`); eval as in convert.py (16 seqs, KL vs GQA-8); "
             f"4-bit/8-bit = MLX affine, group 64", f"- time {time.time() - t0:.0f} s", "",
             "| new matrices | KL vs GQA-8 | top-1 agree | PPL |", "|---|---|---|---|"]
    for n, r in res.items():
        if n != "gqa8":
            lines.append(f"| {n} | {r['kl']:.4f} | {r['top1_agree']:.3f} | {r['ppl']:.1f} |")
    lines += ["", "Inputs of q_up / k_down (q_norm / k_norm outputs), per-dim RMS max/median over 128 dims: "
              f"q median over layers {np.median(qm):.1f} (max {max(qm):.1f}), k median {np.median(km):.1f} (max {max(km):.1f})."]
    (out_dir / "NOTES.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"results: {out_dir}")


if __name__ == "__main__":
    main()
