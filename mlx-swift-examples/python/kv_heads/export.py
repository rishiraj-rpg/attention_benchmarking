"""Export a reduced-KV model as a complete, self-contained MLX model folder (for the iPhone app).

Copies the stock mlx-community/Qwen3-1.7B-4bit snapshot (config, tokenizer, weights), replaces the
28 layers' q/k/v/o projections (weight/scales/biases, 4-bit group 64) with the fused distilled ones
from attn_weights.safetensors, and sets num_key_value_heads in config.json. Everything else (MLP,
norms, embeddings, quantization config) is copied unchanged.

Check: loads the folder with stock mlx_lm.load and with our load_own.load, and compares logits on
test-workload threads against the model as evaluated (stock + attention swap, eval_quality.load_attn);
they must be identical. Also a greedy reply per thread (no <think> leak).

Writes models/kv_heads/export/<name>/ (gitignored; refuses to overwrite) and
results/kv_heads/export/<timestamp>/NOTES.md.
Usage (repo root): python/.venv/bin/python python/kv_heads/export.py [--weights PATH] [--n-kv 4]
"""

import argparse
import json
import platform
import shutil
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx_lm
from huggingface_hub import snapshot_download

import convert  # sets sys.path to python/
from check_equivalence import git_info, prompt_ids
from distill_lora import PROJ, Modes
from eval_quality import load_attn
from load_own import DEFAULT_MODEL, load as load_own
from recover_layerwise import MODEL_BASE, ROOT, WORKLOAD
from validate import eos_ids_for

OUT_RESULTS = ROOT / "results" / "kv_heads" / "export"
CHECK_THREADS = ["b128_00", "b512_00", "b1024_00", "b2048_00", "b4096_00"]


def logits(model, ids):
    out = model(mx.array(ids)[None])[0, -1].astype(mx.float32)
    mx.eval(out)
    return out


def greedy(model, tok, ids, eos_ids, n=40):
    cache = mlx_lm.models.cache.make_prompt_cache(model)
    y = model(mx.array(ids)[None], cache=cache)[0, -1].argmax()
    out = []
    for _ in range(n):
        t = y.item()
        if t in eos_ids:
            break
        out.append(t)
        y = model(mx.array([[t]]), cache=cache)[0, -1].argmax()
    return tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kv", type=int, default=4, choices=[4, 2, 1])
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--name")
    args = ap.parse_args()
    n = args.n_kv
    weights = (args.weights or sorted((MODEL_BASE / f"gqa{n}_distill_long").glob("*/attn_weights.safetensors"))[-1]).resolve()
    name = args.name or f"Qwen3-1.7B-4bit-GQA{n}-distilled"
    out = MODEL_BASE / "export" / name
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")

    src = Path(snapshot_download(DEFAULT_MODEL, local_files_only=True))
    out.mkdir(parents=True)
    for f in src.iterdir():
        if f.name not in ("config.json", "model.safetensors", "model.safetensors.index.json"):
            shutil.copy(f.resolve(), out / f.name)

    cfg = json.loads((src / "config.json").read_text())
    assert cfg["num_key_value_heads"] == 8
    cfg["num_key_value_heads"] = n
    (out / "config.json").write_text(json.dumps(cfg, indent=4))

    base, meta = mx.load(str(src / "model.safetensors"), return_metadata=True)
    new = mx.load(str(weights))
    replaced = 0
    for k, v in new.items():
        assert k in base, k
        base[k] = v
        replaced += 1
    assert replaced == cfg["num_hidden_layers"] * len(PROJ) * 3
    mx.save_safetensors(str(out / "model.safetensors"), base, metadata=meta)
    total = sum(v.nbytes for v in base.values())
    index = {"metadata": {"total_size": total}, "weight_map": {k: "model.safetensors" for k in sorted(base)}}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=4))
    del base, new
    size_mb = sum(f.stat().st_size for f in out.iterdir()) / 2**20
    print(f"wrote {out.relative_to(ROOT)} ({size_mb:.0f} MB), {replaced} tensors replaced")

    # --- check: exported folder == evaluated model ---
    work = json.loads(WORKLOAD.read_text())
    threads = {t["id"]: t for t in work["threads"]}
    ref, tok, config = convert.load_reduced(8)
    eos_ids = eos_ids_for(tok, config)
    modes = Modes(ref)
    modes.add("GQA-8", 8, [{p: getattr(l.self_attn, p) for p in PROJ} for l in ref.layers])
    modes.add("red", n, load_attn(weights, ref))
    modes.use("red")
    prompts = {i: prompt_ids(tok, work["system_prompt"], threads[i]["thread"]) for i in CHECK_THREADS}
    ref_logits = {i: logits(ref, p) for i, p in prompts.items()}
    del ref, modes
    mx.clear_cache()

    rows = []
    for loader_name, loader in (("mlx_lm.load (stock)", lambda: mlx_lm.load(str(out))[0]),
                                ("load_own.load (owned)", lambda: load_own(str(out))[0])):
        m = loader()
        heads = m.layers[0].self_attn.n_kv_heads
        for i, p in prompts.items():
            d = mx.abs(logits(m, p) - ref_logits[i]).max().item()
            rows.append((loader_name, i, len(p), heads, d))
            print(f"{loader_name} {i}: {len(p)} tokens, n_kv_heads {heads}, max |logit diff| {d:.2e}")
        if loader_name.startswith("mlx_lm"):
            replies = {i: greedy(m, tok, p, eos_ids) for i, p in prompts.items()}
        del m
        mx.clear_cache()
    ok = all(r[3] == n and r[4] == 0.0 for r in rows)
    leaks = [i for i, r in replies.items() if "<think>" in r or "</think>" in r]
    print(f"identical: {ok}; think leaks: {leaks or 'none'}")

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    res = OUT_RESULTS / stamp
    res.mkdir(parents=True, exist_ok=False)
    commit, dirty = git_info()
    (res / "NOTES.md").write_text("\n".join([
        f"# KV-head reduction: export of {name} ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/kv_heads/export.py --n-kv {n}"
        f"{' --weights ' + str(args.weights) if args.weights else ''}`",
        f"- Output folder (gitignored): `{out.relative_to(ROOT)}` ({size_mb:.0f} MB)",
        f"- Source: stock `{DEFAULT_MODEL}` snapshot + attention weights `{weights.relative_to(ROOT)}`; "
        f"{replaced} tensors replaced (q/k/v/o weight/scales/biases x 28 layers); config num_key_value_heads 8 -> {n}; "
        "tokenizer and all other weights copied unchanged",
        f"- mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}", "",
        "## Check: exported folder vs the evaluated model (stock + attention swap)", "",
        "Last-position logits on test-workload threads.", "",
        "| Loader | Thread | Prompt tokens | n_kv_heads | max abs logit diff |", "|---|---|---|---|---|",
        *[f"| {a} | {b} | {c} | {h} | {d:.2e} |" for a, b, c, h, d in rows], "",
        f"Identical: **{ok}**. Greedy replies (40 tokens, mlx_lm.load), think leaks: {leaks or 'none'}:", "",
        *[f"- {i}: {r!r}" for i, r in replies.items()], "",
    ]))
    print(f"-> {res.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
