"""Check that the owned Qwen3 (qwen3_own.py) is output-identical to stock mlx-lm.

For one thread per length (short / medium / long) from workloads/dailydialog_buckets.json,
built into a prompt exactly like the app does (system prompt + Them/Me chat turns,
enable_thinking=False):
  1. Prefill logits at every prompt position: max |stock - owned|.
  2. 60 greedy tokens with a KV cache (EOS ignored, like the benchmark): tokens must be
     identical; per-step logit diff is also recorded (exercises the cache path).
  3. No "<think>" in the generated reply text.
PASS if every max |Δlogit| <= 1e-5 and all tokens match.

Only ONE model is in memory at a time (an 8 GB Mac runs out of GPU memory otherwise): the stock
pass saves its outputs to a temporary cache dir, the model is freed, then the owned pass
compares against the saved outputs in chunks of positions.

Writes results/phaseA/equivalence_mac/<timestamp>/{results.json, NOTES.md}; refuses to
overwrite an existing folder. The temporary cache dir is deleted at the end.

Usage: python/.venv/bin/python python/check_equivalence.py [--cache-dir DIR]
"""

import argparse
import gc
import json
import platform
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache

import load_own

ROOT = Path(__file__).resolve().parent.parent
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "phaseA" / "equivalence_mac"
BUCKETS = [128, 1024, 4096]  # short / medium / long
GEN_TOKENS = 60
TOL = 1e-5
CHUNK = 512  # positions compared at a time


def chat_turns(thread):
    """Same as ReplyGenerator.chatTurns in the app: Them -> user, Me -> assistant,
    unlabeled lines continue the current turn, consecutive same-speaker lines merge."""
    turns = []  # [is_me, text]
    for raw in thread.splitlines():
        line = raw.strip()
        if not line:
            continue
        is_me, text = None, line
        for prefix, me in (("me:", True), ("them:", False)):
            if line.lower().startswith(prefix):
                is_me, text = me, line[len(prefix):].strip()
        speaker = is_me if is_me is not None else (turns[-1][0] if turns else False)
        if turns and turns[-1][0] == speaker:
            turns[-1][1] += "\n" + text
        else:
            turns.append([speaker, text])
    return [{"role": "assistant" if me else "user", "content": t} for me, t in turns]


def prompt_ids(tokenizer, system_prompt, thread):
    messages = [{"role": "system", "content": system_prompt}] + chat_turns(thread)
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False
    )


def run_model(model, ids):
    """Full prefill logits (every position) and GEN_TOKENS greedy steps with a KV cache."""
    prefill = model(mx.array([ids]))[0]  # [L, vocab]
    mx.eval(prefill)

    cache = make_prompt_cache(model)
    logits = model(mx.array([ids]), cache=cache)[:, -1, :]
    tokens, steps = [], []
    for _ in range(GEN_TOKENS):
        tok = mx.argmax(logits, axis=-1)
        mx.eval(tok, logits)
        tokens.append(tok.item())
        steps.append(logits[0])
        logits = model(tok[:, None], cache=cache)[:, -1, :]
    steps = mx.stack(steps)  # [GEN_TOKENS, vocab]
    mx.eval(steps)
    return prefill, tokens, steps


def chunked_max_abs_diff(a, b):
    """max |a - b| over [N, vocab] tensors, CHUNK rows at a time in fp32."""
    m = 0.0
    for i in range(0, a.shape[0], CHUNK):
        d = mx.abs(a[i:i + CHUNK].astype(mx.float32) - b[i:i + CHUNK].astype(mx.float32)).max()
        m = max(m, d.item())
    return m


def free(model):
    del model
    gc.collect()
    mx.clear_cache()


def git_info():
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "--short", "HEAD"), bool(run("status", "--porcelain"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", help="temporary dir for stock outputs (default: system temp)")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = OUT_BASE / stamp
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
    cache_dir = Path(args.cache_dir or tempfile.mkdtemp(prefix="equiv_cache_")) / stamp
    cache_dir.mkdir(parents=True, exist_ok=False)

    work = json.loads(WORKLOAD.read_text())
    threads = [next(t for t in work["threads"] if t["bucket"] == b) for b in BUCKETS]

    # ---- Pass 1: stock model, save outputs, free it ----
    stock, tokenizer = mlx_lm.load(work["model"])
    all_ids = {}
    for t in threads:
        ids = prompt_ids(tokenizer, work["system_prompt"], t["thread"])
        all_ids[t["id"]] = ids
        prefill, tokens, steps = run_model(stock, ids)
        mx.save_safetensors(str(cache_dir / f"{t['id']}.safetensors"),
                            {"prefill": prefill, "steps": steps})
        (cache_dir / f"{t['id']}.tokens.json").write_text(json.dumps(tokens))
        del prefill, steps
        mx.clear_cache()
        print(f"stock  {t['id']}: {len(ids)} prompt tokens saved")
    free(stock)

    # ---- Pass 2: owned model, compare against saved stock outputs ----
    own, _ = load_own.load(work["model"])
    assert type(own).__module__ == "qwen3_own", type(own).__module__

    rows = []
    for t in threads:
        ids = all_ids[t["id"]]
        prefill_b, tok_b, steps_b = run_model(own, ids)
        saved = mx.load(str(cache_dir / f"{t['id']}.safetensors"))
        tok_a = json.loads((cache_dir / f"{t['id']}.tokens.json").read_text())

        prefill_diff = chunked_max_abs_diff(saved["prefill"], prefill_b)
        last_diff = chunked_max_abs_diff(saved["prefill"][-1:], prefill_b[-1:])
        decode_diff = chunked_max_abs_diff(saved["steps"], steps_b)
        first_mismatch = next((i for i, (x, y) in enumerate(zip(tok_a, tok_b)) if x != y), None)
        del saved, prefill_b, steps_b
        mx.clear_cache()

        text = tokenizer.decode(tok_b)
        rows.append({
            "id": t["id"], "bucket": t["bucket"], "prompt_tokens": len(ids),
            "prefill_max_abs_logit_diff": prefill_diff,
            "last_pos_max_abs_logit_diff": last_diff,
            "decode_max_abs_logit_diff": decode_diff,
            "tokens_identical": tok_a == tok_b,
            "first_token_mismatch": first_mismatch,
            "think_in_output": "<think>" in text,
            "reply": text.split("<|im_end|>")[0].strip(),
        })
        r = rows[-1]
        print(f"owned  {r['id']}: prefill Δ {prefill_diff:.2e} | decode Δ {decode_diff:.2e} | "
              f"tokens identical {r['tokens_identical']} | <think> {r['think_in_output']}")
        print(f"    reply: {r['reply']!r}")
    free(own)
    shutil.rmtree(cache_dir)

    passed = all(
        r["tokens_identical"] and not r["think_in_output"]
        and max(r["prefill_max_abs_logit_diff"], r["decode_max_abs_logit_diff"]) <= TOL
        for r in rows
    )
    commit, dirty = git_info()
    meta = {
        "timestamp": stamp, "model": work["model"], "workload": str(WORKLOAD.relative_to(ROOT)),
        "buckets": BUCKETS, "gen_tokens": GEN_TOKENS, "tolerance": TOL,
        "mlx": mx.__version__, "mlx_lm": mlx_lm.__version__,
        "machine": platform.platform(), "git_commit": commit, "git_dirty": dirty,
        "pass": passed,
    }
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "threads": rows}, indent=2))

    lines = [
        f"# Mac equivalence check: stock mlx-lm vs owned qwen3_own.py ({stamp})",
        "",
        f"**Result: {'PASS' if passed else 'FAIL'}** (tolerance max |Δlogit| ≤ {TOL} at every "
        f"prefill position and decode step, {GEN_TOKENS} greedy tokens identical, no `<think>`)",
        "",
        "- Command: `python/.venv/bin/python python/check_equivalence.py`",
        f"- Model: `{work['model']}` (4-bit, group 64), mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}; machine: {platform.platform()}",
        f"- Threads: first thread of buckets {BUCKETS}, prompt built like the app, thinking off",
        "- Models run one at a time (stock outputs saved to a temp dir, then compared with the "
        "owned model in chunks of 512 positions). A first attempt with both models and full fp32 "
        "logits in memory at once ran out of GPU memory on the 4096-token thread (8 GB Mac).",
        "",
        "| thread | prompt tok | prefill max Δ (all positions) | last-pos max Δ | decode max Δ | tokens identical | `<think>` |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['prompt_tokens']} | {r['prefill_max_abs_logit_diff']:.2e} | "
            f"{r['last_pos_max_abs_logit_diff']:.2e} | {r['decode_max_abs_logit_diff']:.2e} | "
            f"{r['tokens_identical']} | {r['think_in_output']} |")
    lines += ["", "Greedy replies (owned model, 60 tokens, EOS ignored; text up to first `<|im_end|>`):", ""]
    lines += [f"- {r['id']}: {r['reply']!r}" for r in rows]
    lines += ["", "## Observations", "", "_(fill in)_", ""]
    (out_dir / "NOTES.md").write_text("\n".join(lines))

    print(f"\n{'PASS' if passed else 'FAIL'} -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
