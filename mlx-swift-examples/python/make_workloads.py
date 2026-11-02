"""Build token-length-bucketed test threads from DailyDialog for the reply benchmark.

Each thread is a `Them:` / `Me:` chat (the format `ReplyGenerator.chatTurns(from:)` parses)
that ends on a `Them:` turn; the real next `Me:` message is kept as `reference`.
`prompt_tokens` is the full prompt the app builds: system prompt + chat turns, Qwen3 chat
template with `enable_thinking=False` and the generation prompt.

Usage: python/.venv/bin/python python/make_workloads.py
"""

import argparse
import json
import random
import re
import textwrap
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
SWIFT_SOURCE = REPO_ROOT / "Applications/LLMEval/ViewModels/LLMEvaluator.swift"
DEFAULT_OUT = REPO_ROOT / "workloads/dailydialog_buckets.json"
# Copy bundled into the app (LLMEval target membership is set once in Xcode)
APP_COPY = REPO_ROOT / "Applications/LLMEval/workloads/dailydialog_buckets.json"

BUCKETS = [128, 256, 512, 1024, 2048, 4096]
TOLERANCE = 0.10


def load_system_prompt() -> str:
    """Read `ReplyGenerator.systemPrompt` from the Swift source so the two never drift."""
    source = SWIFT_SOURCE.read_text()
    match = re.search(r'static let systemPrompt = """\n(.*?)\n\s*"""', source, re.S)
    if not match:
        raise RuntimeError(f"systemPrompt not found in {SWIFT_SOURCE}")
    return textwrap.dedent(match.group(1))


def load_dialogs(split: str) -> list:
    path = hf_hub_download(
        "li2017dailydialog/daily_dialog",
        f"default/{split}/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    return [[clean(u) for u in d] for d in pd.read_parquet(path).dialog]


def clean(text: str) -> str:
    """Undo DailyDialog's tokenized spacing ("you ' re" -> "you're", "fine ." -> "fine.")."""
    text = " ".join(text.replace("’", "'").split())
    text = re.sub(r" ([.,!?;:%)])", r"\1", text)
    text = re.sub(r"([($]) ", r"\1", text)
    text = re.sub(r"(\w) ' (s|t|re|ve|ll|d|m)\b", r"\1'\2", text)
    text = re.sub(r"(\w) n't\b", r"\1n't", text)
    return text


def flatten(dialogs: list) -> list:
    """Concatenate dialogs into one alternating (is_me, text) list. Speakers keep alternating
    across dialog boundaries so the app never merges two turns into one."""
    turns = []
    for dialog in dialogs:
        for utterance in dialog:
            is_me = len(turns) % 2 == 1
            turns.append((is_me, utterance))
    return turns


def prompt_tokens(tokenizer, system_prompt: str, turns: list) -> int:
    messages = [{"role": "system", "content": system_prompt}] + [
        {"role": "assistant" if is_me else "user", "content": text} for is_me, text in turns
    ]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, tokenize=True
    )
    return len(ids)


def build_thread(tokenizer, system_prompt, dialogs, order, start, target):
    """Starting at order[start], take consecutive dialogs and cut at the `Them:` turn whose
    prompt length is closest to `target`. Returns (thread, dialogs used) or None."""
    lo, hi = target * (1 - TOLERANCE), target * (1 + TOLERANCE)
    used = []
    best = None
    for idx in order[start:]:
        used.append(idx)
        turns = flatten([dialogs[i] for i in used])
        # Cut points: turns[:k] ends on Them (index k-1 even), turns[k] is the Me reference.
        # Only cut points inside the newest dialog are new; earlier ones were already checked.
        first_new = len(turns) - len(dialogs[idx])
        for k in range(max(first_new, 1), len(turns)):
            if (k - 1) % 2 != 0:
                continue
            n = prompt_tokens(tokenizer, system_prompt, turns[:k])
            if lo <= n <= hi and (best is None or abs(n - target) < abs(best[0] - target)):
                best = (n, turns[:k], turns[k][1], list(used))
            if n > hi:
                break
        if prompt_tokens(tokenizer, system_prompt, turns) > hi:
            break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-bucket", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    system_prompt = load_system_prompt()
    dialogs = load_dialogs(args.split)

    threads = []
    for bucket in BUCKETS:
        # Fresh shuffle per bucket; threads within a bucket never share a dialog.
        order = list(range(len(dialogs)))
        random.Random(args.seed * 1000 + bucket).shuffle(order)
        start = 0
        made = 0
        while made < args.per_bucket and start < len(order):
            result = build_thread(tokenizer, system_prompt, dialogs, order, start, bucket)
            if result is None:
                start += 1
                continue
            n, turns, reference, used = result
            threads.append(
                {
                    "id": f"b{bucket}_{made:02d}",
                    "bucket": bucket,
                    "prompt_tokens": n,
                    "thread": "\n".join(f"{'Me' if me else 'Them'}: {t}" for me, t in turns),
                    "reference": reference,
                    "source_dialog_ids": used,
                }
            )
            made += 1
            start += len(used)
        if made < args.per_bucket:
            raise RuntimeError(f"only {made}/{args.per_bucket} threads for bucket {bucket}")

        counts = [t["prompt_tokens"] for t in threads if t["bucket"] == bucket]
        turns = [t["thread"].count("\n") + 1 for t in threads if t["bucket"] == bucket]
        print(
            f"bucket {bucket:5d}: {len(counts)} threads, tokens {min(counts)}-{max(counts)}, "
            f"turns {min(turns)}-{max(turns)}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "split": args.split,
        "seed": args.seed,
        "tolerance": TOLERANCE,
        "buckets": BUCKETS,
        "system_prompt": system_prompt,
        "threads": threads,
    }
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    for path in [args.out, APP_COPY]:
        path.write_text(text)
        print(f"wrote {len(threads)} threads to {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
