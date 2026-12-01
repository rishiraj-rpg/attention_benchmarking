"""Build the planted-fact recall workload from the existing DailyDialog benchmark threads.

For every thread in workloads/dailydialog_buckets.json (10 per bucket, 128..4096 tokens):
  - plant a fact at the very start of the chat (right after the system block):
        Them: <fact>          e.g. "btw the gate code for my building is 5821, you'll need it Saturday"
        Me:   <acknowledgement>
  - keep the original DailyDialog turns,
  - replace the final `Them:` turn by a question about the fact ("what's the gate code again?").
The expected reply contains the answer string ("5821"). Recall = answer appears in the reply.

Design:
  - 10 facts; fact i goes to thread i of every bucket, so each bucket has the same 10 facts and
    buckets differ only in how much chat sits between the fact and the question.
  - Answers are arbitrary values (numbers, unusual names, a password), so the model cannot
    guess them without seeing the fact (checked by the eval's no-fact control).
  - The fact sits just after the system block, so any method that keeps only the system block
    (Window+sys) or 4 sinks (Window) plus a recent window has evicted it once the prompt is longer
    than the budget. `fact_token_end` / `question_token_start` record where it is.
The existing workload JSON and the app's bundled copy are not modified.

Writes workloads/planted_facts.json. Usage (repo root):
    python/.venv/bin/python python/make_planted.py
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from make_workloads import load_system_prompt

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE = REPO_ROOT / "workloads" / "dailydialog_buckets.json"
DEFAULT_OUT = REPO_ROOT / "workloads" / "planted_facts.json"

# (fact turn by Them, acknowledgement by Me, question by Them, answer, accepted answer variants)
FACTS = [
    ("btw the gate code for my building is 5821, you'll need it on Saturday",
     "Got it, 5821.", "Wait, what's the gate code for my building again?", "5821", []),
    ("My cousin Ottilie is coming to the party too, she just moved here",
     "Cool, can't wait to meet her!", "What did I say my cousin's name was?", "Ottilie", []),
    ("I moved! New apartment is number 417, top floor",
     "Nice, congrats on the new place!", "Remind me, what's my new apartment number?", "417", []),
    ("Let's meet at the Blue Heron cafe, it's on the corner by the station",
     "Sounds good, see you there.", "Which cafe did we say we'd meet at?", "Blue Heron", []),
    ("My flight lands at 7:40 tomorrow night, can you pick me up?",
     "Sure, I'll be there.", "What time did I say my flight lands?", "7:40", ["740", "7.40"]),
    ("We finally got a puppy! We named him Biscuit",
     "Aww, Biscuit is so cute!", "Do you remember what we named our puppy?", "Biscuit", []),
    ("The wifi password at my place is mango42, for when you come over",
     "Thanks, saved it.", "What's the wifi password at my place again?", "mango42", []),
    ("I'm staying in room 1208 at the hotel this week",
     "Okay, room 1208, noted.", "What room did I say I'm staying in?", "1208", []),
    ("My new boss is called Desmond, he seems nice so far",
     "Good to hear!", "What's the name of my new boss again?", "Desmond", []),
    ("My locker at the gym is number 316, I keep forgetting it",
     "Haha, 316, I'll remember for you.", "What's my gym locker number? I forgot again", "316", []),
]


def to_turns(thread):
    turns = []
    for line in thread.split("\n"):
        who, text = line.split(": ", 1)
        assert who in ("Them", "Me"), line
        turns.append((who == "Me", text))
    return turns


def messages(system_prompt, turns):
    return [{"role": "system", "content": system_prompt}] + [
        {"role": "assistant" if me else "user", "content": t} for me, t in turns]


def n_tokens(tok, system_prompt, turns, gen_prompt):
    return len(tok.apply_chat_template(messages(system_prompt, turns), add_generation_prompt=gen_prompt,
                                       enable_thinking=False, tokenize=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    src = json.loads(SOURCE.read_text())
    system_prompt = load_system_prompt()
    assert system_prompt == src["system_prompt"], "system prompt changed since the workload was built"
    tok = AutoTokenizer.from_pretrained(src["model"])

    threads, k = [], {}
    for t in src["threads"]:
        i = k.get(t["bucket"], 0)
        k[t["bucket"]] = i + 1
        fact, ack, question, answer, variants = FACTS[i % len(FACTS)]
        orig = to_turns(t["thread"])
        assert not orig[0][0] and not orig[-1][0], "threads start and end on Them"
        turns = [(False, fact), (True, ack)] + orig[:-1] + [(False, question)]
        n = n_tokens(tok, system_prompt, turns, True)
        threads.append({
            "id": t["id"].replace("b", "p", 1),
            "source_id": t["id"],
            "bucket": t["bucket"],
            "prompt_tokens": n,
            "fact_index": i % len(FACTS),
            "fact": fact,
            "question": question,
            "answer": answer,
            "answer_variants": [answer] + variants,
            # token positions in the full prompt (chat template, thinking off)
            "system_tokens": n_tokens(tok, system_prompt, [], False),
            "fact_token_end": n_tokens(tok, system_prompt, turns[:2], False),
            "question_token_start": n_tokens(tok, system_prompt, turns[:-1], False),
            "thread": "\n".join(f"{'Me' if me else 'Them'}: {x}" for me, x in turns),
            # same thread without the planted exchange (no-fact control: is the answer guessable?)
            "thread_no_fact": "\n".join(f"{'Me' if me else 'Them'}: {x}" for me, x in orig[:-1] + [(False, question)]),
        })

    for b in src["buckets"]:
        ts = [t for t in threads if t["bucket"] == b]
        gaps = [t["prompt_tokens"] - t["fact_token_end"] for t in ts]
        print(f"bucket {b:5d}: {len(ts)} threads, tokens {min(t['prompt_tokens'] for t in ts)}-"
              f"{max(t['prompt_tokens'] for t in ts)}, fact ends at token {ts[0]['fact_token_end']}"
              f" (system {ts[0]['system_tokens']}), fact->end distance {min(gaps)}-{max(gaps)}")

    payload = {k: src[k] for k in ("model", "split", "seed", "buckets", "system_prompt")}
    payload.update({"source": str(SOURCE.relative_to(REPO_ROOT)),
                    "design": "fact planted right after the system block; final Them turn replaced by a "
                              "question about it; recall = answer string in the reply",
                    "threads": threads})
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(threads)} threads to {args.out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
