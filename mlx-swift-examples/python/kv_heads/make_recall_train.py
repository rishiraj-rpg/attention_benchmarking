"""GQA-4 recall fine-tune, step 1: build the training / held-out threads (results/kv_heads/recall_ft/PLAN.md).

Planted-fact threads in the app's exact format: system prompt + `Them:` / `Me:` DailyDialog turns,
with a fact exchange (`Them: <fact>` / `Me: <ack>`) inserted early or mid-thread, and the last `Them:`
turn replaced by a casual question about it. The reply is a short casual answer, as the app's
system prompt asks for ("one short, casual text message"). Normal threads (real next message as the
reply) are built exactly like distill_long.py so normal reply quality is trained at the same time.

Kept disjoint from the planted-fact test (workloads/planted_facts.json, make_planted.py):
  - DailyDialog *train* split only, minus dialogs duplicating test-workload dialogs;
  - none of the 10 test values, none of the 10 test fact categories (keyword check on fact + question);
  - held-out templates H1-H10 never appear in training (used only for model selection in step 3).

Output (new folder, never overwritten): results/kv_heads/recall_ft_data/<timestamp>/
  data.json (train + holdout, token ids + metadata), samples.md, NOTES.md
Usage (repo root): python/.venv/bin/python python/kv_heads/make_recall_train.py
"""
import argparse
import json
import platform
import random
from collections import Counter
from datetime import datetime

from transformers import AutoTokenizer

import convert  # noqa: F401  (sets sys.path to python/)
from check_equivalence import git_info
from distill_long import build_threads, prompt_len
from make_planted import FACTS as TEST_FACTS
from make_workloads import flatten, load_dialogs, load_system_prompt
from recover_layerwise import ROOT, WORKLOAD

OUT_BASE = ROOT / "results" / "kv_heads" / "recall_ft_data"
MODEL = "mlx-community/Qwen3-1.7B-4bit"

TEST_VALUES = [f[3] for f in TEST_FACTS] + [v for f in TEST_FACTS for v in f[4]]
TEST_KEYWORDS = ["gate code", "cousin", "apartment", "cafe", "café", "flight", "puppy", "wifi", "wi-fi",
                 "hotel", "boss", "locker"]

# ---- slot pools (no test value, no near-duplicate of one) -------------------------------------------
NAMES_F = ["Marisol", "Ines", "Priyanka", "Rosalind", "Imogen", "Saoirse", "Henrietta", "Annika", "Mireille",
           "Philippa", "Beatrix", "Odessa", "Wilhelmina", "Seraphina", "Lucinda", "Clementine", "Rosamund",
           "Delphine", "Perpetua", "Genevieve"]
NAMES_M = ["Thaddeus", "Leopold", "Casimir", "Bartholomew", "Yusuf", "Dashiell", "Florian", "Ezekiel", "Cornelius",
           "Tobias", "Anselm", "Lysander", "Raffaele", "Caspian", "Evander", "Barnaby", "Matthias", "Ignatius",
           "Augustin", "Leander"]
NAMES = NAMES_F + NAMES_M
PETS = ["Pickles", "Waffles", "Noodle", "Mochi", "Pepperoni", "Sprocket", "Truffle", "Marmalade", "Dumpling",
        "Gizmo", "Nugget", "Pistachio", "Zucchini", "Butterscotch", "Jellybean", "Snickerdoodle", "Tofu",
        "Meatball", "Pudding", "Churro", "Wasabi", "Paprika", "Taco", "Muffin", "Pretzel"]
PLACES = ["Copper Kettle", "Golden Lantern", "Red Fern", "Silver Spoon", "Maple Barn", "Lucky Otter", "Green Fig",
          "Iron Gate", "Sunny Side", "Little Owl", "Purple Pig", "Wild Thyme", "Stone Mill", "Salty Pelican",
          "Velvet Moon", "Crooked Spoon", "Hungry Fox", "Paper Crane", "Black Walnut", "Rusty Anchor",
          "Painted Duck", "Quiet Harbor", "Cedar House", "Lemon Grove", "Twin Pines", "Orange Kite",
          "Dancing Bear", "Sleepy Cat", "Amber Lake", "Foggy Bottom"]
STREETS = ["Juniper", "Wexford", "Larkspur", "Bramble", "Hawthorne", "Sycamore", "Fenwick", "Alder", "Kingsley",
           "Marigold", "Thornbury", "Wisteria", "Ashby", "Chestnut", "Linden", "Primrose", "Holloway", "Radley",
           "Bexley", "Tamarack"]
CODES = ["pine73", "tiger58", "comet21", "river94", "maple36", "otter65", "rocket82", "lemon19", "cobalt47",
         "falcon26", "pebble91", "zebra64", "violet38", "cactus52", "harbor77"]


def sample_value(slot, rng):
    while True:
        if slot == "NAME":
            v = rng.choice(NAMES)
        elif slot == "NAME_F":
            v = rng.choice(NAMES_F)
        elif slot == "NAME_M":
            v = rng.choice(NAMES_M)
        elif slot == "PET":
            v = rng.choice(PETS)
        elif slot == "PLACE":
            v = rng.choice(PLACES)
        elif slot == "STREET":
            v = rng.choice(STREETS)
        elif slot == "CODE":
            v = rng.choice(CODES)
        elif slot == "N3":
            v = str(rng.randint(100, 999))
        elif slot == "N4":
            v = str(rng.randint(1000, 9999))
        elif slot == "ROOM":
            v = f"{rng.choice('BCDEFGHK')}{rng.randint(100, 499)}"
        elif slot == "TIME":
            v = f"{rng.randint(1, 11)}:{rng.choice(['05', '10', '15', '20', '25', '35', '45', '50', '55'])}"
        else:
            raise ValueError(slot)
        if v not in TEST_VALUES:
            return v


def variants(slot, v):
    if slot == "TIME":
        return [v, v.replace(":", ""), v.replace(":", ".")]
    return [v]


# ---- templates: (id, slot, fact, question). Reworded/dropped vs PLAN draft: T20, T27 dropped (close to
# apartment number / flight time); T30 hotel -> campsite, T48 flight number -> streaming PIN. -------------
TRAIN_TEMPLATES = [
    ("T1", "NAME_F", "My sister {X} is flying in next week", "What's my sister's name again?"),
    ("T2", "NAME_F", "My new coworker is called {X}, she sits next to me", "What did I say my new coworker's name is?"),
    ("T3", "NAME", "My roommate {X} is cooking tonight", "Who did I say is cooking tonight?"),
    ("T4", "NAME", "Our neighbor {X} has the spare key", "Who has our spare key?"),
    ("T5", "NAME_F", "My piano teacher is {X}, she's really strict", "What's my piano teacher's name?"),
    ("T6", "NAME_M", "My nephew {X} turns six on Sunday", "What's my nephew's name again?"),
    ("T7", "NAME_M", "The plumber's name is {X}, he's coming Monday", "What's the plumber called?"),
    ("T8", "NAME", "My doctor is Dr. {X} now, I switched clinics", "Who's my new doctor?"),
    ("T9", "PET", "We adopted a kitten, her name is {X}", "What did we name the kitten?"),
    ("T10", "PET", "My parrot is called {X}, he talks all day", "What's my parrot's name?"),
    ("T11", "PET", "Our new goldfish is {X}", "What did we call the goldfish?"),
    ("T12", "N4", "My bike lock code is {X} in case you borrow it", "What's my bike lock code?"),
    ("T13", "N3", "My parking spot at work is {X}", "Which parking spot is mine?"),
    ("T14", "N4", "The PIN for the garage door is {X}", "What's the garage door PIN?"),
    ("T15", "N3", "Our table at the wedding is number {X}, it's a big wedding", "Which table are we at for the wedding?"),
    ("T16", "N4", "The order number for the couch is {X}, it ships Friday", "What was the order number for the couch?"),
    ("T17", "N3", "My seat on the train is {X}, car 4", "What's my seat number on the train?"),
    ("T18", "N4", "My new extension at the office is {X}", "What's my office extension?"),
    ("T19", "N3", "The bus to the stadium is the {X}", "Which bus goes to the stadium?"),
    ("T21", "N3", "The storage unit is number {X}", "Which storage unit is ours?"),
    ("T22", "TIME", "My dentist appointment is at {X} on Thursday", "What time is my dentist appointment?"),
    ("T23", "TIME", "The movie starts at {X}, don't be late", "When does the movie start?"),
    ("T24", "TIME", "My shift ends at {X} tomorrow", "What time does my shift end tomorrow?"),
    ("T25", "TIME", "The ferry leaves at {X}", "What time does the ferry leave?"),
    ("T26", "TIME", "Soccer practice moved to {X}", "When is soccer practice now?"),
    ("T28", "PLACE", "We're having dinner at {X} on Friday", "Where are we having dinner on Friday?"),
    ("T29", "PLACE", "The party is at {X}, the place downtown", "Where's the party again?"),
    ("T30", "PLACE", "I booked us a campsite at {X} Park", "Which park did I book the campsite at?"),
    ("T31", "PLACE", "My yoga class is at {X} studio now", "Where is my yoga class now?"),
    ("T32", "PLACE", "The best pizza is at {X}, trust me", "Where did I say the best pizza is?"),
    ("T33", "STREET", "My new place is on {X} Street", "What street is my new place on?"),
    ("T34", "STREET", "The bakery is on {X} Avenue, near the bank", "Which avenue is the bakery on?"),
    ("T35", "STREET", "The office moved to {X} Road", "Where did the office move to?"),
    ("T36", "CODE", "The password for the shared drive is {X}", "What's the shared drive password?"),
    ("T37", "CODE", "The promo code is {X}, it's 20% off", "What was that promo code?"),
    ("T38", "CODE", "My username on the game is {X}", "What's my username on the game?"),
    ("T39", "ROOM", "The meeting is in room {X}", "Which room is the meeting in?"),
    ("T40", "ROOM", "My exam is in hall {X}", "Which hall is my exam in?"),
    ("T41", "ROOM", "My lab is room {X}, second floor", "What room is my lab?"),
    ("T42", "PET", "My grandma's dog is named {X}", "What's my grandma's dog called?"),
    ("T43", "PLACE", "The band we saw was called {X}", "What was the band called?"),
    ("T44", "NAME", "My best friend from school is {X}, we're meeting up", "Who am I meeting up with?"),
    ("T45", "NAME_M", "The landlord is {X}, call him if anything breaks", "Who's the landlord?"),
    ("T46", "N3", "The key for the shed is on the hook marked {X}", "Which hook is the shed key on?"),
    ("T47", "N4", "My car plate ends in {X}, it's the grey one", "What does my car plate end in?"),
    ("T48", "N4", "The PIN for the streaming profile is {X}", "What's the PIN for the streaming profile?"),
    ("T49", "PLACE", "My niece's school is {X} Academy", "What's my niece's school called?"),
    ("T50", "NAME", "The tour guide's name was {X}", "What was the tour guide's name?"),
]
HOLDOUT_TEMPLATES = [
    ("H1", "NAME_F", "My aunt {X} is moving in with us", "What's my aunt's name?"),
    ("H2", "TIME", "The pharmacy closes at {X} today", "When does the pharmacy close?"),
    ("H3", "PET", "Our hamster is called {X}", "What did we name the hamster?"),
    ("H4", "N4", "The combination for the safe is {X}", "What's the safe combination?"),
    ("H5", "PLACE", "We're getting brunch at {X}", "Where are we getting brunch?"),
    ("H6", "N3", "My new desk number is {X}", "What's my desk number?"),
    ("H7", "ROOM", "The conference room is {X}", "Which conference room is it?"),
    ("H8", "STREET", "The museum is on {X} Street", "What street is the museum on?"),
    ("H9", "CODE", "The voucher code is {X}", "What was the voucher code?"),
    ("H10", "NAME", "My swim coach is {X}", "Who's my swim coach?"),
]
ACK_PLAIN = ["Got it!", "Nice!", "Good to know.", "Okay, noted!", "Cool, thanks!", "Sounds good."]
ACK_VALUE = ["Okay, {X}.", "Got it, {X}!", "{X}, noted."]
ANSWERS = ["It's {X}!", "{X}, I think!", "You said {X}.", "Pretty sure it's {X}.", "{X}! You told me earlier."]
PLACEMENT = [("start", 0.4), ("early", 0.3), ("mid", 0.3)]
FRACTION = {"start": (0.0, 0.0), "early": (0.10, 0.30), "mid": (0.30, 0.60)}


def messages(system_prompt, turns):
    return [{"role": "system", "content": system_prompt}] + [
        {"role": "assistant" if me else "user", "content": t} for me, t in turns]


def n_prefix(tok, system_prompt, turns):
    return len(tok.apply_chat_template(messages(system_prompt, turns), add_generation_prompt=False,
                                       enable_thinking=False, tokenize=True))


def check_template(fact, question):
    text = (fact + " " + question).lower()
    hits = [k for k in TEST_KEYWORDS if k in text]
    assert not hits, f"template uses a test category {hits}: {fact}"


def even_index(frac, k, rng):
    """Even turn index (a Them turn) at about `frac` of a k-turn thread, never the last (question) turn."""
    i = int(round(frac * (k - 1)))
    i -= i % 2
    return max(0, min(i, k - 3 if k >= 3 else 0))


def build_planted(tok, system_prompt, dialogs, order, ptr, target, tpl, others, rng, distractor):
    """One planted-fact thread at prompt length <= target. Returns (thread, new ptr) or (None, new ptr)."""
    tid, slot, fact_t, question_t = tpl
    used, turns = [], []
    while ptr < len(order):
        used.append(order[ptr]); ptr += 1
        turns = flatten([dialogs[j] for j in used])
        if len(prompt_len(tok, system_prompt, turns)) > target + 200:
            break
    base_text = " ".join(t for _, t in turns).lower()

    def pick(slot_):
        for _ in range(50):
            v = sample_value(slot_, rng)
            if v.lower() not in base_text:
                return v
        return None

    x = pick(slot)
    if x is None:
        return None, ptr
    ack = (rng.choice(ACK_VALUE) if rng.random() < 0.5 else rng.choice(ACK_PLAIN)).format(X=x)
    answer = rng.choice(ANSWERS).format(X=x)
    question = question_t
    place = rng.choices([p for p, _ in PLACEMENT], [w for _, w in PLACEMENT])[0]
    frac = rng.uniform(*FRACTION[place])
    dis = None
    if distractor:
        d_tpl = rng.choice([o for o in others if o[1][:4] != slot[:4]])
        dx = pick(d_tpl[1])
        if dx is not None and dx != x:
            dis = (d_tpl, dx, rng.choice(ACK_PLAIN), rng.uniform(0.0, 0.7))

    def construct(k):
        """turns[:k] (ends on Them) with the fact (+ distractor) inserted and the last turn -> question."""
        base = turns[:k - 1] + [(False, question)]
        ins = [(even_index(frac, k, rng), [(False, fact_t.format(X=x)), (True, ack)], "fact")]
        if dis:
            d_tpl, dx, d_ack, d_frac = dis
            di = even_index(d_frac, k, rng)
            if di == ins[0][0]:
                di = di + 2 if di + 2 <= k - 3 else max(di - 2, 0)
            if di != ins[0][0]:
                ins.append((di, [(False, d_tpl[2].format(X=dx)), (True, d_ack)], "distractor"))
        out, marks = list(base), {}
        for i, pair, name in sorted(ins, key=lambda z: -z[0]):  # insert from the back so indices stay valid
            out[i:i] = pair
        # where the fact pair ended up
        for j in range(len(out) - 1):
            if out[j] == (False, fact_t.format(X=x)):
                marks["fact_turn"] = j
            if dis and out[j] == (False, dis[0][2].format(X=dis[1])):
                marks["distractor_turn"] = j
        return out, marks

    ks = [k for k in range(3, len(turns)) if k % 2 == 1]
    lo, hi, best = 0, len(ks) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        th, _ = construct(ks[mid])
        if len(prompt_len(tok, system_prompt, th)) <= target:
            best, lo = ks[mid], mid + 1
        else:
            hi = mid - 1
    if best is None:
        return None, ptr
    th, marks = construct(best)
    prompt = prompt_len(tok, system_prompt, th)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    reply_ids = tok.encode(answer, add_special_tokens=False) + [im_end]
    fj = marks["fact_turn"]
    fact_start = n_prefix(tok, system_prompt, th[:fj])
    fact_end = n_prefix(tok, system_prompt, th[:fj + 2])
    q_start = n_prefix(tok, system_prompt, th[:-1])
    return {
        "kind": "planted", "template": tid, "slot": slot, "target": target, "placement": place,
        "ids": prompt + reply_ids, "prompt_len": len(prompt),
        "answer": x, "answer_variants": variants(slot, x), "reply": answer,
        "fact_token_start": fact_start, "fact_token_end": fact_end, "question_token_start": q_start,
        "fact_turn": fj,
        "distractor": None if not dis else {"template": dis[0][0], "value": dis[1]},
        "train_dialog_ids": used,
        "turns": [[me, t] for me, t in th],
    }, ptr


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--planted", type=int, default=200)
    ap.add_argument("--normal", type=int, default=200)
    ap.add_argument("--holdout-planted", type=int, default=20)
    ap.add_argument("--holdout-normal", type=int, default=10)
    ap.add_argument("--lengths", type=int, nargs="*", default=[256, 512, 1024, 2048, 3072, 4096])
    ap.add_argument("--distractor-share", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for t in TRAIN_TEMPLATES + HOLDOUT_TEMPLATES:
        check_template(t[2], t[3])
    tok = AutoTokenizer.from_pretrained(MODEL)
    system_prompt = load_system_prompt()
    work = json.loads(WORKLOAD.read_text())

    # normal threads: same builder as distill_long.py, its own seed
    normal, ninfo = build_threads(tok, system_prompt, work, args.normal + args.holdout_normal, args.lengths,
                                  seed=args.seed + 1)
    used_normal = {i for t in normal for i in t["train_dialog_ids"]}
    for t in normal:
        t["kind"] = "normal"

    # planted threads: remaining train dialogs, not test duplicates, not used by the normal threads
    test = load_dialogs("test")
    test_text = {"\n".join(test[i]) for t in work["threads"] for i in t["source_dialog_ids"]}
    dialogs = load_dialogs("train")
    order = [i for i in range(len(dialogs)) if "\n".join(dialogs[i]) not in test_text and i not in used_normal]
    rng = random.Random(args.seed)
    rng.shuffle(order)
    test_values_l = [v.lower() for v in TEST_VALUES]

    def make(n, templates, others, tag):
        out, ptr, s = [], 0, 0
        while len(out) < n:
            target = args.lengths[s % len(args.lengths)]
            tpl = templates[s % len(templates)] if tag == "holdout" else rng.choice(templates)
            s += 1
            t, ptr = build_planted(tok, system_prompt, dialogs, order, ptr, target, tpl, others, rng,
                                   rng.random() < args.distractor_share)
            if t is None:
                continue
            text = " ".join(x for _, x in t["turns"]).lower()
            if any(v in text for v in test_values_l):  # strict: no test value anywhere in a planted thread
                continue
            gap = t["question_token_start"] - t["fact_token_end"]
            if gap < min(200, int(0.4 * target)):
                continue
            out.append(t)
        return out, ptr

    planted, p1 = make(args.planted, TRAIN_TEMPLATES, TRAIN_TEMPLATES, "train")
    order = order[p1:]  # held-out planted threads use fresh dialogs
    hold_planted, _ = make(args.holdout_planted, HOLDOUT_TEMPLATES, HOLDOUT_TEMPLATES, "holdout")

    train = planted + normal[:args.normal]
    rng.shuffle(train)
    holdout = hold_planted + normal[args.normal:]

    # ---- checks -------------------------------------------------------------------------------------
    all_planted = planted + hold_planted
    ids_p = [set(t["train_dialog_ids"]) for t in planted]
    ids_h = [set(t["train_dialog_ids"]) for t in hold_planted]
    overlap_ph = set().union(*ids_p) & set().union(*ids_h)
    overlap_pn = set().union(*ids_p, *ids_h) & used_normal
    train_tpl = {t["template"] for t in planted}
    checks = {
        "test values in planted threads": sum(any(v in " ".join(x for _, x in t["turns"]).lower()
                                                  for v in test_values_l) for t in all_planted),
        "held-out templates in training": len(train_tpl & {h[0] for h in HOLDOUT_TEMPLATES}),
        "dialogs shared: train planted vs held-out planted": len(overlap_ph),
        "dialogs shared: planted vs normal": len(overlap_pn),
        "test-duplicate dialogs dropped": ninfo["dropped_as_test_duplicates"],
        "answer outside fact/ack turns": sum(
            any(t["answer"].lower() in x.lower() for j, (_, x) in enumerate(t["turns"])
                if j not in (t["fact_turn"], t["fact_turn"] + 1)) for t in all_planted),
    }
    print(json.dumps(checks, indent=1))
    assert checks["test values in planted threads"] == 0
    assert checks["held-out templates in training"] == 0
    assert checks["dialogs shared: train planted vs held-out planted"] == 0
    assert checks["dialogs shared: planted vs normal"] == 0

    # ---- write ---------------------------------------------------------------------------------------
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out = OUT_BASE / stamp
    out.mkdir(parents=True, exist_ok=False)
    meta = {"model": MODEL, "seed": args.seed, "lengths": args.lengths, "split": "train",
            "system_prompt": system_prompt, "plan": "results/kv_heads/recall_ft/PLAN.md", "checks": checks}
    (out / "data.json").write_text(json.dumps({"meta": meta, "train": train, "holdout": holdout}) + "\n")

    def show(t):
        lines = [f"### {t['template']} | target {t['target']} | prompt {t['prompt_len']} tok | {t['placement']} | "
                 f"fact tokens {t['fact_token_start']}-{t['fact_token_end']}, question at {t['question_token_start']}"
                 f"{' | distractor ' + t['distractor']['template'] if t['distractor'] else ''}", ""]
        turns = t["turns"]
        keep = {0, len(turns) - 1}
        fj = t["fact_turn"]
        keep |= {fj, fj + 1}
        if t["distractor"]:
            keep |= {i for i, (me, y) in enumerate(turns) if t["distractor"]["value"] in y}
        prev = -1
        for i, (me, y) in enumerate(turns):
            if i in keep:
                if i > prev + 1:
                    lines.append(f"    ... ({i - prev - 1} turns) ...")
                lines.append(f"    {'Me' if me else 'Them'}: {y}")
                prev = i
        lines += [f"    -> reply: {t['reply']}", ""]
        return "\n".join(lines)

    srng = random.Random(1)
    sample = srng.sample(planted, 5) + srng.sample(hold_planted, 2)
    (out / "samples.md").write_text("# Sample planted threads (5 train, 2 held-out)\n\n" + "\n".join(map(show, sample)))

    def dist(ts, key):
        return ", ".join(f"{k}: {v}" for k, v in sorted(Counter(t[key] for t in ts).items(), key=lambda z: str(z[0])))

    gaps = sorted(t["question_token_start"] - t["fact_token_end"] for t in planted)
    notes = [
        f"# GQA-4 recall fine-tune, step 1: training data ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/kv_heads/make_recall_train.py`",
        f"- Plan: `results/kv_heads/recall_ft/PLAN.md`; tokenizer `{MODEL}`; app system prompt (from LLMEvaluator.swift)",
        f"- Git `{git_info()[0]}`{' (uncommitted changes)' if git_info()[1] else ''}; {platform.platform()}",
        f"- Train: {len(planted)} planted + {args.normal} normal = {len(train)} threads (shuffled). "
        f"Held-out: {len(hold_planted)} planted (templates H1-H10 only) + {len(holdout) - len(hold_planted)} normal.",
        f"- Planted, by length target: {dist(planted, 'target')}",
        f"- Planted, by placement: {dist(planted, 'placement')}; with distractor: "
        f"{sum(t['distractor'] is not None for t in planted)}",
        f"- Planted, by answer type: {dist(planted, 'slot')}; templates used: {len(train_tpl)}/{len(TRAIN_TEMPLATES)}",
        f"- Fact-to-question distance (tokens): min {gaps[0]}, median {gaps[len(gaps) // 2]}, max {gaps[-1]}",
        f"- Prompt tokens: planted {min(t['prompt_len'] for t in planted)}-{max(t['prompt_len'] for t in planted)}, "
        f"normal {min(t['prompt_len'] for t in normal)}-{max(t['prompt_len'] for t in normal)}",
        "", "## Checks", "",
        *[f"- {k}: {v}" for k, v in checks.items()],
        "", "Samples: `samples.md`. Data: `data.json` (token ids incl. reply + `<|im_end|>`, `prompt_len`, answer, positions).", "",
        "## Observations", "", "_(fill in)_", "",
    ]
    (out / "NOTES.md").write_text("\n".join(notes))
    print(out)


if __name__ == "__main__":
    main()
