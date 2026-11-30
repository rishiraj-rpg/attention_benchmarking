# LLM-as-judge: GQA-8 vs GQA-4 distilled replies (2026-11-30T002041)

- Command: `python/.venv/bin/python python/kv_heads/llm_judge.py --model gpt-4o` (git `483ad54`)
- Replies: `results/kv_heads/quality_mac/2026-11-27T103520/per_thread.csv` (app sampling, seed per thread, same seed for both configs; 3 replies per thread)
- Judge: OpenAI `gpt-4o`, temperature 0, JSON output; conversation = last 20 lines; each pair judged in both A/B orders; win/loss only if both orders agree, else tie; identical replies = tie
- Tokens: 164244 in, 9112 out

Judge instructions:

```
You evaluate suggested replies for a messaging app. The user ("Me") pastes a conversation with another person ("Them"), and the app suggests the next message for "Me" to send.

Decide which suggested reply is the better next message from "Me": natural and human-sounding, relevant to the latest message, coherent, and consistent with what was said earlier in the conversation. Do not prefer a reply because it is longer or shorter. Replies are limited to about 60 tokens and may be cut off mid-sentence; do not penalise that unless the cut makes the reply unusable. If both are equally good or equally bad, answer "tie".

Respond with JSON only: {"winner": "A" | "B" | "tie", "reason": "<one short sentence>"}
```

| Bucket | Pairs | GQA-4 win | Tie | GQA-4 loss | Win or tie | Orders agree | Words GQA-8 / GQA-4 |
|---|---|---|---|---|---|---|---|
| 128 | 30 | 1 | 13 | 16 | 47% | 70% | 10.3 / 11.2 |
| 256 | 30 | 5 | 6 | 19 | 37% | 87% | 9.7 / 12.2 |
| 512 | 30 | 3 | 6 | 21 | 30% | 87% | 15.2 / 12.5 |
| 1024 | 30 | 12 | 7 | 11 | 63% | 83% | 12.9 / 13.8 |
| 2048 | 30 | 4 | 9 | 17 | 43% | 73% | 14.4 / 12.5 |
| 4096 | 30 | 9 | 5 | 16 | 47% | 83% | 13.5 / 13.1 |
| all | 180 | 34 | 46 | 100 | 44% | 81% | 12.7 / 12.5 |

Per pair: `judgements.csv`. Human spot check: `human_sheet.md` -> `human_ratings.csv`.

## Observations

- **GQA-4 is judged worse than GQA-8, but not uniformly.** Out of 180 pairs: 34 wins (19%), 46 ties (26%), 100 losses (56%). Excluding ties, GQA-4 wins 25% of decided pairs (34/134). A model as good as GQA-8 would sit near 50/50.
- **No length trend.** Win-or-tie is 30–63% per bucket with no monotone pattern; 1024 is best (12 wins / 11 losses). With 30 pairs per bucket, differences between buckets are within noise (±~18 pp). This matches the flat KL across lengths after long distillation.
- **Not a length artefact.** Mean words are 12.7 (GQA-8) vs 12.5 (GQA-4). The judge's reasons cite relevance/specificity (e.g. GQA-8 answers the question asked, GQA-4 is vaguer: "Yes, please." vs "Sure, but I need to know the premium.").
- **Order bias is moderate.** The two A/B orders agree on 81% of pairs; the disagreements are counted as ties, which is conservative in both directions.
- Cost: 164k input + 9k output tokens on gpt-4o (≈ $0.5).
- Caveat: there is no judge noise floor yet (GQA-8 vs GQA-8 with a different seed would show how often the judge prefers one of two equally good models). The human spot check is below.

## Human spot check

- Human (GQA-4 vs GQA-8): win 5, tie 5, loss 2 (12 rated); agreement with the LLM judge on the same pairs: 5/12
- Ratings were written by the user next to each item in `human_sheet.md`. I transcribed them into `human_ratings.csv`: 1 A, 2 A, 3 tie, 4 tie, 5 A, 6 tie, 7 tie, 8 B, 9 B, 10 tie, 11 A, 12 B.
- On the same 12 pairs, the judge gave GQA-4 5 wins / 1 tie / 6 losses; the human gave 5 wins / 5 tie / 2 losses. The judge and the human match on 5/12 outcomes. Most disagreements are "human: tie, judge: GQA-8 better" (4 of 7). In 2 pairs they disagree in direction.
- Observation: the human is milder than the judge. Several of GQA-8's "wins" are pairs where both replies seem acceptable to a person. With 12 pairs this is only indicative, but it suggests the judge's 56% loss rate overstates how noticeable the quality gap is to a user.
