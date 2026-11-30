# LLM-as-judge: GQA-8 vs GQA-4 distilled replies (2026-11-30T001815)

- Command: `python/.venv/bin/python python/kv_heads/llm_judge.py --model gpt-4o --threads 1` (git `483ad54`)
- Replies: `results/kv_heads/quality_mac/2026-11-27T103520/per_thread.csv` (app sampling, seed per thread, same seed for both configs; 3 replies per thread)
- Judge: OpenAI `gpt-4o`, temperature 0, JSON output; conversation = last 20 lines; each pair judged in both A/B orders; win/loss only if both orders agree, else tie; identical replies = tie
- Tokens: 15990 in, 882 out

Judge instructions:

```
You evaluate suggested replies for a messaging app. The user ("Me") pastes a conversation with another person ("Them"), and the app suggests the next message for "Me" to send.

Decide which suggested reply is the better next message from "Me": natural and human-sounding, relevant to the latest message, coherent, and consistent with what was said earlier in the conversation. Do not prefer a reply because it is longer or shorter. Replies are limited to about 60 tokens and may be cut off mid-sentence; do not penalise that unless the cut makes the reply unusable. If both are equally good or equally bad, answer "tie".

Respond with JSON only: {"winner": "A" | "B" | "tie", "reason": "<one short sentence>"}
```

| Bucket | Pairs | GQA-4 win | Tie | GQA-4 loss | Win or tie | Orders agree | Words GQA-8 / GQA-4 |
|---|---|---|---|---|---|---|---|
| 128 | 3 | 0 | 0 | 3 | 0% | 100% | 10.0 / 12.7 |
| 256 | 3 | 0 | 1 | 2 | 33% | 67% | 14.3 / 12.7 |
| 512 | 3 | 0 | 0 | 3 | 0% | 100% | 24.0 / 8.7 |
| 1024 | 3 | 3 | 0 | 0 | 100% | 100% | 24.0 / 23.7 |
| 2048 | 3 | 0 | 1 | 2 | 33% | 67% | 8.3 / 5.7 |
| 4096 | 3 | 0 | 1 | 2 | 33% | 67% | 13.7 / 11.3 |
| all | 18 | 3 | 3 | 12 | 33% | 83% | 15.7 / 12.4 |

Per pair: `judgements.csv`. Human spot check: `human_sheet.md` -> `human_ratings.csv`.

## Observations

- Trial run (1 thread per bucket, 18 pairs) to check the prompt and output format. The full run is `2026-11-30T002041`.
