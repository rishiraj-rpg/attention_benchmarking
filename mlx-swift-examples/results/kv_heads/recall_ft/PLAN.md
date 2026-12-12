# GQA-4 recall fine-tune: plan (step 0 design, 2026-12-12)

**Question:** did GQA-4 lose long-range recall (10% vs GQA-8 87%) because of the distillation objective
(chat text never rewards retrieving one exact token far back) or because of head pooling itself?
**Test:** continue the final GQA-4 LoRA on a mix of planted-fact and normal threads, then rerun the
planted-fact test once on the 60 test threads. Fills `report_v2` Section V-F (Table IV, `\RF...` macros).

## Starting point
- Student: final GQA-4 = layer-wise k/v `models/kv_heads/gqa4_layerwise/2026-11-26T185756/` +
  LoRA r=16 on q/k/v/o `models/kv_heads/gqa4_distill_long/2026-11-27T023336/adapters_400.safetensors`.
- Teacher: stock GQA-8 (same model, projections swapped per pass), as in `distill_long.py`.
- Same LoRA continues training; no new trainable weights. Speed/memory unchanged (same shapes).

## Training data
| | Value |
|---|---|
| Source dialogs | DailyDialog **train** split, minus the 47 test duplicates (`results/kv_heads/distill_long/2026-11-27T023336/data_ids.json` logic) |
| Size | 400 train threads: **200 planted-fact + 200 normal** (normal = same construction as `distill_long.py`) |
| Held-out | 20 planted threads from **held-out templates** (H1–H10 below, never trained on) + 10 normal: model selection only |
| Prompt lengths | uniform over 256 / 512 / 1024 / 2048 / 3072 / 4096 tokens (adds 256 to distill_long's set; test recall is weak already at 128–512) |
| Fact position | 40% right after the system block (as in the test), 30% at 10–30% of the thread, 30% at 30–60%. Fact always >= 200 tokens before the question |
| Distractor | 25% of planted threads also contain a second fact of a different category (forces retrieving the right one) |
| Thread format | `Them: <fact>` / `Me: <ack>` inserted at the position, DailyDialog turns, last turn replaced by `Them: <question>`; reply = `<answer sentence>` + `<|im_end|>` |

## Loss and schedule
- KL(GQA-8 || student) on the last 128 thread positions + every reply position (unchanged from `distill_long.py`).
  On planted threads the reply is the correct answer, so the teacher's distribution at the answer tokens
  carries the fact (GQA-8 recalls 87% greedy).
- Fallback only if held-out recall does not move by step 200: add cross-entropy on the answer tokens (weight 0.5).
- lr 2e-5, 1 thread/step, gradient checkpointing; 200 steps, check, then up to 400.
- Held-out eval every 50 steps: KL on 10 normal threads + greedy recall on the 20 held-out planted threads.

## Stopping rule (step 3)
- Continue to 400 if held-out recall at step 200 is clearly above the start (measured at step 0) and held-out KL <= 0.55
  (current 0.48).
- Stop if recall is still near the start value: report "pooling, not the objective, removes recall".

## Leakage guards (automated checks in step 1)
- None of the test values in any training thread: 5821, Ottilie, 417, Blue Heron, 7:40, Biscuit, mango42, 1208, Desmond, 316.
- No test categories with the same wording: gate code, cousin's name, apartment number, cafe to meet, flight time,
  puppy name, wifi password, hotel room, boss's name, gym locker. (Training uses other categories.)
- No train thread uses a dialog from the test workload; no planted answer appears in the thread except in the fact turn.
- Answers are distinctive (names, >= 3-digit numbers, h:mm times, two-word places, word+digit codes) so substring
  matching cannot hit by chance.
- The 60 test threads are evaluated once, at step 5.

## Fact templates (draft): 50 train (T) + 10 held-out (H)
Slot pools (values never equal to a test value): `{NAME}` 40 uncommon first names; `{PET}` 25 pet names;
`{N3}` 3-digit, `{N4}` 4-digit numbers; `{TIME}` h:mm (not 7:40); `{PLACE}` 30 two-word venue names;
`{STREET}` 20 street names; `{CODE}` word+2 digits; `{ROOM}` letter+3 digits (e.g. B214).

| # | Fact (Them) | Question (Them) | Answer |
|---|---|---|---|
| T1 | My sister {NAME} is flying in next week | What's my sister's name again? | {NAME} |
| T2 | My new coworker is called {NAME}, she sits next to me | What did I say my new coworker's name is? | {NAME} |
| T3 | My roommate {NAME} is cooking tonight | Who did I say is cooking tonight? | {NAME} |
| T4 | Our neighbor {NAME} has the spare key | Who has our spare key? | {NAME} |
| T5 | My piano teacher is {NAME}, she's really strict | What's my piano teacher's name? | {NAME} |
| T6 | My nephew {NAME} turns six on Sunday | What's my nephew's name again? | {NAME} |
| T7 | The plumber's name is {NAME}, he's coming Monday | What's the plumber called? | {NAME} |
| T8 | My doctor is Dr. {NAME} now, I switched clinics | Who's my new doctor? | {NAME} |
| T9 | We adopted a kitten, her name is {PET} | What did we name the kitten? | {PET} |
| T10 | My parrot is called {PET}, he talks all day | What's my parrot's name? | {PET} |
| T11 | Our new goldfish is {PET} | What did we call the goldfish? | {PET} |
| T12 | My bike lock code is {N4} in case you borrow it | What's my bike lock code? | {N4} |
| T13 | My parking spot at work is {N3} | Which parking spot is mine? | {N3} |
| T14 | The PIN for the garage door is {N4} | What's the garage door PIN? | {N4} |
| T15 | Our table at the wedding is number {N3}... it's a big wedding | Which table are we at for the wedding? | {N3} |
| T16 | The order number for the couch is {N4}, it ships Friday | What was the order number for the couch? | {N4} |
| T17 | My seat on the train is {N3}, car 4 | What's my seat number on the train? | {N3} |
| T18 | My new extension at the office is {N4} | What's my office extension? | {N4} |
| T19 | The bus to the stadium is the {N3} | Which bus goes to the stadium? | {N3} |
| T20 | My mailbox number is {N3}, can you grab my mail? | What's my mailbox number? | {N3} |
| T21 | The storage unit is number {N3} | Which storage unit is ours? | {N3} |
| T22 | My dentist appointment is at {TIME} on Thursday | What time is my dentist appointment? | {TIME} |
| T23 | The movie starts at {TIME}, don't be late | When does the movie start? | {TIME} |
| T24 | My shift ends at {TIME} tomorrow | What time does my shift end tomorrow? | {TIME} |
| T25 | The ferry leaves at {TIME} | What time does the ferry leave? | {TIME} |
| T26 | Soccer practice moved to {TIME} | When is soccer practice now? | {TIME} |
| T27 | My train gets in at {TIME} on Sunday | What time does my train get in? | {TIME} |
| T28 | We're having dinner at {PLACE} on Friday | Where are we having dinner on Friday? | {PLACE} |
| T29 | The party is at {PLACE}, the place downtown | Where's the party again? | {PLACE} |
| T30 | I booked us a room at the {PLACE} hotel | Which hotel did I book? | {PLACE} |
| T31 | My yoga class is at {PLACE} studio now | Where is my yoga class now? | {PLACE} |
| T32 | The best pizza is at {PLACE}, trust me | Where did I say the best pizza is? | {PLACE} |
| T33 | My new place is on {STREET} Street | What street is my new place on? | {STREET} |
| T34 | The bakery is on {STREET} Avenue, near the bank | Which avenue is the bakery on? | {STREET} |
| T35 | The office moved to {STREET} Road | Where did the office move to? | {STREET} |
| T36 | The password for the shared drive is {CODE} | What's the shared drive password? | {CODE} |
| T37 | The promo code is {CODE}, it's 20% off | What was that promo code? | {CODE} |
| T38 | My username on the game is {CODE} | What's my username on the game? | {CODE} |
| T39 | The meeting is in room {ROOM} | Which room is the meeting in? | {ROOM} |
| T40 | My exam is in hall {ROOM} | Which hall is my exam in? | {ROOM} |
| T41 | My lab is room {ROOM}, second floor | What room is my lab? | {ROOM} |
| T42 | My grandma's dog is named {PET} | What's my grandma's dog called? | {PET} |
| T43 | The band we saw was called {PLACE} | What was the band called? | {PLACE} |
| T44 | My best friend from school is {NAME}, we're meeting up | Who am I meeting up with? | {NAME} |
| T45 | The landlord is {NAME}, call him if anything breaks | Who's the landlord? | {NAME} |
| T46 | The key for the shed is on the hook marked {N3} | Which hook is the shed key on? | {N3} |
| T47 | My car plate ends in {N4}, it's the grey one | What does my car plate end in? | {N4} |
| T48 | Our flight number is {CODE} | What's our flight number? | {CODE} |
| T49 | My niece's school is {PLACE} Academy | What's my niece's school called? | {PLACE} |
| T50 | The tour guide's name was {NAME} | What was the tour guide's name? | {NAME} |
| H1 | My aunt {NAME} is moving in with us | What's my aunt's name? | {NAME} |
| H2 | The pharmacy closes at {TIME} today | When does the pharmacy close? | {TIME} |
| H3 | Our hamster is called {PET} | What did we name the hamster? | {PET} |
| H4 | The combination for the safe is {N4} | What's the safe combination? | {N4} |
| H5 | We're getting brunch at {PLACE} | Where are we getting brunch? | {PLACE} |
| H6 | My new desk number is {N3} | What's my desk number? | {N3} |
| H7 | The conference room is {ROOM} | Which conference room is it? | {ROOM} |
| H8 | The museum is on {STREET} Street | What street is the museum on? | {STREET} |
| H9 | The voucher code is {CODE} | What was the voucher code? | {CODE} |
| H10 | My swim coach is {NAME} | Who's my swim coach? | {NAME} |

Acknowledgements (Me) are short and do **not** repeat the value in half of the threads ("Got it!", "Nice!"),
and repeat it in the other half ("Okay, {X}."), as in the test set. Answer sentences vary
("It's {X}.", "{X}, I think!", "You said {X}.").

Closest to a test fact (reword or drop before step 1 if you prefer): T20 mailbox number (test: apartment number),
T27 train arrival time (test: flight landing time), T13 parking spot (test: gym locker number).
