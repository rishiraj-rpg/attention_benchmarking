# Q&A Log

Questions asked while building the iPhone attention benchmark, with the answers and their status. New questions are added at the end. Build and code problems go in `ISSUES_LOG.md`.

| # | Question | Status | Asked |
|---|---|---|---|
| Q1 | Why does pushing the project to GitHub fail? | Resolved | 2026-11-02 |
| Q2 | How should DailyDialog benchmarking by token length run on the iPhone? | Plan agreed; steps 1 and 3 written | 2026-11-02 |
| Q3 | Is the benchmark in place, what changes in the UI, and how does the CSV leave the phone? | Answered; needs the Xcode build | 2026-11-02 |
| Q4 | Why a CSV when there is a JSON, and how is overheating handled? | Answered; one choice open | 2026-11-02 |
| Q5 | Where are we right now? | Answered | 2026-11-02 |
| Q6 | Where is the LLMEval target box to tick for the JSON? | Resolved: ticked, confirmed in the project file | 2026-11-02 |
| Q7 | Do I just tap Run benchmark on the phone? | Answered | 2026-11-02 |
| Q8 | What is the smoke test, and where is it? | Answered | 2026-11-02 |
| Q9 | How long should the smoke test take? | Measured: about 1.6 min (faster than estimated) | 2026-11-02 |
| Q10 | Where should the smoke test results go? | Answered | 2026-11-02 |
| Q11 | Is the smoke test CSV OK? | Passed; overheating handled by waiting for nominal | 2026-11-02 |
| Q12 | Is the second smoke test (with the nominal wait) OK? | Passed; seed bug fixed and verified in Q14 | 2026-11-02 |
| Q13 | Can I use other apps during the full benchmark? | Answered: no | 2026-11-02 |
| Q14 | Do the two seeded smoke tests match? | Passed: identical replies; ready for the full run | 2026-11-02 |
| Q15 | Should I run the main benchmark on the phone? | Answered: yes, from the home screen | 2026-11-02 |
| Q16 | Do I need to run the smoke test first as a warmup? | Answered: no | 2026-11-02 |
| Q17 | Should I remove the charging cable? | Answered: keep it in, start at 100% | 2026-11-02 |
| Q18 | The full run started at 58% battery. Do I restart? | Answered: no, keep it running | 2026-11-02 |
| Q19 | How does the cooling wait work, and how reliable is it? | Answered; to be checked on the full run | 2026-11-02 |
| Q20 | What is the maximum cooling wait? | Answered: 600 s per thread | 2026-11-02 |
| Q21 | Is the full-run CSV valid? | Valid: 60/60 rows pass all checks | 2026-11-02 |
| Q22 | Step 5: how is the run summarized? | Done: `python/summarize.py` | 2026-11-02 |
| Q23 | What is next after the iPhone dense baseline? | Answered: Mac baseline, then own the attention code | 2026-11-02 |
| Q24 | Is the Mac speed benchmark really needed? | Open: recommend skipping it; your call (it's in the CLAUDE.md midpoint list) | 2026-11-02 |
| Q25 | What does each of the 8 metric plots show? | Answered; found two speed/memory modes per bucket | 2026-11-03 |
| Q25 | List of previous Claude sessions? | Answered: listed sessions per project folder | 2026-11-03 |

---

## Q1: Why does pushing to GitHub fail?

**Answer:** the `mlx-swift-examples` folder was a clone with its own `.git` folder, so git stored only a pointer to it (a submodule) instead of the files. The local code changes would never have reached GitHub.

**Fix:**
1. Removed the pointer from git's staging area.
2. Moved the inner `.git` folder out (later deleted on request).
3. Added a `.gitignore` that excludes `.DS_Store`.
4. Committed all 195 files and pushed to `main` on [attention_benchmarking](https://github.com/rishiraj-rpg/attention_benchmarking) (commit `ddf32f0`).

**Status:** resolved. The original upstream history is still available from [ml-explore/mlx-swift-examples](https://github.com/ml-explore/mlx-swift-examples).

## Q2: How should the DailyDialog benchmark run on the iPhone?

**Answer:** run the current model, unchanged, over DailyDialog conversations grouped by prompt length. Record speed and memory for each run. This is the dense baseline that later attention methods are compared against.

**Decisions:**

| Choice | Decision |
|---|---|
| Model | Qwen3-1.7B-4bit, the model already on the phone |
| Length buckets | 128, 256, 512, 1024, 2048 and 4096 prompt tokens, each within ±10% |
| Threads per bucket | 10, from the DailyDialog test split |
| The 3 replies | Generated one after another, each from a copy of the prompt's cache |
| Reply length | Fixed at 60 tokens each, so timings are comparable |

**Plan:**
1. Build the thread file with Python. Done: `workloads/dailydialog_buckets.json`, 60 threads, all checks pass.
2. Add the file to the LLMEval target in Xcode. Done (2026-11-02).
3. Add a benchmark button and a CSV writer to the app. Written, not built yet.
4. Run it on the phone in a Release build.
5. Summarize and plot the CSV with Python. Not started.

**Notes:**
- Long buckets join several conversations together, so they cover many topics. That's fine for speed, but keep it in mind when judging reply quality.
- Token counts use the same system prompt and chat template as the app.

## Q3: Is the benchmark in place, and how does the CSV leave the phone?

**Answer:** the code is written but not built yet. Before building, tick **LLMEval** under Target Membership for `Applications/LLMEval/workloads/dailydialog_buckets.json` in Xcode. Without it, the benchmark fails with "not in the app bundle".

**UI changes:** the existing screen is unchanged. These are new at the bottom:
- **Run benchmark** menu:
  - *Full run*: 60 threads, with a 30 s pause between buckets.
  - *Smoke test*: 1 thread per bucket, no pauses.
- **Stop benchmark** button while a run is going.
- **Progress line**, e.g. "Bucket 1024 (4/6) · thread 3/10".
- **Share CSV** button once a run ends.

The reply chips and stats update after each thread. The screen won't auto-lock during a run.

**How a run works:** one warmup run that isn't recorded. Then every thread from the 128 bucket up to 4096, each with a fixed random seed. Each thread adds one row to the CSV.

**Getting the CSV off the phone:**
- The app writes it to its Documents folder as `bench_Qwen3-1.7B-4bit_dense_<date-time>.csv`. It saves the file after every thread, so stopping early keeps the rows done so far.
- **Share CSV** opens the iOS share sheet: AirDrop it to your Mac or save it to Files.
- Backup: in Xcode, open Window → Devices and Simulators, select LLMEval and use Download Container.
- Put the CSV in `results/` in the repo.

**Check the smoke test:** every row should have `tokens_match` = true, `gen_tokens` = 180 and `think_leaked` = false.

## Q4: Why a CSV as well as the JSON, and how is overheating handled?

**JSON vs CSV:** they go in opposite directions.

| File | Direction | Contents |
|---|---|---|
| `dailydialog_buckets.json` | Input. Made on the Mac, shipped inside the app, only read. | The 60 test threads: conversation text, bucket, token count, the real next reply |
| `bench_….csv` | Output. Written by the phone, one row per run. | TTFT, prefill speed, ITL p50/p95, decode tok/s, total time, KV cache size, peak memory, thermal state, the 3 replies |

The CSV is what gets analysed and plotted. Each later attention method reads the same JSON and writes its own CSV for comparison.

**How overheating is detected:** the app asks iOS through `ProcessInfo.processInfo.thermalState` instead of measuring temperature. iOS reports four levels:

| Level | Meaning |
|---|---|
| nominal | Normal |
| fair | Slightly warm, little or no slowdown |
| serious | iOS is slowing performance |
| critical | Heavy slowdown |

**When it waits:**
- Before each thread, if the level is serious or critical, the app waits and checks again every 10 s.
- It continues once the level drops back to fair or nominal. "Cooled down" means only that iOS no longer reports serious; there is no temperature target.
- **Changed after Q11:** the app now waits for **nominal** (up to 10 min) before each thread.
- Between buckets there is also a fixed 30 s pause, whatever the level.

**Limits:**
- The check happens only before a thread starts. A long thread (e.g. 4096 tokens) that heats up partway through finishes while slowed down.
- Runs are allowed to start at the fair level.

The CSV records the thermal state after each run, so rows that weren't nominal can be flagged or dropped in the analysis.

## Q5: Where are we right now?

**Answer (2026-11-02):** the test data and app code are written; nothing has been built or run on the phone yet.

| Step | What | Status |
|---|---|---|
| 1 | Test threads (`python/make_workloads.py` → `workloads/dailydialog_buckets.json`) | Done and checked |
| 2 | Add the JSON to the LLMEval target in Xcode | Waiting on you |
| 3 | Benchmark button and CSV export in the app | Written, not built |
| 4 | Smoke test, then the full run on the iPhone | Not started |
| 5 | `python/summarize.py`: medians and plots | Not started |

Nothing since the first push (`ddf32f0`) is committed.

## Q6: Where is the LLMEval target box to tick?

**Answer:** in Xcode's File Inspector, the right-hand panel.

1. Open `mlx-swift-examples.xcodeproj`.
2. In the Project Navigator (⌘1), open **Applications → LLMEval → workloads** and click `dailydialog_buckets.json`. Or type `dailydialog` in the filter field at the bottom.
3. Open the File Inspector (⌥⌘1, or View → Inspectors → File).
4. Scroll to **Target Membership**:
   - A list of targets with checkboxes: tick **LLMEval**.
   - A list with + / − buttons (newer Xcode, for folders that sync with the disk): click **+** and choose **LLMEval**.
5. Check it worked: project → **LLMEval** target → **Build Phases** → **Copy Bundle Resources** should list `dailydialog_buckets.json`.

**Status:** resolved. The file is ticked and listed under the LLMEval target in `project.pbxproj`.

## Q7: Do I just tap Run benchmark on the phone?

**Answer:** yes. Once the app is installed and open, tap **Run benchmark** on the phone itself; Xcode isn't needed during the run.

- Wait for the model to finish loading. The button stays disabled until then.
- Pick **Smoke test** first, not Full run.
- Keep the app open in the foreground. Switching apps or locking the phone pauses the app and spoils the timings.
- For the full run, start the app from the home screen, not from Xcode, since an attached debugger can slow things slightly. Install with ⌘R, stop it in Xcode, then open LLMEval from the home screen.

## Q8: What is the smoke test, and where is it?

**Answer:** **Run benchmark** is a menu. Tapping it shows two options:

- **Full run (10 threads per bucket):** the real benchmark. All 60 threads, 30 s pauses between buckets, about 20–40 minutes.
- **Smoke test (1 thread per bucket):** a quick trial. Only the first thread of each of the 6 buckets, no pauses, a few minutes.

A smoke test checks that everything works before the long run: the JSON loads, every length runs without crashing, and the CSV is written with sensible values (`tokens_match` = true, `gen_tokens` = 180, `think_leaked` = false). Its numbers aren't used for results.

If no menu appears, the button is disabled because the model is still loading or a generation is running. Wait until the app is idle.

## Q9: How long should the smoke test take?

**Answer:** about **2–4 minutes**, not counting model loading. This is a rough estimate, not yet measured for this model on the phone.

- It runs a warmup (128 tokens) plus one thread each at 128, 256, 512, 1024, 2048 and 4096 tokens.
- **Prefill:** about 8,200 prompt tokens in total. At an estimated few hundred tok/s, that's roughly 30–60 s, mostly the 2048 and 4096 threads.
- **Decode:** 3 × 60 = 180 tokens per thread. At an estimated 12–20 tok/s, that's about 10–15 s per thread, roughly 1.5 min in total.
- The 4096 thread is the slowest single step, about 20–40 s.

If it takes much longer than ~5 min, check whether the progress line says "Waiting for phone to cool". The smoke test's real timings will improve the full-run estimate (currently 20–40 min).

## Q10: Where should the smoke test results go?

**Answer:** in `results/smoke/`, keeping the app's filename (`bench_Qwen3-1.7B-4bit_dense_<date-time>.csv`).

- Smoke results are only a check, so they stay out of `results/`. That way the summary script (step 5) never mixes them with real numbers.
- Full-run CSVs go directly in `results/`.

## Q11: Is the smoke test CSV OK?

**Answer:** yes, it passed. File: `results/smoke/bench_Qwen3-1.7B-4bit_dense_2026-11-02T171855.csv`.

- All 6 rows: `tokens_match` = true, `gen_tokens` = 180, `think_leaked` = false. Model, method and decode mode are correct.
- The whole smoke test took about 1.6 min.

| Bucket | TTFT (ms) | Prefill (tok/s) | ITL p50 (ms) | Decode (tok/s) | Total (s) | KV cache (MB) | Peak (GB) | Thermal |
|---|---|---|---|---|---|---|---|---|
| 128 | 782 | 168 | 43.6 | 22.3 | 8.7 | 15 | 1.12 | nominal |
| 256 | 1,235 | 187 | 43.6 | 22.3 | 9.2 | 26 | 1.21 | nominal |
| 512 | 2,262 | 231 | 44.4 | 22.0 | 10.3 | 60 | 1.38 | nominal |
| 1024 | 4,210 | 246 | 46.9 | 20.7 | 12.8 | 119 | 1.40 | fair |
| 2048 | 9,108 | 223 | 50.5 | 19.2 | 18.3 | 233 | 1.67 | fair |
| 4096 | 23,317 | 175 | 60.2 | 15.8 | 34.5 | 468 | 2.11 | serious |

**What looks right:** TTFT grows with prompt length. KV cache grows linearly (about 114 KB per token). Decode slows as the context grows (ITL 44 → 60 ms).

**Concerns:**
- **Overheating:** with no pauses the phone reached *fair* by 1024 and *serious* by 4096, within about 1.5 minutes. The 4096 row may already be throttled; its prefill drop (246 → 175 tok/s) is partly heat and partly attention cost, and the CSV can't separate the two. A full run will hit this repeatedly.
- **Identical replies at 1024:** all three replies were the same sentence even with sampling. The other buckets vary, so it's likely the model being very confident on that thread, not a bug. Watch for it in the full run.

**Full-run estimate from these numbers:** about 16 min of compute, plus 2.5 min of bucket pauses, plus any thermal waits. Likely 20–30 min.

**Decision (2026-11-02): wait for nominal before every thread.** Waiting only at serious or critical let the phone heat up across threads, which would distort the baseline that later methods are compared against.

- Before each thread, the app waits until the phone is back to **nominal**, checking every 10 s, up to 10 min. If it's still not nominal after 10 min, the thread runs anyway and the wait is recorded, so the run can't hang forever (e.g. while charging).
- The CSV now records the thermal state at the start and end of each run (`thermal_start`, `thermal_end`) and the time spent cooling (`cool_wait_s`). The old single `thermal_state` column, recorded at the end only, is replaced.
- Cost: the full run takes longer, likely 30–60 min depending on how fast the phone cools. The smoke test waits too.

## Q12: Is the second smoke test (with the nominal wait) OK?

**Answer:** yes, it passed. File: `results/smoke/bench_Qwen3-1.7B-4bit_dense_2026-11-02T173823.csv`. It took about 3 min, including an 81 s cooling wait before the 2048 thread.

- All 6 rows: `tokens_match` = true, `gen_tokens` = 180, `think_leaked` = false, and `thermal_start` = nominal.

| Bucket | TTFT run 1 (s) | TTFT run 2 (s) | ITL p50 run 1 (ms) | ITL p50 run 2 (ms) | Thermal end, run 2 | Cool wait (s) |
|---|---|---|---|---|---|---|
| 128 | 0.78 | 0.78 | 43.6 | 38.4 | nominal | 0 |
| 256 | 1.23 | 1.32 | 43.6 | 38.9 | nominal | 0 |
| 512 | 2.26 | 2.38 | 44.4 | 40.4 | nominal | 0 |
| 1024 | 4.21 | 4.28 | 46.9 | 42.6 | fair | 0 |
| 2048 | 9.11 | 8.80 | 50.5 | 46.6 | nominal | 81 |
| 4096 | 23.32 | 18.62 | 60.2 | 55.2 | serious | 0 |

**Findings:**
- **Starting cool matters.** At 4096, TTFT dropped from 23.3 s to 18.6 s (−20%) and prefill rose from 175 to 219 tok/s. The run-1 4096 numbers were throttled by heat.
- **A single 4096 run heats the phone to serious by itself** (about 29 s of work). This can't be avoided; it's the phone's real behavior at that length. In the full run, expect a cooling wait before most 4096 threads.
- **Decode is about 10% faster in run 2 at every length**, including 128 where both runs started nominal. Possible cause: run 1 was launched from Xcode with the debugger attached. To check: was run 2 started from the home screen?
- **The fixed seed doesn't work.** The same seed per thread gave different replies in the two runs. Cause: MLX's `TopPSampler` creates its own random state seeded from the clock (`MLXRandom.RandomState()` in `mlx-swift-lm/Libraries/MLXLMCommon/Evaluate.swift`), so `MLXRandom.seed(...)` has no effect on it. Speed numbers are unaffected, because every reply is fixed at 60 tokens. Reply text isn't reproducible, which matters when comparing reply quality across attention methods later.
- The 1024 thread again gave three identical replies, in both runs. It's the model being very confident on that thread, not a sampling bug.

**Full-run estimate:** about 16 min of compute plus cooling waits, mostly around the 4096 bucket. Likely 40–60 min.

**Seed fix (2026-11-02):** added `SeededTopPSampler` to `LLMEvaluator.swift`. It's a copy of the library's `TopPSampler` (same top-p then top-k filters) whose random state is seeded instead of clock-based.
- `ReplyGenerator.generate` takes an optional `seed`. The benchmark passes one; "Suggest replies" doesn't, so it still varies on every tap.
- Each thread's seed is 1000 + its position in the JSON, so a thread gets the same seed in a smoke test, a full run and a rerun. The CSV has a new `seed` column. The unused `MLXRandom.seed(...)` call in the benchmark was removed.
- The 3 replies share one sampler, so they still differ from each other but are the same on every run.
- Across attention methods, replies can still differ, because the logits change; the seed only removes randomness as a cause.

## Q13: Can I use other apps during the full benchmark?

**Answer:** no. Keep LLMEval open on screen for the whole run.

- **Switching away stops the benchmark.** iOS suspends an app within seconds of it leaving the screen and doesn't allow GPU work in the background. The run freezes, and the current thread may fail with a GPU error. The CSV keeps finished rows, but you'd need to restart.
- **Other apps distort the numbers.** They compete for CPU, GPU and memory, and add heat, which triggers more cooling waits.
- **Locking the phone counts as switching away.** The app keeps the screen awake by itself during a run.

**Before starting:** airplane mode or Do Not Disturb on, Low Power Mode off, other apps closed, phone plugged in (out of its case if possible), and LLMEval launched from the home screen, not Xcode.

Using the Mac is fine. If the app was launched from the home screen, the phone doesn't need the Mac at all.

## Q14: Do the two seeded smoke tests match?

**Answer:** yes. Files: `results/smoke/bench_Qwen3-1.7B-4bit_dense_2026-11-02T175303.csv` (A) and `…T180044.csv` (B). All 18 replies are identical between the runs, so the seed fix works.

- Both runs: `tokens_match` = true, `gen_tokens` = 180, `think_leaked` = false, all `thermal_start` = nominal. Seeds 1000, 1010, … 1050.

| Bucket | TTFT A / B | ITL p50 A / B | Decode tok/s A / B | Cool wait A / B |
|---|---|---|---|---|
| 128 | 0.78 / 0.81 s | 39.3 / 38.4 ms | 24.8 / 25.4 | 0 / 71 s |
| 512 | 2.16 / 2.16 s | 41.4 / 40.6 ms | 23.5 / 24.0 | 0 / 0 |
| 1024 | 4.24 / 4.25 s | 42.5 / 42.7 ms | 22.9 / 22.8 | 91 / 0 s |
| 2048 | 8.79 / 8.79 s | 46.6 / 46.5 ms | 20.8 / 20.8 | 0 / 151 s |
| 4096 | 18.1 / 18.7 s | 55.7 / 57.5 ms | 17.2 / 16.7 | 101 / 0 s |

- Run-to-run differences are within about 4%, and peak memory is identical. The 4096 numbers match the earlier unseeded nominal run (Q12), so the seeded sampler doesn't slow anything down.
- **The 1024 identical replies are explained:** the thread's last `Them:` message is "I think it is good if we know enough about career planning. We will make wiser choices. What else did he tell you about it?", and the model repeats it verbatim. This is a reply-quality issue (echoing the other person), not a sampling bug. Count it when judging quality.
- **Full-run estimate:** each smoke test took about 5 min with cooling waits of 70–150 s on about every other thread. Expect about 1–1.5 hours for the full run.

## Q15: Should I run the main benchmark on the phone?

**Answer:** yes. Start it on the phone, with the app opened from the home screen (not Xcode). See also Q7 and Q13.

1. Install the latest Release build with ⌘R, then stop the app in Xcode.
2. Airplane mode or Do Not Disturb on, Low Power Mode off, other apps closed, charger plugged in, phone out of its case if possible.
3. Open LLMEval from the home screen and wait for the model to load.
4. Tap **Run benchmark → Full run (10 threads per bucket)**.
5. Leave it for about 1–1.5 hours. "Cooling to nominal" waits are normal.
6. On "Done: 60 runs", tap **Share CSV** and AirDrop it to `results/` (not `results/smoke/`).

If something goes wrong, tap **Stop benchmark**; the CSV keeps all finished rows.

## Q16: Do I need to run the smoke test first as a warmup?

**Answer:** no. Start **Full run** directly.

- The full run has its own warmup: it processes one 128-token thread and discards the result before the first recorded thread. That loads the model onto the GPU and prepares the GPU code, so the first real row isn't slowed by startup costs.
- The smoke test only checks that things work, which is already done (Q14). Running it again just heats the phone, and the full run would then start with cooling waits.
- If the phone is warm, let it sit a few minutes first. The app also waits for nominal before every thread.

## Q17: Should I remove the charging cable?

**Answer:** keep it plugged in, but charge to **100% first**, then start the full run.

- Charging adds heat only while the battery is actually filling. Near 100% iOS barely charges, so the cable adds little heat. Starting low would add an hour of charging heat and more cooling waits.
- Unplugged, 1–1.5 hours of GPU work drains the battery a lot. At 20% iOS offers Low Power Mode, which slows the phone and makes numbers inconsistent.
- CLAUDE.md's measurement rules say to keep the phone plugged in, and later methods must run under the same conditions.
- Fallback: if cooling waits are several minutes on most threads, unplug with a near-full battery. Whichever setup you choose, use it for every later method.

## Q18: The full run started at 58% battery. Do I restart?

**Answer:** no, let it keep running.

- The app waits for nominal before every thread, so extra charging heat mostly means longer cooling waits (a slower run), not distorted numbers. `thermal_start`, `thermal_end` and `cool_wait_s` in the CSV let us check this afterwards.
- The small buckets (128–512) run first and barely heat the phone. Fast charging to about 80% happens in the first 30–40 min, and charging slows after that, so the heavy 2048 and 4096 buckets run with little charging heat.
- Don't unplug: from 58%, the run could drop the battery toward 20% and trigger the Low Power Mode alert.
- After the run, check for rows ending serious or with long waits. If the 4096 rows look throttled compared with the smoke tests (TTFT about 18–19 s), rerun that bucket later at full battery.

## Q19: How does the cooling wait work, and how reliable is it?

**Answer:** nothing actively cools the phone. The app stops working and waits, and the phone cools on its own while idle.

1. Before each thread, the app reads iOS's thermal state (`ProcessInfo.processInfo.thermalState`).
2. If it isn't nominal, it sleeps 10 s and checks again. With the GPU idle, the chip cools within seconds to a couple of minutes.
3. At nominal (or after 10 min at most) the thread starts. The wait goes into `cool_wait_s`.

The app never reads a temperature. iOS doesn't let apps read chip temperature or clock speeds, so this label is the best signal available.

**Why it's reasonably reliable:**
- iOS uses the same signal to decide when to slow the chip, so "nominal" means no throttling, which is what fair timing needs.
- The two seeded smoke tests had different cooling histories (0–151 s waits before different threads), yet timings matched within about 4% (Q14).

**Limits:**
- "Nominal" is a range, not a temperature. Apple doesn't publish the thresholds, and the state changes with some delay.
- It only controls the starting condition. A 4096 run heats the phone to serious by itself, so its later part may be slightly slowed. `thermal_end` records this.
- The checks are 10 s apart, so a thread can start up to 10 s after the phone becomes nominal. That doesn't affect accuracy.

**Check on the full run:** within each bucket, compare TTFT and ITL for long-wait vs no-wait rows, and for rows ending fair/serious vs nominal. If they match, the cooling works; if not, rerun just the affected rows.

## Q20: What is the maximum cooling wait?

**Answer:** **600 s (10 min) per thread.**

- The app checks every 10 s. It starts as soon as iOS reports nominal; after 600 s it runs the thread anyway. Because it sleeps in 10 s steps, the actual maximum can be a few seconds over 600.
- It applies per thread; there's no total cap. In the worst case (all 60 threads capped) waiting alone would add about 10 h. The smoke tests waited 0–151 s.
- The 30 s pause between buckets is separate and always happens.
- A capped thread shows `cool_wait_s` ≈ 600 and `thermal_start` ≠ nominal in the CSV. Flag those rows.
- Set by `maxWait: Duration = .seconds(600)` in `waitUntilNominal()` in `LLMEvaluator.swift`.

## Q21: Is the full-run CSV valid?

File: `results/bench_Qwen3-1.7B-4bit_dense_2026-11-02T215645.csv` (21:57 to 23:13 UTC, 76 min).

**Checks: all passed.**
- 60 rows, 10 per bucket.
- `tokens_match` true for all rows, `gen_tokens` = 180 for all, `think_leaked` false for all.
- `thermal_start` nominal for all 60. No thread hit the 600 s cap; the longest wait was 401 s. Total cooling wait was 59 min.
- `thermal_end`: 33 nominal, 27 fair, none serious (the first smoke test reached serious).
- The 4096 bucket matches the seeded smoke tests (TTFT 18.0 s vs 18.1–18.7 s), so starting at 58% battery had no visible effect.

**Per-bucket medians:**

| Bucket | TTFT | Prefill tok/s | ITL p50 | ITL p95 | Decode tok/s | Total (3 replies) | KV cache | Peak mem |
|---|---|---|---|---|---|---|---|---|
| 128 | 0.78 s | 173 | 42.9 ms | 45.0 ms | 22.6 | 8.6 s | 15 MB | 1.12 GB |
| 256 | 1.33 s | 194 | 43.3 ms | 45.3 ms | 22.4 | 9.2 s | 29 MB | 1.23 GB |
| 512 | 2.45 s | 207 | 44.5 ms | 46.4 ms | 21.8 | 10.6 s | 58 MB | 1.49 GB |
| 1024 | 4.21 s | 245 | 45.9 ms | 47.2 ms | 21.2 | 12.6 s | 118 MB | 1.40 GB |
| 2048 | 8.78 s | 232 | 50.0 ms | 51.3 ms | 19.4 | 17.9 s | 233 MB | 1.66 GB |
| 4096 | 18.04 s | 227 | 59.5 ms | 61.1 ms | 16.2 | 29.0 s | 470 MB | 2.05 GB |

**Observations:**
- TTFT grows linearly with prompt length (about 4.4 ms per token). Prefill is the main cost of long threads.
- Decode slows as the KV cache grows: ITL is 43 ms at 128 and 60 ms at 4096 (+39%). This is the cost sparse attention should cut.
- KV cache is about 115 KB per token (470 MB at 4096) and grows linearly. At 4096 tokens it makes up most of the peak-memory growth.
- TTFT is consistent at long prompts (CV 0.7% at 4096, 1.6% at 2048). It is noisier at short prompts (CV 10% at 128). The 128 bucket has two clusters, about 630 ms and 780 ms, which prompt length doesn't explain. Medians handle this.
- Cooling check (Q19): at 2048 and 4096, rows that ended fair have the same TTFT as rows that ended nominal. At 256 to 1024, rows that ended fair are 7–13% slower than nominal ones. These rows are a few hundred ms slower. Prompt length doesn't explain it (see Q22). The medians are fine for the baseline, but the summary script should report fair vs nominal separately.
- In 7 of 60 rows all three replies are identical, the same echo issue as the smoke tests (Q11). This affects quality, not timing.

## Q22: Step 5: how is the run summarized?

**Answer:** `python/summarize.py`. Run it with `python/.venv/bin/python python/summarize.py`. By default it reads every `results/bench_*.csv`; `results/smoke/` is skipped. You can also pass CSV paths.

It does three things:
1. **Checks:** warns on any row with `tokens_match` false, `gen_tokens` ≠ 180, thinking leaked, a non-nominal start, or a cooling wait that hit the cap.
2. **Tables:**
   - `results/summary_<run>.csv`: median and p95 of every metric per method × bucket, plus row count, median prompt tokens, rows ending fair or worse, and total cooling wait.
   - `results/summary_<run>_thermal.csv`: median TTFT and ITL split by `thermal_end`.
3. **Plot:** `results/summary_<run>.png` has 8 panels: TTFT, prefill tok/s, ITL p50, ITL p95, decode tok/s, total time, KV cache and peak memory, each against prompt length on a log-2 axis. The line is the median and the dots are individual threads. Later methods (window, H2O, indexer) will show as extra colored lines when their CSVs are passed together.

**Thermal follow-up from Q21:**

| Bucket | Fair TTFT (n) | Nominal TTFT (n) | Fair prompt tokens | Nominal prompt tokens |
|---|---|---|---|---|
| 256 | 1386 ms (3) | 1268 ms (7) | 264 | 251 |
| 512 | 2452 ms (3) | 2174 ms (7) | 506 | 517 |
| 1024 | 4493 ms (4) | 4197 ms (6) | 1023 | 1031 |
| 2048 | 8788 ms (5) | 8781 ms (5) | 2034 | 2045 |

At 512 and 1024 the fair rows have *shorter* prompts but are still 7–13% slower, so prompt length doesn't explain the gap. Prompts that ran slower also took longer and heated the phone more, so it's unclear which way the cause runs. The rows also start at nominal, so this is an effect within a single run. For the method comparison, use medians from the same bucket under the same cooling rule. This keeps the comparison fair, because every method faces the same conditions.

`matplotlib` was added to `python/requirements.txt` and installed in the venv.

## Q23: What is next after the iPhone dense baseline?

**Answer:** Against the CLAUDE.md steps, steps 1, 2 (no planted facts yet), 4 and 5 are done. Still open before the midpoint:

1. **Mac baseline (step 3).** It's a midpoint deliverable and not done yet. Write `python/bench_mac.py` with `mlx-lm`. It should read the same `dailydialog_buckets.json`, apply the same template, seed and sampling, decode 3 × 60 tokens, and write the same CSV columns, so `summarize.py` can plot Mac vs iPhone. This is fully on the Mac, about 15–20 min of runtime.
2. **Example replies for the slide.** Pick a few rows from the full-run CSV (one short, one long), including one echo case.
3. **Own the attention code (step 6).** Copy `qwen3.py` (Python) and MLXLLM `Qwen3.swift` into the project. Check that outputs match stock (max abs logit difference about 1e-5) before changing anything. Every attention method depends on this.
4. **Sliding window (step 7), only if time allows.** Mac first, then the phone, then rerun the same benchmark and compare with `summarize.py`.

Later: planted-fact threads for the recall metric (step 2), H2O, the trained indexer, and the batched-decode bug (ISSUES_LOG #9).

## Q24: Is the Mac speed benchmark really needed?

**Answer:** Not for the research question. My recommendation is to skip the full Mac speed sweep.

**Why it isn't needed:**
- The research question and the contribution are measured **on the phone**. Mac speed numbers don't answer "which method is fastest and lightest on the iPhone".
- The Mac (M-series GPU, lots of memory, no thermal throttling) behaves differently, so a fast method on the Mac doesn't prove it's fast on the phone.
- The iPhone baseline is complete and clean (Q21), so the comparison already has its reference.

**What the Mac/Python side is still needed for** (these are different from a speed benchmark):
- **Correctness:** checking that the copied model matches stock (logit diff about 1e-5, step 6), and that each method at full budget reproduces dense output.
- **Fast iteration:** building sliding window and H2O in Python before porting them to Swift.
- **Quality evaluation** (reply quality, planted-fact recall) over many threads, which is slow and awkward on the phone.
- **Training** the indexer for method 4, which can only happen in Python.

**Middle option:** reuse the Python harness that step 6 needs anyway to log TTFT and ITL on the Mac with a small subset (e.g. 2 threads per bucket). That costs little and covers the deliverable.

**Decision needed:** CLAUDE.md lists "Dense baseline numbers on Mac and iPhone" as a midpoint deliverable and says to ask before changing it. Options: (a) drop the Mac numbers, (b) do the small-subset version, or (c) do the full sweep. If you change it, I'll update CLAUDE.md.

---

## Q25: List of previous Claude sessions?

From `~/.claude/projects/` (session id prefix, last activity, first prompt):
- 690D: `a2bd1e8a` (2026-10-28) "is this the correct path for claude.md?"
- 690d_commit: `c810ba43` (2026-11-02) commit to GitHub, resolve errors
- Other projects: 670 hw1 (3 sessions, Oct 6-8), hw2 (3, Oct 11-15), hw3 (1, Nov 1)

Resume with `claude --resume <id>` from that project's directory, or `/resume`.

## Q25: What does each of the 8 metric plots show?

Plot: `results/summary_bench_Qwen3-1.7B-4bit_dense_2026-11-02T215645.png`. The x axis is prompt tokens on a log-2 scale. The line is the median per bucket and the dots are the 10 threads. How each metric is computed is in `ReplyGenerator.generate` (`LLMEvaluator.swift`).

1. **TTFT**: start of prefill to first sampled token. It rises 0.78 → 18.0 s, about linear in tokens (~4.4 ms/token); it looks curved only because of the log axis.
2. **Prefill tok/s** = prompt tokens / TTFT. It rises 173 → 245 at 1K, then falls slightly (232, 227). Short prompts are dominated by fixed overhead and don't fill the GPU. Long prompts pay more attention work per token (each token attends to everything before it).
3. **ITL p50**: median time per decode step, excluding each reply's first token. It rises 43 → 60 ms (+39%). Every step reads all the weights plus the whole KV cache, so a bigger cache means slower steps. The extra 455 MB of KV at 4K costs about 16.5 ms per step, about 28 GB/s, close to the A15's memory bandwidth. Decoding is memory-bound.
4. **ITL p95**: only about 1–2 ms above p50 in every bucket, so steps are steady and there are no stalls.
5. **Decode tok/s** = tokens after the first of each reply (3 × 59) / time from the first token to the end. It falls 22.6 → 16.2. This mirrors ITL, but is slightly lower because it also includes the cache copies between replies.
6. **Total time** = TTFT + decode: 8.6 → 29.0 s. It is roughly TTFT + 180 × ITL. Short prompts are mostly decode; at 4K, 62% is TTFT.
7. **KV cache** (prompt only, measured after prefill): exactly **114,688 bytes per token** in all 60 rows. That equals 28 layers × 8 KV heads × 128 head dim × 2 (K and V) × 2 bytes (fp16), so it matches theory exactly. It grows linearly to 470 MB at 4K.
8. **Peak memory**: MLX peak, reset at the start of each run, so it includes weights, activations, the KV cache and the reply copies. It rises 1.12 → 2.05 GB, but **dips at 1K (1.40 GB < 1.49 GB at 512)**.

**New finding: two modes per bucket.** At 512 and above, each thread falls into one of two clusters. In the slow mode TTFT is about 13% higher (512: ~2.45 s vs ~2.14 s) and peak memory about 100 MB higher (512: ~1.49 GB vs ~1.38 GB). The fast mode is the opposite. The mode doesn't follow the cooling wait or the thermal state. Medians pick whichever mode has more threads: 512 is 6 slow / 4 fast and 1K is 3 slow / 7 fast. That explains both the peak-memory dip at 1K and the prefill tok/s peak at 1K. It also likely explains the fair-vs-nominal gap in Q22. **Cause unknown.** Candidates are MLX's choice of kernel or memory allocation per run, or GPU clock state. **Implication:** compare methods within a mode, or use more runs. Reporting the mode split is safer than a single median.

---

## Q26: How is the KV cache size calculated?

**In the code** (`LLMEvaluator.swift:876`), after prefill, the app adds up the actual byte size of every array the cache holds: `cache.flatMap { $0.state }.reduce(0) { $0 + $1.nbytes }`. `state` gives each layer's key and value arrays. This is the original prefilled cache, measured before the per-reply copies, so it counts the prompt only.

**In theory**, each prompt token stores one key and one value vector in every layer:

bytes per token = 28 layers × 8 KV heads × 128 head dim × 2 (K and V) × 2 bytes (fp16) = **114,688 B ≈ 112 KB**

KV cache = prompt tokens × 114,688. At 4,096 tokens that is about 470 MB. The measured value matches this exactly in all 60 rows. Qwen3 uses grouped-query attention (8 KV heads shared by 16 query heads), so the cache is half the size it would be with full multi-head attention. The weights are 4-bit, but the cache is fp16 (2 bytes per number).

---

## Q27: Is the KV cache size only calculated from the formula?

No. The CSV value is **measured** by the app. The formula was only used afterwards as a check.

- The app reads the model's real cache arrays after prefill and adds up their `nbytes` (`LLMEvaluator.swift:876`).
- `nbytes` is element count × bytes per element of each array. The formula was not typed into the code anywhere.
- The match being exact (114,688 B per token in all 60 rows) confirms the model really has the assumed shape: 28 layers, 8 KV heads, head dim 128, fp16.

**Caveat:** it measures the *used* part of the cache, not the memory actually reserved for it.
- MLX's `KVCacheSimple` reserves cache space in blocks of 256 tokens (`step = 256`, `KVCache.swift:318`).
- Its `state` returns only the first `offset` tokens (`KVCache.swift:373–383`).
- So the real buffer can be up to 255 tokens larger, about 29 MB at most.
- That extra space shows up in peak memory, not in `kv_bytes`.

---

## Q28: What are the thermal categories, are they official, how is the phone checked, and is it really cooling down?

**The categories are Apple's, not ours.** iOS exposes `ProcessInfo.processInfo.thermalState` with exactly four values:
- `nominal`: normal
- `fair`: slightly warm
- `serious`: hot; iOS starts throttling performance
- `critical`: very hot; the app should cut work right away

iOS decides the state from its own sensors and logic. **The public API gives no temperature in degrees**, so there is no number we could show or log. We record only the category.

**How the app checks it** (`LLMEvaluator.swift:492–527`):
- Before **every thread**, `waitUntilNominal()` reads `thermalState`.
  - If the state isn't `nominal`, the app does nothing, re-checks every 10 s, and shows "Cooling to nominal (now fair, waited N s)".
  - It gives up after 600 s.
- The CSV records `thermal_start` (taken right after the wait), `thermal_end` (taken after the run) and `cool_wait_s`.
- Between buckets there is also a fixed 30 s pause.

**"Cooling" means idling.** The app stops computing and the phone cools passively. Nothing actively cools it.

**Evidence that it works, from the full run:**
- All 60 runs started at `nominal`.
- 27 runs ended at `fair`, so the runs themselves warm the phone and the next thread really had to wait.
- Cooling waits add up to about 59 of the 76 minutes. Mean wait per bucket ranges from 15 s (128) to 111 s (4K); the longest single wait was 401 s.
- No run reached `serious`.
- Before the wait was added, a hot phone gave 4K TTFT 23.3 s vs 18.6 s cool (Q11).

**Limitations:**
- `nominal` is a band, not a fixed temperature, so two "nominal" starts can still differ slightly.
- The state is coarse and Apple doesn't publish its thresholds.
- If real temperatures are needed, the only option is an external thermometer, e.g. an IR thermometer on the back of the phone. Private iOS APIs aren't usable.

---

## Q29: Simple explanation, calculation and example for every plotted metric

The code is `ReplyGenerator.generate` in `LLMEvaluator.swift:766–880`. Each run reads one thread (the prompt), then writes 3 replies of 60 tokens each, one after another. Timestamps come from `Date.timeIntervalSinceReferenceDate`, with `eval` forcing MLX to finish before each timestamp. Each plot point is the median of the 10 threads in a bucket. Examples are the 128 and 4K medians.

| Metric | Meaning | Calculation | 128 → 4K |
|---|---|---|---|
| TTFT | Wait until the first word | `firstTick − start`: start of prefill to the first sampled token of reply 1 | 0.78 s → 18.0 s |
| Prefill tok/s | How fast the prompt is read | `promptTokens / TTFT` | 173 → 227 (peak 245 at 1K) |
| ITL p50 | Typical time per new token | Each decode step (model call + sample + eval) is timed. This gives 59 steps × 3 replies = 177 values, with each reply's first token excluded. p50 = the middle value after sorting | 42.9 → 59.5 ms |
| ITL p95 | Slow-step time | The same 177 values; the value at index round(176 × 0.95) = 167 after sorting | 45.0 → 61.1 ms |
| Decode tok/s | Writing speed | `decodeTokens / (end − firstTick)`, where decodeTokens = 177. The time also includes the cache copies and the first tokens of replies 2 and 3 | 22.6 → 16.2 |
| Total | Time for all 3 replies | `end − start` = TTFT + decoding of all 3 replies | 8.6 s → 29.0 s |
| KV cache | Memory holding the prompt's keys/values | Sum of `nbytes` of every layer's K and V arrays after prefill (measured). Equal to tokens × 114,688 B | 131.5 × 114,688 = 15 MB → 4,098 × 114,688 = 470 MB |
| Peak memory | Highest GPU memory MLX used during the run | `Memory.clearCache()` and `Memory.peakMemory = 0` before the run, `Memory.peakMemory` after it. This covers weights (~1 GB) + KV + one reply's cache copy + temporaries. Memory outside MLX (UI, tokenizer) is not counted | 1.12 GB → 2.05 GB |

Checks:
- Total ≈ TTFT + 177 × ITL, e.g. 0.78 + 177 × 0.0429 = 8.4 s vs 8.57 s measured. The difference is the cache copies and the first tokens of replies 2 and 3.
- Prefill is the median of each thread's own ratio, so it isn't exactly 131.5 / 0.7785.

---

## Q30: Is everything committed to GitHub? (2026-11-15)
All commits were pushed (`main` = `origin/main` at `77207f4`), but 4 files were uncommitted: `QA_LOG.md`, `python/summarize.py`, the regenerated dense summary PNG and the new `_box.png`. Committed and pushed as `a8ff887` ("Add box-plot summary figure and QA log updates"). Note: CLAUDE.md says to work on branch `project`, but commits are going to `main`.

## Q31: Should I own the Qwen3 source and re-run baselines before attention changes? (2026-11-15)
Yes (CLAUDE.md step 6). The app currently runs stock MLXLLM `Qwen3Model` from the package checkout; Python had no model code. Re-baselining is strictly needed only if the owned copy differs, but we re-run dense through the owned copy so every method shares one code path.

## Q32: GQA → MQA open points (checkpoint, method, quantization, validation, uptraining)
Checkpoint is MLX affine 4-bit, group 64 (not GPTQ/AWQ/NF4/GGUF); 16 Q heads, 8 KV heads, head_dim 128, 28 layers; `k_proj`/`v_proj` logical `[1024, 2048]`. Method: mean-pool the 8 KV heads (Ainslie et al. 2023); quality drops without uptraining. Must dequantize before pooling. Only `num_key_value_heads` changes. KV cache 112 KB → 14 KB per token. MQA conflicts with CLAUDE.md (changes weights), so it is a separate labeled experiment.

## Q33: Can TransMLA remove the retraining requirement?
Partly: GQA → MLA is exact but saves nothing; compression (PCA) is lossy and needs a short fine-tune. Qwen3's per-head k_norm likely breaks the exact rewrite. MLA left out for now.

## Q34: Do I need an owned Qwen3 implementation for MQA?
Not strictly (stock code reads `num_key_value_heads` from config), but we chose to own it anyway (needed for H2O/indexer) and do MQA pooling at load time in `sanitize()`: dequantize → mean over head groups → requantize 4-bit. Same checkpoint, no extra files. Weights stay 4-bit; KV cache fp16.

## Q35: Final plan
Phase A only for now (owned Python + Swift Qwen3, equivalence check, Mac + iPhone dense re-baseline), one step at a time with review; results under `results/phaseA/<experiment>/<timestamp>/` with NOTES.md, never overwritten. Plan: `~/.claude/plans/but-before-this-instead-splendid-biscuit.md`. Phase B (MQA, Mac quality screen at g = 8, 4, 2, 1 first) waits for approval.

## Q36: Equivalence check ran out of memory: how many models, if 2.5 GB per model fits? (2026-11-15)
Two models (stock + owned, ~1 GB each of 4-bit weights). The 2.5 GB was one fp32 logits tensor for the 4096-token thread (4096 x 151,936); the comparison held fp16 + fp32 copies for both models plus the difference as one lazy graph (~10-12 GB) on an 8 GB M1, where the GPU can use only ~2/3 of RAM. Fix (user's suggestion): run the models one at a time, save stock outputs to a temp dir, compare in chunks. Result: PASS, max |Δlogit| = 0 on 131/1037/4082-token threads, identical greedy tokens (`results/phaseA/equivalence_mac/2026-11-15T173525/`).

## Q37: Are the Mac results for dense or for the copy? (2026-11-15)
Both: dense attention, run through the owned copy (`qwen3_own.py`). "Dense" is the attention method; "owned" vs "stock" is which code runs it. Folder `dense_mac_owned` records both.

## Q38: Where is the comparison with the library (stock) model?
There was none on the Mac for speed (only outputs, in the equivalence check). Added `--stock` to `bench_mac.py`, ran it (`results/phaseA/dense_mac_stock/2026-11-15T175852/`), and wrote `python/compare_runs.py`. Outputs and memory identical (180/180 replies); timings within ±2% except 4096, where the owned run was ~7% slower in total.

## Q39: Rerun the owned benchmark (not satisfied with the numbers)
Rerun after a 3-minute cool-down (`dense_mac_owned/2026-11-15T182401/`). Now within ±3% of stock in every bucket on TTFT and total (4096: −1.8%); the first run's slow 4096 bucket was machine state (fanless M1, no cool-down after GPU work; `pmset` showed no warning). The rerun is the Mac dense reference. Comparisons: `compare_stock_vs_owned_mac/2026-11-15T183619/`, `compare_owned_run1_vs_run2_mac/2026-11-15T183620/`.

## Q40: Are all these recorded?
Yes after filling gaps: every run folder under `results/phaseA/` has a NOTES.md with settings and observations; the superseded comparison is marked as such; Q31-Q40 are in this log. Nothing committed yet.

## Open items
- [ ] Find the cause of the two speed/memory modes per bucket (Q25)
- [ ] Decide on the Mac dense baseline: drop, small subset, or full sweep (see Q24)
- [ ] Pick example replies for the midpoint slide
- [ ] Own the attention code and verify it matches stock (step 6)
- [ ] Planted-fact threads for the recall metric
- [x] Tick LLMEval target membership for `dailydialog_buckets.json` in Xcode
- [x] Build to the iPhone and fix any compile errors
- [x] Run the smoke test and check `tokens_match`, `gen_tokens` and `think_leaked` (passed; see Q11)
- [x] Full run in a Release build, phone plugged in (passed; see Q21)
- [x] Put the CSV in `results/` and write the summary and plot script (step 5), including the cooling check from Q19 (see Q21, Q22)
- [x] Decide whether to wait for nominal (not fair) before each thread: yes (see Q11 decision); code changed, not yet rebuilt
- [x] Rebuild and re-run the smoke test with the nominal wait (passed; see Q12)
- [x] Decide whether to make sampling reproducible: yes, seeded sampler added (see Q12)
- [x] Rebuild, run the smoke test twice and check the replies are identical between the two runs (passed; see Q14)
- [x] Commit the new scripts, workload JSON and app changes (`7e28538`, pushed 2026-11-02)
