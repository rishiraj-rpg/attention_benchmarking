# Final report, version 2 (Overleaf project)

Same results as `report/`, restructured to tell the story of the final presentation
(`FINAL_PRESENTATION_updated.pptx`), with space reserved for the GQA-4 recall fine-tune.
`report/` is untouched. Main file: `main.tex` (pdfLaTeX + BibTeX, IEEEtran conference). 10 pages.

To use on Overleaf: upload `overleaf_report_v2.zip` (New Project -> Upload Project).

## How it follows the slides

| Slides | Section |
|---|---|
| 1-2 Title, contribution | Title, abstract, I Introduction (five contributions, four prior methods reproduced) |
| 3 Model choice | III-A, Fig. 1 (`model_choice.pdf`) |
| 4 System and device integration | III-B, Fig. 2; III-C workloads and metrics |
| 5 GQA-8 baseline | IV |
| 6 Compression techniques applied | IV-A, Table I (two groups: attention / memory) |
| 7-9 Techniques 1-3 | V-A to V-C |
| 10 Latency and memory, attention methods | V-D, Table II, Fig. 4 |
| 11 Accuracy, attention methods | V-E, Table III, Fig. 5 |
| (new) GQA-4 recall fine-tune | V-F, Table IV: **reserved** |
| 12 Ablations, attention methods | V-G, Table V (upper part) |
| 13 Technique 4 | VI-A, Fig. 6 left |
| 14 Latency and memory, pruned model | VI-B, Table VI |
| 15 Accuracy, pruned model | VI-C, Fig. 6 right |
| 16 Ablations, pruned model | VI-D, Table V (lower part) |
| 17 Trade-offs | VII, Fig. 7, Table VII |
| 18 Final system | VIII, Table VIII: the slide's projection next to the Dec 9 measurement |
| Demo | Code and Demo |

## What is new compared with `report/`

- Order: Part 1 (attention) and Part 2 (memory) each go technique -> latency -> accuracy -> ablations,
  then trade-offs and the final system, as in the talk. `report/` used methods / experiments / discussion.
- Model choice (949-thread size ladder, 4-bit cost, fine-tune), which `report/` did not have.
- Pruned model: file composition and judge-score figure, the "redundancy-aware score" ablation,
  the held-out numbers behind 1.54 -> 1.65.
- Final system as projected (slide 18) vs. measured.
- Limitations adds the uncalibrated judge and the synthetic share of the 949 threads.
- Peak memory of the combined system is -33% (1,365 / 2,052 MB = -33.5%); one NOTES file says -34%.

## Reserved: GQA-4 recall fine-tune

All of it hangs on one switch and a few macros at the top of `main.tex`:

1. Fill in `\RFa` ... `\RFf`, `\RFall`, `\RFlong` (recall, greedy), `\RFkl`, `\RFtop` (vs. GQA-8 at 4K),
   `\RFtrain` (training time). They fill Table IV, one row of Table III and one row of Table VII.
2. Write the three paragraphs (Method, Result, Reading) under `\ifrecallfix` in
   `sections/gqa4_recall_fix.tex`. The first paragraph of that subsection states a hypothesis
   (the distillation objective, not the smaller cache, lost the recall); adjust it if the result says otherwise.
3. Change `\recallfixfalse` to `\recallfixtrue`. The yellow box and marks disappear, and the sentences
   marked `RECALL-FIX` in `abstract.tex`, `tradeoffs.tex` and `conclusion.tex` switch to placeholders to rewrite.
4. Add the fine-tuned model to the recall figure:
   `python/.venv/bin/python python/make_report_v2_figures.py --gqa4-ft-recall <eval_recall summary.csv>`

Speed and memory of GQA-4 depend only on tensor shapes, so Table II needs no new row.

## Figures

    python/.venv/bin/python python/make_report_v2_figures.py

`python/make_report_v2_figures.py` imports `make_paper_figures.py` (same iPhone CSVs, same
`medians.csv`, checked identical to `report/figures/medians.csv`) and adds `model_choice.pdf` and
`pruned_model.pdf`. The numbers of those two come from the keyboard repo and are written at the top of
the script with their sources (`eval/runs/summary.csv`, `docs/NEURON_PRUNING_PLAN.md`).
The PDFs here were rendered on Linux, where matplotlib falls back to STIX for Times; rerunning on the
Mac gives Times New Roman.

## Before submitting

- Author contributions block at the end of `sections/conclusion.tex` is commented out.
- 10 pages against 8 for `report/`. If there is a page limit, the cheapest cuts are Section II
  (background) and Table VII, whose numbers are also in Tables II-III.
- The judge is called "a judge model" and the teacher "GPT-6 Luna", as on the slides.
