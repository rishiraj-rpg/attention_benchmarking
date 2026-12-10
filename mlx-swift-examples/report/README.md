# Workshop report (Overleaf project)

Upload `overleaf_report.zip` to Overleaf (New Project -> Upload Project). Main file: `main.tex`.
Compiler: pdfLaTeX (Overleaf default); bibliography: BibTeX (`references.bib`, IEEEtran style).

```
main.tex              document class (IEEEtran conference), packages, title, \input of sections
sections/             abstract, introduction, related, system, methods, experiments, discussion, conclusion
figures/              vector PDFs + app screenshot (PNG); medians.csv = numbers behind the figures
references.bib
```

## Regenerating the figures
All plots come from existing benchmark CSVs in `results/` (no new measurements):

    python/.venv/bin/python python/make_paper_figures.py

Sources (iPhone runs, recall runs) are listed at the top of that script. Numbers quoted in the text are
from the same CSVs (`figures/medians.csv`) or from the NOTES.md / SUMMARY.md of the cited result folders:
`results/sliding/`, `results/kv_heads/SUMMARY.md`, `results/transmla/SUMMARY.md`, `results/pruned_sft/`.
Pruned-model quality and its ablations come from the final presentation (teammate's evaluation in a
separate repository).
