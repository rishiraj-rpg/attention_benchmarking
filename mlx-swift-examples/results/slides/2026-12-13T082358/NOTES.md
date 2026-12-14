# Slide recall figure with the GQA-4 recall fine-tune (2026-12-13)

`recall_ft.png`: same panels and style as `make_slide_figures.py` (recall.png), with GQA-8 naming and a
"+ recall fine-tune" line in the GQA-4 panel. Used on slide 11 of `FINAL_PRESENTATION_recallft.pptx`
(repo root), which updates slides 2, 11 and 17 of FINAL_PRESENTATION_measured.pptx with the recall fine-tune result.

Inputs: results/sliding/recall_mac/2026-12-01T170802, results/kv_heads/recall_mac/2026-12-01T203535,
results/kv_heads/recall_mac/2026-12-12T131111 (fine-tuned GQA-4: 100/100/90/90/70/70%, 87% overall).

Rebuild from mlx-swift-examples/: `python/.venv/bin/python results/slides/2026-12-13T082358/make_recall_ft.py`
(writes a new timestamped folder).
