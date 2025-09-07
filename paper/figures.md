# Figures

- Reliability diagrams: export from `outputs/*_rel.png`.
- Confidence histograms: add via `plots.py` if desired.
- Confusion matrices: optional for qualitative error patterns.

Instructions:
1. Run ablations:
   ```
   python -m experiments.run_ablations --epochs 1 --limit 1000 --methods uncal,temp,iso,da
   ```
2. Copy images from `outputs/` into `paper/figs/` and include in LaTeX or embed in Markdown.
