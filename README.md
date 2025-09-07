# Drift-Aware Calibration under Covariate Shift

Short description: Label-free, test-time temperature adaptation that improves probability calibration under distribution drift with near-zero overhead. Includes strong baselines, Streamlit GUI, ablations, and a paper scaffold.

## Highlights
- Drift-aware temperature scaling: adapts a single parameter at test time by matching validation vs test confidence statistics (no labels, no retraining).
- Strong baselines: Uncalibrated, Temperature, Isotonic-on-Confidence.
- Metrics and plots: Accuracy, NLL, Brier, ECE, reliability diagrams.
- Reproducible pipeline: single command to run experiments and populate paper figures.
- CPU-friendly: runs on CPU in minutes; supports GPU if available.

## Quickstart
Requirements: Python 3.12 recommended (Windows ok). Inside PowerShell:
```powershell
cd .\drift_calibration
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Epochs 1 -AblationLimit 1000 -DriftAwareLimit 500
```
This will:
- Create/activate a virtualenv
- Install dependencies
- Run ablations and drift-aware experiments
- Copy plots into `paper/figs/`
- (Optional) Launch GUI with `-WithGUI`

GUI (optional):
```powershell
cd .\drift_calibration
.\.venv\Scripts\Activate.ps1
streamlit run src/app_streamlit.py
```

## Manual usage
Install:
```powershell
cd .\drift_calibration
.\.venv\Scripts\Activate.ps1  # if already created
pip install -r requirements.txt
```
Baselines:
```powershell
python -m experiments.run_baselines --epochs 1 --limit 500
```
Drift-aware CLI (CSV to `outputs/results.csv`):
```powershell
python -m experiments.run_driftaware --epochs 1 --limit 500
```
Ablations + figures (CSV to `outputs/ablations.csv`):
```powershell
python -m experiments.run_ablations --epochs 1 --limit 1000 --methods uncal,temp,iso,da
```

## Method overview
- Temperature scaling fits \(T\) on validation by minimizing NLL; at test time logits are scaled by \(1/T\).
- Isotonic-on-confidence learns a 1D monotone map from confidence to empirical correctness.
- Drift-aware temperature (ours): at test time, line-search a multiplier \(m\) to align average confidence of test logits with validation; use \(T' = mT\). Improves ECE/Brier while preserving accuracy.

## Results (example)
See `outputs/ablations.csv`. Typical trend on MNIST with synthetic drifts:
- DriftAware < Temp < Uncal ≈ Iso in ECE and Brier; accuracy unchanged.
- Reliability diagrams in `paper/figs/*_rel.png` show tighter alignment to the diagonal.

## Project structure
```
src/
  driftcal/
    calibration.py    # Temperature, isotonic-on-confidence
    driftaware.py     # Drift-aware temperature adaptation
    datasets.py       # MNIST loader with FakeData fallback + drifts
    models.py         # Small CNN and train/eval helpers
    metrics.py        # Accuracy, NLL, Brier, ECE
    plots.py          # Reliability diagrams, confusion, histograms
    utils.py          # Seeding, device, CSV helpers
experiments/
  run_baselines.py    # Train + baselines
  run_driftaware.py   # Drift-aware CLI + CSV
  run_ablations.py    # Toggle methods; save CSV + figures
paper/
  main.tex            # LaTeX paper (compile to PDF)
  paper.md            # Markdown paper (optional)
  refs.bib            # References
  figs/               # Auto-copied figures
notebooks/
  report.ipynb        # Quick CSV summary
scripts/
  prepare_paper_assets.py  # Copy figures from outputs/ to paper/figs/
run_all.ps1           # End-to-end automation script
```

## Reproducibility
- Seed: 42 by default (CPU has minor variance)
- Environment: Python 3.12, Torch 2.8, TorchVision 0.23
- Data: MNIST auto-download; `FakeData` fallback for offline runs
- Outputs: CSVs in `outputs/`, figures copied to `paper/figs/`
- Paper: compile `paper/main.tex` to PDF (LaTeX toolchain or VS Code extension)

## Cite
If this repository helped your work, please consider citing related calibration and shift literature (see `paper/refs.bib`).

## License
MIT License © AmirHosseinRasti. See [LICENSE](./LICENSE).
