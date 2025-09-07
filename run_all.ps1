param(
	[switch]$WithGUI = $false,
	[int]$AblationLimit = 1000,
	[int]$DriftAwareLimit = 500,
	[int]$Epochs = 1
)

$ErrorActionPreference = "Stop"

Write-Host "[1/6] Ensuring virtual environment..." -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
	python -m venv .venv
}

Write-Host "[2/6] Activating venv and installing requirements..." -ForegroundColor Cyan
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "[3/6] Running ablations (methods: uncal,temp,iso,da)..." -ForegroundColor Cyan
python -m experiments.run_ablations --epochs $Epochs --limit $AblationLimit --methods uncal,temp,iso,da

Write-Host "[4/6] Running drift-aware CLI..." -ForegroundColor Cyan
python -m experiments.run_driftaware --epochs $Epochs --limit $DriftAwareLimit

Write-Host "[5/6] Preparing paper figures..." -ForegroundColor Cyan
python .\scripts\prepare_paper_assets.py

Write-Host "Results and figures are in: $(Join-Path $PWD 'outputs'), and copied to paper/figs" -ForegroundColor Green

if ($WithGUI) {
	Write-Host "[6/6] Launching Streamlit GUI (Ctrl+C to stop)..." -ForegroundColor Cyan
	streamlit run src/app_streamlit.py
} else {
	Write-Host "[6/6] Skipping GUI. To launch later: 'streamlit run src/app_streamlit.py'" -ForegroundColor Yellow
}
