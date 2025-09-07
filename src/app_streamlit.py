import os
import sys

_THIS_DIR = os.path.dirname(__file__)
_PROJ_ROOT = os.path.dirname(_THIS_DIR)
_SRC_DIR = os.path.join(_PROJ_ROOT, "src")
_OUT_DIR = os.path.join(_PROJ_ROOT, "outputs")
if _SRC_DIR not in sys.path:
	sys.path.insert(0, _SRC_DIR)

import io
import streamlit as st
import torch
from torch import optim
from driftcal.datasets import get_mnist_dataloaders
from driftcal.models import SmallMNISTCNN, train_epoch, evaluate_logits
from driftcal.calibration import TemperatureScaler, IsotonicOnConfidence
from driftcal.driftaware import DriftAwareTemp
from driftcal.metrics import summarize_metrics
from driftcal.plots import reliability_diagram
from driftcal.utils import ensure_dir

st.set_page_config(page_title="Drift Calibration Baselines", layout="wide")
st.title("Drift-Aware Calibration (Baselines + DriftAware)")

with st.sidebar:
	st.header("Settings")
	epochs = st.number_input("Epochs", min_value=1, max_value=10, value=1)
	batch_size = st.selectbox("Batch size", [32, 64, 128], index=1)
	lr = st.number_input("Learning rate", min_value=1e-4, max_value=1e-2, value=1e-3, step=1e-4, format="%f")
	limit = st.number_input("Train limit", min_value=100, max_value=10000, value=500, step=100)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	st.write(f"Device: {device}")
	if st.button("Run Training + Eval"):
		st.session_state["run"] = True

run = st.session_state.get("run", False)

if run:
	st.write("Loading data...")
	train_loader, val_loader, test_clean, test_drifts = get_mnist_dataloaders(batch_size=batch_size, train_limit=int(limit), val_limit=max(100, int(limit)//5), test_limit=1000)
	st.write("Data ready.")

	model = SmallMNISTCNN().to(device)
	optimizer = optim.Adam(model.parameters(), lr=lr)

	progress = st.progress(0)
	for epoch in range(1, int(epochs) + 1):
		loss = train_epoch(model, train_loader, optimizer, device)
		st.write(f"epoch {epoch} train_loss={loss:.4f}")
		progress.progress(int(epoch * 100 / epochs))

	st.write("Calibrating...")
	val_logits, val_labels = evaluate_logits(model, val_loader, device)
	temp = TemperatureScaler().fit(val_logits, val_labels)
	iso = IsotonicOnConfidence().fit(val_logits, val_labels)
	da = DriftAwareTemp().fit(val_logits, val_labels)

	rows = []
	def eval_block(name, loader):
		logits, labels = evaluate_logits(model, loader, device)
		uncal = summarize_metrics(logits, labels)
		temp_m = summarize_metrics(temp.transform(logits), labels)
		iso_m = summarize_metrics(torch.log(iso.transform(logits).clamp(min=1e-12)), labels)
		da.adapt(logits)
		da_m = summarize_metrics(da.transform(logits), labels)
		st.subheader(name)
		col1, col2 = st.columns(2)
		with col1:
			st.write({"uncal": uncal, "temp": temp_m, "iso": iso_m, "driftaware": da_m})
		with col2:
			fig = reliability_diagram(torch.softmax(logits, dim=1), labels, title=f"Reliability: {name}")
			st.pyplot(fig)
			# Also show drift-aware diagram
			fig2 = reliability_diagram(torch.softmax(da.transform(logits), dim=1), labels, title=f"Reliability (DA): {name}")
			st.pyplot(fig2)
		rows.extend([
			{"split": name, "method": "uncal", **uncal},
			{"split": name, "method": "temp", **temp_m},
			{"split": name, "method": "iso", **iso_m},
			{"split": name, "method": "driftaware_temp", **da_m},
		])

	eval_block("clean", test_clean)
	for dname, dloader in test_drifts.items():
		eval_block(dname, dloader)

	ensure_dir(_OUT_DIR)
	csv_path = os.path.join(_OUT_DIR, "gui_results.csv")
	import csv
	with open(csv_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=["split", "method", "acc", "nll", "brier", "ece"])
		writer.writeheader()
		for r in rows:
			writer.writerow(r)
	st.success(f"Saved results to {csv_path}")
	st.session_state["run"] = False
else:
	st.info("Configure settings on the left and click Run.")
