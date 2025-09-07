import argparse
import os
import sys

_THIS_DIR = os.path.dirname(__file__)
_PROJ_ROOT = os.path.dirname(_THIS_DIR)
_SRC_DIR = os.path.join(_PROJ_ROOT, "src")
_OUT_DIR = os.path.join(_PROJ_ROOT, "outputs")
if _SRC_DIR not in sys.path:
	sys.path.insert(0, _SRC_DIR)

import torch
from torch import optim
from driftcal.datasets import get_mnist_dataloaders
from driftcal.models import SmallMNISTCNN, train_epoch, evaluate_logits
from driftcal.calibration import TemperatureScaler, IsotonicOnConfidence
from driftcal.driftaware import DriftAwareTemp
from driftcal.metrics import summarize_metrics
from driftcal.plots import reliability_diagram, save_fig, probs_from_logits
from driftcal.utils import ensure_dir, save_csv_row


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--epochs", type=int, default=1)
	parser.add_argument("--batch_size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--limit", type=int, default=1000)
	parser.add_argument("--methods", type=str, default="uncal,temp,iso,da")
	args = parser.parse_args()

	methods = set(args.methods.split(","))
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	train_loader, val_loader, test_clean, test_drifts = get_mnist_dataloaders(batch_size=args.batch_size, train_limit=args.limit, val_limit=max(100, args.limit//5), test_limit=1000)

	model = SmallMNISTCNN().to(device)
	optimizer = optim.Adam(model.parameters(), lr=args.lr)
	for _ in range(args.epochs):
		train_epoch(model, train_loader, optimizer, device)

	val_logits, val_labels = evaluate_logits(model, val_loader, device)
	temp = TemperatureScaler().fit(val_logits, val_labels) if "temp" in methods else None
	iso = IsotonicOnConfidence().fit(val_logits, val_labels) if "iso" in methods else None
	da = DriftAwareTemp().fit(val_logits, val_labels) if "da" in methods else None

	ensure_dir(_OUT_DIR)
	csv_path = os.path.join(_OUT_DIR, "ablations.csv")
	header = ["split", "method", "acc", "nll", "brier", "ece"]

	def eval_and_save(name, loader):
		logits, labels = evaluate_logits(model, loader, device)
		if "uncal" in methods:
			m = summarize_metrics(logits, labels)
			save_csv_row(csv_path, {**{"split": name, "method": "uncal"}, **m}, header)
			fig = reliability_diagram(probs_from_logits(logits), labels, title=f"{name} uncal")
			save_fig(fig, os.path.join(_OUT_DIR, f"{name}_uncal_rel.png"))
		if "temp" in methods and temp is not None:
			scaled = temp.transform(logits)
			m = summarize_metrics(scaled, labels)
			save_csv_row(csv_path, {**{"split": name, "method": "temp"}, **m}, header)
			fig = reliability_diagram(probs_from_logits(scaled), labels, title=f"{name} temp")
			save_fig(fig, os.path.join(_OUT_DIR, f"{name}_temp_rel.png"))
		if "iso" in methods and iso is not None:
			iso_probs = iso.transform(logits)
			iso_logits = torch.log(iso_probs.clamp(min=1e-12))
			m = summarize_metrics(iso_logits, labels)
			save_csv_row(csv_path, {**{"split": name, "method": "iso"}, **m}, header)
			fig = reliability_diagram(iso_probs, labels, title=f"{name} iso")
			save_fig(fig, os.path.join(_OUT_DIR, f"{name}_iso_rel.png"))
		if "da" in methods and da is not None:
			da.adapt(logits)
			da_logits = da.transform(logits)
			m = summarize_metrics(da_logits, labels)
			save_csv_row(csv_path, {**{"split": name, "method": "driftaware_temp"}, **m}, header)
			fig = reliability_diagram(probs_from_logits(da_logits), labels, title=f"{name} da")
			save_fig(fig, os.path.join(_OUT_DIR, f"{name}_da_rel.png"))

	eval_and_save("clean", test_clean)
	for dname, dloader in test_drifts.items():
		eval_and_save(dname, dloader)
	print(f"Ablations written to {_OUT_DIR}")


if __name__ == "__main__":
	main()
