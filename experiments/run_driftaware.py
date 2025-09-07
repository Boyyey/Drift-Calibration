import argparse
import os
import sys

_THIS_DIR = os.path.dirname(__file__)
_PROJ_ROOT = os.path.dirname(_THIS_DIR)
_SRC_DIR = os.path.join(_PROJ_ROOT, "src")
if _SRC_DIR not in sys.path:
	sys.path.insert(0, _SRC_DIR)

import torch
from torch import optim
from driftcal.datasets import get_mnist_dataloaders
from driftcal.models import SmallMNISTCNN, train_epoch, evaluate_logits
from driftcal.calibration import TemperatureScaler, IsotonicOnConfidence
from driftcal.driftaware import DriftAwareTemp
from driftcal.metrics import summarize_metrics
from driftcal.utils import ensure_dir, save_csv_row


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--epochs", type=int, default=1)
	parser.add_argument("--batch_size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--limit", type=int, default=500)
	parser.add_argument("--out", type=str, default=os.path.join(_PROJ_ROOT, "outputs", "results.csv"))
	args = parser.parse_args()

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	train_loader, val_loader, test_clean, test_drifts = get_mnist_dataloaders(batch_size=args.batch_size, train_limit=args.limit, val_limit=max(100, args.limit//5), test_limit=1000)

	model = SmallMNISTCNN().to(device)
	optimizer = optim.Adam(model.parameters(), lr=args.lr)
	for _ in range(args.epochs):
		train_epoch(model, train_loader, optimizer, device)

	val_logits, val_labels = evaluate_logits(model, val_loader, device)
	temp = TemperatureScaler().fit(val_logits, val_labels)
	iso = IsotonicOnConfidence().fit(val_logits, val_labels)
	da = DriftAwareTemp().fit(val_logits, val_labels)

	ensure_dir(os.path.dirname(args.out))
	header = ["split", "method", "acc", "nll", "brier", "ece"]

	def eval_and_log(name, loader):
		logits, labels = evaluate_logits(model, loader, device)
		# uncal
		m = summarize_metrics(logits, labels)
		save_csv_row(args.out, {**{"split": name, "method": "uncal"}, **m}, header)
		# temp
		m = summarize_metrics(temp.transform(logits), labels)
		save_csv_row(args.out, {**{"split": name, "method": "temp"}, **m}, header)
		# iso
		iso_logits = torch.log(iso.transform(logits).clamp(min=1e-12))
		m = summarize_metrics(iso_logits, labels)
		save_csv_row(args.out, {**{"split": name, "method": "iso"}, **m}, header)
		# drift-aware
		da.adapt(logits)
		m = summarize_metrics(da.transform(logits), labels)
		save_csv_row(args.out, {**{"split": name, "method": "driftaware_temp"}, **m}, header)

	eval_and_log("clean", test_clean)
	for dname, dloader in test_drifts.items():
		eval_and_log(dname, dloader)
	print(f"Wrote results to {args.out}")


if __name__ == "__main__":
	main()
