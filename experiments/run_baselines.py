import argparse
import os
import sys
import time

# Ensure 'src' is on the module path when running this script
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
from driftcal.metrics import summarize_metrics


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--epochs", type=int, default=1)
	parser.add_argument("--batch_size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--limit", type=int, default=500)
	args = parser.parse_args()

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using device: {device}", flush=True)
	print("Loading data...", flush=True)
	train_loader, val_loader, test_clean, test_drifts = get_mnist_dataloaders(batch_size=args.batch_size, train_limit=args.limit, val_limit=max(100, args.limit//5), test_limit=1000)
	print("Data ready.", flush=True)

	model = SmallMNISTCNN().to(device)
	optimizer = optim.Adam(model.parameters(), lr=args.lr)

	for epoch in range(1, args.epochs + 1):
		start = time.time()
		loss = train_epoch(model, train_loader, optimizer, device)
		print(f"epoch {epoch} train_loss={loss:.4f} took {time.time()-start:.1f}s", flush=True)

	print("Collecting validation logits for calibration...", flush=True)
	val_logits, val_labels = evaluate_logits(model, val_loader, device)
	print("Fitting calibrators...", flush=True)
	temp = TemperatureScaler().fit(val_logits, val_labels)
	iso = IsotonicOnConfidence().fit(val_logits, val_labels)

	def evaluate_set(name, loader):
		print(f"Evaluating {name}...", flush=True)
		logits, labels = evaluate_logits(model, loader, device)
		uncal = summarize_metrics(logits, labels)
		scaled_logits = temp.transform(logits)
		temp_metrics = summarize_metrics(scaled_logits, labels)
		iso_probs = iso.transform(logits)
		iso_logits = torch.log(iso_probs.clamp(min=1e-12))
		iso_metrics = summarize_metrics(iso_logits, labels)
		print(f"[{name}] uncal: {uncal}", flush=True)
		print(f"[{name}] temp:  {temp_metrics}", flush=True)
		print(f"[{name}] iso:   {iso_metrics}", flush=True)

	evaluate_set("clean", test_clean)
	for dname, dloader in test_drifts.items():
		evaluate_set(dname, dloader)
	print("Done.", flush=True)


if __name__ == "__main__":
	main()
