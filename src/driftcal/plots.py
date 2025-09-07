from typing import Optional, Tuple
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def reliability_diagram(probs: torch.Tensor, labels: torch.Tensor, num_bins: int = 15, title: Optional[str] = None):
	conf, preds = probs.max(dim=1)
	acc = preds.eq(labels).float()
	bins = torch.linspace(0, 1, steps=num_bins + 1)
	bin_acc = []
	bin_conf = []
	for i in range(num_bins):
		mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
		if mask.sum() == 0:
			bin_acc.append(0.0)
			bin_conf.append(((bins[i] + bins[i + 1]) / 2).item())
			continue
		bin_acc.append(float(acc[mask].mean().item()))
		bin_conf.append(float(conf[mask].mean().item()))

	plt.figure(figsize=(5, 5))
	sns.set_style("whitegrid")
	plt.plot([0, 1], [0, 1], "k--", label="Perfect")
	plt.bar(bin_conf, [abs(a - c) for a, c in zip(bin_acc, bin_conf)], width=1/num_bins, alpha=0.4, label="Gap")
	plt.plot(bin_conf, bin_acc, marker="o", label="Accuracy")
	plt.xlabel("Confidence")
	plt.ylabel("Accuracy")
	if title:
		plt.title(title)
	plt.legend()
	plt.tight_layout()
	return plt.gcf()


def calibration_curve(probs: torch.Tensor, labels: torch.Tensor, num_bins: int = 15, title: Optional[str] = None):
	conf, preds = probs.max(dim=1)
	acc = preds.eq(labels).float()
	bins = torch.linspace(0, 1, steps=num_bins + 1)
	x = []
	y = []
	for i in range(num_bins):
		mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
		if mask.sum() == 0:
			continue
		x.append(float(conf[mask].mean().item()))
		y.append(float(acc[mask].mean().item()))
	plt.figure(figsize=(5, 5))
	plt.plot([0, 1], [0, 1], "k--")
	plt.plot(x, y, marker="o")
	plt.xlabel("Confidence")
	plt.ylabel("Accuracy")
	if title:
		plt.title(title)
	plt.tight_layout()
	return plt.gcf()


def confidence_hist(probs: torch.Tensor, labels: Optional[torch.Tensor] = None, title: Optional[str] = None):
	conf = probs.max(dim=1).values
	plt.figure(figsize=(5, 3))
	sns.histplot(conf.numpy(), bins=20, kde=False)
	plt.xlabel("Confidence")
	plt.ylabel("Count")
	if title:
		plt.title(title)
	plt.tight_layout()
	return plt.gcf()


def plot_confusion(logits: torch.Tensor, labels: torch.Tensor, normalize: bool = True, title: Optional[str] = None):
	preds = logits.argmax(dim=1)
	cm = confusion_matrix(labels.numpy(), preds.numpy(), normalize=("true" if normalize else None))
	plt.figure(figsize=(5, 4))
	sns.heatmap(cm, cmap="Blues", annot=False)
	plt.xlabel("Predicted")
	plt.ylabel("True")
	if title:
		plt.title(title)
	plt.tight_layout()
	return plt.gcf()


def save_fig(fig, path: str, dpi: int = 150) -> None:
	fig.savefig(path, dpi=dpi, bbox_inches="tight")


def probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
	return torch.softmax(logits, dim=1)
