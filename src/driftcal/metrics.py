import torch
import torch.nn.functional as F
from typing import Dict


@torch.no_grad()
def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
	preds = logits.argmax(dim=1)
	return float((preds == labels).float().mean().item())


@torch.no_grad()
def nll(logits: torch.Tensor, labels: torch.Tensor) -> float:
	return float(F.cross_entropy(logits, labels, reduction="mean").item())


@torch.no_grad()
def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
	num_classes = probs.size(1)
	one_hot = F.one_hot(labels, num_classes=num_classes).float()
	return float(((probs - one_hot) ** 2).sum(dim=1).mean().item())


@torch.no_grad()
def ece(probs: torch.Tensor, labels: torch.Tensor, num_bins: int = 15) -> float:
	conf, preds = probs.max(dim=1)
	acc = preds.eq(labels).float()
	bins = torch.linspace(0, 1, steps=num_bins + 1)
	ece_val = 0.0
	for i in range(num_bins):
		mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
		if mask.sum() == 0:
			continue
		bin_acc = acc[mask].mean()
		bin_conf = conf[mask].mean()
		ece_val += (mask.float().mean() * torch.abs(bin_conf - bin_acc))
	return float(ece_val.item())


def summarize_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
	probs = torch.softmax(logits, dim=1)
	return {
		"acc": accuracy(logits, labels),
		"nll": nll(logits, labels),
		"brier": brier_score(probs, labels),
		"ece": ece(probs, labels),
	}
