from dataclasses import dataclass
import torch


def _avg_confidence_from_logits(logits: torch.Tensor) -> float:
	probs = torch.softmax(logits, dim=1)
	return float(probs.max(dim=1).values.mean().item())


@dataclass
class DriftAwareTemp:
	base_temperature: float = 1.0
	alpha: float = 0.5  # interpolation factor for adjustment

	def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor):
		# Use standard temperature scaling on validation as base
		from .calibration import TemperatureScaler
		t = TemperatureScaler().fit(val_logits, val_labels).temperature
		self.base_temperature = t
		self.val_conf = _avg_confidence_from_logits(val_logits / t)
		return self

	def adapt(self, test_logits: torch.Tensor):
		# Simple heuristic: if test confidence is higher than val, increase temperature; else decrease
		test_conf = _avg_confidence_from_logits(test_logits / self.base_temperature)
		delta = test_conf - getattr(self, "val_conf", test_conf)
		# Line search on temperature multiplier m in [0.7, 1.3]
		candidates = torch.linspace(0.7, 1.3, steps=13)
		# Bias direction by delta sign
		if delta > 0:
			candidates = candidates[candidates >= 1.0]
		else:
			candidates = candidates[candidates <= 1.0]
		best_m = 1.0
		best_gap = float("inf")
		for m in candidates:
			m = float(m.item())
			conf = _avg_confidence_from_logits(test_logits / (self.base_temperature * m))
			gap = abs(conf - self.val_conf)
			if gap < best_gap:
				best_gap = gap
				best_m = m
		self.adapted_temperature = float(self.base_temperature * best_m)
		return self

	def transform(self, logits: torch.Tensor) -> torch.Tensor:
		t = getattr(self, "adapted_temperature", self.base_temperature)
		return logits / t
