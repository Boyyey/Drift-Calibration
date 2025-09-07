from dataclasses import dataclass
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression


def softmax_logits(logits: torch.Tensor) -> torch.Tensor:
	return torch.softmax(logits, dim=1)


@dataclass
class TemperatureScaler:
	temperature: float = 1.0

	def fit(self, logits: torch.Tensor, labels: torch.Tensor):
		nll = nn.CrossEntropyLoss()
		temperature = torch.tensor([1.0], requires_grad=True)
		optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)

		def closure():
			optimizer.zero_grad()
			scaled = logits / temperature.clamp(min=1e-3)
			loss = nll(scaled, labels)
			loss.backward()
			return loss

		optimizer.step(closure)
		self.temperature = float(temperature.detach().cpu().item())
		return self

	def transform(self, logits: torch.Tensor) -> torch.Tensor:
		return logits / self.temperature


class IsotonicOnConfidence:
	def __init__(self):
		self.iso = IsotonicRegression(out_of_bounds="clip")

	def fit(self, logits: torch.Tensor, labels: torch.Tensor):
		with torch.no_grad():
			probs = softmax_logits(logits)
			conf, preds = probs.max(dim=1)
		y = (preds == labels).int().numpy()
		x = conf.numpy()
		self.iso.fit(x, y)
		return self

	def transform(self, logits: torch.Tensor) -> torch.Tensor:
		with torch.no_grad():
			probs = softmax_logits(logits)
			conf, preds = probs.max(dim=1)
			calibrated_conf = torch.from_numpy(self.iso.predict(conf.numpy())).float()
			factor = (calibrated_conf / (conf + 1e-12)).clamp(min=0.0, max=2.0)
			probs = probs * factor.unsqueeze(1)
			probs = probs / probs.sum(dim=1, keepdim=True)
		return probs
