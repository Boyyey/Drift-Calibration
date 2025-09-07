import os
from dataclasses import dataclass
from typing import Any, Dict
import yaml


@dataclass
class Config:
	seed: int = 42
	dataset: str = "mnist"
	batch_size: int = 64
	epochs: int = 1
	lr: float = 1e-3
	limit: int = 500

	@staticmethod
	def from_yaml(path: str) -> "Config":
		if not os.path.exists(path):
			return Config()
		with open(path, "r", encoding="utf-8") as f:
			data: Dict[str, Any] = yaml.safe_load(f) or {}
		cfg = Config()
		for k, v in data.items():
			if hasattr(cfg, k):
				setattr(cfg, k, v)
		return cfg
