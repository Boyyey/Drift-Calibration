import os
import random
import time
from dataclasses import dataclass
from typing import Optional, Callable, Any, Dict

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
	if prefer_cuda and torch.cuda.is_available():
		return torch.device("cuda")
	return torch.device("cpu")


@dataclass
class Timer:
	name: str = "timer"
	start_time: Optional[float] = None

	def __enter__(self):
		self.start_time = time.time()
		return self

	def __exit__(self, exc_type, exc, tb):
		if self.start_time is None:
			return False
		elapsed = time.time() - self.start_time
		print(f"{self.name} took {elapsed:.2f}s", flush=True)
		return False


def ensure_dir(path: str) -> None:
	os.makedirs(path, exist_ok=True)


def save_csv_row(csv_path: str, row: Dict[str, Any], header: Optional[list] = None) -> None:
	exists = os.path.exists(csv_path)
	with open(csv_path, "a", encoding="utf-8") as f:
		if header and not exists:
			f.write(",".join(header) + "\n")
		ordered = [str(row.get(k, "")) for k in (header or row.keys())]
		f.write(",".join(ordered) + "\n")
