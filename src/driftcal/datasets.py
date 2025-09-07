import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from typing import Tuple, Dict, Optional


def _build_transforms() -> Tuple[transforms.Compose, Dict[str, transforms.Compose]]:
	base_transform = transforms.Compose([
		transforms.ToTensor(),
	])

	drift_transforms = {
		"gaussian_noise": transforms.Compose([
			transforms.ToTensor(),
			transforms.Lambda(lambda x: (x + 0.15 * torch.randn_like(x)).clamp(0.0, 1.0)),
		]),
		"blur": transforms.Compose([
			transforms.ToTensor(),
			transforms.GaussianBlur(kernel_size=3, sigma=1.0),
		]),
		"contrast": transforms.Compose([
			transforms.ToTensor(),
			transforms.Lambda(lambda x: (x - 0.5) * 1.5 + 0.5),
			transforms.Lambda(lambda x: x.clamp(0.0, 1.0)),
		]),
	}
	return base_transform, drift_transforms


def _load_mnist_or_fake(train: bool, transform: transforms.Compose):
	try:
		return datasets.MNIST(root="data", train=train, download=True, transform=transform)
	except Exception:
		length = 60000 if train else 10000
		return datasets.FakeData(size=length, image_size=(1, 28, 28), num_classes=10, transform=transform)


def _maybe_limit(ds, limit: Optional[int]):
	if limit is None:
		return ds
	idx = list(range(min(limit, len(ds))))
	return Subset(ds, idx)


def get_mnist_dataloaders(batch_size: int = 128, val_fraction: float = 0.1, num_workers: int = 0, train_limit: Optional[int] = None, val_limit: Optional[int] = None, test_limit: Optional[int] = None):
	base_transform, drift_transforms = _build_transforms()

	train_full = _load_mnist_or_fake(train=True, transform=base_transform)
	val_size = int(len(train_full) * val_fraction)
	train_size = len(train_full) - val_size
	train_set, val_set = random_split(train_full, [train_size, val_size])

	# Apply limits
	train_set = _maybe_limit(train_set, train_limit)
	val_set = _maybe_limit(val_set, val_limit)

	test_clean = _maybe_limit(_load_mnist_or_fake(train=False, transform=base_transform), test_limit)
	test_drifts = {
		name: _maybe_limit(_load_mnist_or_fake(train=False, transform=tr), test_limit)
		for name, tr in drift_transforms.items()
	}

	train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
	val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
	test_clean_loader = DataLoader(test_clean, batch_size=batch_size, shuffle=False, num_workers=num_workers)
	test_drift_loaders = {
		name: DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
		for name, ds in test_drifts.items()
	}

	return train_loader, val_loader, test_clean_loader, test_drift_loaders
