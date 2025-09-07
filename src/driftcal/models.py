import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallMNISTCNN(nn.Module):
	def __init__(self):
		super().__init__()
		self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
		self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
		self.pool = nn.MaxPool2d(2, 2)
		self.dropout = nn.Dropout(0.25)
		self.fc1 = nn.Linear(64 * 14 * 14, 128)
		self.fc2 = nn.Linear(128, 10)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = F.relu(self.conv1(x))
		x = self.pool(F.relu(self.conv2(x)))
		x = self.dropout(x)
		x = torch.flatten(x, 1)
		x = F.relu(self.fc1(x))
		x = self.dropout(x)
		logits = self.fc2(x)
		return logits


def train_epoch(model: nn.Module, loader, optimizer, device: torch.device) -> float:
	model.train()
	total_loss = 0.0
	criterion = nn.CrossEntropyLoss()
	for inputs, targets in loader:
		inputs, targets = inputs.to(device), targets.to(device)
		optimizer.zero_grad()
		logits = model(inputs)
		loss = criterion(logits, targets)
		loss.backward()
		optimizer.step()
		total_loss += loss.item() * inputs.size(0)
	return total_loss / len(loader.dataset)


@torch.no_grad()

def evaluate_logits(model: nn.Module, loader, device: torch.device):
	model.eval()
	logits_list = []
	labels_list = []
	for inputs, targets in loader:
		inputs = inputs.to(device)
		logits = model(inputs)
		logits_list.append(logits.cpu())
		labels_list.append(targets)
	return torch.cat(logits_list), torch.cat(labels_list)
