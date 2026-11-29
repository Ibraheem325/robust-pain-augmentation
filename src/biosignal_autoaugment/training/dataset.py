"""PyTorch dataset that augments training samples on the fly (online)."""

import torch
from torch.utils.data import Dataset


class SignalDataset(Dataset):
    """Wraps X (N, channels, time) and y (N,).

    transform: optional policy applied to each sample every time it is read,
               so every epoch sees new augmentations. None = no augmentation
               (always the case for test data).
    """

    def __init__(self, X, y, transform=None):
        self.X, self.y, self.transform = X, y, transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.transform is not None:
            x = self.transform(x)
        return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(self.y[i])
