"""
PyTorch Dataset / DataLoader for /stft features.

``SignalDataset`` wraps the feature/label arrays produced by the /stft
pipeline into a PyTorch map-style Dataset that yields ``(features, label)``
tuples, ready for training or class-balance evaluation.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class SignalDataset(Dataset):
    """Wraps numpy feature/label arrays as a PyTorch map-style Dataset.

    Parameters
    ----------
    features : np.ndarray, float32, shape (n_windows, n_bands)
    labels : np.ndarray, int64, shape (n_windows,), values {0, 1}
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = torch.from_numpy(np.ascontiguousarray(features))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def create_signal_dataloader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
) -> DataLoader:
    """Build a DataLoader over ``(features, label)`` tuples."""
    return DataLoader(SignalDataset(features, labels), batch_size=batch_size, shuffle=shuffle)
