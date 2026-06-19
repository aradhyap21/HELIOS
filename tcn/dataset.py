"""
PyTorch Dataset / DataLoader wrappers for TCN data.

The Dataset accepts pre-computed (X, y) arrays.  To swap in real /signal
data later, only the data *source* (the arrays fed to the constructor)
needs to change — the Dataset class itself stays the same.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TCNDataset(Dataset):
    """Wraps numpy feature/label arrays as a PyTorch map-style Dataset.

    Parameters
    ----------
    X : np.ndarray, float32, shape (n_samples, seq_len, n_bands)
    y : np.ndarray, float32, shape (n_samples,)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.from_numpy(X)  # (N, T, F)
        self.y = torch.from_numpy(y)  # (N,)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def create_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
) -> DataLoader:
    """Factory: build a DataLoader from numpy arrays.

    Parameters
    ----------
    X, y : numpy arrays as described in :class:`TCNDataset`.
    batch_size : int
    shuffle : bool

    Returns
    -------
    DataLoader
    """
    ds = TCNDataset(X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
