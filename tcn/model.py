"""
Placeholder TCN model for pipeline validation.

PLACEHOLDER — replace with real TCN (Bai et al. 2018 architecture:
dilated causal convolutions) once pipeline is validated.

This minimal network proves that tensor shapes flow correctly through
the training/evaluation/checkpoint pipeline.  It intentionally has very
few parameters so training completes in seconds on CPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from tcn.config import N_FREQ_BANDS, SEQUENCE_LENGTH


class PlaceholderTCN(nn.Module):
    """Tiny stand-in for the real TCN.

    Input:  (batch, SEQUENCE_LENGTH, N_FREQ_BANDS)
    Output: (batch, 1)  — raw logit (pre-sigmoid)
    """

    def __init__(self) -> None:
        super().__init__()
        # Two small Conv1d layers operating over the time dimension.
        # Input channels = N_FREQ_BANDS, after permute to (B, F, T).
        self.conv1 = nn.Conv1d(N_FREQ_BANDS, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(8, 1, kernel_size=3, padding=1)
        # Global average pool over T, then project to a single logit.
        self.fc = nn.Linear(SEQUENCE_LENGTH, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor, shape (batch, SEQUENCE_LENGTH, N_FREQ_BANDS)

        Returns
        -------
        Tensor, shape (batch, 1) — raw logit
        """
        # (B, T, F) -> (B, F, T) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))  # (B, 8, T)
        x = self.conv2(x)             # (B, 1, T)
        x = x.squeeze(1)              # (B, T)
        logit = self.fc(x)            # (B, 1)
        return logit
