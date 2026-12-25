"""
Real TCN model (Bai et al. 2018 architecture: dilated causal convolutions).

Input:  (batch, SEQUENCE_LENGTH, N_FREQ_BANDS)
Output: (batch, 1) — raw logit (pre-sigmoid)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from tcn.config import N_FREQ_BANDS


class Chomp1d(nn.Module):
    """Remove the right padding added by causal convolution."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """A single TCN block with dilated causal convolution + gated activation + residual."""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        kernel_size: int,
        stride: int,
        dilation: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.conv2 = nn.Conv1d(
            n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)

        self.dropout = nn.Dropout(dropout)

        # Gated activation: sigmoid gate * tanh activation
        self.gate_conv = nn.Conv1d(n_outputs, n_outputs, kernel_size=1)

        # Residual projection if channel dim changes
        self.downsample = (
            nn.Conv1d(n_inputs, n_outputs, kernel_size=1) if n_inputs != n_outputs else None
        )
        self.relu = nn.ReLU()

        self.init_weights()

    def init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T)
        residual = x

        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.dropout(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.dropout(out)

        # Gated activation
        gate = torch.sigmoid(self.gate_conv(out))
        out = gate * torch.tanh(out)

        # Residual connection
        if self.downsample is not None:
            residual = self.downsample(residual)

        # Crop residual if time dimension differs (shouldn't with proper padding)
        if residual.size(2) != out.size(2):
            residual = residual[:, :, : out.size(2)]

        return self.relu(out + residual)


class TCN(nn.Module):
    """Full Temporal Convolutional Network for instability probability prediction."""

    def __init__(
        self,
        input_channels: int = N_FREQ_BANDS,
        num_channels: list[int] = [32, 32, 32, 32, 32],  # 5 layers
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2**i
            in_channels = input_channels if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers.append(
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=1,
                    dilation=dilation_size,
                    dropout=dropout,
                )
            )

        self.network = nn.Sequential(*layers)

        # Per-band standardisation, fitted on the training set and saved with
        # the weights so that inference can never use different scaling.
        self.register_buffer("feature_mean", torch.zeros(input_channels))
        self.register_buffer("feature_std", torch.ones(input_channels))

        # Global average pooling over time, then project to logit
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(num_channels[-1], 1)

        # Receptive field calculation (for documentation)
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (2**num_levels - 1)

    def fit_scaler(self, X) -> None:
        """Set the standardisation from training features (n, T, F)."""
        flat = torch.as_tensor(X, dtype=torch.float32).reshape(-1, self.feature_mean.numel())
        self.feature_mean.copy_(flat.mean(dim=0))
        self.feature_std.copy_(flat.std(dim=0).clamp_min(1e-6))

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
        x = (x - self.feature_mean) / self.feature_std
        x = x.permute(0, 2, 1)
        x = self.network(x)  # (B, C_out, T)
        x = self.global_pool(x).squeeze(-1)  # (B, C_out)
        logit = self.fc(x)  # (B, 1)
        return logit


# Keep the old name as an alias for backward compatibility
PlaceholderTCN = TCN