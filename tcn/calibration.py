"""
Post-hoc calibration wrapper for TCN predictions.

Currently implements Platt scaling (learned scalar + bias on the logit
before sigmoid).

# TODO: try isotonic regression as a future alternative — it is
#       non-parametric and may capture non-linearities better, but
#       requires more validation data.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from tcn.config import N_FREQ_BANDS, SEQUENCE_LENGTH


class CalibratedPredictor:
    """Wraps a trained model and applies Platt-scaling calibration.

    Usage
    -----
    1. Train the base model.
    2. Call ``fit_calibration(logits, labels)`` on a held-out validation set.
    3. Call ``predict(x)`` to get calibrated probabilities in [0, 1].
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        # Platt scaling parameters: prob = sigmoid(scale * logit + bias)
        self.scale: float = 1.0
        self.bias: float = 0.0

    # ------------------------------------------------------------------
    # Calibration fitting
    # ------------------------------------------------------------------

    def fit_calibration(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        lr: float = 0.01,
        n_steps: int = 200,
    ) -> None:
        """Fit Platt scaling parameters on validation logits/labels.

        Parameters
        ----------
        logits : np.ndarray, shape (n,) — raw model logits
        labels : np.ndarray, shape (n,) — binary labels {0, 1}
        lr     : learning rate for the small optimisation
        n_steps: gradient-descent steps
        """
        scale = torch.tensor(1.0, requires_grad=True)
        bias = torch.tensor(0.0, requires_grad=True)
        logits_t = torch.from_numpy(logits.astype(np.float32))
        labels_t = torch.from_numpy(labels.astype(np.float32))

        opt = torch.optim.SGD([scale, bias], lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()

        for _ in range(n_steps):
            opt.zero_grad()
            calibrated = scale * logits_t + bias
            loss = loss_fn(calibrated, labels_t)
            loss.backward()
            opt.step()

        self.scale = scale.item()
        self.bias = bias.item()

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return calibrated probability of instability for each sample.

        Parameters
        ----------
        x : np.ndarray, float32, shape (n, SEQUENCE_LENGTH, N_FREQ_BANDS)

        Returns
        -------
        np.ndarray, float32, shape (n,), values in [0, 1]
        """
        self.model.eval()
        x_t = torch.from_numpy(x)
        logits = self.model(x_t).squeeze(-1)  # (n,)
        calibrated = self.scale * logits + self.bias
        probs = torch.sigmoid(calibrated).numpy()

        assert probs.min() >= 0.0 and probs.max() <= 1.0, (
            f"Calibrated output out of [0,1] range: min={probs.min()}, max={probs.max()}"
        )
        return probs

    # ------------------------------------------------------------------
    # Serialisation helpers (used by checkpoint.py)
    # ------------------------------------------------------------------

    def get_calibration_params(self) -> dict:
        return {"scale": self.scale, "bias": self.bias}

    def set_calibration_params(self, params: dict) -> None:
        self.scale = params["scale"]
        self.bias = params["bias"]
