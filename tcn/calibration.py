"""
Post-hoc calibration wrapper for TCN predictions.

Implements three calibration methods selectable by mode:
  - 'platt'    : Platt scaling (learned scalar + bias on the logit before sigmoid)
  - 'isotonic' : Isotonic regression (non-parametric, captures non-linearities)
  - 'beta'     : Beta transformation (parametric, well-suited to bounded scores)

Default mode is Platt scaling.  Switch via the ``mode`` argument to
``CalibratedPredictor``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression

CalibrationMode = Literal["platt", "isotonic", "beta"]


class CalibratedPredictor:
    """Wraps a trained model and applies the selected calibration method.

    Usage
    -----
    1. Train the base model.
    2. Call ``fit_calibration(logits, labels)`` on a held-out validation set.
    3. Call ``predict(x)`` to get calibrated probabilities in [0, 1].
    """

    def __init__(self, model: nn.Module, mode: CalibrationMode = "platt") -> None:
        self.model = model
        self.mode = mode

        # Platt scaling parameters: prob = sigmoid(scale * logit + bias)
        self.scale: float = 1.0
        self.bias: float = 0.0

        # Isotonic regression model
        self.isotonic: IsotonicRegression | None = None
        # Fitted isotonic X/Y (persisted for checkpoint round-trip)
        self.iso_X: np.ndarray | None = None
        self.iso_Y: np.ndarray | None = None

        # Beta transformation parameters
        self.beta_a: float = 1.0
        self.beta_b: float = 1.0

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
        """Fit calibration parameters on validation logits/labels."""
        if self.mode == "platt":
            self._fit_platt(logits, labels, lr, n_steps)
        elif self.mode == "isotonic":
            self._fit_isotonic(logits, labels)
        elif self.mode == "beta":
            self._fit_beta(logits, labels)
        else:
            raise ValueError(f"Unknown calibration mode: {self.mode}")

    def _fit_platt(
        self, logits: np.ndarray, labels: np.ndarray, lr: float, n_steps: int
    ) -> None:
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

    def _fit_isotonic(self, logits: np.ndarray, labels: np.ndarray) -> None:
        # Sort logits; isotonic regression requires increasing x
        order = np.argsort(logits)
        x = logits[order]
        y = labels[order]
        self.isotonic = IsotonicRegression(
            y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
        )
        self.isotonic.fit(x, y)
        # Persist for checkpoint round-trip
        self.iso_X = x.copy()
        self.iso_Y = y.copy()

    def _fit_beta(self, logits: np.ndarray, labels: np.ndarray) -> None:
        # Map logits to [0, 1] via sigmoid, then fit Beta via method-of-moments.
        probs = torch.sigmoid(torch.from_numpy(logits.astype(np.float32))).numpy()
        # Clamp to avoid degenerate moments
        probs = np.clip(probs, 1e-3, 1 - 1e-3)
        mean = float(probs.mean())
        var = float(probs.var())
        # Beta params from mean/variance, guard against var -> 0
        denom = max(mean * (1.0 - mean) - var, 1e-6)
        self.beta_a = max(mean * (mean * (1.0 - mean) / denom - 1.0), 1e-3)
        self.beta_b = max((1.0 - mean) * (mean * (1.0 - mean) / denom - 1.0), 1e-3)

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
        logits = self.model(x_t).squeeze(-1).numpy()  # (n,)

        if self.mode == "platt":
            calibrated = self.scale * logits + self.bias
            probs = torch.sigmoid(torch.from_numpy(calibrated)).numpy()
        elif self.mode == "isotonic":
            assert self.isotonic is not None
            probs = self.isotonic.predict(logits)
        elif self.mode == "beta":
            p = torch.sigmoid(torch.from_numpy(logits)).numpy()
            p = np.clip(p, 1e-3, 1 - 1e-3)
            from scipy.stats import beta  # local import; optional dep

            probs = beta.cdf(p, self.beta_a, self.beta_b)
        else:
            raise ValueError(f"Unknown calibration mode: {self.mode}")

        assert probs.min() >= 0.0 and probs.max() <= 1.0, (
            f"Calibrated output out of [0,1] range: min={probs.min()}, max={probs.max()}"
        )
        return probs.astype(np.float32)

    # ------------------------------------------------------------------
    # Serialisation helpers (used by checkpoint.py)
    # ------------------------------------------------------------------

    def get_calibration_params(self) -> dict:
        if self.mode == "platt":
            return {"mode": self.mode, "scale": self.scale, "bias": self.bias}
        elif self.mode == "isotonic":
            assert self.iso_X is not None and self.iso_Y is not None
            return {"mode": self.mode, "iso_X": self.iso_X, "iso_Y": self.iso_Y}
        else:
            return {"mode": self.mode, "beta_a": self.beta_a, "beta_b": self.beta_b}

    def set_calibration_params(self, params: dict) -> None:
        self.mode = params.get("mode", self.mode)
        if self.mode == "platt":
            self.scale = params["scale"]
            self.bias = params["bias"]
        elif self.mode == "beta":
            self.beta_a = params["beta_a"]
            self.beta_b = params["beta_b"]
        else:  # isotonic — rebuild the sklearn model from persisted X/Y
            self.iso_X = np.asarray(params["iso_X"])
            self.iso_Y = np.asarray(params["iso_Y"])
            self.isotonic = IsotonicRegression(
                y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
            )
            self.isotonic.fit(self.iso_X, self.iso_Y)
