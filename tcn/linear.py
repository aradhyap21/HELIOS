"""Logistic regression on the TCN's input, for the Stanford recordings.

With 123 training recordings it does as well as the network and is far
simpler, so it is the recommended model for this data.  Stored as plain arrays.

Run:  python -m tcn.linear      (trains and saves models/linear_real.npz)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_PATH = Path("models/linear_real.npz")


class LinearPredictor:
    def __init__(self, mean, std, weight, bias) -> None:
        self.mean, self.std, self.weight, self.bias = mean, std, weight, float(bias)

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> "LinearPredictor":
        from sklearn.linear_model import LogisticRegression

        flat = X.reshape(len(X), -1).astype(np.float64)
        mean, std = flat.mean(axis=0), np.maximum(flat.std(axis=0), 1e-6)
        model = LogisticRegression(max_iter=300, C=0.01).fit((flat - mean) / std, y)
        return cls(mean, std, model.coef_[0], model.intercept_[0])

    @classmethod
    def load(cls, path=DEFAULT_PATH) -> "LinearPredictor":
        with np.load(path) as d:
            return cls(d["mean"], d["std"], d["weight"], d["bias"])

    def save(self, path=DEFAULT_PATH) -> None:
        np.savez(path, mean=self.mean, std=self.std, weight=self.weight, bias=self.bias)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Probability of instability for features (n, SEQUENCE_LENGTH, N_FREQ_BANDS)."""
        z = (X.reshape(len(X), -1) - self.mean) / self.std
        return (1.0 / (1.0 + np.exp(-(z @ self.weight + self.bias)))).astype(np.float32)


if __name__ == "__main__":
    from tcn.real_data import get_real_dataset

    X, y, _ = get_real_dataset("train")
    LinearPredictor.fit(X, y).save()
    print("saved", DEFAULT_PATH)
