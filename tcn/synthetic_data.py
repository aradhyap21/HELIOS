"""
Synthetic data generator for TCN pipeline validation.

SYNTHETIC — replace with real labelled output from /signal once available.

Generates random feature windows with ~10% of samples containing a
synthetic "ramp-up" pattern (rising energy in select bands) labelled as
instability precursors (y=1).  This gives the training loop something
non-trivial to learn, rather than pure noise.
"""

from __future__ import annotations

import numpy as np

from tcn.config import SEQUENCE_LENGTH, N_FREQ_BANDS


def generate_synthetic_dataset(
    n_samples: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)`` of synthetic TCN training data.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    seed : int | None
        Optional RNG seed for reproducibility.

    Returns
    -------
    X : np.ndarray, float32, shape (n_samples, SEQUENCE_LENGTH, N_FREQ_BANDS)
    y : np.ndarray, float32, shape (n_samples,), values in {0, 1}
    """
    rng = np.random.default_rng(seed)

    # Base: random noise in [0, 1)
    X = rng.random((n_samples, SEQUENCE_LENGTH, N_FREQ_BANDS), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.float32)

    # Mark ~10 % of samples as positive (instability precursors).
    n_positive = max(1, int(n_samples * 0.10))
    positive_indices = rng.choice(n_samples, size=n_positive, replace=False)

    for idx in positive_indices:
        # Inject a "ramp-up" pattern: linearly increasing energy across the
        # time axis in a random subset of frequency bands.
        n_bands_to_ramp = rng.integers(3, N_FREQ_BANDS // 2 + 1)
        bands = rng.choice(N_FREQ_BANDS, size=n_bands_to_ramp, replace=False)
        ramp = np.linspace(0.2, 1.0, SEQUENCE_LENGTH, dtype=np.float32)
        for b in bands:
            X[idx, :, b] = ramp + rng.random(dtype=np.float32) * 0.1

    y[positive_indices] = 1.0

    return X, y
