"""
Per-window instability labeling for the /stft component.

``label_windows`` turns a raw pressure time-series into a per-STFT-window
binary label (0=stable, 1=unstable) using a narrowband RMS-energy heuristic.  The STFT framing matches
``stft.stft_pipeline.extract_features`` exactly, so the returned labels align
1:1 with that function's ``features`` array.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, stft

from stft.config import SAMPLE_RATE, WIN_LEN, WINDOW_FUNCTION

__all__ = ["label_windows", "DEFAULT_RMS_THRESHOLD_PA"]

# Suits signals whose instability lies in 3-5 kHz, such as the simulator's.
# It is wrong for the Stanford recordings, whose instability is near 500 Hz:
# use tcn/heuristic_labels.py for those.
DEFAULT_RMS_THRESHOLD_PA = 0.48


def _validate(pressure: np.ndarray, sample_rate: int, window_size: int) -> np.ndarray:
    if pressure.dtype != np.float32:
        pressure = pressure.astype(np.float32)
    if pressure.ndim != 1:
        raise ValueError(f"pressure must be 1-D, got shape {pressure.shape}")
    if sample_rate < 40_000:
        raise ValueError(f"sample_rate must be >= 40000 Hz for Nyquist compliance, got {sample_rate}")
    if window_size < 256 or window_size % 2 == 0:
        raise ValueError(f"window_size must be an odd integer >= 256, got {window_size}")
    if pressure.shape[0] < window_size:
        raise ValueError(f"pressure too short: need >= {window_size} samples, got {pressure.shape[0]}")
    return pressure


def label_windows(
    pressure_array: np.ndarray,
    metadata=None,
    sample_rate: int = SAMPLE_RATE,
    window_size: int = WIN_LEN,
    threshold: float = DEFAULT_RMS_THRESHOLD_PA,
) -> np.ndarray:
    """Label each STFT window as stable (0) or unstable (1).

    A narrowband (3-5 kHz) band-pass is applied to the centered pressure; the
    per-frame RMS of that filtered signal (under scipy's default spectrum
    scaling, ``|Zxx|**2`` is ~band power) is compared to ``threshold``.

    Parameters
    ----------
    pressure_array : float32 ndarray, shape (n_samples,)
        Pressure (Pa or bar; only relative energy matters for the threshold).
    metadata : optional
        If a dict with a ``"threshold"`` key, overrides ``threshold``.
    sample_rate, window_size : STFT framing (must match ``extract_features``).
    threshold : float
        Narrowband RMS above which a window is flagged unstable.

    Returns
    -------
    np.ndarray, shape (n_windows,), int64, values {0, 1}.
    """
    if isinstance(metadata, dict) and "threshold" in metadata:
        threshold = float(metadata["threshold"])

    pressure = _validate(pressure_array, sample_rate, window_size)

    # Narrowband filter, 3-5 kHz.
    p_centered = pressure - np.mean(pressure)
    nyq = sample_rate / 2.0
    b, a = butter(4, [3000 / nyq, 5000 / nyq], btype="band")
    filtered = filtfilt(b, a, p_centered)

    # Same STFT framing as extract_features -> identical frame count.
    f, t, Zxx = stft(
        filtered,
        fs=sample_rate,
        window=WINDOW_FUNCTION,
        nperseg=window_size,
        noverlap=window_size // 2,
    )

    power = np.abs(Zxx) ** 2
    rms = np.sqrt(power.mean(axis=0))  # (n_frames,)

    return (rms > threshold).astype(np.int64)
