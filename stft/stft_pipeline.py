"""
STFT feature extraction pipeline for the /stft component.

Turns a raw pressure time-series into per-window frequency-band energy
features (dB) plus window-center timestamps, following the stft/README.md
interface contract.  Labels are produced separately by label_windows(); when
metadata is supplied, extract_features folds them into the returned dict.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import stft

from stft.config import (
    FREQ_EDGES,
    N_FREQ_BANDS,
    WIN_LEN,
    WINDOW_FUNCTION,
)

__all__ = ["extract_features"]

# Floor added to spectral power before the dB conversion so log(0) never
# produces -inf.  Pressure is in bar, so this is well below any real signal.
_POWER_FLOOR = 1e-12


def _validate(pressure: np.ndarray, sample_rate: int, window_size: int) -> np.ndarray:
    """Coerce and validate inputs against the interface contract."""
    if pressure.dtype != np.float32:
        pressure = pressure.astype(np.float32)
    if pressure.ndim != 1:
        raise ValueError(f"pressure must be 1-D, got shape {pressure.shape}")
    if sample_rate < 40_000:
        raise ValueError(
            f"sample_rate must be >= 40000 Hz for Nyquist compliance with 3-20 kHz signals, got {sample_rate}"
        )
    if window_size < 256 or window_size % 2 == 0:
        raise ValueError(
            f"window_size must be an odd integer >= 256, got {window_size}"
        )
    if pressure.shape[0] < window_size:
        raise ValueError(
            f"pressure too short: need >= {window_size} samples, got {pressure.shape[0]}"
        )
    return pressure


def _band_energies_dB(zxx: np.ndarray, freqs: np.ndarray, edges) -> np.ndarray:
    """Average spectral power per frequency band, returned in dB.

    Parameters
    ----------
    zxx : np.ndarray, shape (n_freq, n_windows), complex
        STFT output.
    freqs : np.ndarray, shape (n_freq,)
        Frequency bin centers in Hz.

    Returns
    -------
    np.ndarray, shape (n_windows, N_FREQ_BANDS), float32, in dB.
    """
    power = np.abs(zxx) ** 2  # (n_freq, n_windows)
    features = np.zeros((zxx.shape[1], N_FREQ_BANDS), dtype=np.float32)
    for i in range(N_FREQ_BANDS):
        lo, hi = edges[i], edges[i + 1]
        band_mask = (freqs >= lo) & (freqs < hi)
        # Bins may fall on band edges; guard against an empty mask.
        if not np.any(band_mask):
            continue
        band_power = power[band_mask, :].mean(axis=0)
        features[:, i] = (10.0 * np.log10(band_power + _POWER_FLOOR)).astype(np.float32)
    return features


def extract_features(
    pressure_array: np.ndarray,
    sample_rate: int,
    window_size: int,
    metadata=None,
    edges=FREQ_EDGES,
) -> dict:
    """Run a short-time Fourier transform over ``pressure_array``.

    Parameters
    ----------
    pressure_array : float32 ndarray, shape (n_samples,)
        Pressure in bar.
    sample_rate : int, >= 40000
        Samples per second (Nyquist for 3-20 kHz signals).
    window_size : int, odd, >= 256
        Samples per STFT window.
    metadata : optional
        Passed through to label_windows() when provided, so the returned dict
        already carries ``labels``.

    Returns
    -------
    dict with keys:
        features : float32 ndarray, shape (n_windows, N_FREQ_BANDS)
            Per-band energy in dB.
        labels : int64 ndarray, shape (n_windows,) OR None
            Stable/unstable markers (0/1). None until label_windows runs.
        timestamps : float32 ndarray, shape (n_windows,)
            Window-center time in seconds.
    """
    pressure = _validate(pressure_array, sample_rate, window_size)

    freqs, times, zxx = stft(
        pressure,
        fs=sample_rate,
        window=WINDOW_FUNCTION,
        nperseg=window_size,
        noverlap=window_size // 2,
    )

    features = _band_energies_dB(zxx, freqs, edges)
    timestamps = times.astype(np.float32)

    out: dict = {
        "features": features,
        "labels": None,
        "timestamps": timestamps,
    }
    if metadata is not None:
        # Lazy import keeps label_windows decoupled until it exists/needed.
        from stft.labeling import label_windows

        out["labels"] = label_windows(pressure, metadata)
    return out