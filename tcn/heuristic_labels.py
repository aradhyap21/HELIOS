"""Instability measure for the Stanford recordings.

The instability is a tone at the chamber's fundamental, about 450-800 Hz
depending on length and mixture, so it is measured there: the amplitude
envelope of the pressure between 300 and 1000 Hz.

An earlier version used the 3-5 kHz band.  That band holds almost none of the
instability (2 Pa of a 2000 Pa oscillation), so its labels did not mark it.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

FS = 40_000
FUNDAMENTAL_BAND_HZ = (300.0, 1000.0)
P_REF = 20e-6  # Pa, reference of dB SPL


def fundamental_envelope(pressure_pa: np.ndarray, fs: int = FS, smooth_s: float = 0.010) -> np.ndarray:
    """Amplitude in Pa of the fundamental tone over time.

    The filter looks both ways in time, so use this for labels only, never as
    an input of a predictor.
    """
    sos = butter(4, FUNDAMENTAL_BAND_HZ, btype="band", fs=fs, output="sos")
    tone = sosfiltfilt(sos, np.asarray(pressure_pa, float) - np.mean(pressure_pa))
    n = max(1, int(smooth_s * fs))
    power = np.abs(hilbert(tone)) ** 2
    total = np.concatenate([[0.0], np.cumsum(np.pad(power, (n // 2, n - 1 - n // 2), mode="edge"))])
    return np.sqrt((total[n:] - total[:-n]) / n).astype(np.float32)


def level_db(amplitude_pa) -> np.ndarray:
    """dB SPL of a tone with the given amplitude (not RMS)."""
    return 20 * np.log10(np.maximum(amplitude_pa, 1e-9) / np.sqrt(2) / P_REF)
