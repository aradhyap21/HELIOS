"""Frames for live use: the newest windows of a running pressure signal.

``extract_features`` pads both ends of its input, so its first and last frames
are partly zeros.  These helpers keep only frames made of real samples, which
makes a live buffer and an offline recording give identical features.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import firwin, upfirdn

from stft.config import SAMPLE_RATE, WIN_LEN
from stft.stft_pipeline import extract_features

HOP = WIN_LEN - WIN_LEN // 2

# Anti-alias filter for halving an 80 kHz signal.
_HALF_TAPS = firwin(41, 0.92 * SAMPLE_RATE / 2, fs=2 * SAMPLE_RATE).astype(np.float32)


def samples_needed(n_frames: int) -> int:
    """40 kHz samples that yield exactly ``n_frames`` full frames."""
    return (n_frames + 1) * HOP


def halve_rate(x80: np.ndarray) -> np.ndarray:
    """80 kHz -> 40 kHz, dropping the filter's incomplete edges."""
    n = len(_HALF_TAPS)
    return upfirdn(_HALF_TAPS, x80, down=1)[n - 1 : len(x80)][::2]


HALVE_LOSS = len(_HALF_TAPS) - 1  # 80 kHz samples used up by the filter


def full_frames(pressure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Features of complete frames, and the index of the last sample of each."""
    feats = extract_features(np.ascontiguousarray(pressure, np.float32), SAMPLE_RATE, WIN_LEN)["features"]
    centre = np.arange(len(feats)) * HOP
    half = WIN_LEN // 2
    keep = (centre >= half) & (centre + half < len(pressure))
    return feats[keep], (centre + half)[keep]
