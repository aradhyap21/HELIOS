"""
Tests for the /stft STFT feature extraction pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest

from stft.config import N_FREQ_BANDS, SAMPLE_RATE, WIN_LEN
from stft.stft_pipeline import extract_features


def _make_tone(pressure_len: int, freq_hz: float, sample_rate: int, amp: float = 1.0) -> np.ndarray:
    """Generate a pure sinusoid at freq_hz."""
    t = np.arange(pressure_len) / sample_rate
    return (amp * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


class TestExtractFeatures:
    def test_output_structure(self):
        """Output dict has the three contract keys with correct shapes."""
        pressure = np.random.default_rng(0).standard_normal(5000).astype(np.float32)
        out = extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=WIN_LEN)

        assert set(out.keys()) == {"features", "labels", "timestamps"}
        assert out["features"].ndim == 2
        assert out["features"].shape[1] == N_FREQ_BANDS
        assert out["features"].dtype == np.float32
        assert out["timestamps"].ndim == 1
        assert out["timestamps"].dtype == np.float32
        assert out["timestamps"].shape[0] == out["features"].shape[0]
        assert out["labels"] is None  # metadata not provided

    def test_band_energy_follows_tone(self):
        """A pure tone at 10 kHz should excite the 10-11 kHz band most strongly."""
        pressure = _make_tone(10000, 10_000.0, SAMPLE_RATE)
        out = extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=WIN_LEN)
        feats = out["features"]

        band_10k = 7   # edges[7]=10000, edges[8]=11000
        band_3k = 0    # edges[0]=3000, edges[1]=4000
        assert feats[:, band_10k].mean() > feats[:, band_3k].mean()

    def test_validation_raises_on_bad_sample_rate(self):
        pressure = np.ones(1000, dtype=np.float32)
        with pytest.raises(ValueError, match="sample_rate must be >= 40000"):
            extract_features(pressure, sample_rate=30_000, window_size=WIN_LEN)

    def test_validation_raises_on_even_window(self):
        pressure = np.ones(1000, dtype=np.float32)
        with pytest.raises(ValueError, match="window_size must be an odd integer"):
            extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=256)

    def test_validation_raises_on_small_window(self):
        pressure = np.ones(1000, dtype=np.float32)
        with pytest.raises(ValueError, match="window_size must be an odd integer"):
            extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=127)

    def test_validation_raises_on_short_pressure(self):
        pressure = np.ones(100, dtype=np.float32)
        with pytest.raises(ValueError, match="pressure too short"):
            extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=WIN_LEN)

    def test_validation_raises_on_wrong_dim(self):
        pressure = np.ones((10, 100), dtype=np.float32)
        with pytest.raises(ValueError, match="pressure must be 1-D"):
            extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=WIN_LEN)

    def test_deterministic(self):
        """Same input yields identical output."""
        rng = np.random.default_rng(42)
        pressure = rng.standard_normal(5000).astype(np.float32)
        a = extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=WIN_LEN)
        b = extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=WIN_LEN)
        np.testing.assert_array_equal(a["features"], b["features"])
        np.testing.assert_array_equal(a["timestamps"], b["timestamps"])

    def test_features_are_finite(self):
        """No NaNs or infs in output."""
        pressure = np.random.default_rng(1).standard_normal(5000).astype(np.float32)
        out = extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=WIN_LEN)
        assert np.all(np.isfinite(out["features"]))
        assert np.all(np.isfinite(out["timestamps"]))

    def test_dtype_coercion_from_float64(self):
        """Input float64 is coerced to float32."""
        pressure = np.random.default_rng(2).standard_normal(5000).astype(np.float64)
        out = extract_features(pressure, sample_rate=SAMPLE_RATE, window_size=WIN_LEN)
        assert out["features"].dtype == np.float32
        assert out["timestamps"].dtype == np.float32