import numpy as np

from stft.streaming import HALVE_LOSS, full_frames, halve_rate, samples_needed


def test_buffer_matches_offline():
    x = np.random.default_rng(0).standard_normal(60_000).astype(np.float32)
    feats, ends = full_frames(x)
    n = samples_needed(20)
    k = 100
    live, live_ends = full_frames(x[ends[k] + 1 - n : ends[k] + 1])
    assert len(live) == 20 and live_ends[-1] == n - 1
    np.testing.assert_allclose(live, feats[k - 19 : k + 1], atol=1e-3)


def test_halve_rate_length_and_tone():
    t = np.arange(8000) / 80_000
    y = halve_rate(np.sin(2 * np.pi * 5000 * t))
    assert len(y) == (8000 - HALVE_LOSS) / 2
    assert abs(np.sqrt(2 * np.mean(y**2)) - 1) < 0.01
