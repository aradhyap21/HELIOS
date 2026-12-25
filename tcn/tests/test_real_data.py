"""Tests on made-up recordings, so the 12 GB dataset is not needed."""

import numpy as np

from tcn.heuristic_labels import FS, fundamental_envelope, level_db
from tcn.linear import LinearPredictor
from tcn.real_data import UNSTABLE_DB, assign_splits, samples_of


def test_envelope_measures_the_500_hz_tone_only():
    t = np.arange(FS) / FS
    p = 200 * np.sin(2 * np.pi * 500 * t) + 300 * np.sin(2 * np.pi * 4000 * t) + 50
    mid = fundamental_envelope(p)[FS // 4 : -FS // 4]
    np.testing.assert_allclose(mid, 200, rtol=0.03)


def test_level_db_uses_rms():
    assert abs(level_db(np.sqrt(2)) - 93.98) < 0.01  # 1 Pa RMS


def test_labels_look_ahead_100_ms():
    loud, quiet = 20e-6 * np.sqrt(2) * 10 ** ((UNSTABLE_DB + np.array([5, -5])) / 20)
    envelope = np.full(3000, quiet)
    envelope[2000:] = loud
    n = 220
    recording = {
        "envelope": envelope,
        "end_ms": 25.6 + 12.8 * np.arange(n),
        "features": np.repeat(np.arange(n, dtype=np.float32)[:, None], 17, axis=1),
    }
    X, y, now = samples_of(recording, stride=1)
    end = np.ceil(recording["end_ms"][19 : 19 + len(y)])
    np.testing.assert_array_equal(now, end >= 2000)
    np.testing.assert_array_equal(y == 1, end + 100 >= 2000)
    np.testing.assert_array_equal(X[0, :, 0], np.arange(20))  # only the past


def test_splits_are_disjoint_and_repeatable():
    recs = [{"name": f"r{i}", "kind": ("quiet", "bursting", "locked")[i % 3]} for i in range(60)]
    split = assign_splits(recs)
    assert split == assign_splits(recs) and len(split) == 60
    assert sorted(split.values()).count("test") == 12


def test_linear_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 20, 17)).astype(np.float32)
    y = (X[:, -1, 4] > 0).astype(np.float32)
    model = LinearPredictor.fit(X, y)
    assert ((model.predict(X) > 0.5) == y).mean() > 0.9
    model.save(tmp_path / "m.npz")
    np.testing.assert_allclose(LinearPredictor.load(tmp_path / "m.npz").predict(X), model.predict(X))
