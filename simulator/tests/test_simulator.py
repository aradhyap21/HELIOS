import numpy as np
import pytest

from simulator import Chamber, Operating, growth, simulate
from simulator.generate import generate_dataset
from simulator.validate import validate_spectrograms


def test_contract():
    out = simulate(10.0, 100.0, 300.0, 2.6, 80_000, duration=0.2, seed=1)
    assert out["pressure"].dtype == np.float32 and out["pressure"].shape == (16_000,)
    assert set(out["metadata"]) == {"stable", "modes", "timestamp"}
    assert isinstance(out["metadata"]["stable"], bool)


@pytest.mark.parametrize("bad", [
    dict(p_chamber=0.5), dict(throttle=5.0), dict(temp=200.0), dict(mixture_ratio=4.0),
])
def test_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        Chamber(Operating(**bad))


def test_rejects_low_sample_rate():
    with pytest.raises(ValueError):
        simulate(10.0, 100.0, 300.0, 2.6, 40_000)


def test_growth_sign_decides_stability():
    assert growth(Operating(mixture_ratio=2.6)).real.max() > 0
    assert not simulate(10, 100, 300, 2.6, duration=1.0, seed=0)["metadata"]["stable"]
    assert growth(Operating(mixture_ratio=1.7)).real.max() < 0
    assert simulate(10, 100, 300, 1.7, duration=1.0, seed=0)["metadata"]["stable"]


def test_same_seed_same_run():
    a, b = (simulate(10, 80, 320, 2.2, duration=0.1, seed=7)["pressure"] for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_matches_theory_and_direct_integration():
    r = validate_spectrograms()
    assert abs(r["expected_peak_hz"] - r["measured_peak_hz"]) < 40
    for averaged, direct in r["growth"]:
        assert averaged == pytest.approx(direct, abs=5.0)


def test_generate_dataset(tmp_path):
    files = generate_dataset(3, tmp_path)
    assert len(files) == 3
    with np.load(files[0]) as run:
        assert run["pressure"].shape == run["amplitude"].shape
