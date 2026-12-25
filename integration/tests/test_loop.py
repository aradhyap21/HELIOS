"""End-to-end tests with a mock predictor, so no trained model is needed."""

import numpy as np
import pytest

from integration.loop import ClosedLoop
from integration.run import DEMO, latency_report, run_closed_loop
from rl.controllers import no_control
from simulator.config import UNSTABLE_FRACTION
from tcn.config import N_FREQ_BANDS, SEQUENCE_LENGTH

LOUD = lambda features: float(features[-1].max() > -50)


def test_features_match_the_tcn_contract():
    loop = ClosedLoop(LOUD, DEMO)
    assert loop.features.shape == (SEQUENCE_LENGTH, N_FREQ_BANDS)
    loop.step(0.0, 0.0)
    assert loop.features.shape == (SEQUENCE_LENGTH, N_FREQ_BANDS)


def test_correction_suppresses_the_demo(tmp_path):
    off = run_closed_loop(LOUD, no_control)
    on = run_closed_loop(LOUD, lambda o: (-0.5, 0.0), log_path=tmp_path / "run.npz")
    assert off["amplitude"][-1] > UNSTABLE_FRACTION > on["amplitude"][-1]
    assert on["violations"] == 0
    with np.load(tmp_path / "run.npz") as saved:
        assert {"pressure", "features", "instability_prob", "delta_mixture_ratio"} <= set(saved)


def test_time_advances_by_control_step():
    log = run_closed_loop(LOUD, no_control, steps=5)
    assert np.diff(log["time"]) == pytest.approx(0.010, abs=1e-6)


def test_stops_when_stable():
    log = run_closed_loop(lambda f: 0.0, no_control, steps=120, stable_steps=10)
    assert len(log["time"]) < 120


def test_latency_report():
    report = latency_report(run_closed_loop(LOUD, no_control, steps=20))
    assert set(report) == {"signal", "tcn", "controller", "safety", "total", "within_budget"}
