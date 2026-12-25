import math

import numpy as np
from gymnasium.utils.env_checker import check_env

from integration.loop import confidence
from rl.env import EPISODE_STEPS, CombustionEnv, from_observation, to_observation
from rl.safety import MAX_DELTA_MR, MAX_DELTA_PHASE, MAX_STEP_MR, SafetyFilter

QUIET = lambda features: 0.1


def test_filter_holds_limits_for_any_request():
    rng = np.random.default_rng(0)
    f = SafetyFilter()
    for _ in range(5000):
        before = f.delta_mixture_ratio
        nominal = 2.5 + 1.0 * math.sin(f.steps / 300)
        out = f.apply(rng.normal(0, 5), rng.normal(0, 100), nominal)
        assert abs(out["delta_mixture_ratio"]) <= MAX_DELTA_MR
        assert abs(out["delta_injector_phase"]) <= MAX_DELTA_PHASE
        assert 1.5 - 1e-9 <= nominal + out["delta_mixture_ratio"] <= 3.5 + 1e-9
        assert abs(out["delta_mixture_ratio"] - before) <= MAX_STEP_MR + 1e-9
    assert f.violations == 0


def test_filter_holds_last_command_on_nan():
    f = SafetyFilter()
    f.apply(0.03, 1.0, 2.5)
    out = f.apply(float("nan"), float("inf"), 2.5)
    assert out == {"delta_mixture_ratio": 0.03, "delta_injector_phase": 1.0}


def test_env_follows_gymnasium_api():
    check_env(CombustionEnv(QUIET), skip_render_check=True)


def test_episode_length_and_no_violations():
    env = CombustionEnv(QUIET)
    env.reset(seed=3)
    for i in range(EPISODE_STEPS):
        *_, truncated, info = env.step(env.action_space.sample())
    assert truncated and info["violations"] == 0


def test_observation_round_trip():
    x = CombustionEnv(QUIET).reset(seed=1)[0]
    np.testing.assert_allclose(to_observation(from_observation(x)), x, atol=1e-6)


def test_confidence():
    assert confidence(0.5) == 0.0 and confidence(1.0) == 1.0
    assert 0 < confidence(0.8) < confidence(0.95) < 1
