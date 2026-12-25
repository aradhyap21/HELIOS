"""Gymnasium environment around the closed loop.

Observation (7 values, scaled to about [-1, 1]): instability probability and
confidence from the TCN, chamber pressure, throttle, mixture ratio, and the two
corrections now applied.  The true oscillation amplitude is used only in the
reward, never shown to the policy.

Action: target mixture-ratio and injector-phase corrections, each in [-1, 1].
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from integration.loop import ClosedLoop, Predictor
from rl.safety import MAX_DELTA_MR, MAX_DELTA_PHASE
from rl.scenarios import random_scenario
from simulator.config import UNSTABLE_FRACTION

EPISODE_STEPS = 120  # 1.2 s


def to_observation(o: dict) -> np.ndarray:
    return np.array([
        2 * o["instability_prob"] - 1,
        2 * o["confidence"] - 1,
        (o["p_chamber"] - 105.0) / 95.0,
        (o["throttle"] - 55.0) / 45.0,
        o["mixture_ratio"] - 2.5,
        o["delta_mixture_ratio"] / MAX_DELTA_MR,
        o["delta_injector_phase"] / MAX_DELTA_PHASE,
    ], dtype=np.float32)


def to_command(action) -> tuple[float, float]:
    return float(action[0]) * MAX_DELTA_MR, float(action[1]) * MAX_DELTA_PHASE


def from_observation(x) -> dict:
    """Inverse of ``to_observation``."""
    return {
        "instability_prob": (float(x[0]) + 1) / 2,
        "confidence": (float(x[1]) + 1) / 2,
        "p_chamber": float(x[2]) * 95.0 + 105.0,
        "throttle": float(x[3]) * 45.0 + 55.0,
        "mixture_ratio": float(x[4]) + 2.5,
        "delta_mixture_ratio": float(x[5]) * MAX_DELTA_MR,
        "delta_injector_phase": float(x[6]) * MAX_DELTA_PHASE,
    }


def to_action(delta_mr: float, delta_phase: float) -> tuple[float, float]:
    return delta_mr / MAX_DELTA_MR, delta_phase / MAX_DELTA_PHASE


class CombustionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, predictor: Predictor, growth_range=(-60.0, 45.0)) -> None:
        self.predictor = predictor
        self.growth_range = growth_range
        self.observation_space = gym.spaces.Box(-2.0, 2.0, (7,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def set_growth_range(self, low: float, high: float) -> None:
        self.growth_range = (low, high)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario = (options or {}).get("scenario") or random_scenario(self.np_random, self.growth_range)
        self.loop = ClosedLoop(self.predictor, scenario)
        self.count = 0
        return to_observation(self.loop.observe()), {}

    def step(self, action):
        self.loop.step(*to_command(action))
        self.count += 1
        mr = self.loop.safety.delta_mixture_ratio / MAX_DELTA_MR
        phase = self.loop.safety.delta_injector_phase / MAX_DELTA_PHASE
        # Oscillation dominates; the effort terms bring the engine back to its
        # intended mixture when a correction is not needed.
        reward = -min(self.loop.peak / UNSTABLE_FRACTION, 3.0) - 0.15 * mr**2 - 0.03 * phase**2
        info = {
            "amplitude": self.loop.peak,
            "violations": self.loop.safety.violations,
            "interventions": self.loop.safety.interventions,
        }
        return to_observation(self.loop.observe()), reward, False, self.count >= EPISODE_STEPS, info
