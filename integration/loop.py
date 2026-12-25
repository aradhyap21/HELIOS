"""The closed loop: simulator -> signal -> tcn -> controller -> simulator."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from rl.safety import SafetyFilter
from simulator import config as sim_config
from simulator.model import Chamber, Operating
from stft.streaming import HALVE_LOSS, full_frames, halve_rate, samples_needed
from tcn.config import SEQUENCE_LENGTH

CONTROL_DT = 0.010  # seconds between controller decisions
BUFFER = 2 * samples_needed(SEQUENCE_LENGTH) + HALVE_LOSS  # 80 kHz samples the TCN looks at

Predictor = Callable[[np.ndarray], float]


def load_predictor(path) -> Predictor:
    """The calibrated TCN of a checkpoint as ``features -> probability``."""
    import torch

    from tcn.checkpoint import load_checkpoint

    torch.set_num_threads(1)  # one small window: threads only add latency
    _, calibrator = load_checkpoint(path)
    return lambda features: float(calibrator.predict(features[None])[0])


def confidence(prob: float) -> float:
    """1 for a certain prediction, 0 for a coin toss (one minus entropy in bits)."""
    if prob <= 0.0 or prob >= 1.0:
        return 1.0
    return 1.0 + prob * math.log2(prob) + (1 - prob) * math.log2(1 - prob)


@dataclass(frozen=True)
class Scenario:
    """The operating point the engine is asked to follow, before corrections."""

    start: Operating
    end: Operating
    hold: float = 0.2  # s at start
    ramp: float = 0.3  # s from start to end
    seed: int = 0

    def at(self, t: float) -> Operating:
        s = float(np.clip((t - self.hold) / self.ramp, 0.0, 1.0))
        a, b = self.start, self.end
        return Operating(*(
            (1 - s) * getattr(a, f) + s * getattr(b, f)
            for f in ("p_chamber", "throttle", "temp", "mixture_ratio")
        ))


class ClosedLoop:
    """One engine, its sensor pipeline and its safety filter."""

    def __init__(self, predictor: Predictor, scenario: Scenario) -> None:
        self.predictor = predictor
        self.scenario = scenario
        self.safety = SafetyFilter()
        self.chamber = Chamber(scenario.start, seed=scenario.seed)
        self.latency_ms = {}
        pressure, _, bar = self.chamber.advance(BUFFER / self.chamber.sample_rate)
        self.buffer = pressure / bar
        self.amplitude = self.peak = self.chamber.amplitude
        self.t0 = self.chamber.time
        self._sense()

    @property
    def time(self) -> float:
        return self.chamber.time - self.t0

    def _sense(self) -> None:
        t0 = time.perf_counter()
        self.features, _ = full_frames(halve_rate(self.buffer))
        t1 = time.perf_counter()
        self.prob = self.predictor(self.features)
        t2 = time.perf_counter()
        self.latency_ms.update(signal=1e3 * (t1 - t0), tcn=1e3 * (t2 - t1))

    def observe(self) -> dict:
        """Inputs of the controller, as named in rl/README.md."""
        nominal = self.scenario.at(self.time)
        return {
            "instability_prob": self.prob,
            "confidence": confidence(self.prob),
            "p_chamber": 10.0 * nominal.p_chamber,  # bar
            "throttle": nominal.throttle,
            "mixture_ratio": nominal.mixture_ratio,
            "delta_mixture_ratio": self.safety.delta_mixture_ratio,
            "delta_injector_phase": self.safety.delta_injector_phase,
        }

    def step(self, delta_mixture_ratio: float, delta_injector_phase: float) -> dict:
        """Apply one command for CONTROL_DT and sense again."""
        t0 = time.perf_counter()
        nominal = self.scenario.at(self.time + CONTROL_DT)
        command = self.safety.apply(delta_mixture_ratio, delta_injector_phase, nominal.mixture_ratio)
        op = nominal.with_(
            mixture_ratio=float(np.clip(
                nominal.mixture_ratio + command["delta_mixture_ratio"], *sim_config.MIXTURE_RATIO
            )),
            injector_phase=command["delta_injector_phase"],
        )
        t1 = time.perf_counter()
        pressure, amplitude, bar = self.chamber.advance(CONTROL_DT, op)
        t2 = time.perf_counter()
        self.buffer = np.concatenate([self.buffer[len(pressure):], pressure / bar])
        self.amplitude, self.peak = float(amplitude[-1]), float(amplitude.max())
        self._sense()
        self.latency_ms.update(safety=1e3 * (t1 - t0), simulator=1e3 * (t2 - t1))
        return {**command, "action_timestamp": self.time}
