"""Random engine transients, sorted by how unstable they become."""

from __future__ import annotations

import numpy as np

from integration.loop import Scenario
from rl.safety import MAX_DELTA_MR, MAX_DELTA_PHASE
from simulator.config import MIXTURE_RATIO
from simulator.generate import random_operating
from simulator.model import growth


def worst_growth(op) -> float:
    return float(growth(op).real.max())


def best_growth(op) -> float:
    """Lowest growth any allowed correction can reach at this point."""
    return min(
        worst_growth(op.with_(mixture_ratio=float(np.clip(op.mixture_ratio + dm, *MIXTURE_RATIO)), injector_phase=ph))
        for dm in np.linspace(-MAX_DELTA_MR, MAX_DELTA_MR, 11)
        for ph in (-MAX_DELTA_PHASE, 0.0, MAX_DELTA_PHASE)
    )


def random_scenario(rng: np.random.Generator, growth_range=(-60.0, 45.0)) -> Scenario:
    """A ramp from a stable point to one whose growth rate lies in the range."""
    while worst_growth(start := random_operating(rng)) > -5.0:
        pass
    while not growth_range[0] <= worst_growth(end := random_operating(rng)) <= growth_range[1]:
        pass
    return Scenario(
        start, end, hold=rng.uniform(0.05, 0.3), ramp=rng.uniform(0.1, 0.5), seed=int(rng.integers(2**31))
    )
