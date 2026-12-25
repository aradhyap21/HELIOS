"""Hard limits between the policy and the engine.

Every command passes through ``SafetyFilter``, so no policy, trained or not,
can exceed the contract's limits, move an actuator faster than allowed, or
push the mixture ratio out of the engine's range.
"""

from __future__ import annotations

import math

from simulator.config import MIXTURE_RATIO

MAX_DELTA_MR = 0.5
MAX_DELTA_PHASE = 10.0  # degrees
MAX_STEP_MR = 0.05  # per 10 ms control step
MAX_STEP_PHASE = 2.0


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class SafetyFilter:
    def __init__(self) -> None:
        self.delta_mixture_ratio = 0.0
        self.delta_injector_phase = 0.0
        self.steps = self.interventions = self.violations = 0

    def apply(self, delta_mr: float, delta_phase: float, nominal_mr: float) -> dict:
        mr0, ph0 = self.delta_mixture_ratio, self.delta_injector_phase
        # A broken policy must not move the engine: hold the last command.
        mr = float(delta_mr) if math.isfinite(delta_mr) else mr0
        ph = float(delta_phase) if math.isfinite(delta_phase) else ph0
        asked = (mr, ph)

        # The absolute mixture limit comes last because it outranks the rate limit.
        mr = _clip(mr, -MAX_DELTA_MR, MAX_DELTA_MR)
        mr = _clip(mr, mr0 - MAX_STEP_MR, mr0 + MAX_STEP_MR)
        mr = _clip(mr, MIXTURE_RATIO[0] - nominal_mr, MIXTURE_RATIO[1] - nominal_mr)
        ph = _clip(ph, -MAX_DELTA_PHASE, MAX_DELTA_PHASE)
        ph = _clip(ph, ph0 - MAX_STEP_PHASE, ph0 + MAX_STEP_PHASE)

        self.steps += 1
        self.interventions += asked != (mr, ph)
        # Independent check of what is really sent to the engine.
        eps = 1e-9
        self.violations += not (
            abs(mr) <= MAX_DELTA_MR + eps
            and abs(ph) <= MAX_DELTA_PHASE + eps
            and MIXTURE_RATIO[0] - eps <= nominal_mr + mr <= MIXTURE_RATIO[1] + eps
        )
        self.delta_mixture_ratio, self.delta_injector_phase = mr, ph
        return {"delta_mixture_ratio": mr, "delta_injector_phase": ph}
