"""Run the closed loop, log every stage and check the latency budget.

Run:  python -m integration.run --log data/logs/run.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from integration.loop import ClosedLoop, Predictor, Scenario, load_predictor
from simulator.model import Operating
from tcn.config import PREDICTION_HORIZON_MS

STAGES = ("signal", "tcn", "controller", "safety")  # the simulator stands in for the engine
DEMO = Scenario(Operating(10.0, 90.0, 300.0, 1.8), Operating(10.0, 100.0, 300.0, 2.45), seed=1)


def run_closed_loop(
    predictor: Predictor,
    controller,
    scenario: Scenario = DEMO,
    steps: int = 120,
    stable_steps: int | None = None,
    log_path: str | Path | None = None,
) -> dict:
    """Run up to ``steps`` control steps and return the log as arrays.

    With ``stable_steps`` the run ends early, once the ramp is over and the
    alarm has been silent for that many steps in a row.
    """
    import time

    loop, rows, quiet = ClosedLoop(predictor, scenario), [], 0
    for _ in range(steps):
        observation = loop.observe()
        t0 = time.perf_counter()
        action = controller(observation)
        loop.latency_ms["controller"] = 1e3 * (time.perf_counter() - t0)
        command = loop.step(*action)
        rows.append({
            "time": loop.time,
            "amplitude": loop.peak,
            "pressure": loop.buffer[-800:].copy(),
            "features": loop.features[-1].copy(),
            "instability_prob": loop.prob,
            "delta_mixture_ratio": command["delta_mixture_ratio"],
            "delta_injector_phase": command["delta_injector_phase"],
            **{f"ms_{k}": loop.latency_ms[k] for k in (*STAGES, "simulator")},
        })
        quiet = quiet + 1 if loop.prob < 0.5 else 0
        if stable_steps and quiet >= stable_steps and loop.time > scenario.hold + scenario.ramp:
            break
    log = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    log["violations"] = np.array(loop.safety.violations)
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(log_path, **log)
    return log


def latency_report(log: dict, budget_ms: float = PREDICTION_HORIZON_MS) -> dict:
    """Mean and 99th percentile per stage, and the budget left for actuators."""
    stages = {s: log[f"ms_{s}"][5:] for s in STAGES}  # skip warm-up calls
    total = sum(stages.values())
    report = {s: (float(v.mean()), float(np.percentile(v, 99))) for s, v in {**stages, "total": total}.items()}
    report["within_budget"] = bool(np.percentile(total, 99) < budget_ms)
    return report


if __name__ == "__main__":
    from rl.controllers import no_control, policy
    from rl.train import DEFAULT_OUT, DEFAULT_TCN

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tcn", type=Path, default=DEFAULT_TCN)
    p.add_argument("--ppo", type=Path, default=DEFAULT_OUT)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--log", type=Path)
    a = p.parse_args()
    predictor = load_predictor(a.tcn)
    off = run_closed_loop(predictor, no_control, steps=a.steps)
    on = run_closed_loop(predictor, policy(a.ppo), steps=a.steps, log_path=a.log)
    for name, log in (("no control", off), ("controller", on)):
        print(f"{name:<11} final oscillation {100 * log['amplitude'][-30:].max():5.2f}% of chamber pressure")
    print(f"limit violations: {int(on['violations'])}")
    for stage, value in latency_report(on).items():
        print(f"{stage:<14}", value if isinstance(value, bool) else "mean %.2f ms, p99 %.2f ms" % value)
