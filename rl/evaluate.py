"""Compare controllers on the same unseen transients.

A transient counts as unstable if the oscillation is above 5% of chamber
pressure at any moment of the last 0.3 s.

Run:  python -m rl.evaluate --episodes 400
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from integration.loop import ClosedLoop, load_predictor
from rl import controllers
from rl.env import EPISODE_STEPS
from rl.scenarios import best_growth, random_scenario
from rl.train import DEFAULT_OUT, DEFAULT_TCN
from simulator.config import UNSTABLE_FRACTION

NAMES = ("none", "rule", "ppo")


def _evaluate(args) -> list[dict]:
    seeds, tcn, ppo = args
    predictor = load_predictor(tcn)
    table = dict(zip(NAMES, (controllers.no_control, controllers.rule, controllers.policy(ppo))))
    rows = []
    for seed in seeds:
        scenario = random_scenario(np.random.default_rng(seed))
        row = {"controllable": best_growth(scenario.end) < -2.0}
        for name, control in table.items():
            loop, peaks, effort = ClosedLoop(predictor, scenario), [], []
            for _ in range(EPISODE_STEPS):
                loop.step(*control(loop.observe()))
                peaks.append(loop.peak)
                effort.append(abs(loop.safety.delta_mixture_ratio))
            row[name] = {
                "ends_unstable": max(peaks[-30:]) > UNSTABLE_FRACTION,
                "ever_unstable": max(peaks) > UNSTABLE_FRACTION,
                "effort": float(np.mean(effort)),
                "violations": loop.safety.violations,
                "steps": loop.safety.steps,
            }
        rows.append(row)
    return rows


def evaluate(episodes=400, tcn=DEFAULT_TCN, ppo=DEFAULT_OUT, first_seed=5_000_000, workers=4) -> dict:
    chunks = [(range(first_seed + i, first_seed + episodes, workers), tcn, ppo) for i in range(workers)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(_evaluate, chunks) for r in part]
    hard = [r for r in rows if r["none"]["ends_unstable"]]
    fixable = [r for r in hard if r["controllable"]]
    result = {"episodes": len(rows), "unstable_without_control": len(hard), "of_those_controllable": len(fixable)}
    for name in NAMES:
        mean = lambda group, key: float(np.mean([r[name][key] for r in group])) if group else float("nan")
        result[name] = {
            "ends_unstable": mean(rows, "ends_unstable"),
            "ever_unstable": mean(rows, "ever_unstable"),
            "suppressed": 1 - mean(hard, "ends_unstable"),
            "suppressed_controllable": 1 - mean(fixable, "ends_unstable"),
            "mean_abs_delta_mr": mean(rows, "effort"),
            "violation_rate": sum(r[name]["violations"] for r in rows) / sum(r[name]["steps"] for r in rows),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--tcn", type=Path, default=DEFAULT_TCN)
    p.add_argument("--ppo", type=Path, default=DEFAULT_OUT)
    a = p.parse_args()
    print(json.dumps(evaluate(a.episodes, a.tcn, a.ppo), indent=2))
