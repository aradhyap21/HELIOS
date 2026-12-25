"""Batch generation: runs that drift between random operating points.

Each run is saved as an NPZ with the pressure, the true amplitude and the
operating points, so labels of any look-ahead can be derived later.

Run:  python -m simulator.generate --n 100 --out data/simulated
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from simulator import config as c
from simulator.model import Chamber, Operating


def random_operating(rng: np.random.Generator) -> Operating:
    return Operating(
        p_chamber=rng.uniform(3.0, 18.0),
        throttle=rng.uniform(40.0, 100.0),
        temp=rng.uniform(280.0, 360.0),
        mixture_ratio=rng.uniform(1.6, 3.4),
    )


def random_run(seed: int, duration: float = 1.5, sample_rate: int = c.DEFAULT_SAMPLE_RATE) -> dict:
    """One run: hold, ramp slowly to a second operating point, hold."""
    rng = np.random.default_rng(seed)
    a, b = random_operating(rng), random_operating(rng)
    chamber = Chamber(a, sample_rate, seed=int(rng.integers(2**31)))
    hold = rng.uniform(0.15, 0.4) * duration
    ramp = rng.uniform(0.2, 0.4) * duration
    parts = [chamber.advance(hold)]
    for i in range(1, 11):  # ten short ramps follow the curved growth map
        s = i / 10
        parts.append(
            chamber.advance(
                ramp / 10,
                Operating(*(
                    (1 - s) * getattr(a, f) + s * getattr(b, f)
                    for f in ("p_chamber", "throttle", "temp", "mixture_ratio")
                )),
            )
        )
    parts.append(chamber.advance(duration - hold - ramp))
    amplitude = np.concatenate([p[1] for p in parts])
    return {
        "pressure": np.concatenate([p[0] for p in parts]),
        "amplitude": amplitude,
        "chamber_bar": np.concatenate([p[2] for p in parts]),
        "sample_rate": sample_rate,
        "unstable": bool((amplitude > c.UNSTABLE_FRACTION).any()),
        "start": np.array([a.p_chamber, a.throttle, a.temp, a.mixture_ratio]),
        "end": np.array([b.p_chamber, b.throttle, b.temp, b.mixture_ratio]),
    }


def generate_dataset(n_samples: int, output_dir: str | Path, seed: int = 0) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n_samples):
        run = random_run(seed + i)
        path = out / f"run_{seed + i:06d}_{'unstable' if run['unstable'] else 'stable'}.npz"
        np.savez_compressed(path, **run)
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("data/simulated"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    files = generate_dataset(args.n, args.out, args.seed)
    print(f"{len(files)} runs, {sum('unstable' in f.name for f in files)} unstable -> {args.out}")
