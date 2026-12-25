"""Look-ahead training data from the simulator.

Every sample is the last SEQUENCE_LENGTH feature windows (about 65 ms) up to
some moment, labelled 1 if the oscillation passes 5% of chamber pressure within
the next PREDICTION_HORIZON_MS.  Pressure is divided by the mean chamber
pressure, so the features do not depend on how large the engine runs.

Splits are made of different runs; windows of one run never cross a split.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from simulator.config import UNSTABLE_FRACTION
from simulator.generate import random_run
from stft.config import SAMPLE_RATE
from stft.streaming import HALVE_LOSS, full_frames, halve_rate
from tcn.config import PREDICTION_HORIZON_MS, SEQUENCE_LENGTH

SPLITS = {"train": (0, 1200), "val": (100_000, 300), "test": (200_000, 400)}  # first seed, runs
STRIDE = 4  # keep every 4th window; neighbours are nearly identical


def run_to_samples(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, y, already unstable) of one simulated run."""
    run = random_run(seed)
    relative = halve_rate(run["pressure"] / run["chamber_bar"])
    # Sample i of the halved signal was complete at 80 kHz sample 2i + HALVE_LOSS.
    amplitude = run["amplitude"][HALVE_LOSS::2][: len(relative)]
    unstable = amplitude > UNSTABLE_FRACTION
    feats, ends = full_frames(relative)
    horizon = int(PREDICTION_HORIZON_MS * SAMPLE_RATE / 1000)
    count = np.concatenate([[0], np.cumsum(unstable)])

    X, y, now = [], [], []
    for i in range(SEQUENCE_LENGTH - 1, len(feats), STRIDE):
        end = ends[i]
        if end + horizon >= len(unstable):
            break
        X.append(feats[i - SEQUENCE_LENGTH + 1 : i + 1])
        y.append(count[end + horizon + 1] > count[end])
        now.append(unstable[end])
    return np.stack(X), np.array(y, np.float32), np.array(now, bool)


def get_sim_dataset(split: str, n_runs: int | None = None):
    """(X, y, now) of a split; ``now`` marks samples already unstable."""
    first, default = SPLITS[split]
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(run_to_samples, range(first, first + (n_runs or default)), chunksize=8))
    return tuple(np.concatenate(p) for p in zip(*parts))
