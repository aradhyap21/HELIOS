"""Look-ahead training data from the Stanford recordings.

A sample is SEQUENCE_LENGTH feature frames (about 270 ms) up to some moment.
Its label is 1 if the 500 Hz tone passes UNSTABLE_DB within the next
PREDICTION_HORIZON_MS.  ``now`` marks samples that are above it already.

The recordings are steady operating points.  Onsets therefore come from the
conditions near the stability limit, where the flame bursts in and out of
oscillation; nobody turned a knob during a recording.

Splits hold out whole recordings, never parts of one.

Run:  python -m tcn.real_data      (prints the splits)
"""

from __future__ import annotations

import numpy as np

from tcn.config import N_FREQ_BANDS, PREDICTION_HORIZON_MS, SEQUENCE_LENGTH
from tcn.heuristic_labels import level_db
from tcn.real_cache import CACHE_DIR

# Quiet recordings practically never touch this level and locked-in
# oscillations sit near 155-160 dB, so crossing it means a burst or worse.
UNSTABLE_DB = 140.0
STRIDE = 16  # frames between samples (0.2 s)
SPLIT_SEED = 0


def load_recordings() -> list[dict]:
    """All cached recordings, each with its mean tone level and class."""
    rows = []
    for path in sorted(CACHE_DIR.glob("Lc_*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as d:
            row = {k: d[k] for k in d.files}
        level = float(level_db(np.sqrt(np.mean(row["envelope"] ** 2))))
        above = float(np.mean(level_db(row["envelope"]) > UNSTABLE_DB))
        kind = "quiet" if above < 0.01 else "locked" if above > 0.99 else "bursting"
        rows.append({**row, "name": path.stem, "level_db": level, "time_above": above, "kind": kind})
    if not rows:
        raise FileNotFoundError("Run tcn.download_data, then tcn.real_cache first")
    return rows


def assign_splits(recordings: list[dict]) -> dict[str, str]:
    """60/20/20 by recording, with the same mix of kinds in every split."""
    rng = np.random.default_rng(SPLIT_SEED)
    pattern = ("train", "val", "train", "test", "train")
    split = {}
    for kind in ("quiet", "bursting", "locked"):
        names = [r["name"] for r in recordings if r["kind"] == kind]
        for i, j in enumerate(rng.permutation(len(names))):
            split[names[j]] = pattern[i % 5]
    return split


def samples_of(recording: dict, stride: int = STRIDE):
    """(X, y, now) of one recording."""
    unstable = level_db(recording["envelope"]) > UNSTABLE_DB
    count = np.concatenate([[0], np.cumsum(unstable)])
    feats, end = recording["features"], np.ceil(recording["end_ms"]).astype(int)
    last = np.arange(SEQUENCE_LENGTH - 1, len(feats), stride)
    last = last[end[last] + PREDICTION_HORIZON_MS < len(unstable)]
    X = feats[last[:, None] + np.arange(1 - SEQUENCE_LENGTH, 1)]
    e = end[last]
    y = count[e + PREDICTION_HORIZON_MS + 1] > count[e + 1]
    return X, y.astype(np.float32), unstable[e]


def stack(recordings: list[dict]):
    if not recordings:
        return (np.empty((0, SEQUENCE_LENGTH, N_FREQ_BANDS), np.float32), np.empty(0, np.float32), np.empty(0, bool))
    return tuple(np.concatenate(p) for p in zip(*map(samples_of, recordings)))


def get_real_dataset(split: str):
    """(X, y, now) of "train", "val" or "test"."""
    recordings = load_recordings()
    where = assign_splits(recordings)
    return stack([r for r in recordings if where[r["name"]] == split])


def print_split_table() -> None:
    recordings = load_recordings()
    where = assign_splits(recordings)
    for r in recordings:
        print(f"{r['name']:<36} {r['level_db']:6.1f} dB {float(r['f0']):5.0f} Hz "
              f"{100 * r['time_above']:5.1f}% above  {r['kind']:<8} {where[r['name']]}")
    for split in ("train", "val", "test"):
        X, y, now = get_real_dataset(split)
        kinds = [r["kind"] for r in recordings if where[r["name"]] == split]
        print(f"{split:<5} {len(kinds)} recordings {({k: kinds.count(k) for k in sorted(set(kinds))})}, "
              f"{len(y)} samples, {int((~now).sum())} still quiet, {int((y[~now] == 1).sum())} onsets ahead")


if __name__ == "__main__":
    print_split_table()
