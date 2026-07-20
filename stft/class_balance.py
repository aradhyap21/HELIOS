"""
Class-balance check / report for /stft window labels.

Rare instability events make naive training biased toward the stable class.
This script reports the positive (unstable) rate and prints a concrete
oversampling / class-weighting plan (pos_weight for BCEWithLogitsLoss or
WeightedRandomSampler, or imbalanced-learn resampling).
"""

from __future__ import annotations

import numpy as np


def report_class_balance(labels: np.ndarray) -> dict:
    """Print and return a class-balance summary for window ``labels``.

    Returns a dict with keys: n, n_pos, n_neg, pos_rate, pos_weight.
    ``pos_weight`` is ``n_neg / n_pos`` (inf when there are no positives),
    suitable for ``torch.nn.BCEWithLogitsLoss(pos_weight=...)``.
    """
    labels = np.asarray(labels).astype(np.int64)
    n = len(labels)
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    pos_rate = n_pos / n if n else 0.0
    pos_weight = (n_neg / n_pos) if n_pos else float("inf")

    print("=== Class balance report ===")
    print(f"total windows : {n}")
    print(f"stable   (0)  : {n_neg} ({1 - pos_rate:.2%})")
    print(f"unstable (1)  : {n_pos} ({pos_rate:.2%})")

    if n_pos == 0:
        print("No unstable windows; inject synthetic events or relax the threshold.")
    elif pos_rate < 0.1:
        print(f"Rare-event class ({pos_rate:.2%}). Mitigation plan:")
        print(f"  - WeightedRandomSampler with pos_weight={pos_weight:.2f}")
        print(f"  - BCEWithLogitsLoss(pos_weight=torch.tensor({pos_weight:.2f}))")
        print("  - or imbalanced-learn RandomOverSampler / SMOTE on windows")
    else:
        print("Class balance acceptable; standard training OK.")

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_rate": pos_rate,
        "pos_weight": pos_weight,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    demo_labels = (rng.random(1000) < 0.05).astype(np.int64)  # ~5% positive
    report_class_balance(demo_labels)
