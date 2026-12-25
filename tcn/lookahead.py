"""How well does the TCN warn before an instability, not just during one?

Samples that are already unstable are easy, so this report leaves them out: it
asks whether a still-quiet flame will cross the limit within the horizon.  Two
baselines get the same false-alarm rate as the network: the loudest band of the
newest frame, and logistic regression on the same input.

Run:  python -m tcn.lookahead --data-source real
      python -m tcn.lookahead --data-source real --transfer   (other chamber)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from tcn.checkpoint import load_checkpoint
from tcn.linear import LinearPredictor

CHECKPOINTS = Path("models")


def report(score, y, now, threshold=None, false_alarm_rate=None) -> dict:
    s, t = score[~now], y[~now].astype(bool)
    if threshold is None:
        threshold = np.quantile(s[~t], 1 - false_alarm_rate)
    alarm = s >= threshold
    return {
        "auc": float(roc_auc_score(t, s)),
        "average_precision": float(average_precision_score(t, s)),
        "warned_before_onset": float(alarm[t].mean()),
        "false_alarm_rate": float(alarm[~t].mean()),
        "precision": float(t[alarm].mean()) if alarm.any() else float("nan"),
    }


def compare(predictor, train, test) -> dict:
    (Xa, ya, _), (X, y, now) = train, test
    prob = np.concatenate([predictor.predict(X[i : i + 4096]) for i in range(0, len(X), 4096)])
    tcn = report(prob, y, now, threshold=0.5)
    linear = LinearPredictor.fit(Xa, ya).predict(X)
    bins = np.clip((prob * 10).astype(int), 0, 9)
    error = sum(abs(prob[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins))
    rate = tcn["false_alarm_rate"]
    return {
        "samples": len(y), "still_quiet": int((~now).sum()), "onsets_ahead": int((y[~now] == 1).sum()),
        "accuracy_all_samples": float(((prob >= 0.5) == y).mean()), "calibration_error": float(error),
        "tcn": tcn,
        "loudness": report(X[:, -1].max(axis=1), y, now, false_alarm_rate=rate),
        "logistic": report(linear, y, now, false_alarm_rate=rate),
        "logistic_at_0.5": report(linear, y, now, threshold=0.5),
        "logistic_accuracy_all_samples": float(((linear >= 0.5) == y).mean()),
    }


def main(source: str, transfer: bool = False) -> dict:
    if transfer:
        from tcn.train import load_split

        return {
            f"trained_{a}_tested_{b}": compare(
                load_checkpoint(CHECKPOINTS / f"tcn_real{a}.pt")[1],
                load_split(f"real{a}", "train"),
                load_split(f"real{b}", "all"),
            )
            for a, b in (("305", "230"), ("230", "305"))
        }
    if source == "real":
        from tcn.real_data import get_real_dataset as get
    else:
        from tcn.sim_data import get_sim_dataset as get
    return compare(load_checkpoint(CHECKPOINTS / f"tcn_{source}.pt")[1], get("train"), get("test"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-source", choices=["sim", "real"], default="sim")
    p.add_argument("--transfer", action="store_true")
    a = p.parse_args()
    print(json.dumps(main(a.data_source, a.transfer), indent=2))
