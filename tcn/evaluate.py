"""
TCN evaluation script — loads a checkpoint and reports metrics on
a fresh synthetic test set.

Metrics reported:
- Precision, Recall, F1, AUC  (via sklearn)
- Inference latency (mean and p95 over 100 single-sample predictions)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from tcn.checkpoint import load_checkpoint
from tcn.synthetic_data import generate_synthetic_dataset

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent / "checkpoints" / "tcn_synthetic.pt"
)
TEST_SAMPLES = 500


def evaluate(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    n_test: int = TEST_SAMPLES,
    seed: int = 99,
    data_source: str = "synthetic",
) -> dict:
    """Run evaluation and return a metrics dict.

    Returns
    -------
    dict with keys: precision, recall, f1, auc, latency_ms_mean, latency_ms_p95
    """
    # ------------------------------------------------------------------
    # 1. Load model + calibrator
    # ------------------------------------------------------------------
    model, calibrator = load_checkpoint(checkpoint_path)

    # ------------------------------------------------------------------
    # 2. Generate fresh test data (or load real val data)
    # ------------------------------------------------------------------
    if data_source == "real":
        from tcn.real_data import get_real_dataset
        X_test, y_test, _ = get_real_dataset("test")
    elif data_source == "sim":
        from tcn.sim_data import get_sim_dataset
        X_test, y_test, _ = get_sim_dataset("test")
    else:
        X_test, y_test = generate_synthetic_dataset(n_test, seed=seed)

    # ------------------------------------------------------------------
    # 3. Classification metrics
    # ------------------------------------------------------------------
    probs = calibrator.predict(X_test)
    y_pred = (probs >= 0.5).astype(np.float32)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # AUC needs both classes present
    try:
        auc = roc_auc_score(y_test, probs)
    except ValueError:
        auc = float("nan")

    # ------------------------------------------------------------------
    # 4. Latency benchmark (single-sample predictions)
    # ------------------------------------------------------------------
    latencies_ms: list[float] = []
    for i in range(min(100, len(X_test))):
        single = X_test[i : i + 1]  # (1, T, F)
        t0 = time.perf_counter()
        calibrator.predict(single)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    latency_mean = float(np.mean(latencies_ms))
    latency_p95 = float(np.percentile(latencies_ms, 95))

    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "latency_ms_mean": latency_mean,
        "latency_ms_p95": latency_p95,
    }

    # ------------------------------------------------------------------
    # 5. Pretty-print
    # ------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("  TCN Evaluation Summary")
    print("=" * 50)
    print(f"  {'Metric':<22} {'Value':>12}")
    print(f"  {'-'*22} {'-'*12}")
    for k, v in metrics.items():
        print(f"  {k:<22} {v:>12.4f}")
    print("=" * 50 + "\n")

    return metrics


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TCN checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="default: models/tcn_<data source>.pt",
    )
    parser.add_argument("--n-test", type=int, default=TEST_SAMPLES)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--data-source", type=str, choices=["synthetic", "sim", "real"], default="synthetic")
    args = parser.parse_args()

    evaluate(
        checkpoint_path=args.checkpoint or Path("models") / f"tcn_{args.data_source}.pt",
        n_test=args.n_test,
        seed=args.seed,
        data_source=args.data_source,
    )


if __name__ == "__main__":
    main()
