"""
TCN training script — walking-skeleton pipeline test.

Generates synthetic train/val data, trains the PlaceholderTCN with
binary cross-entropy loss, fits Platt-scaling calibration on the
validation set, and saves a checkpoint.

This is a pipeline validation run, not a real training run.  Default
settings finish in well under a minute on CPU.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from tcn.calibration import CalibratedPredictor
from tcn.checkpoint import save_checkpoint
from tcn.dataset import create_dataloader
from tcn.model import TCN
from tcn.synthetic_data import generate_synthetic_dataset

# Default paths / hyper-parameters
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 1e-3
DEFAULT_PATIENCE = 10
TRAIN_SAMPLES = 1000
VAL_SAMPLES = 200


def load_split(data_source: str, split: str):
    """(X, y, already unstable).  "real230" and "real305" use one chamber length
    only, so that the other length can serve as an unseen combustor."""
    if data_source == "sim":
        from tcn.sim_data import get_sim_dataset

        return get_sim_dataset(split)
    from tcn.real_data import assign_splits, load_recordings, stack

    recordings = load_recordings()
    where = assign_splits(recordings)
    length = data_source.removeprefix("real")
    return stack([
        r for r in recordings
        if (split == "all" or where[r["name"]] == split)
        and (not length or float(r["combustor_length_mm"]) == float(length))
    ])


def compute_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute precision, recall, F1, accuracy for a set of predictions."""
    preds = (probs >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    tn = int(np.sum((preds == 0) & (labels == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def train(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    patience: int = DEFAULT_PATIENCE,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    seed: int = 42,
    data_source: str = "synthetic",
    calibration_mode: str = "platt",
) -> Path:
    """Run the full training + calibration pipeline.

    Returns the path to the saved checkpoint.
    """
    # ------------------------------------------------------------------
    # 0. Optional Weights & Biases integration
    # ------------------------------------------------------------------
    wandb_run = None
    try:
        import wandb  # type: ignore

        wandb_run = wandb.init(
            project="helios-tcn",
            config={
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "train_samples": TRAIN_SAMPLES,
                "val_samples": VAL_SAMPLES,
            },
        )
        print("[wandb] Logging enabled.")
    except Exception:
        print("[wandb] W&B not configured -- skipping remote logging (this is fine).")

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    print(f"Generating data ({data_source}) ...")
    if data_source != "synthetic":
        X_train, y_train, _ = load_split(data_source, "train")
        X_val, y_val, _ = load_split(data_source, "val")
    else:
        X_train, y_train = generate_synthetic_dataset(TRAIN_SAMPLES, seed=seed)
        X_val, y_val = generate_synthetic_dataset(VAL_SAMPLES, seed=seed + 1)
        
    train_loader = create_dataloader(X_train, y_train, batch_size=batch_size)
    val_loader = create_dataloader(X_val, y_val, batch_size=batch_size, shuffle=False)

    # ------------------------------------------------------------------
    # 2. Model + optimiser
    # ------------------------------------------------------------------
    torch.manual_seed(seed)
    model = TCN()
    model.fit_scaler(X_train)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=max(1, patience // 2)
    )
    loss_fn = nn.BCEWithLogitsLoss()

    # ------------------------------------------------------------------
    # 3. Training loop with early stopping
    # ------------------------------------------------------------------
    print(f"Training for up to {epochs} epoch(s) (patience={patience}) ...")
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for X_batch, y_batch in train_loader:
            logits = model(X_batch).squeeze(-1)  # (B,)
            loss = loss_fn(logits, y_batch)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)

        # Validation loss for early stopping
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                logits = model(X_batch).squeeze(-1)
                val_loss += loss_fn(logits, y_batch).item()
                val_batches += 1
        avg_val_loss = val_loss / max(val_batches, 1)
        scheduler.step(avg_val_loss)

        print(f"  Epoch {epoch}/{epochs}  train_loss={avg_loss:.4f}  val_loss={avg_val_loss:.4f}")

        if wandb_run is not None:
            wandb_run.log({"epoch": epoch, "train_loss": avg_loss, "val_loss": avg_val_loss})

        # Early stopping check
        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (no val improvement for {patience} epochs)")
                break

    # ------------------------------------------------------------------
    # 4. Calibration on validation set, using the best epoch's weights
    # ------------------------------------------------------------------
    model.load_state_dict(best_state)
    print(f"Fitting calibration ({calibration_mode}) on validation set ...")
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            logits = model(X_batch).squeeze(-1)
            all_logits.append(logits.numpy())
            all_labels.append(y_batch.numpy())

    val_logits = np.concatenate(all_logits)
    val_labels = np.concatenate(all_labels)

    calibrator = CalibratedPredictor(model, mode=calibration_mode)
    calibrator.fit_calibration(val_logits, val_labels)

    # Compute validation metrics with calibrated probabilities
    all_features: list[np.ndarray] = []
    with torch.no_grad():
        for X_batch, _ in val_loader:
            all_features.append(X_batch.numpy())
    val_features = np.concatenate(all_features)
    val_probs = calibrator.predict(val_features)
    metrics = compute_metrics(val_probs, val_labels)
    print(
        f"  Val metrics: precision={metrics['precision']:.3f}  "
        f"recall={metrics['recall']:.3f}  f1={metrics['f1']:.3f}  "
        f"acc={metrics['accuracy']:.3f}"
    )

    # ------------------------------------------------------------------
    # 5. Save checkpoint
    # ------------------------------------------------------------------
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"tcn_{data_source}.pt"
    save_checkpoint(
        model,
        calibrator,
        ckpt_path,
        metadata={
            "epochs_trained": epoch,
            "best_val_loss": best_val_loss,
            "metrics": metrics,
            "calibration_mode": calibration_mode,
            "data_source": data_source,
        },
    )
    print(f"Checkpoint saved -> {ckpt_path}")

    if wandb_run is not None:
        wandb_run.finish()

    return ckpt_path


# ------------------------------------------------------------------
# CLI entry-point
# ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train PlaceholderTCN (pipeline test)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-source", type=str, choices=["synthetic", "sim", "real", "real230", "real305"], default="synthetic")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--calibration-mode", type=str, choices=["platt", "isotonic", "beta"], default="platt")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("models"),
    )
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        data_source=args.data_source,
        patience=args.patience,
        calibration_mode=args.calibration_mode,
    )


if __name__ == "__main__":
    main()
