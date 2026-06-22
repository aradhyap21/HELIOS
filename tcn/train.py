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
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from tcn.calibration import CalibratedPredictor
from tcn.checkpoint import save_checkpoint
from tcn.dataset import create_dataloader
from tcn.model import PlaceholderTCN
from tcn.synthetic_data import generate_synthetic_dataset

# Default paths / hyper-parameters
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 1e-3
TRAIN_SAMPLES = 1000
VAL_SAMPLES = 200


def train(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    seed: int = 42,
    data_source: str = "synthetic",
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
    if data_source == "real":
        from tcn.real_data import get_real_dataset
        X_train, y_train = get_real_dataset("train")
        X_val, y_val = get_real_dataset("val")
    else:
        X_train, y_train = generate_synthetic_dataset(TRAIN_SAMPLES, seed=seed)
        X_val, y_val = generate_synthetic_dataset(VAL_SAMPLES, seed=seed + 1)
        
    train_loader = create_dataloader(X_train, y_train, batch_size=batch_size)
    val_loader = create_dataloader(X_val, y_val, batch_size=batch_size, shuffle=False)

    # ------------------------------------------------------------------
    # 2. Model + optimiser
    # ------------------------------------------------------------------
    model = PlaceholderTCN()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    # ------------------------------------------------------------------
    # 3. Training loop
    # ------------------------------------------------------------------
    print(f"Training for {epochs} epoch(s) ...")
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
        print(f"  Epoch {epoch}/{epochs}  loss={avg_loss:.4f}")

        if wandb_run is not None:
            wandb_run.log({"epoch": epoch, "train_loss": avg_loss})

    # ------------------------------------------------------------------
    # 4. Calibration on validation set
    # ------------------------------------------------------------------
    print("Fitting calibration on validation set ...")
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

    calibrator = CalibratedPredictor(model)
    calibrator.fit_calibration(val_logits, val_labels)
    print(f"  Platt scale={calibrator.scale:.4f}  bias={calibrator.bias:.4f}")

    # ------------------------------------------------------------------
    # 5. Save checkpoint
    # ------------------------------------------------------------------
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / "tcn_placeholder.pt"
    save_checkpoint(model, calibrator, ckpt_path)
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
    parser.add_argument("--data-source", type=str, choices=["synthetic", "real"], default="synthetic")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
    )
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        data_source=args.data_source,
    )


if __name__ == "__main__":
    main()
