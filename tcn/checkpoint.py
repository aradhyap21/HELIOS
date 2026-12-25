"""
Checkpoint save / load for the TCN + calibrator pair.

Both the model state-dict AND the calibration parameters are bundled
together in a single ``.pt`` file, since they must always be deployed
as a matched pair.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from tcn.calibration import CalibratedPredictor
from tcn.model import TCN


def save_checkpoint(
    model: TCN,
    calibrator: CalibratedPredictor,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist model weights + calibration params to *path*."""
    payload = {
        "model_state_dict": model.state_dict(),
        "calibration_params": calibrator.get_calibration_params(),
        "config": {
            "input_channels": model.network[0].conv1.in_channels,
            "num_channels": [b.conv2.out_channels for b in model.network],
            "kernel_size": model.network[0].conv1.kernel_size[0],
            "dropout": model.network[0].dropout.p,
            "receptive_field": model.receptive_field,
        },
    }
    if metadata:
        payload["metadata"] = metadata
    torch.save(payload, path)


def load_checkpoint(path: str | Path) -> tuple[TCN, CalibratedPredictor]:
    """Restore a (model, calibrator) pair from a checkpoint file.

    Returns
    -------
    model : TCN  (weights loaded, in eval mode)
    calibrator : CalibratedPredictor (calibration params restored)
    """
    payload = torch.load(path, weights_only=False)

    # Reconstruct model from saved config
    config = payload.get("config", {})
    model = TCN(
        input_channels=config.get("input_channels", 16),
        num_channels=config.get("num_channels", [32, 32, 32, 32, 32]),
        kernel_size=config.get("kernel_size", 3),
        dropout=config.get("dropout", 0.2),
    )
    # Checkpoints saved before the scaler existed keep its identity default.
    result = model.load_state_dict(payload["model_state_dict"], strict=False)
    missing = set(result.missing_keys) - {"feature_mean", "feature_std"}
    if missing or result.unexpected_keys:
        raise RuntimeError(f"Bad checkpoint: missing {missing}, unexpected {result.unexpected_keys}")
    model.eval()

    calibrator = CalibratedPredictor(model)
    calibrator.set_calibration_params(payload["calibration_params"])
    return model, calibrator