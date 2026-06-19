"""
Checkpoint save / load for the TCN + calibrator pair.

Both the model state-dict AND the calibration parameters are bundled
together in a single ``.pt`` file, since they must always be deployed
as a matched pair.
"""

from __future__ import annotations

from pathlib import Path

import torch

from tcn.calibration import CalibratedPredictor
from tcn.model import PlaceholderTCN


def save_checkpoint(
    model: PlaceholderTCN,
    calibrator: CalibratedPredictor,
    path: str | Path,
) -> None:
    """Persist model weights + calibration params to *path*."""
    payload = {
        "model_state_dict": model.state_dict(),
        "calibration_params": calibrator.get_calibration_params(),
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path) -> tuple[PlaceholderTCN, CalibratedPredictor]:
    """Restore a (model, calibrator) pair from a checkpoint file.

    Returns
    -------
    model : PlaceholderTCN  (weights loaded, in eval mode)
    calibrator : CalibratedPredictor (calibration params restored)
    """
    payload = torch.load(path, weights_only=False)
    model = PlaceholderTCN()
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    calibrator = CalibratedPredictor(model)
    calibrator.set_calibration_params(payload["calibration_params"])
    return model, calibrator
