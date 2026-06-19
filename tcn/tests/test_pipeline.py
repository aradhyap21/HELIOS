"""
End-to-end pipeline tests for the TCN walking skeleton.

These tests verify that all components (synthetic data, model, calibration,
training, checkpointing, evaluation) work together correctly before the
real TCN architecture or real /signal data is connected.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from tcn.calibration import CalibratedPredictor
from tcn.checkpoint import load_checkpoint, save_checkpoint
from tcn.config import N_FREQ_BANDS, SEQUENCE_LENGTH
from tcn.evaluate import evaluate
from tcn.model import PlaceholderTCN
from tcn.synthetic_data import generate_synthetic_dataset
from tcn.train import train


# ======================================================================
# Test 1 — synthetic_data produces correct shapes & label distribution
# ======================================================================


class TestSyntheticData:
    def test_shapes(self) -> None:
        X, y = generate_synthetic_dataset(200, seed=0)
        assert X.shape == (200, SEQUENCE_LENGTH, N_FREQ_BANDS)
        assert y.shape == (200,)
        assert X.dtype == np.float32
        assert y.dtype == np.float32

    def test_labels_contain_both_classes(self) -> None:
        _, y = generate_synthetic_dataset(200, seed=0)
        assert 0.0 in y, "Expected some y=0 samples"
        assert 1.0 in y, "Expected some y=1 samples"


# ======================================================================
# Test 2 — PlaceholderTCN forward pass shape
# ======================================================================


class TestPlaceholderTCN:
    def test_output_shape(self) -> None:
        model = PlaceholderTCN()
        batch = torch.randn(8, SEQUENCE_LENGTH, N_FREQ_BANDS)
        out = model(batch)
        assert out.shape == (8, 1), f"Expected (8, 1), got {out.shape}"

    def test_single_sample(self) -> None:
        model = PlaceholderTCN()
        single = torch.randn(1, SEQUENCE_LENGTH, N_FREQ_BANDS)
        out = model(single)
        assert out.shape == (1, 1)


# ======================================================================
# Test 3 — CalibratedPredictor.predict() returns values in [0, 1]
# ======================================================================


class TestCalibratedPredictor:
    def test_predict_range(self) -> None:
        model = PlaceholderTCN()
        calibrator = CalibratedPredictor(model)
        X, _ = generate_synthetic_dataset(50, seed=7)
        probs = calibrator.predict(X)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0
        assert probs.dtype == np.float32

    def test_fit_calibration(self) -> None:
        model = PlaceholderTCN()
        calibrator = CalibratedPredictor(model)
        logits = np.random.randn(100).astype(np.float32)
        labels = (logits > 0).astype(np.float32)
        calibrator.fit_calibration(logits, labels)
        # After fitting, scale and bias should have moved from defaults
        assert not (calibrator.scale == 1.0 and calibrator.bias == 0.0)


# ======================================================================
# Test 4 — train.py runs for 2 epochs and produces a checkpoint
# ======================================================================


class TestTraining:
    def test_train_produces_checkpoint(self, tmp_path: Path) -> None:
        ckpt_path = train(
            epochs=2,
            batch_size=16,
            checkpoint_dir=tmp_path,
            seed=42,
        )
        assert ckpt_path.exists(), "Checkpoint file was not created"
        assert ckpt_path.stat().st_size > 0


# ======================================================================
# Test 5 — round-trip checkpoint consistency
# ======================================================================


class TestCheckpointRoundTrip:
    def test_predictions_match_after_reload(self, tmp_path: Path) -> None:
        # Train and save
        ckpt_path = train(epochs=2, batch_size=16, checkpoint_dir=tmp_path, seed=42)

        # Load the checkpoint
        model, calibrator = load_checkpoint(ckpt_path)

        # Generate test input
        X_test, _ = generate_synthetic_dataset(10, seed=123)

        # Prediction from loaded checkpoint
        probs_loaded = calibrator.predict(X_test)

        # Re-load again to ensure determinism
        model2, calibrator2 = load_checkpoint(ckpt_path)
        probs_reloaded = calibrator2.predict(X_test)

        np.testing.assert_array_almost_equal(
            probs_loaded,
            probs_reloaded,
            decimal=6,
            err_msg="Predictions differ after checkpoint round-trip",
        )


# ======================================================================
# Test 6 — evaluate.py returns expected metrics dict
# ======================================================================


class TestEvaluation:
    def test_evaluate_returns_expected_keys(self, tmp_path: Path) -> None:
        ckpt_path = train(epochs=2, batch_size=16, checkpoint_dir=tmp_path, seed=42)
        metrics = evaluate(checkpoint_path=ckpt_path, n_test=100, seed=99)

        expected_keys = {
            "precision",
            "recall",
            "f1",
            "auc",
            "latency_ms_mean",
            "latency_ms_p95",
        }
        assert set(metrics.keys()) == expected_keys, (
            f"Missing keys: {expected_keys - set(metrics.keys())}"
        )
        # Latency should be a positive number
        assert metrics["latency_ms_mean"] > 0
