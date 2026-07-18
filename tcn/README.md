# TCN - Temporal Convolutional Network Predictor

## Purpose
This component implements a Temporal Convolutional Network (TCN) to predict instability probabilities based on frequency-domain features from signal extraction. It forms the core neural network of our combustion instability prediction system.

## What you need to build

- [ ] TCN architecture:
  - 1D Dilated convolutional layers (3-5 layers typical)
  - Gated activation functions
  - Receptive field: 80-120ms prediction window

- [ ] Input data requirements:
  - Accepts signal component's feature vectors
  - Handles time-series prediction (sliding window approach)

- [ ] Calibration step:
  - [Option 1] Platt scaling
  - [Option 2] Isotonic regression
  - [Option 3] Beta transformation

- [ ] Training script:
  - [ ] Training loop with validation data
  - [ ] Hyperparameter tuning (learn rate, weight decay)
  - [ ] Conclusion reporting (precision/recall/F1)

- [ ] Model checkpoint format:
  - Saves model weights, scaler parameters, metadata

## Interface Contract

**INPUT (from signal component):**
- `features`: float32 numpy array, shape (n_windows, n_bands)
- `timestamps`: float64 array (timestamps for reference)

**OUTPUT (to RL component):**
- Returns: `dict` with keys:
  - `instability_prob`: float32 numpy array (single-sample probability)
  - `confidence_interval`: dict with lower/upper bounds
  - `prediction_time`: float64 timestamp

**Any changes to this interface require team approval.**

## What to learn first

1. TCN architecture fundamentals (Architectural Principles of Neural Networks with Vanishing Gradient Problem - https://core.ac.uk/download/pdf/7505861.pdf)
2. Spectral feature encoding (https://www.sciencedirect.com/science/article/pii/S0025070409602615)
3. Calibration techniques (https://arxiv.org/abs/1607.07196)
4. Probabilistic interpretation of network outputs

## Status
Status: real TCN architecture (Bai et al. 2018 dilated causal convolutions + gated activations) implemented and validated with synthetic data. Calibration supports Platt/Isotonic/Beta. Training has early stopping + LR scheduling + precision/recall/F1 reporting. Ready to swap in real /signal data via `--data-source real`.

## Owner
Owner: [Aradhya]