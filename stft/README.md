# Signal - STFT Feature Extraction Pipeline

## Purpose
This component transforms raw pressure time-series from the simulator into frequency-band energy features suitable for the TCN predictor. It applies short-time Fourier transforms to extract spectral characteristics that indicate instability onset, bridging raw physics data to machine-learning-ready features.

## What you need to build

- [ ] STFT pipeline: `extract_features(pressure_array, sample_rate, window_size) -> feature_vectors`
- [ ] Configurable sample rate (minimum 40000 Hz for Nyquist compliance with 3-20 kHz signals)
- [ ] Labeling script: `label_windows(pressure_array, metadata) -> labels_array` (stable/unstable markers)
- [ ] Class-balance check/report script with oversampling/weighting plan for rare instability events
- [ ] Data loader class: `SignalDataset` that returns `(features, label)` tuples for PyTorch

## Interface Contract

**INPUT:**
- `pressure`: float32 numpy array, shape `(n_samples,)`, pressure in bar
- `sample_rate`: int, samples per second, range [>= 40000] (Nyquist for 3-20 kHz signals)
- `window_size`: int, samples per window, range [>= 256, odd]

**OUTPUT:**
- Returns: `dict` with keys:
  - `features`: float32 numpy array, shape `(n_windows, n_bands)`, frequency band energy values in dB
  - `labels`: int64 numpy array, shape `(n_windows,)`, values {0: stable, 1: unstable}
  - `timestamps`: float32 numpy array, shape `(n_windows,)`, time in seconds

**Any change to this contract MUST be discussed with the team before merging.**

## What to learn first

1. STFT fundamentals: scipy.signal.stft documentation
2. Nyquist criterion: understand 40 kHz minimum sample rate for 3-20 kHz target (real data is 40 kHz)
3. Frequency band selection: choose 1 kHz bands across 3-20 kHz range (17 bands)
4. Window functions: Hann/Hamming tradeoffs for spectral leakage
5. Class imbalance handling: PyTorch WeightedRandomSampler or imbalanced-learn

## Status
Status: working. `streaming.py` gives live buffers the same features as recordings. The Stanford recordings use 100 Hz bands from 100 to 1800 Hz (`REAL_FREQ_EDGES`), because their instability is near 500 Hz.

## Owner
Owner: [SIGNAL_PERSON_NAME]