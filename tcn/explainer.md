> **Outdated for the real data.** This describes the first version, which labelled ten recordings by their 3-5 kHz energy. The instability is near 500 Hz, and none of those ten recordings reaches a sustained one. See `heuristic_labels.py`, `real_data.py` and `models/README.md` for the current method.

# TCN Pipeline Explainer

This document briefly connects the dots between the files in the `tcn` directory, explaining how raw thermoacoustic data is transformed into a trained Temporal Convolutional Network (TCN).

## 1. Data Exploration & Pipeline Setup
*These files help us understand the raw data and define the rules for training.*

* **`explore_all_files.py`**: The sandbox script. We used this to analyze all `.npy` files, compare broadband vs. narrowband (3–5 kHz) noise, find a distinct jump indicating instability, and mathematically decide our train/validation split.
* **`real_data_catalog.py`**: A helper that scans the raw data folder and parses the filenames to extract metadata (like equivalence ratio `phi` and hydrogen percentage `H2%`).
* **`heuristic_labels.py`**: The "ground truth" generator. It applies a narrowband filter to the pressure signals and calculates the Root Mean Square (RMS) energy. If the energy crosses our threshold (`0.48 Pa`), it labels the file as `1` (Unstable). Otherwise, it's `0` (Stable).

## 2. The Bridge to the Neural Network
*These files format the physics data into tensors that PyTorch can understand.*

* **`real_data.py`**: The main data loader. It takes the parsed catalog, computes the labels, applies Short-Time Fourier Transform (STFT) to extract frequency features, and chops the continuous signal into small, sliding "windows" of time. It then outputs the `X_train, y_train` and `X_val, y_val` splits.
* **`synthetic_data.py`**: Generates fake, random data. Used strictly as a "walking-skeleton" test to ensure the code doesn't crash before we bother loading gigabytes of real data.

## 3. Core Training & Evaluation
*The actual machine learning lifecycle.*

* **`train.py`**: The training engine. You run this to pull data (via `real_data.py`), pass it through the network, calculate the loss, update the weights, and save the final model checkpoint.
* **`evaluate.py`**: The testing engine. Loads the saved checkpoint and runs the validation data through it to report our final metrics (AUC, Precision, Recall, F1) and inference latency.

## 4. The Architecture Foundation
*The underlying structural code supporting the pipeline.*

* **`model.py`**: Defines the PyTorch neural network architecture (the `PlaceholderTCN`).
* **`dataset.py`**: Wraps our `X` and `y` arrays into PyTorch `DataLoader` objects so we can feed them to the model in batches.
* **`calibration.py`**: Applies Platt scaling so the model's raw output numbers map to actual, trustworthy probabilities (e.g., "I am 85% sure this is unstable").
* **`checkpoint.py`**: Handles safely saving and loading the trained model state to/from the disk.
* **`config.py`**: Stores global constants (like how many time-steps a window should have) so both the signal processing and the neural network agree on the tensor shapes.

## How It All Connects (The Flow)
1. **Raw Files** -> `real_data_catalog.py` (Identify files)
2. **Metadata** -> `heuristic_labels.py` (Assign Stable/Unstable labels)
3. **Data + Labels** -> `real_data.py` (Extract STFT features & create sliding windows)
4. **Features** -> `train.py` (Train the `model.py` architecture)
5. **Trained Model** -> `evaluate.py` (Verify the model caught the instabilities!)
