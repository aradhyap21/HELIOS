"""
Step 4 — Real data loader matching the synthetic interface.

Extracts STFT features from raw pressure data and produces overlapping
windows of SEQUENCE_LENGTH. 

NOTE: This duplicates feature-extraction logic that properly belongs 
in the /signal component. This STFT logic should be consolidated with 
Person 3's real implementation once it exists, rather than maintaining 
two STFT implementations long-term.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from scipy.signal import stft

from tcn.config import SEQUENCE_LENGTH, N_FREQ_BANDS
from tcn.real_data_catalog import build_data_catalog
from tcn.heuristic_labels import compute_heuristic_label, RMS_THRESHOLD_PA

# Explicit file-level train/val split
# We hold out one stable and one unstable file from phi=0.5 for validation.
VAL_FILENAMES = {
    "Lc_230-Ub_22.5-phi_0.5-XH2_65.npy",
    "Lc_230-Ub_22.5-phi_0.5-XH2_70.npy",
}

# STFT configuration (matching /signal expectations)
FS = 40000  # Implied sample rate from our exploration
WINDOW_SIZE = 2048
HOP_SIZE = WINDOW_SIZE // 2

def process_file_to_windows(filepath: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads a single .npy file, extracts STFT features, and slides a 
    SEQUENCE_LENGTH window to produce (X, y) samples.
    """
    arr = np.load(filepath)
    pressure_pa = arr['p (pa)']
    
    # 1. Compute heuristic label for the entire file
    file_label, _ = compute_heuristic_label(pressure_pa, threshold=RMS_THRESHOLD_PA)
    
    # 2. Extract STFT features (duplicating /signal logic temporarily)
    # We want N_FREQ_BANDS. stft gives us len(f) = nperseg//2 + 1 bands.
    # To strictly match N_FREQ_BANDS, we take the lowest N_FREQ_BANDS bands,
    # or sum into bins. For simplicity, we just slice the first N_FREQ_BANDS 
    # (ignoring DC component).
    f, t, Zxx = stft(pressure_pa, fs=FS, nperseg=WINDOW_SIZE, noverlap=HOP_SIZE)
    magnitude = np.abs(Zxx)
    magnitude_db = 20 * np.log10(magnitude + 1e-12)
    
    # Transpose to shape (time_steps, freqs)
    features = magnitude_db.T 
    # Slice to strictly match N_FREQ_BANDS (e.g., from index 1 to N_FREQ_BANDS+1)
    features = features[:, 1:N_FREQ_BANDS+1].astype(np.float32)
    
    # 3. Slide SEQUENCE_LENGTH window
    n_time_steps = features.shape[0]
    n_samples = n_time_steps - SEQUENCE_LENGTH + 1
    
    if n_samples <= 0:
        # File is too short
        return np.empty((0, SEQUENCE_LENGTH, N_FREQ_BANDS), dtype=np.float32), np.empty((0,), dtype=np.float32)
        
    X_list = []
    y_list = []
    
    # Sliding window extraction
    # Using stride tricks is faster, but a loop is fine for this size
    for i in range(n_samples):
        window = features[i : i + SEQUENCE_LENGTH, :]
        X_list.append(window)
        y_list.append(file_label)
        
    X = np.stack(X_list)
    y = np.array(y_list, dtype=np.float32)
    
    return X, y

def get_real_dataset(split: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (X, y) for the real data, matching synthetic_data shape contract.
    split : "train" or "val"
    """
    catalog = build_data_catalog()
    
    X_all = []
    y_all = []
    
    for item in catalog:
        is_val = item['filename'] in VAL_FILENAMES
        
        if (split == "train" and is_val) or (split == "val" and not is_val):
            continue
            
        X_file, y_file = process_file_to_windows(item['filepath'])
        X_all.append(X_file)
        y_all.append(y_file)
        
    if not X_all:
        # Return empty arrays with correct shape if no files match
        return np.empty((0, SEQUENCE_LENGTH, N_FREQ_BANDS), dtype=np.float32), np.empty((0,), dtype=np.float32)
        
    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    return X, y

def print_split_table():
    """Prints the train/val file assignment table."""
    catalog = build_data_catalog()
    
    print("\n=== Real Data Train/Val File Assignment ===")
    print(f"{'Split':<7} | {'Filename':<35} | {'H2 %':<6} | {'RMS (Pa)':<10} | {'Label (0=S, 1=U)'}")
    print("-" * 85)
    
    for item in catalog:
        arr = np.load(item['filepath'])
        pressure_pa = arr['p (pa)']
        label, rms = compute_heuristic_label(pressure_pa, threshold=RMS_THRESHOLD_PA)
        
        split = "VAL" if item['filename'] in VAL_FILENAMES else "TRAIN"
        
        print(f"{split:<7} | {item['filename']:<35} | {item['h2_percent']:<6} | {rms:<10.2f} | {label}")
    print("-" * 85)
    print("NOTE: Using 10 files with 2 held out for validation.")
    print("Metrics will be less noisy than before but still based on a small sample.\n")

if __name__ == "__main__":
    print_split_table()
