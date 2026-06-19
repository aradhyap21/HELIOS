"""
Step 1 — Inspect one real .npy file from the Stanford thermoacoustic dataset.

Prints shape, dtype, basic statistics.  Plots a raw time-series and an STFT
spectrogram to /tcn/explore_outputs/.

Run:  python -m tcn.explore_real_data
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for saving
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

# ─── paths ────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "stanford_thermoacoustic"
OUT_DIR = Path(__file__).resolve().parent / "explore_outputs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Find all .npy files and pick the first one -----------------------
    npy_files = sorted(DATA_DIR.glob("*.npy"))
    if not npy_files:
        print(f"[ERROR] No .npy files found in {DATA_DIR}")
        return
    sample_path = npy_files[0]
    print(f"=== Inspecting: {sample_path.name} ===\n")

    # --- Look for metadata / documentation --------------------------------
    print("--- Searching for metadata files ---")
    meta_exts = {".txt", ".md", ".json", ".csv", ".yaml", ".yml"}
    for search_dir in [DATA_DIR, DATA_DIR.parent, DATA_DIR.parent.parent]:
        for f in sorted(search_dir.iterdir()):
            if f.suffix.lower() in meta_exts:
                print(f"  Found: {f}")
    print()

    # --- Load and summarise -----------------------------------------------
    arr = np.load(sample_path)
    print(f"shape : {arr.shape}")
    print(f"dtype : {arr.dtype}")
    print(f"ndim  : {arr.ndim}")
    print(f"size  : {arr.size:,} elements")
    print(f"nbytes: {arr.nbytes / 1e6:.2f} MB")
    
    # Extract fields from structured array
    time_s = arr['t (s)']
    oh_v = arr['oh (v)']
    pressure_pa = arr['p (pa)']
    
    print("\n--- Field Statistics ---")
    print(f"t (s)   - min: {time_s.min():.6f}, max: {time_s.max():.6f}")
    print(f"oh (v)  - min: {oh_v.min():.6f}, max: {oh_v.max():.6f}, mean: {oh_v.mean():.6f}")
    print(f"p (pa)  - min: {pressure_pa.min():.6f}, max: {pressure_pa.max():.6f}, mean: {pressure_pa.mean():.6f}")

    # --- Estimate sample rate from time array -----------------------------
    dt = time_s[1] - time_s[0]
    fs = int(np.round(1.0 / dt))
    print(f"\nImplied sample rate from t(s): {fs:,} Hz")
    print(f"Total recording duration: {time_s.max() - time_s.min():.4f} seconds")

    # --- Plot 1: raw time-series ------------------------------------------
    # Use pressure for plotting since /signal README specifies pressure
    plot_data = pressure_pa

    fig, ax = plt.subplots(figsize=(12, 4))
    # Show first 50000 samples for readability
    n_show = min(len(plot_data), 50000)
    ax.plot(time_s[:n_show], plot_data[:n_show], linewidth=0.3, color="#1f77b4")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pressure (Pa)")
    ax.set_title(f"Raw Pressure Signal: {sample_path.name} (first {n_show:,} samples)")
    fig.tight_layout()
    raw_png = OUT_DIR / "sample_raw.png"
    fig.savefig(raw_png, dpi=150)
    plt.close(fig)
    print(f"\nSaved raw plot -> {raw_png}")

    # --- Plot 2: STFT spectrogram -----------------------------------------
    # Use window size from /signal README recommendations or just a good default
    nperseg = 2048 # better frequency resolution for high fs
    f, t, Zxx = stft(plot_data, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)

    fig, ax = plt.subplots(figsize=(12, 6))
    magnitude = np.abs(Zxx)
    # Use log scale for visibility
    magnitude_db = 20 * np.log10(magnitude + 1e-12)
    im = ax.pcolormesh(t, f, magnitude_db, shading="gouraud", cmap="inferno")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title(f"STFT spectrogram of Pressure: {sample_path.name}")
    fig.colorbar(im, ax=ax, label="Magnitude [dB]")
    fig.tight_layout()
    spec_png = OUT_DIR / "sample_spectrogram.png"
    fig.savefig(spec_png, dpi=150)
    plt.close(fig)
    print(f"Saved spectrogram -> {spec_png}")

    # --- Extra: all file sizes for comparison -----------------------------
    print(f"\n--- All files in dataset ---")
    for f in npy_files:
        a = np.load(f, mmap_mode="r")
        print(f"  {f.name:50s}  shape={str(a.shape):>20s}  dtype={a.dtype}  size={f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
