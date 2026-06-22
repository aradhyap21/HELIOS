"""
Step 3 — Derive heuristic instability labels.

We compute a simple instability indicator (RMS of pressure) per file and 
compare it against a threshold. 

HEURISTIC LABEL WARNING: 
These are derived labels based on signal energy, not ground-truth labels 
from the authors. Ideally, this should be cross-checked against the 
original Stanford thermoacoustic paper's stability map for these (phi, XH2) 
combinations.
"""

import numpy as np
from pathlib import Path
from tcn.real_data_catalog import build_data_catalog

from scipy.signal import butter, filtfilt

# Heuristic threshold: auto-selected from gap analysis
RMS_THRESHOLD_PA = 0.48 

def compute_heuristic_label(pressure_pa: np.ndarray, threshold: float = RMS_THRESHOLD_PA) -> tuple[int, float]:
    """
    Computes a heuristic binary label (0=stable, 1=unstable) based on narrowband RMS pressure.
    """
    p_centered = pressure_pa - np.mean(pressure_pa)
    
    # Narrowband filter (3-5 kHz)
    fs = 40000
    nyq = fs / 2.0
    b, a = butter(4, [3000 / nyq, 5000 / nyq], btype="band")
    filtered = filtfilt(b, a, p_centered)
    
    rms_pressure = np.sqrt(np.mean(filtered**2))
    
    return 1 if rms_pressure > threshold else 0, rms_pressure

def main():
    catalog = build_data_catalog()
    
    print("\n=== Heuristic Instability Labels ===")
    print(f"{'Filename':<35} | {'H2 %':<6} | {'RMS Pressure (Pa)':<18} | {'Label (0/1)':<11}")
    print("-" * 80)
    
    for item in catalog:
        # Load the data
        arr = np.load(item['filepath'])
        pressure_pa = arr['p (pa)']
        
        # Compute heuristic label
        label, rms = compute_heuristic_label(pressure_pa, threshold=RMS_THRESHOLD_PA)
        
        print(f"{item['filename']:<35} | {item['h2_percent']:<6} | {rms:<18.2f} | {label:<11}")

if __name__ == "__main__":
    main()
