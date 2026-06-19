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

# Heuristic threshold: if RMS pressure > THRESHOLD, consider it unstable.
# We will inspect the printed RMS values to pick a sensible threshold.
# For now, let's compute and observe.
RMS_THRESHOLD_PA = 22.0 

def compute_heuristic_label(pressure_pa: np.ndarray, threshold: float = RMS_THRESHOLD_PA) -> int:
    """
    Computes a heuristic binary label (0=stable, 1=unstable) based on RMS pressure.
    
    Assumption: Thermoacoustic instability is characterized by large-amplitude 
    pressure oscillations. If the overall root-mean-square (RMS) pressure 
    exceeds the threshold, we label the entire file as unstable.
    """
    # Calculate RMS (root mean square) of the pressure signal
    # Subtract mean to remove any DC offset before calculating RMS
    p_centered = pressure_pa - np.mean(pressure_pa)
    rms_pressure = np.sqrt(np.mean(p_centered**2))
    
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
