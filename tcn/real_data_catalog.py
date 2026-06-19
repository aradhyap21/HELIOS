"""
Step 2 — Parse filename metadata.

Scans the raw data directory and extracts operating conditions from the
filenames.

Example filename: Lc_230-Ub_22.5-phi_0.5-XH2_50.npy
"""

import re
from pathlib import Path

# ─── paths ────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "stanford_thermoacoustic"

def build_data_catalog() -> list[dict]:
    """Scans DATA_DIR and returns a list of metadata dictionaries."""
    catalog = []
    
    if not DATA_DIR.exists():
        return catalog
        
    for file_path in sorted(DATA_DIR.glob("*.npy")):
        filename = file_path.stem
        # Expected format: Lc_230-Ub_22.5-phi_0.5-XH2_50
        match = re.match(r"Lc_([0-9.]+)-Ub_([0-9.]+)-phi_([0-9.]+)-XH2_([0-9.]+)", filename)
        
        if match:
            meta = {
                "combustor_length_mm": float(match.group(1)),
                "bulk_velocity_m_s": float(match.group(2)),
                "equivalence_ratio": float(match.group(3)),
                "h2_percent": float(match.group(4)),
                "filepath": file_path,
                "filename": file_path.name
            }
            catalog.append(meta)
        else:
            print(f"[WARNING] Could not parse metadata from filename: {filename}")
            
    return catalog

def main():
    catalog = build_data_catalog()
    
    print("\n=== Stanford Thermoacoustic Data Catalog ===")
    print(f"{'Filename':<35} | {'Lc (mm)':<10} | {'Ub (m/s)':<10} | {'Phi':<6} | {'H2 %':<6}")
    print("-" * 75)
    
    for item in catalog:
        print(f"{item['filename']:<35} | {item['combustor_length_mm']:<10} | {item['bulk_velocity_m_s']:<10} | {item['equivalence_ratio']:<6} | {item['h2_percent']:<6}")
    
    print(f"-" * 75)
    print(f"Total files: {len(catalog)}\n")

if __name__ == "__main__":
    main()
