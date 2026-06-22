"""
Explore all 10 .npy files — broadband & narrowband RMS analysis.

Steps covered:
  Step 1: Broadband RMS table + RMS-vs-H2% line chart
  Step 2: Narrowband (bandpass 3–5 kHz) RMS + comparison chart
  Step 3: Updated instability labels from narrowband RMS
  Step 4: Train/val split table

Run:  python -m tcn.explore_all_files
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft, butter, filtfilt

# ─── paths ────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "stanford_thermoacoustic"
OUT_DIR  = Path(__file__).resolve().parent / "explore_outputs"

# ─── STFT / filter constants ─────────────────────────────────────────
FS = 40_000          # sample rate (Hz)
BANDPASS_LO = 3000   # Hz  — lower edge of narrowband filter
BANDPASS_HI = 5000   # Hz  — upper edge


# =====================================================================
#  helpers
# =====================================================================

def parse_filename(name: str) -> dict | None:
    """Extract operating-condition metadata from an .npy filename."""
    m = re.match(
        r"Lc_([0-9.]+)-Ub_([0-9.]+)-phi_([0-9.]+)-XH2_([0-9.]+)", name
    )
    if not m:
        return None
    return {
        "Lc_mm":  float(m.group(1)),
        "Ub_ms":  float(m.group(2)),
        "phi":    float(m.group(3)),
        "h2_pct": float(m.group(4)),
    }


def broadband_rms(pressure: np.ndarray) -> float:
    """DC-removed broadband RMS."""
    p = pressure - pressure.mean()
    return float(np.sqrt(np.mean(p ** 2)))


def narrowband_rms(
    pressure: np.ndarray,
    fs: int = FS,
    lo: float = BANDPASS_LO,
    hi: float = BANDPASS_HI,
    order: int = 4,
) -> float:
    """RMS of pressure after Butterworth bandpass filter [lo, hi] Hz."""
    nyq = fs / 2.0
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    filtered = filtfilt(b, a, pressure - pressure.mean())
    return float(np.sqrt(np.mean(filtered ** 2)))


def load_catalog() -> list[dict]:
    """Load all .npy files, compute RMS values, return sorted catalog."""
    rows: list[dict] = []
    for fp in sorted(DATA_DIR.glob("*.npy")):
        meta = parse_filename(fp.stem)
        if meta is None:
            print(f"[WARN] skipping unparseable file: {fp.name}")
            continue
        arr = np.load(fp)
        pressure = arr["p (pa)"]
        meta["filepath"] = fp
        meta["filename"] = fp.name
        meta["bb_rms"]   = broadband_rms(pressure)
        meta["nb_rms"]   = narrowband_rms(pressure)
        rows.append(meta)
    # sort by phi, then h2_pct
    rows.sort(key=lambda r: (r["phi"], r["h2_pct"]))
    return rows


# =====================================================================
#  STEP 1 — broadband RMS table + line chart
# =====================================================================

def step1(catalog: list[dict]) -> None:
    print("\n" + "=" * 78)
    print("  STEP 1 — Broadband RMS across all files")
    print("=" * 78)

    hdr = f"{'Filename':<42} {'phi':>5} {'H2%':>5} {'RMS (Pa)':>10}"
    print(hdr)
    print("-" * len(hdr))
    for r in catalog:
        print(
            f"{r['filename']:<42} {r['phi']:>5.1f} {r['h2_pct']:>5.0f} "
            f"{r['bb_rms']:>10.2f}"
        )
    print("-" * len(hdr))

    # ── line chart: RMS vs H2% with one line per phi ──
    fig, ax = plt.subplots(figsize=(8, 5))
    for phi_val in sorted({r["phi"] for r in catalog}):
        sub = [r for r in catalog if r["phi"] == phi_val]
        h2  = [r["h2_pct"] for r in sub]
        rms = [r["bb_rms"] for r in sub]
        ax.plot(h2, rms, "o-", label=f"φ = {phi_val}", linewidth=2, markersize=7)

    ax.set_xlabel("H₂ mole fraction (%)", fontsize=12)
    ax.set_ylabel("Broadband RMS pressure (Pa)", fontsize=12)
    ax.set_title("Broadband RMS vs H₂%  (all 10 files)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = OUT_DIR / "rms_vs_h2.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved -> {out}")


# =====================================================================
#  STEP 2 — narrowband RMS comparison
# =====================================================================

def step2(catalog: list[dict]) -> None:
    print("\n" + "=" * 78)
    print("  STEP 2 — Broadband vs Narrowband (3–5 kHz) RMS")
    print("=" * 78)

    hdr = (
        f"{'Filename':<42} {'phi':>5} {'H2%':>5} "
        f"{'BB RMS':>9} {'NB RMS':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in catalog:
        print(
            f"{r['filename']:<42} {r['phi']:>5.1f} {r['h2_pct']:>5.0f} "
            f"{r['bb_rms']:>9.2f} {r['nb_rms']:>9.2f}"
        )
    print("-" * len(hdr))

    # ── comparison chart (2 subplots) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    for phi_val in sorted({r["phi"] for r in catalog}):
        sub = [r for r in catalog if r["phi"] == phi_val]
        h2  = [r["h2_pct"] for r in sub]
        bb  = [r["bb_rms"] for r in sub]
        nb  = [r["nb_rms"] for r in sub]

        ax1.plot(h2, bb, "o-", label=f"φ = {phi_val}", linewidth=2, markersize=7)
        ax2.plot(h2, nb, "s-", label=f"φ = {phi_val}", linewidth=2, markersize=7)

    for ax, title in zip(
        [ax1, ax2],
        ["Broadband RMS (Pa)", "Narrowband 3–5 kHz RMS (Pa)"],
    ):
        ax.set_xlabel("H₂ mole fraction (%)", fontsize=12)
        ax.set_ylabel("RMS pressure (Pa)", fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = OUT_DIR / "rms_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved → {out}")


# =====================================================================
#  STEP 3 — updated instability labels (narrowband-based)
# =====================================================================

def step3(catalog: list[dict]) -> float:
    """Prints label table and returns the chosen threshold."""
    # Strategy: pick threshold as the midpoint of the largest gap in
    # sorted narrowband RMS values.
    nb_vals = sorted(r["nb_rms"] for r in catalog)
    max_gap = 0.0
    threshold = nb_vals[0]
    for i in range(len(nb_vals) - 1):
        gap = nb_vals[i + 1] - nb_vals[i]
        if gap > max_gap:
            max_gap = gap
            threshold = (nb_vals[i] + nb_vals[i + 1]) / 2.0

    print("\n" + "=" * 78)
    print("  STEP 3 — Instability labels (narrowband RMS threshold)")
    print("=" * 78)
    print(f"  Auto-selected threshold = {threshold:.2f} Pa")
    print(f"  (largest gap in sorted NB-RMS values = {max_gap:.2f} Pa)\n")

    hdr = (
        f"{'Filename':<42} {'phi':>5} {'H2%':>5} "
        f"{'NB RMS':>9} {'Label':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    n_stable = 0
    n_unstable = 0
    for r in catalog:
        label = 1 if r["nb_rms"] > threshold else 0
        r["label"] = label
        tag = "UNSTABLE" if label else "stable"
        print(
            f"{r['filename']:<42} {r['phi']:>5.1f} {r['h2_pct']:>5.0f} "
            f"{r['nb_rms']:>9.2f} {tag:>7}"
        )
        if label:
            n_unstable += 1
        else:
            n_stable += 1
    print("-" * len(hdr))
    print(f"\n  Class distribution: {n_stable} stable,  {n_unstable} unstable")
    ok = n_stable >= 3 and n_unstable >= 3
    print(f"  Balance check (≥3 each): {'PASS ✓' if ok else 'FAIL ✗'}")
    return threshold


# =====================================================================
#  STEP 4 — train/val split
# =====================================================================

def step4(catalog: list[dict]) -> None:
    """Assign train/val ensuring both classes and both phi in train."""
    print("\n" + "=" * 78)
    print("  STEP 4 — Train / Val file assignment")
    print("=" * 78)

    # Heuristic split:
    #   val gets 1 stable + 1 unstable from phi=0.5 (our larger group)
    #   everything else → train
    # Pick the boundary files for val so we test the hardest cases.

    # Gather indices by (phi, label)
    stable_05   = [r for r in catalog if r["phi"] == 0.5 and r["label"] == 0]
    unstable_05 = [r for r in catalog if r["phi"] == 0.5 and r["label"] == 1]
    stable_06   = [r for r in catalog if r["phi"] == 0.6 and r["label"] == 0]
    unstable_06 = [r for r in catalog if r["phi"] == 0.6 and r["label"] == 1]

    val_filenames: set[str] = set()

    # Take one stable from phi=0.5 (highest H2% among stables → near boundary)
    if stable_05:
        val_filenames.add(stable_05[-1]["filename"])
    # Take one unstable from phi=0.5 (lowest H2% among unstables → near boundary)
    if unstable_05:
        val_filenames.add(unstable_05[0]["filename"])

    # If we still don't have 2 val files, pull from phi=0.6
    if len(val_filenames) < 2:
        pool = stable_06 + unstable_06
        for r in pool:
            if r["filename"] not in val_filenames:
                val_filenames.add(r["filename"])
                if len(val_filenames) >= 2:
                    break

    # Assign split
    for r in catalog:
        r["split"] = "val" if r["filename"] in val_filenames else "train"

    hdr = (
        f"{'Split':<6} {'Filename':<42} {'phi':>5} {'H2%':>5} "
        f"{'NB RMS':>9} {'Label':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    train_labels, val_labels = [], []
    for r in catalog:
        tag = "UNSTABLE" if r["label"] else "stable"
        print(
            f"{r['split'].upper():<6} {r['filename']:<42} {r['phi']:>5.1f} "
            f"{r['h2_pct']:>5.0f} {r['nb_rms']:>9.2f} {tag:>8}"
        )
        (val_labels if r["split"] == "val" else train_labels).append(r["label"])
    print("-" * len(hdr))

    # Verification
    train_phis = {r["phi"] for r in catalog if r["split"] == "train"}
    val_has_both = 0 in val_labels and 1 in val_labels
    train_has_both_phi = len(train_phis) >= 2
    print(f"\n  Train files: {len(train_labels)}  (stable={train_labels.count(0)}, unstable={train_labels.count(1)})")
    print(f"  Val   files: {len(val_labels)}  (stable={val_labels.count(0)}, unstable={val_labels.count(1)})")
    print(f"  Val has both classes : {'YES ✓' if val_has_both else 'NO ✗'}")
    print(f"  Train has both phi   : {'YES ✓' if train_has_both_phi else 'NO ✗'}")


# =====================================================================
#  main
# =====================================================================

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading all files from:", DATA_DIR)
    catalog = load_catalog()
    print(f"Found {len(catalog)} files.\n")

    if not catalog:
        print("[ERROR] No files found — aborting.")
        return

    step1(catalog)
    step2(catalog)
    threshold = step3(catalog)
    step4(catalog)


if __name__ == "__main__":
    main()
