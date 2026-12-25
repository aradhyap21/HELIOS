"""Reduce every Stanford recording to features and tone amplitude.

58 MB of raw signal becomes about 0.5 MB, so training never touches the raw
files again.

Run:  python -m tcn.real_cache
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import welch

from stft.config import REAL_FREQ_EDGES, REAL_WIN_LEN
from stft.stft_pipeline import extract_features
from tcn.heuristic_labels import FS, FUNDAMENTAL_BAND_HZ, fundamental_envelope
from tcn.real_data_catalog import DATA_DIR, build_data_catalog

CACHE_DIR = DATA_DIR.parent.parent / "processed" / "stanford_features"
HOP = REAL_WIN_LEN - REAL_WIN_LEN // 2  # 512 samples, 12.8 ms


def reduce_file(item: dict) -> Path:
    out = CACHE_DIR / (item["filepath"].stem + ".npz")
    if out.exists():
        return out
    pressure = np.load(item["filepath"])["p (pa)"]
    feats = extract_features(pressure.astype(np.float32), FS, REAL_WIN_LEN, edges=REAL_FREQ_EDGES)["features"]
    half = REAL_WIN_LEN // 2
    centre = np.arange(len(feats)) * HOP
    keep = (centre >= half) & (centre + half < len(pressure))  # frames without padding
    envelope = fundamental_envelope(pressure)[::40]  # one value per ms
    f, p = welch(pressure - pressure.mean(), FS, nperseg=16384)
    band = (f >= FUNDAMENTAL_BAND_HZ[0]) & (f <= FUNDAMENTAL_BAND_HZ[1])
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        features=feats[keep],
        end_ms=((centre + half)[keep] / 40).astype(np.float32),  # when each frame is complete
        envelope=envelope,
        f0=f[band][np.argmax(p[band])],
        rms=pressure.std(),
        **{k: item[k] for k in ("combustor_length_mm", "equivalence_ratio", "h2_percent")},
    )
    tmp.replace(out)
    return out


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    catalog = build_data_catalog()
    with ProcessPoolExecutor(3) as pool:
        done = list(pool.map(reduce_file, catalog))
    print(f"{len(done)} recordings in {CACHE_DIR}")


if __name__ == "__main__":
    main()
