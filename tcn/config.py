"""
TCN configuration constants — interface contract with /signal.

These values define the shape of the input tensor that /signal must produce
and that the TCN consumes.  They MUST match whatever /signal actually outputs;
if /signal changes its feature-vector layout, update these constants (or,
better, import from a shared config once /shared/config.py exists).

NOTE: No /shared/config.py exists in the repo yet.  When one is created,
migrate these constants there so every component imports from one source of
truth.
"""

# --- Interface contract (must match /signal output) ---

SEQUENCE_LENGTH: int = 20
"""Number of consecutive feature windows the TCN looks back on."""

N_FREQ_BANDS: int = 17
"""Number of frequency-band features per window (matches /signal's 3-20 kHz STFT output)."""

PREDICTION_HORIZON_MS: int = 100
"""How far ahead (in ms) the model predicts instability."""
