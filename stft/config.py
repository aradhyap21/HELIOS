"""
STFT feature configuration.

Configuration values that define the output shape for TCN features.
Must match tcn.config's expected dimensions.

NOTE: N_FREQ_BANDS defaults to 27 per stft/README.md (3-30 kHz, 1 kHz steps).
If changed, update tcn/config.py N_FREQ_BANDS to match.
"""

# --- Core parameters ---
N_FREQ_BANDS = 27  # Matches stft/README.md's 3-30 kHz in 1 kHz steps
SEQUENCE_LENGTH = 20  # Window count to maintain TCN context

# --- STFT parameters ---
SAMPLE_RATE = 60_000  # Minimum required for Nyquist compliance
WIN_LEN = 257  # Odd window size per README
OVERLAP = WIN_LEN // 2  # 50% overlap
WINDOW_FUNCTION = "hann"  # Window function from README

# --- Frequency band edges (3-30 kHz, 1 kHz steps) ---
FREQ_EDGES = list(range(3000, 31000, 1000))  # [3000, 4000,...,30000]