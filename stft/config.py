"""
STFT feature configuration.

Configuration values that define the output shape for TCN features.
Must match tcn.config's expected dimensions.

NOTE: N_FREQ_BANDS is 17 (3-20 kHz in 1 kHz steps), matching the real 40 kHz data.
If changed, update tcn/config.py N_FREQ_BANDS to match.
"""

# --- Core parameters ---
# 17 bands spanning 3-20 kHz in 1 kHz steps.  This matches the real data
# sample rate (40 kHz, Nyquist 20 kHz).  If changed, update tcn/config.py
# N_FREQ_BANDS to match.
N_FREQ_BANDS = 17
SEQUENCE_LENGTH = 20  # Window count to maintain TCN context

# --- STFT parameters ---
SAMPLE_RATE = 40_000  # Real data sample rate; Nyquist (20 kHz) bounds the band
WIN_LEN = 257  # Odd window size per README
OVERLAP = WIN_LEN // 2  # 50% overlap
WINDOW_FUNCTION = "hann"  # Window function from README

# --- Frequency band edges (3-20 kHz, 1 kHz steps) ---
FREQ_EDGES = list(range(3000, 21000, 1000))  # [3000, 4000,...,20000] -> 17 bands

# --- Stanford recordings ---
# Their instability is a tone near 500 Hz, far below 3 kHz.  The same 17-band
# shape is used with 100 Hz bands and a longer window (25.6 ms) to resolve it.
REAL_FREQ_EDGES = list(range(100, 1900, 100))  # [100, 200,...,1800] -> 17 bands
REAL_WIN_LEN = 1023