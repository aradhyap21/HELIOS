"""Constants for the reduced-order combustor model.

The values are illustrative, chosen for a small liquid-rocket chamber whose
transverse modes fall inside the 3-20 kHz range that /stft covers.  They are
not fitted to a specific engine.
"""

import numpy as np

# Limits from the interface contract (simulator/README.md).
P_CHAMBER_MPA = (1.0, 20.0)
THROTTLE_PCT = (10.0, 100.0)
TEMP_K = (273.0, 373.0)
MIXTURE_RATIO = (1.5, 3.5)
MIN_SAMPLE_RATE = 60_000
DEFAULT_SAMPLE_RATE = 80_000  # twice the 40 kHz used by /stft

CHAMBER_RADIUS_M = 0.09
SOUND_SPEED_M_S = 1200.0

# Zeros of J'_m: acoustic modes 1T, 2T, 1R, 3T, 4T, 1T1R, 5T, 2T1R.
MODE_NAMES = ("1T", "2T", "1R", "3T", "4T", "1T1R", "5T", "2T1R")
MODE_ZEROS = np.array([1.8412, 3.0542, 3.8317, 4.2012, 5.3176, 5.3314, 6.4156, 6.7061])
N_MODES = len(MODE_ZEROS)

# Linear damping (1/s) and flame gain (1/s) of the first mode.
DAMPING_1 = 80.0
FLAME_GAIN = 115.0
TIME_LAG_S = 0.255e-3  # about one period of 1T, the most sensitive phase

# Cubic saturation (1/s per (p'/p)^2) and random forcing (1/s).
SATURATION = 3000.0
FORCING = 2e-5
SENSOR_NOISE = 3e-4  # broadband noise as a fraction of chamber pressure

# An oscillation above 5% of chamber pressure counts as unstable.
UNSTABLE_FRACTION = 0.05

ENVELOPE_DT = 0.5e-3  # integration step of the slow equations
