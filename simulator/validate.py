"""Checks of the simulator against theory and a direct integration.

There is no published spectrogram of this illustrative chamber to compare with,
so ``validate_spectrograms`` tests what can be known independently: where the
spectral peaks must be, and whether the averaged equations reproduce the
original delayed oscillator.

Run:  python -m simulator.validate
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from simulator import config as c
from simulator.model import Operating, growth, linear_coefficients, mode_omegas, simulate, time_lag


def direct_growth(op: Operating, mode: int = 0, duration: float = 0.06, per_cycle: int = 200) -> float:
    """Growth rate measured from the unaveraged, linear delay equation."""
    w = mode_omegas()[mode]
    damping, gain = (x[mode] for x in linear_coefficients(op))
    dt = 2 * np.pi / w / per_cycle
    # The injector phase acts as a shift of the lag.
    lag = time_lag(op) - np.deg2rad(op.injector_phase) / w
    delay = int(round(lag / dt))
    n = int(duration / dt)
    x, v = np.zeros(n), np.zeros(n)
    x[0] = 1e-3
    for i in range(n - 1):
        late = v[i - delay] if i >= delay else 0.0
        v[i + 1] = v[i] + dt * (-w * w * x[i] - 2 * damping * v[i] + 2 * gain * late)
        x[i + 1] = x[i] + dt * v[i + 1]
    energy = np.sqrt(x**2 + (v / w) ** 2)
    t = np.arange(n) * dt
    late_half = t > duration / 3
    return float(np.polyfit(t[late_half], np.log(energy[late_half]), 1)[0])


def validate_spectrograms() -> dict:
    op = Operating()
    run = simulate(op.p_chamber, op.throttle, op.temp, op.mixture_ratio, duration=2.0, seed=0)
    f, power = welch(run["pressure"], c.DEFAULT_SAMPLE_RATE, nperseg=8192)
    expected = mode_omegas()[int(np.argmax(growth(op).real))] / (2 * np.pi)
    points = [op, op.with_(mixture_ratio=1.8), op.with_(injector_phase=10.0), op.with_(temp=360.0)]
    return {
        "expected_peak_hz": float(expected),
        "measured_peak_hz": float(f[np.argmax(power)]),
        "growth": [(float(growth(p).real[0]), direct_growth(p)) for p in points],
    }


if __name__ == "__main__":
    result = validate_spectrograms()
    print(f"peak: expected {result['expected_peak_hz']:.0f} Hz, measured {result['measured_peak_hz']:.0f} Hz")
    for averaged, direct in result["growth"]:
        print(f"growth of 1T: averaged {averaged:7.1f} /s, direct {direct:7.1f} /s")
