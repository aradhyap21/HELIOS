"""Galerkin model of chamber acoustics with a time-lagged flame.

The pressure is expanded in the chamber's transverse modes.  With a flame that
answers pressure after a lag tau, every modal amplitude obeys

    e'' + w^2 e = -2 d e' + 2 g e'(t - tau) - 8 k (sum e^2) e' + forcing

Growth is slow compared with one acoustic cycle, so writing
``e = Re(A exp(i w t))`` and averaging over a cycle gives the equations that
``Chamber`` integrates:

    A_n' = [-d_n + g_n exp(-i(w_n tau - phi))] A_n
           - k (|A_n|^2 + 2 sum_{m != n} |A_m|^2) A_n + forcing

``phi`` is the injector phase, the controller's second handle.  All amplitudes
are fractions of the mean chamber pressure.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from simulator import config as c


@dataclass(frozen=True)
class Operating:
    """Operating point, in the units of the simulator contract."""

    p_chamber: float = 10.0  # MPa
    throttle: float = 100.0  # %
    temp: float = 300.0  # K
    mixture_ratio: float = 2.6  # O/F
    injector_phase: float = 0.0  # degrees

    def validate(self) -> "Operating":
        for name, (lo, hi) in {
            "p_chamber": c.P_CHAMBER_MPA,
            "throttle": c.THROTTLE_PCT,
            "temp": c.TEMP_K,
            "mixture_ratio": c.MIXTURE_RATIO,
        }.items():
            value = getattr(self, name)
            if not lo <= value <= hi:
                raise ValueError(f"{name}={value} is outside [{lo}, {hi}]")
        return self

    def with_(self, **changes) -> "Operating":
        return replace(self, **changes)


def mode_omegas() -> np.ndarray:
    """Angular frequencies of the modes, rad/s."""
    return c.MODE_ZEROS * c.SOUND_SPEED_M_S / c.CHAMBER_RADIUS_M


def time_lag(op: Operating) -> float:
    """Flame time lag in seconds: shorter when hot, dense and at full flow."""
    return (
        c.TIME_LAG_S
        * (op.p_chamber / 10.0) ** -0.08
        * (op.temp / 300.0) ** -0.4
        * (op.throttle / 100.0) ** -0.08
        * (1.0 + 0.12 * (op.mixture_ratio - 2.6))
    )


def linear_coefficients(op: Operating) -> tuple[np.ndarray, np.ndarray]:
    """Damping and flame gain of every mode, 1/s."""
    ratio = c.MODE_ZEROS / c.MODE_ZEROS[0]
    damping = c.DAMPING_1 * ratio
    gain = (
        c.FLAME_GAIN
        * np.exp(-(((op.mixture_ratio - 2.6) / 0.8) ** 2))
        * (op.p_chamber / 10.0) ** 0.1
        * ratio**0.5
    )
    return damping, gain


def growth(op: Operating) -> np.ndarray:
    """Complex linear growth of every mode; a positive real part is unstable."""
    damping, gain = linear_coefficients(op)
    phase = mode_omegas() * time_lag(op) - np.deg2rad(op.injector_phase)
    return -damping + gain * np.exp(-1j * phase)


class Chamber:
    """Stateful simulator that can be advanced while parameters change."""

    def __init__(
        self,
        op: Operating,
        sample_rate: int = c.DEFAULT_SAMPLE_RATE,
        seed: int | None = None,
    ) -> None:
        if sample_rate < c.MIN_SAMPLE_RATE:
            raise ValueError(f"sample_rate must be >= {c.MIN_SAMPLE_RATE}, got {sample_rate}")
        self.op = op.validate()
        self.sample_rate = int(sample_rate)
        self.rng = np.random.default_rng(seed)
        self.omega = mode_omegas()
        self.n = 0  # samples produced so far
        # Start in the statistical steady state of a safely damped chamber.
        self.A = self._noise(np.sqrt(c.FORCING / 50.0))

    def _noise(self, scale: float) -> np.ndarray:
        z = self.rng.standard_normal((2, c.N_MODES))
        return scale * (z[0] + 1j * z[1]) / np.sqrt(2.0)

    @property
    def time(self) -> float:
        return self.n / self.sample_rate

    @property
    def amplitude(self) -> float:
        """Combined oscillation amplitude as a fraction of chamber pressure."""
        return float(np.sqrt(np.sum(np.abs(self.A) ** 2)))

    def advance(self, duration: float, op: Operating | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run for ``duration`` seconds, ramping linearly to ``op`` if given.

        Returns, at ``sample_rate``, the pressure oscillation in bar, its
        amplitude as a fraction of chamber pressure, and the mean chamber
        pressure in bar (all float32).
        """
        n_out = int(round(duration * self.sample_rate))
        start, end = self.op, (op or self.op).validate()
        steps = max(1, int(np.ceil(duration / c.ENVELOPE_DT)))
        dt = duration / steps

        # A ramp is short against the parameter scales, so interpolating the
        # growth rates is as good as recomputing them at every step.
        s0, s1 = growth(start), growth(end)
        path = np.empty((steps + 1, c.N_MODES), dtype=complex)
        path[0] = A = self.A
        for i in range(steps):
            power = np.abs(A) ** 2
            rate = s0 + (s1 - s0) * (i + 0.5) / steps - c.SATURATION * (2.0 * power.sum() - power)
            A = A * np.exp(rate * dt) + self._noise(np.sqrt(2.0 * c.FORCING * dt))
            path[i + 1] = A

        t_out = np.arange(n_out) / self.sample_rate
        pos = t_out / dt
        k = np.minimum(pos.astype(int), steps - 1)
        w = (pos - k)[:, None]
        env = path[k] * (1.0 - w) + path[k + 1] * w
        t_abs = (self.n + np.arange(n_out)) / self.sample_rate
        wave = np.real(env * np.exp(1j * np.outer(t_abs, self.omega))).sum(axis=1)
        wave += c.SENSOR_NOISE * self.rng.standard_normal(n_out)

        self.A, self.op, self.n = A, end, self.n + n_out
        bar = 10.0 * np.linspace(start.p_chamber, end.p_chamber, n_out)
        amplitude = np.sqrt(np.sum(np.abs(env) ** 2, axis=1))
        return (wave * bar).astype(np.float32), amplitude.astype(np.float32), bar.astype(np.float32)


def simulate(
    p_chamber: float,
    throttle: float,
    temp: float,
    mixture_ratio: float,
    sample_rate: int = c.DEFAULT_SAMPLE_RATE,
    duration: float = 1.0,
    seed: int | None = None,
) -> dict:
    """Simulate a fixed operating point; see simulator/README.md for the contract."""
    op = Operating(p_chamber, throttle, temp, mixture_ratio)
    chamber = Chamber(op, sample_rate, seed)
    pressure, amplitude, _ = chamber.advance(duration)
    tail = amplitude[-max(1, len(amplitude) // 5) :]
    return {
        "pressure": pressure,
        "metadata": {
            "stable": bool(tail.mean() < c.UNSTABLE_FRACTION),
            "modes": [int(i) for i in np.flatnonzero(growth(op).real > 0)],
            "timestamp": chamber.time,
        },
    }


# Name used by the interface contract.
predict_pipeline = simulate
