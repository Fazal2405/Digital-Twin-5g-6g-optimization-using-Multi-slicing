"""Temporally correlated Rician fading for slot-level simulation.

The original ``rician_power_gain`` (paper Eq. 2) draws an independent NLoS
component on every call, which is appropriate for 1 s steps but not for 1 ms
slots. Here the NLoS component follows a first-order Gauss-Markov process

    z(t+1) = rho * z(t) + sqrt(1 - rho^2) * w(t),   w ~ CN(0, 1),

so |h|^2 keeps the same Rician marginal (same K factor, unit mean) while
consecutive slots are correlated. rho defaults to Clarke/Jakes' J0(2 pi f_D dt)
with f_D = v / lambda (assumption: v is the FBS speed, the dominant motion).
Path loss reuses ``path_gain`` from the original channel module.
"""

from __future__ import annotations

import numpy as np

from src.channel.rician import SPEED_OF_LIGHT_MPS, path_gain


def bessel_j0(x: float) -> float:
    """J0(x) by its power series (accurate for the |x| < 10 range used here)."""
    x = float(x)
    if abs(x) > 10.0:
        raise ValueError("bessel_j0 series is only used for |x| <= 10")
    term, total, k = 1.0, 1.0, 0
    while abs(term) > 1e-15:
        k += 1
        term *= -(x / 2.0) ** 2 / (k * k)
        total += term
    return total


def jakes_correlation(speed_mps: float, carrier_frequency_hz: float, slot_seconds: float) -> float:
    doppler_hz = speed_mps * carrier_frequency_hz / SPEED_OF_LIGHT_MPS
    return float(bessel_j0(2.0 * np.pi * doppler_hz * slot_seconds))


class GaussMarkovRicianChannel:
    """Per-user correlated Rician power gains driven by a dedicated RNG stream."""

    def __init__(self, num_users: int, carrier_frequency_hz: float, k_factor: float, path_loss_exponent: float,
                 correlation: float, rng: np.random.Generator):
        if not -1.0 <= correlation <= 1.0:
            raise ValueError("correlation must lie in [-1, 1]")
        if k_factor < 0:
            raise ValueError("k_factor must be non-negative")
        self.M = num_users
        self.fc = carrier_frequency_hz
        self.k = k_factor
        self.n = path_loss_exponent
        self.rho = correlation
        self.rng = rng
        self.wavelength = SPEED_OF_LIGHT_MPS / carrier_frequency_hz
        self.nlos = self._innovation()

    def _innovation(self) -> np.ndarray:
        return (self.rng.normal(size=self.M) + 1j * self.rng.normal(size=self.M)) / np.sqrt(2.0)

    def advance(self) -> None:
        """Evolve the small-scale state by one slot (action-independent)."""
        self.nlos = self.rho * self.nlos + np.sqrt(1.0 - self.rho**2) * self._innovation()

    def small_scale_power(self, distances_m: np.ndarray) -> np.ndarray:
        """|h|^2 with E[|h|^2] = 1."""
        los = np.exp(-1j * 2.0 * np.pi * np.asarray(distances_m, dtype=float) / self.wavelength)
        h = np.sqrt(self.k / (self.k + 1.0)) * los + np.sqrt(1.0 / (self.k + 1.0)) * self.nlos
        return np.abs(h) ** 2

    def power_gains(self, distances_m: np.ndarray) -> np.ndarray:
        gains = path_gain(distances_m, self.fc, self.n) * self.small_scale_power(distances_m)
        return np.maximum(gains, np.finfo(float).tiny)
