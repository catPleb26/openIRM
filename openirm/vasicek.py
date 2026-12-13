"""Optional single-factor market used by the MATLAB research scripts."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .market import Prices, loading


@dataclass(frozen=True)
class Vasicek:
    speed: float = 0.5
    intercept: float = 0.0035
    risk_price: float = 0.02
    sigma: float = 0.03
    rate: float = 0.001
    drift: float = 0.04
    vola: float = 0.2
    rho: float = -0.1
    stock: float = 100.0

    def __post_init__(self):
        if (
            self.speed <= 0
            or min(self.vola, self.sigma) < 0
            or not -1 <= self.rho <= 1
            or self.stock <= 0
        ):
            raise ValueError("Invalid Vasicek parameters")

    @property
    def q_level(self):
        return (self.intercept - self.sigma * self.risk_price) / self.speed

    def bond(self, tenor, rate=None):
        """Q bond price with mean reversion to the risk-adjusted level."""
        r = self.rate if rate is None else rate
        b = loading(self.speed, tenor)
        variance = (self.sigma / self.speed) ** 2 * (
            tenor - 2 * b + loading(2 * self.speed, tenor)
        )
        return np.exp(-self.q_level * tenor - (r - self.q_level) * b + 0.5 * variance)

    def scenarios(self, rng, n, steps, dt, term, *, measure="Q"):
        """Jointly sample rate, integral and correlated stock Brownian motion."""
        if measure not in ("P", "Q"):
            raise ValueError("Expected P or Q")
        level = self.q_level if measure == "Q" else self.intercept / self.speed
        drift = np.array([[-self.speed, 0, 0], [1, 0, 0], [0, 0, 0]])
        c = self.sigma * self.rho
        diffusion = np.array([[self.sigma**2, 0, c], [0, 0, 0], [c, 0, 1]])
        transition = expm(
            np.block([[drift, diffusion], [np.zeros((3, 3)), -drift.T]]) * dt
        )
        cov = transition[:3, 3:] @ transition[:3, :3].T
        eig, vec = np.linalg.eigh((cov + cov.T) / 2)
        root = vec * np.sqrt(np.maximum(0, eig))
        tenors = np.arange(1, term + 1) * dt
        rate = np.full(n, self.rate)
        stock = np.full(n, self.stock)
        discount = np.ones(n)
        for k in range(steps + 1):
            if k:
                dr, di, dw = (rng.standard_normal((n, 3)) @ root.T).T
                integral = level * dt + (rate - level) * loading(self.speed, dt) + di
                rate = level + (rate - level) * np.exp(-self.speed * dt) + dr
                discount = discount * np.exp(-integral)
                carry = integral if measure == "Q" else self.drift * dt
                stock = stock * np.exp(carry - 0.5 * self.vola**2 * dt + self.vola * dw)
            yield Prices(
                rate,
                np.zeros(n),
                stock,
                self.bond(tenors, rate[:, None]),
                discount,
                rate,
            )
