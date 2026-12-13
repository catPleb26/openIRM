"""G2++ term structure and generalized Black-Scholes stock, equations 1–10."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import expm
from scipy.special import roots_legendre

from .bonds import use_maturity_vectors
from .inputs import DATA, calibration, numeric_rows, parse_day

if TYPE_CHECKING:
    from .pca import CurveShock

_NODES, _WEIGHTS = roots_legendre(96)

RATE_FIELDS = ("alpha_x", "alpha_y", "beta_x", "beta_y", "rho_xy", "lambd_x", "lambd_y")
NSS_FIELDS = ("beta0", "beta1", "beta2", "beta3", "tau1", "tau2")

CALIBRATIONS = {
    "Custom": ("rate_params.csv", "nss_params.csv"),
    "Sim": (
        "EIOPA_calibrations_simulation_functions.csv",
        "filtered_NSS_EIOPA_simulation_functions.csv",
    ),
    "EIOPA": ("EIOPA_calibrations.csv", "filtered_NSS_EIOPA.csv"),
    "OIS_1": (
        "allCalibrations_ois_6mCaps_3m10yForwardAfter1y_neu.csv",
        "filtered_NSS_OIS.csv",
    ),
    "OIS_2": (
        "allCalibrations_ois_6mCaps_3m10yForwardAfter20y_neu.csv",
        "filtered_NSS_OIS.csv",
    ),
}


def source_files(source):
    if source not in CALIBRATIONS:
        raise ValueError(f"Unknown calibration source {source}")
    return CALIBRATIONS[source]


def stock_parameters(folder):
    rows = numeric_rows(Path(folder) / "stock_params.csv", ("drift", "vola"))
    if len(rows) != 1 or rows[0][1] < 0:
        raise ValueError("Expected one stock parameter row with nonnegative volatility")
    return rows[0]


def loading(a, t):
    return -np.expm1(-a * np.asarray(t)) / a


def nss_basis(t, tau1, tau2):
    t = np.asarray(t, dtype=float)
    u, v = t / tau1, t / tau2

    def level(x):
        return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)

    return np.stack(
        (np.ones_like(t), level(u), level(u) - np.exp(-u), level(v) - np.exp(-v)),
        axis=-1,
    )


@dataclass(frozen=True)
class Market:
    alpha_x: float
    alpha_y: float
    beta_x: float
    beta_y: float
    rho_xy: float
    lambd_x: float
    lambd_y: float
    nss: tuple
    drift: float
    vola: float
    rate_date: str | None = None
    curve_date: str | None = None
    curve_shock: "CurveShock | None" = None

    @classmethod
    def load(cls, day, folder=DATA, source="Sim", *, history=None):
        day = parse_day(day, history)
        folder = Path(folder)
        rate_file, curve_file = source_files(source)
        rate_date, rates = calibration(folder / rate_file, day, RATE_FIELDS)
        curve_date, curve = calibration(folder / curve_file, day, NSS_FIELDS)
        drift, vola = stock_parameters(folder)
        return cls(
            **dict(zip(RATE_FIELDS, rates)),
            nss=curve,
            drift=drift,
            vola=vola,
            rate_date=rate_date,
            curve_date=curve_date,
        )

    def __post_init__(self):
        if (
            min(self.alpha_x, self.alpha_y, *self.nss[4:]) <= 0
            or min(self.beta_x, self.beta_y, self.vola) < 0
            or abs(self.rho_xy) > 1
        ):
            raise ValueError(
                "Invalid mean reversion, NSS times, volatility or correlation"
            )

    def _base_yield(self, t):
        return nss_basis(t, *self.nss[4:]) @ self.nss[:4] / 100

    def yield_rate(self, t):
        """Effective initial zero yield, including the optional PCA shock."""
        base = self._base_yield(t)
        return (
            base
            if self.curve_shock is None
            else base + self.curve_shock.yield_change(t)
        )

    def expectations(self, t, measure="Q"):
        """Return E[r(t)] and E[log(S(t)/S(0))] for zero initial OU factors."""
        if measure not in ("P", "Q"):
            raise ValueError("Expected P or Q")
        t = np.asarray(t, dtype=float)
        rate = self.shift(t)
        log_return = self.integrated_shift(t) - 0.5 * self.vola**2 * t
        if measure == "P":
            log_return += self.drift * t
            for speed, level in (
                (self.alpha_x, self.lambd_x),
                (self.alpha_y, self.lambd_y),
            ):
                rate += level * speed * loading(speed, t)
                log_return += level * (t - loading(speed, t))
        return rate, log_return

    def shift(self, t):
        b0, b1, b2, b3, t1, t2 = self.nss
        u, v = np.asarray(t) / t1, np.asarray(t) / t2
        forward = (b0 + (b1 + b2 * u) * np.exp(-u) + b3 * v * np.exp(-v)) / 100
        x = self.beta_x * loading(self.alpha_x, t)
        y = self.beta_y * loading(self.alpha_y, t)
        base = forward + 0.5 * (x * x + y * y) + self.rho_xy * x * y
        return base if self.curve_shock is None else base + self.curve_shock.forward(t)

    def variance(self, t):
        """Conditional variance of the integrated rate over a tenor t (eq. 5)."""
        a, b = self.alpha_x, self.alpha_y
        if min(a, b) < 1e-3:
            # OIS fits reach speeds of 1e-7. The closed form subtracts nearly
            # equal terms before dividing by squared speeds. Integrate the
            # smooth covariance kernel directly on the distinct tenors.
            times, index = np.unique(t, return_inverse=True)
            nodes = times[:, None] * ((_NODES + 1) / 2)
            bx = self.beta_x * loading(a, nodes)
            by = self.beta_y * loading(b, nodes)
            kernel = (bx + self.rho_xy * by) ** 2 + (1 - self.rho_xy**2) * by**2
            values = times * (kernel @ _WEIGHTS) / 2
            return values[index].reshape(np.shape(t))
        x, y = self.beta_x / a, self.beta_y / b
        ca, cb = loading(a, t), loading(b, t)
        return (
            x * x * (t - 2 * ca + loading(2 * a, t))
            + y * y * (t - 2 * cb + loading(2 * b, t))
            + 2 * self.rho_xy * x * y * (t - ca - cb + loading(a + b, t))
        )

    def integrated_shift(self, t):
        base = self._base_yield(t) * t + 0.5 * self.variance(t)
        return base if self.curve_shock is None else base + self.curve_shock.integral(t)

    def log_base(self, t, tenor):
        return (
            self.integrated_shift(t)
            - self.integrated_shift(t + tenor)
            + 0.5 * self.variance(tenor)
        )

    def bond(self, t, tenor, x=0.0, y=0.0):
        """Price at absolute time t, with remaining tenor in years."""
        return np.exp(
            self.log_base(t, tenor)
            - loading(self.alpha_x, tenor) * x
            - loading(self.alpha_y, tenor) * y
        )

    def covariance(self, dt):
        """OU endpoint innovations and their summed integral.

        Van Loan's block exponential integrates the covariance kernel without
        subtracting almost equal exponentials for short steps.
        """
        a, b = self.alpha_x, self.alpha_y
        x, y = self.beta_x, self.beta_y
        c = self.rho_xy * x * y
        drift = np.array([[-a, 0, 0], [0, -b, 0], [1, 1, 0]])
        diffusion = np.array([[x * x, c, 0], [c, y * y, 0], [0, 0, 0]])
        block = np.block([[drift, diffusion], [np.zeros((3, 3)), -drift.T]])
        transition = expm(block * dt)
        sigma = transition[:3, 3:] @ transition[:3, :3].T
        return (sigma + sigma.T) / 2


@dataclass(frozen=True)
class Prices:
    x: np.ndarray
    y: np.ndarray
    stock: np.ndarray
    bonds: np.ndarray  # shortest remaining maturity first, including newly issued
    discount: np.ndarray
    rate: np.ndarray


def scenarios(
    market,
    rng,
    n,
    steps,
    dt,
    term,
    *,
    measure="Q",
    scheme="exact",
    start=0.0,
    initial=(0.0, 0.0, 100.0),
):
    """Yield the initial state, then one vector of n states at each date."""
    if scheme not in ("euler", "OUexact", "exact") or measure not in ("P", "Q"):
        raise ValueError("Choose P or Q and euler, OUexact or exact")
    m = market
    a = np.array([m.alpha_x, m.alpha_y])
    level = np.array([m.lambd_x, m.lambd_y]) if measure == "P" else np.zeros(2)
    drift = m.drift if measure == "P" else 0.0
    times = start + np.arange(steps + 1) * dt
    tenors = np.arange(1, term + 1) * dt
    shifts = m.shift(times)
    det_int = np.diff(m.integrated_shift(times))
    base = m.log_base(times[:, None], tenors)
    weight = loading(a[:, None], tenors)
    by_maturity = use_maturity_vectors(n, term)
    if scheme == "euler":
        decay = 1 - a * dt
        vol = np.array([m.beta_x, m.beta_y])
        cov = dt * np.outer(vol, vol) * np.array([[1, m.rho_xy], [m.rho_xy, 1]])
    else:
        decay = np.exp(-a * dt)
        cov = m.covariance(dt)
        if scheme == "OUexact":
            cov = cov[:2, :2]
    # Some calibrations have perfectly anticorrelated drivers.
    eig, vec = np.linalg.eigh(cov)
    if eig.min() < -1e-12 * max(eig.max(), 1e-20):
        raise ValueError("Indefinite market covariance")
    root = vec * np.sqrt(np.maximum(0, eig))
    integral_weight = loading(a, dt)
    factors = np.tile(np.array(initial[:2], float), (n, 1))
    stock = np.full(n, initial[2], float)
    discount = np.ones(n)
    rate = factors.sum(axis=1) + shifts[0]
    for k in range(steps + 1):
        if k:
            z = rng.standard_normal((n, len(root) + 1))
            shock = z[:, :-1] @ root.T
            prev = factors
            factors = level + (prev - level) * decay + shock[:, :2]
            new_rate = factors.sum(axis=1) + shifts[k]
            if scheme == "exact":
                integral = (
                    det_int[k - 1]
                    + level.sum() * dt
                    + (prev - level) @ integral_weight
                    + shock[:, 2]
                )
            else:
                integral = (rate + new_rate) * (dt / 2)
            with np.errstate(over="ignore"):
                stock = stock * np.exp(
                    integral
                    + (drift - 0.5 * m.vola**2) * dt
                    + m.vola * np.sqrt(dt) * z[:, -1]
                )
                discount = discount * np.exp(-integral)
            rate = new_rate
        with np.errstate(over="ignore"):
            if by_maturity:
                # Each maturity is contiguous across paths. Only reuse the
                # current product, since callers may retain earlier prices.
                grid = weight.T @ factors.T
                np.subtract(base[k, :, None], grid, out=grid)
                np.exp(grid, out=grid)
                bonds = grid.T
            else:
                bonds = np.exp(base[k] - factors @ weight)
        if measure == "P" and any(
            not np.isfinite(v).all() or np.any(v <= 0) for v in (stock, discount, bonds)
        ):
            raise ValueError(
                f"Unrepresentable P prices at step {k}. Check the calibration date and source."
            )
        yield Prices(factors[:, 0], factors[:, 1], stock, bonds, discount, rate)
