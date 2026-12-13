"""Deterministic tail matching and empirical calibration of the eight shocks."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import betaln, log_ndtr, ndtr, ndtri, stdtr
from scipy.stats import rankdata

from .risk import NAMES, RiskParameters

_BASE = RiskParameters()
TAIL = 0.005
_Z = ndtri(1 - TAIL)


@dataclass(frozen=True)
class CalibrationTargets:
    """0.5% and 99.5% marginal targets, expressed in simulation units."""

    pc1_low: float = -0.15
    pc1_high: float = 0.25
    pc2_high: float = 0.05
    pc3_high: float = 0.05
    volatility_high: float = 0.15
    credit_low: float = 0.80
    mortality_low: float = 0.85
    mortality_high: float = 1.20
    lapse_high: float = 1.50
    mass_low: float = 0.75

    def __post_init__(self):
        for k, v in vars(self).items():
            if (
                isinstance(v, bool)
                or not isinstance(v, (float, int))
                or not np.isfinite(v)
            ):
                raise ValueError(f"Expected finite number for {k}")
        if (
            min(self.pc2_high, self.pc3_high, self.volatility_high, self.mortality_low)
            <= 0
            or self.lapse_high <= 1
            or not TAIL < self.credit_low < 1
            or not TAIL < self.mass_low < 1
        ):
            raise ValueError("Invalid normal or retention target")


def _shifted(low, mean, high):
    # With d = mean - shift, quantile(p) = mean + d * expm1(z*s - s²/2).
    # Eliminate d, then take the lower-dispersion solution.
    if not low < mean < high or high - mean <= mean - low:
        raise ValueError(
            "Shifted lognormal targets must straddle the mean with a longer right tail"
        )
    ratio = (high - mean) / (mean - low)

    def skew(s):
        if s == 0:
            return 1.0
        return np.expm1(_Z * s - s * s / 2) / (-np.expm1(-_Z * s - s * s / 2))

    peak = minimize_scalar(lambda s: -skew(s), bounds=(0, _Z), method="bounded")
    if ratio > skew(peak.x):
        raise ValueError("Infeasible shifted lognormal targets")
    sd = brentq(lambda s: skew(s) - ratio, 0, peak.x)
    d = (mean - low) / (-np.expm1(-_Z * sd - sd * sd / 2))
    return np.log(d) - sd * sd / 2, sd, mean - d


def _normal_sd(distance, high):
    # distance from the untruncated center to the lower bound.
    def error(sd):
        if sd == 0:
            return -high
        return -sd * ndtri(TAIL * ndtr(distance / sd)) - high

    return brentq(error, 0, 2 * high / _Z)


def _retention_scale(low, df):
    def error(scale):
        if scale == 0:
            return -TAIL
        lower = stdtr(df, -1 / scale)
        return (stdtr(df, (low - 1) / scale) - lower) / (0.5 - lower) - TAIL

    hi = 1.0
    while hi < 1e6 and error(hi) < 0:
        hi *= 2
    return brentq(error, 0, hi)


def _check_volatility(volatility):
    if not np.isfinite(volatility) or volatility < 0:
        raise ValueError("Expected finite nonnegative stock volatility")


def fit_targets(targets=CalibrationTargets(), *, volatility=0.25, base=_BASE):
    """Match both tails and means for PC1 and mortality, one tail otherwise.

    Preserve the supplied Student degrees of freedom and Gaussian copula.
    """
    _check_volatility(volatility)
    t = targets
    pc1 = _shifted(t.pc1_low, 0, t.pc1_high)
    mort = _shifted(t.mortality_low, 1, t.mortality_high)
    return replace(
        base,
        pc1_mean=pc1[0],
        pc1_sd=pc1[1],
        pc1_shift=pc1[2],
        pc2_mean=0.0,
        pc2_sd=t.pc2_high / _Z,
        pc3_mean=0.0,
        pc3_sd=t.pc3_high / _Z,
        volatility_mean=0.0,
        volatility_sd=_normal_sd(volatility, t.volatility_high),
        credit_scale=_retention_scale(t.credit_low, base.credit_df),
        mortality_mean=mort[0],
        mortality_sd=mort[1],
        mortality_shift=mort[2],
        lapse_mean=1.0,
        lapse_sd=_normal_sd(1.0, t.lapse_high - 1),
        mass_scale=_retention_scale(t.mass_low, base.mass_df),
    )


def _normal_mle(x, lower):
    # Standardize to the observed deviation for stable optimization. For a
    # lower-truncated normal, the coefficient of variation about the bound
    # approaches 1 from below in the exponential limit.
    scale = x.std()
    distance = (x.mean() - lower) / scale
    if distance > 9:
        # Truncation is below floating point precision.
        return x.mean(), scale
    if distance <= 1:
        raise ValueError("No finite truncated normal fit for these observations")

    def nll(params):
        loc, log_sd = params
        sd = np.exp(log_sd)
        return log_sd + (1 + (distance - loc) ** 2) / (2 * sd**2) + log_ndtr(loc / sd)

    result = minimize(
        nll,
        [distance, 0.0],
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-12},
    )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Truncated normal fit did not converge")
    return lower + scale * result.x[0], scale * np.exp(result.x[1])


def _retention_mle(x, df):
    squares = (1 - x) ** 2 / df

    def nll(log_scale):
        scale = np.exp(log_scale)
        return (
            log_scale
            + np.log(0.5 - stdtr(df, -1 / scale))
            + (df + 1) / 2 * np.log1p(squares / scale**2).mean()
        )

    result = minimize_scalar(nll, bounds=(-30, 15), method="bounded")
    # At infinite scale the conditional density is uniform on [0, 1].
    uniform = -0.5 * np.log(df) - betaln(df / 2, 0.5)
    if (
        not result.success
        or not -29.99 < result.x < 14.99
        or result.fun >= uniform - 1e-10
    ):
        raise ValueError("No interior retention scale estimate")
    return np.exp(result.x)


def fit_risk_factors(
    observations, *, volatility=0.25, base=_BASE, fit_correlation=True
):
    """Fit marginal likelihoods and optionally Gaussian rank correlation.

    Rows must be joint observations in NAMES order. Shifts and Student
    degrees of freedom are fixed at the supplied base values.
    """
    _check_volatility(volatility)
    x = np.asarray(observations, dtype=float)
    if (
        x.ndim != 2
        or len(x) < 2
        or x.shape[1] != len(NAMES)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a finite observations-by-eight matrix")
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Cannot fit constant factors")
    pc1, pc2, pc3, vol, credit, mort, lapse, mass = x.T
    if (
        pc1.min() <= base.pc1_shift
        or mort.min() <= base.mortality_shift
        or vol.min() < -volatility
        or lapse.min() < 0
        or min(credit.min(), mass.min()) < 0
        or max(credit.max(), mass.max()) > 1
    ):
        raise ValueError("Observations outside marginal support")
    corr = base.correlation
    if fit_correlation:
        scores = ndtri((rankdata(x, axis=0) - 0.5) / len(x))
        if np.linalg.matrix_rank(scores - scores.mean(axis=0)) < len(NAMES):
            raise ValueError("Need full-rank observations to estimate correlation")
        corr = np.corrcoef(scores, rowvar=False)
    pc1 = np.log(pc1 - base.pc1_shift)
    mort = np.log(mort - base.mortality_shift)
    vol_mu, vol_sd = _normal_mle(vol, -volatility)
    lapse_mu, lapse_sd = _normal_mle(lapse, 0)
    return replace(
        base,
        pc1_mean=pc1.mean(),
        pc1_sd=pc1.std(),
        pc2_mean=pc2.mean(),
        pc2_sd=pc2.std(),
        pc3_mean=pc3.mean(),
        pc3_sd=pc3.std(),
        volatility_mean=vol_mu,
        volatility_sd=vol_sd,
        credit_scale=_retention_mle(credit, base.credit_df),
        mortality_mean=mort.mean(),
        mortality_sd=mort.std(),
        lapse_mean=lapse_mu,
        lapse_sd=lapse_sd,
        mass_scale=_retention_mle(mass, base.mass_df),
        correlation=corr,
    )


def fit_equity_volatility(market, loss=0.45):
    """Match the lower 0.5% one-year P stock return to -loss, holding drift fixed."""
    if not 0 < loss < 1:
        raise ValueError("Expected an equity loss between zero and one")
    # Var(log S) = V(0,1) + sigma². Solve the quadratic in total standard deviation.
    variance = market.variance(1.0)
    _, intercept = replace(market, vola=0.0).expectations(1.0, "P")
    excess = intercept - _Z * np.sqrt(variance) - np.log1p(-loss)
    if excess < 0:
        raise ValueError("Equity loss target is exceeded at zero stock volatility")
    floor = _Z + np.sqrt(variance)
    increment = 2 * excess / (floor + np.sqrt(floor**2 + 2 * excess))
    return float(np.sqrt(increment * (increment + 2 * np.sqrt(variance))))
