"""One-year non-market-path shocks, paper sections 6.1–6.6."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr, ndtri, ndtri_exp, stdtr, stdtrit

from .market import nss_basis
from .pca import (
    CURVE_STRESSES,
    DEFAULT_CURVE_STRESS,
    DEFAULT_FORWARD_DECAY_YEARS,
    CurveShock,
    stress_grid,
)

NAMES = (
    "yield_curve_pc1_risk_factor",
    "yield_curve_pc2_risk_factor",
    "yield_curve_pc3_risk_factor",
    "stock_vola_risk_factor",
    "credit_default_risk_factor",
    "mortality_risk_factor",
    "base_lapse_risk_factor",
    "mass_lapse_risk_factor",
)
CORRELATION = np.full((8, 8), 0.25)
CORRELATION[:3, :3] = 0
CORRELATION[5, :] = CORRELATION[:, 5] = 0
CORRELATION[3, 4] = CORRELATION[4, 3] = 0.5
np.fill_diagonal(CORRELATION, 1)


@dataclass(frozen=True)
class RiskParameters:
    """Marginals in NAMES order and the latent Gaussian correlation."""

    pc1_mean: float = -1.167
    pc1_sd: float = 0.235
    pc1_shift: float = -0.32
    pc2_mean: float = 0.0
    pc2_sd: float = 0.0194
    pc3_mean: float = 0.0
    pc3_sd: float = 0.0194
    volatility_mean: float = 0.0
    volatility_sd: float = 0.0582
    credit_scale: float = 0.0587
    credit_df: float = 13
    mortality_mean: float = -0.6813
    mortality_sd: float = 0.1317
    mortality_shift: float = 0.4896
    lapse_mean: float = 1.0
    lapse_sd: float = 0.1941
    mass_scale: float = 0.0714
    mass_df: float = 11
    correlation: tuple = tuple(map(tuple, CORRELATION.tolist()))

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "correlation":
                continue
            if not np.isfinite(value) or (
                name.endswith(("_sd", "_scale", "_df")) and value <= 0
            ):
                raise ValueError(f"Invalid risk parameter {name}")
        if self.mortality_shift < 0:
            raise ValueError("Mortality shift must be nonnegative")
        corr = np.asarray(self.correlation, dtype=float)
        if (
            corr.shape != (8, 8)
            or not np.isfinite(corr).all()
            or not np.allclose(corr, corr.T, atol=1e-12, rtol=0)
            or not np.allclose(corr.diagonal(), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("Expected a symmetric 8x8 correlation with unit diagonal")
        try:
            np.linalg.cholesky(corr)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Correlation must be positive definite") from exc
        object.__setattr__(self, "correlation", tuple(map(tuple, corr.tolist())))


def sample_risks(rng, n, volatility=0.25, risks=RiskParameters()):
    """Gaussian copula with the eight calibrated marginal distributions."""
    z = (rng.standard_normal((n, 8)) @ np.linalg.cholesky(risks.correlation).T).T
    return _marginals(z, np.clip(ndtr(z), 1e-15, 1 - 1e-15), volatility, risks)


def risk_quantiles(probabilities, volatility=0.25, risks=RiskParameters()):
    """Marginal quantiles in NAMES order, one row per probability."""
    probs = np.atleast_1d(np.asarray(probabilities, dtype=float))
    if probs.ndim != 1 or not np.all((probs > 0) & (probs < 1)):
        raise ValueError("Expected probabilities between zero and one")
    if not np.isfinite(volatility) or volatility < 0:
        raise ValueError("Expected finite nonnegative stock volatility")
    u = np.broadcast_to(probs, (len(NAMES), len(probs)))
    return _marginals(ndtri(u), u, volatility, risks)


def _marginals(z, u, volatility, risks):

    def positive_normal(i, mean, scale):
        # Survival probabilities avoid rounding the upper tail up to 1.
        if mean < 0:
            log_tail = np.log1p(-u[i]) + log_ndtr(mean / scale)
            return mean - scale * ndtri_exp(log_tail)
        return mean - scale * ndtri((1 - u[i]) * ndtr(mean / scale))

    def retention(i, scale, df):
        lower = stdtr(df, -1 / scale)
        return 1 + scale * stdtrit(df, lower + (0.5 - lower) * u[i])

    return np.column_stack(
        (
            np.exp(risks.pc1_mean + risks.pc1_sd * z[0]) + risks.pc1_shift,
            risks.pc2_mean + risks.pc2_sd * z[1],
            risks.pc3_mean + risks.pc3_sd * z[2],
            positive_normal(3, volatility + risks.volatility_mean, risks.volatility_sd)
            - volatility,
            retention(4, risks.credit_scale, risks.credit_df),
            np.exp(risks.mortality_mean + risks.mortality_sd * z[5])
            + risks.mortality_shift,
            positive_normal(6, risks.lapse_mean, risks.lapse_sd),
            retention(7, risks.mass_scale, risks.mass_df),
        )
    )


def fit_nss(tenors, yields, initial):
    """Fit stressed decimal yields using the MATLAB log-tenor simplex search.

    Matching the initialization and restart rule matters for the extrapolated
    27–70 year curve, where different local minima can disagree materially.
    """
    target = np.asarray(yields) * 100

    def objective(x):
        if np.any(np.abs(x[4:]) > 50):
            return np.inf
        residual = nss_basis(tenors, *np.exp(x[4:])) @ x[:4] - target
        return residual @ residual

    jitter = np.array([0.02, -0.02, 0.02, -0.02, 0.05, 0.05])
    best = None
    scale = max(1e-6, np.abs(target).mean())
    for i in range(5):
        start = np.array(initial) + i * jitter
        start[4:] = np.log(start[4:])
        fit = minimize(
            objective,
            start,
            method="Nelder-Mead",
            options={"maxfev": 5000, "maxiter": 3000, "xatol": 1e-4, "fatol": 1e-4},
        )
        if np.isfinite(fit.fun) and (best is None or fit.fun < best.fun):
            best = fit
        tau = np.exp(fit.x[4:])
        if np.sqrt(fit.fun / target.size) <= scale and np.all((tau > 0.1) & (tau < 50)):
            break
    if best is None or np.sqrt(best.fun / target.size) > scale:
        raise ValueError("Stressed NSS curve fit failed the relative RMSE check")
    return (*best.x[:4], *np.exp(best.x[4:]))


def stress_market(
    market,
    risks,
    *,
    pca=None,
    curve_stress=DEFAULT_CURVE_STRESS,
    forward_decay_years=DEFAULT_FORWARD_DECAY_YEARS,
):
    """Stress the original market once, retaining its realized OU factors."""
    if market.curve_shock is not None:
        raise ValueError("Apply the yield stress to the original market")
    if curve_stress not in CURVE_STRESSES:
        raise ValueError(f"Unknown curve_stress {curve_stress}")
    if not np.isfinite(forward_decay_years) or forward_decay_years <= 0:
        raise ValueError("forward_decay_years must be finite and positive")
    pc1, pc2, pc3, vol, credit, mortality, lapse, mass = risks
    if (
        not np.isfinite(risks).all()
        or min(mortality, lapse) < 0
        or not 0 <= credit <= 1
        or not 0 <= mass <= 1
    ):
        raise ValueError("Invalid risk factors")
    stressed = replace(market, vola=market.vola + vol)
    scores = (pc1, pc2, pc3)
    if not any(scores):
        return stressed
    if curve_stress == "pca_direct":
        return replace(
            stressed, curve_shock=CurveShock(scores, forward_decay_years, pca)
        )
    # Replicate the MATLAB search, including its implicit extrapolation.
    tenors, loadings = stress_grid(pca)
    if len(tenors) < 6:
        raise ValueError("NSS stress fitting needs at least six tenors")
    yields = market.yield_rate(tenors) + loadings @ scores
    return replace(stressed, nss=fit_nss(tenors, yields, market.nss))
