"""One-year non-market-path shocks, paper sections 6.1–6.6."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, stdtr, stdtrit

from .inputs import tables
from .market import nss_basis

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


def sample_risks(rng, n, volatility=0.25):
    """Gaussian copula with the eight calibrated marginal distributions."""
    z = (rng.standard_normal((n, 8)) @ np.linalg.cholesky(CORRELATION).T).T
    u = np.clip(ndtr(z), 1e-15, 1 - 1e-15)

    def positive_normal(i, mean, scale):
        # Survival probabilities avoid rounding the upper tail up to 1.
        return mean - scale * ndtri((1 - u[i]) * ndtr(mean / scale))

    def retention(i, scale, df):
        lower = stdtr(df, -1 / scale)
        return 1 + scale * stdtrit(df, lower + (0.5 - lower) * u[i])

    return np.column_stack(
        (
            np.exp(-1.167 + 0.235 * z[0]) - 0.32,
            0.0194 * z[1],
            0.0194 * z[2],
            positive_normal(3, volatility, 0.0582) - volatility,
            retention(4, 0.0587, 13),
            np.exp(-0.6813 + 0.1317 * z[5]) + 0.4896,
            positive_normal(6, 1, 0.1941),
            retention(7, 0.0714, 11),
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


def stress_market(market, risks):
    pc1, pc2, pc3, vol, credit, mortality, lapse, mass = risks
    if (
        not np.isfinite(risks).all()
        or min(mortality, lapse) < 0
        or not 0 <= credit <= 1
        or not 0 <= mass <= 1
    ):
        raise ValueError("Invalid risk factors")
    nss = market.nss
    if pc1 or pc2 or pc3:
        # The mean drops out when adding shocks to PCA scores.
        loadings = tables()[1]
        tenors = np.arange(1, len(loadings) + 1) * 0.25
        yields = market.yield_rate(tenors) + loadings @ [pc1, pc2, pc3]
        nss = fit_nss(tenors, yields, nss)
    return replace(market, vola=market.vola + vol, nss=nss)
