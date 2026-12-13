"""One-year non-market-path shocks, paper sections 6.1–6.6."""

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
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
    """Fit decimal yields. Only the two decay times require nonlinear search."""

    def solve(log_tau):
        basis = nss_basis(tenors, *np.exp(log_tau))
        beta = np.linalg.lstsq(basis, yields * 100, rcond=1e-10)[0]
        return beta, basis @ beta - yields * 100

    # Limit extrapolation from almost collinear bases far outside the grid.
    starts = [initial[4:], (1, 8), (8, 1)]
    best = None
    for start in starts:
        fit = least_squares(
            lambda x: solve(x)[1],
            np.log(start),
            bounds=np.log([0.05, 100]),
            max_nfev=150,
        )
        if fit.success and (best is None or fit.cost < best.cost):
            best = fit
        if fit.success and fit.cost < 1e-12:
            break
    if best is None:
        raise ValueError("Stressed NSS curve did not converge")
    return (*solve(best.x)[0], *np.exp(best.x))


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
