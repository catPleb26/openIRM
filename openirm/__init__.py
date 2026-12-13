"""Native Python implementation of openIRM."""

from ._version import __version__
from .api import (
    AC0_simulation,
    compute_SCR,
    generateData_openIRM,
    p_simulation,
    q_simulation,
    scr_from_samples,
)
from .calibration import calibrate
from .config import Parameters
from .contracts import Portfolio, synthetic
from .diagnostics import Diagnostics, Estimate
from .experiment import load_metadata
from .fitting import (
    CalibrationTargets,
    fit_equity_volatility,
    fit_risk_factors,
    fit_targets,
)
from .inputs import trading_days
from .market import Market
from .parallel import process_pool
from .pca import YieldPCA, fit_source_pca, fit_yield_pca
from .reporting import TRACE_GROUPS, Analysis, Reporting, trace_fields
from .risk import RiskParameters, risk_quantiles
from .simulation import Model, Valuation

__all__ = [
    "TRACE_GROUPS",
    "AC0_simulation",
    "Analysis",
    "CalibrationTargets",
    "Diagnostics",
    "Estimate",
    "Market",
    "Model",
    "Parameters",
    "Portfolio",
    "Reporting",
    "RiskParameters",
    "Valuation",
    "YieldPCA",
    "__version__",
    "calibrate",
    "compute_SCR",
    "fit_equity_volatility",
    "fit_risk_factors",
    "fit_source_pca",
    "fit_targets",
    "fit_yield_pca",
    "generateData_openIRM",
    "load_metadata",
    "p_simulation",
    "process_pool",
    "q_simulation",
    "risk_quantiles",
    "scr_from_samples",
    "synthetic",
    "trace_fields",
    "trading_days",
]
