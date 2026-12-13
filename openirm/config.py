"""Validated model settings and single-row MATLAB/Python CSV configuration."""

import csv
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .market import CALIBRATIONS
from .pca import CURVE_STRESSES, DEFAULT_CURVE_STRESS, DEFAULT_FORWARD_DECAY_YEARS
from .risk import RiskParameters


@dataclass(frozen=True)
class Parameters:
    dt: float = 0.25
    bond_years: float = 3
    target: float = 0.10
    guarantee: float = 0.0025
    gamma: float = 0.15
    psi: float = 0.10
    omega: float = 0.3
    alpha: float = 0.9
    theta: float = 0.9
    lapse: float = 0.03
    contributions: bool = True

    pimin: float = 0.0
    pimax: float = 0.35
    ac0_target: float = 0.20
    q_target: float | None = None
    ac0_years: float = 65
    q_years: float = 70
    entry_min: float = 15
    entry_max: float = 65
    entry_mean: float = 38
    entry_variance: float = 64
    exit_min: float = 65
    exit_max: float = 80
    exit_mean: float = 73
    exit_variance: float = 25
    premium_min: float = 50
    premium_max: float = 500
    prob_female: float = 0.5
    new_business: bool = True
    arrival_min: float = 0.005
    arrival_max: float = 0.022
    arrival_alpha: float = 1.0
    arrival_beta: float = 1.0
    portfolio_size: int | None = None
    piinitial: float | None = None
    cashinitial: float | None = None
    zeta_gamma: float | None = None
    zeta_psi: float | None = None
    L_initial: float | None = None
    L_prior_initial: float | None = None
    calib_source: str = "Sim"
    stock_drift: float | None = None
    stock_volatility: float | None = None
    risks: RiskParameters = field(default_factory=RiskParameters)
    pca_sha256: str | None = None
    curve_stress: str = DEFAULT_CURVE_STRESS
    forward_decay_years: float = DEFAULT_FORWARD_DECAY_YEARS

    def __post_init__(self):
        if not isinstance(self.risks, RiskParameters):
            raise TypeError("Expected RiskParameters")
        if self.calib_source not in CALIBRATIONS:
            raise ValueError(f"Unknown calibration source {self.calib_source}")
        if self.curve_stress not in CURVE_STRESSES:
            raise ValueError(f"Unknown curve_stress {self.curve_stress}")
        if self.pca_sha256 is not None and (
            not isinstance(self.pca_sha256, str)
            or len(self.pca_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.pca_sha256)
        ):
            raise ValueError("Expected lowercase pca_sha256 digest")
        for key, value in vars(self).items():
            if (
                key in ("risks", "calib_source", "pca_sha256", "curve_stress")
                or value is None
            ):
                continue
            if key in ("new_business", "contributions"):
                if not isinstance(value, bool):
                    raise ValueError(f"Expected a boolean for {key}")
            elif (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
            ):
                raise ValueError(f"Expected a finite number for {key}")
        if self.forward_decay_years is None or self.forward_decay_years <= 0:
            raise ValueError("forward_decay_years must be positive")
        if self.portfolio_size is not None and (
            not isinstance(self.portfolio_size, int) or self.portfolio_size < 1
        ):
            raise ValueError("portfolio_size must be a positive integer")
        if self.stock_volatility is not None and self.stock_volatility < 0:
            raise ValueError("Stock volatility must be nonnegative")
        if not 0 <= self.pimin <= self.pimax <= 1:
            raise ValueError("Require 0 <= pimin <= pimax <= 1")
        if not (
            0 <= self.entry_min < self.entry_max <= self.exit_min < self.exit_max
            and self.entry_variance > 0
            and self.exit_variance > 0
            and 0 <= self.prob_female <= 1
            and 0 < self.premium_min <= self.premium_max
            and 0 <= self.arrival_min <= self.arrival_max
            and min(self.arrival_alpha, self.arrival_beta) > 0
        ):
            raise ValueError("Invalid portfolio or new business parameters")
        if not (
            0 < self.dt <= 1
            and np.isclose(1 / self.dt, self.periods, rtol=0, atol=1e-10)
        ):
            raise ValueError("dt must divide one year")
        if self.term < 2 or not np.isclose(
            self.bond_years / self.dt, self.term, rtol=0, atol=1e-10
        ):
            raise ValueError(
                "Bond tenor must be an integer number of at least two periods"
            )
        if (
            not 0 < self.theta <= 1
            or not 0 < self.gamma < 1
            or not 0 < self.psi < 1
            or not all(
                0 <= v <= 1
                for v in (self.target, self.ac0_target, self.omega, self.alpha)
            )
            or (self.q_target is not None and not 0 <= self.q_target <= 1)
            or self.guarantee < 0
            or self.lapse < 0
        ):
            raise ValueError("Invalid management or policy parameter")

        self.steps(self.ac0_years)
        self.steps(self.q_years)

    def steps(self, years):
        exact = years * self.periods
        if exact < 1 or not np.isclose(exact, round(exact), atol=1e-10, rtol=0):
            raise ValueError("Horizon must cover a positive whole number of periods")
        return round(exact)

    @property
    def periods(self):
        return round(1 / self.dt)

    @property
    def term(self):
        return round(self.bond_years / self.dt)

    @property
    def guaranteed_growth(self):
        return (1 + self.guarantee) ** self.dt

    def growth(self, free, reserve):
        total = free + reserve
        gamma = np.divide(
            free, total, out=np.zeros_like(total, dtype=float), where=total > 0
        )
        return (
            1 + np.maximum(self.guarantee, self.omega * (gamma - self.gamma))
        ) ** self.dt

    def settings(self, *, changed_only=False):
        """Flat serializable values shared by CSV files and P scenarios."""
        result = {k: v for k, v in vars(self).items() if k != "risks"}
        result.update({f"risk_{k}": v for k, v in vars(self.risks).items()})
        if changed_only:
            defaults = Parameters().settings()
            return {k: v for k, v in result.items() if v != defaults[k]}
        return result

    def to_csv(self, path):
        row = self.settings()
        row["risk_correlation"] = json.dumps(row["risk_correlation"])
        with Path(path).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)

    @classmethod
    def from_csv(cls, path, *, stage=None):
        """Read a single configuration. Specify stage='ac0' for MATLAB AC0."""
        return load_parameters(path, stage=stage)


_ALIASES = {
    "entmin": "entry_min",
    "entmax": "entry_max",
    "entmu": "entry_mean",
    "entvar": "entry_variance",
    "exmin": "exit_min",
    "exmax": "exit_max",
    "exmu": "exit_mean",
    "exvar": "exit_variance",
    "premmin": "premium_min",
    "premmax": "premium_max",
    "ins_port_size": "portfolio_size",
    "gammatar": "gamma",
    "psitar": "psi",
    "ihatgar": "guarantee",
    "surrender_par": "lapse",
    "shareholder_contributions_switch": "contributions",
    "new_costumers_switch": "new_business",
    "new_customers_switch": "new_business",
    "lambdamin": "arrival_min",
    "lambdamax": "arrival_max",
    "alphapar": "arrival_alpha",
    "betapar": "arrival_beta",
}


def read_config(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = [key.strip() for key in next(reader, [])]
        rows = [row for row in reader if row]
    if not header or "" in header or len(set(header)) != len(header):
        raise ValueError("Missing or duplicate configuration column")
    if len(rows) != 1 or len(rows[0]) != len(header):
        raise ValueError("Expected one configuration row matching the header")
    return {key: value.strip() for key, value in zip(header, rows[0]) if value.strip()}


def _parse_value(key, value):
    if key in ("calib_source", "pca_sha256", "curve_stress"):
        return value
    if key == "risk_correlation":
        return json.loads(value) if isinstance(value, str) else value
    if key in ("new_business", "contributions"):
        if str(value).lower() in ("true", "1", "1.0"):
            return True
        if str(value).lower() in ("false", "0", "0.0"):
            return False
        raise ValueError(f"Invalid switch {key}")
    number = float(value)
    if key == "portfolio_size":
        if not number.is_integer():
            raise ValueError("Expected an integer portfolio_size")
        return int(number)
    return number


def _from_row(row, base, stage, dt):
    measure = row.pop("measure", "").upper()
    if (
        measure not in ("", "P", "Q")
        or row.pop("model_choice", "2fhw").lower() != "2fhw"
    ):
        raise ValueError("Expected measure P or Q and model_choice 2fhw")
    stage = stage or ("q" if measure == "Q" else "p")
    if stage not in ("p", "q", "ac0", "scr"):
        raise ValueError("Expected stage p, q, ac0 or scr")
    if (measure == "Q" and stage in ("p", "scr")) or (
        measure == "P" and stage in ("q", "ac0")
    ):
        raise ValueError("Configuration measure does not match the simulation stage")
    if "tau_unit" in row and "tau" not in row:
        raise ValueError("tau_unit requires tau")
    unit = row.pop("tau_unit", "dt")
    if unit not in ("years", "dt", "periods"):
        raise ValueError("tau_unit must be years or dt")
    if dt is not None:
        row["dt"] = dt
    if "tau" in row:
        if "bond_years" in row:
            raise ValueError("Specify only one bond tenor")
        row["bond_years"] = float(row.pop("tau")) * (
            1 if unit == "years" else float(row.get("dt", base.dt))
        )
    if "simend" in row and stage in ("p", "scr") and float(row.pop("simend")) != 1:
        raise ValueError("The P projection must span one year")
    aliases = dict(_ALIASES)
    if stage in ("q", "ac0"):
        aliases["simend"] = stage + "_years"
        aliases["pitarget"] = stage + "_target"
        # MATLAB's Q switch controls Q only. It must not change the P book.
        for key in ("new_costumers_switch", "new_customers_switch"):
            if key in row and _parse_value("new_business", row.pop(key)):
                raise ValueError("Q valuations require closed business")
    else:
        aliases["pitarget"] = "target"

    valid = base.settings()
    updates = {}
    for name, value in row.items():
        key = aliases.get(name, name)
        if key not in valid:
            raise ValueError(f"Unknown configuration column {name}")
        if key in updates:
            raise ValueError(f"Duplicate parameter {key}")
        updates[key] = _parse_value(key, value)
    risk = {
        key[5:]: updates.pop(key) for key in list(updates) if key.startswith("risk_")
    }
    return replace(base, risks=replace(base.risks, **risk), **updates)


def load_parameters(parameters=None, *, stage=None, dt=None, base=None):
    """Apply a CSV or explicit settings to defaults or a recorded P state."""
    base = base or Parameters()
    if parameters is None or isinstance(parameters, Parameters):
        p = parameters or base
        return p if dt is None else replace(p, dt=dt)
    row = (
        read_config(parameters)
        if not isinstance(parameters, dict)
        else parameters.copy()
    )
    # Optional run metadata is handled by the CLI.
    row.pop("calib_date", None)
    row.pop("anzsim_total", None)
    return _from_row(row, base, stage, dt)
