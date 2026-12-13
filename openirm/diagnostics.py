"""Online pathwise audits and paired Monte Carlo estimates for one valuation."""

from dataclasses import dataclass
from math import sqrt

import numpy as np


@dataclass(frozen=True)
class Estimate:
    """Store the centered sum of squares so unequal batches can be pooled."""

    n: int
    mean: float
    m2: float

    @classmethod
    def from_paths(cls, values):
        return cls(
            len(values), float(np.mean(values)), float(np.var(values) * len(values))
        )

    def merge(self, other):
        n = self.n + other.n
        delta = other.mean - self.mean
        return Estimate(
            n,
            self.mean + delta * other.n / n,
            self.m2 + other.m2 + delta**2 * self.n * other.n / n,
        )

    @property
    def se(self):
        return sqrt(self.m2 / (self.n * (self.n - 1))) if self.n > 1 else None

    @property
    def z(self):
        return self.mean / self.se if self.se else None

    @property
    def ci95(self):
        if self.se is None:
            return None
        radius = 1.959963984540054 * self.se
        return self.mean - radius, self.mean + radius

    def to_dict(self):
        return {"mean": self.mean, "se": self.se, "z": self.z, "ci95": self.ci95}


@dataclass(frozen=True)
class Diagnostics:
    paths: int
    max_errors: dict[str, float]
    max_scaled_errors: dict[str, float]
    estimates: dict[str, Estimate]

    def merge(self, other):
        return Diagnostics(
            self.paths + other.paths,
            {k: max(v, other.max_errors[k]) for k, v in self.max_errors.items()},
            {
                k: max(v, other.max_scaled_errors[k])
                for k, v in self.max_scaled_errors.items()
            },
            {k: v.merge(other.estimates[k]) for k, v in self.estimates.items()},
        )

    def assert_identities(self, tolerance=1e-10):
        """Check deterministic identities separately from sampling uncertainty."""
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Expected a finite nonnegative tolerance")
        for key, error in self.max_scaled_errors.items():
            if error > tolerance:
                raise ArithmeticError(
                    f"{key} scaled error {error:.4g} exceeds {tolerance:.4g}"
                )

    def to_dict(self):
        return {
            "paths": self.paths,
            "max_scaled_errors": self.max_scaled_errors,
            "max_errors": self.max_errors,
            "estimates": {k: v.to_dict() for k, v in self.estimates.items()},
        }


class Audit:
    """Accumulate checks without retaining a periods-by-paths trace."""

    def __init__(self, book, balance, loans, p, outer):
        self.p = p
        self.outer = outer
        self.n = len(loans)
        self.errors = {}
        self.scaled = {}
        self.opening = np.maximum(
            1.0, book.reserve + balance.free + balance.equity + loans
        )
        self.reserve = book.reserve
        self.guaranteed = book.count @ book.guaranteed
        self.own = balance.free + balance.equity
        # Opening bridge is settled at par. Only issued debt needs revaluation.
        self.bank = balance.bridge - loans
        self.gains = np.zeros(self.n)

    def check(self, key, residual):
        maximum = float(np.max(np.abs(residual)))
        if not np.isfinite(maximum):
            raise ArithmeticError(f"Nonfinite {key} residual")
        self.scaled[key] = max(
            self.scaled.get(key, 0.0), float(np.max(np.abs(residual) / self.scale))
        )
        self.errors[key] = max(self.errors.get(key, 0.0), maximum)

    def step(self, t, before):
        self.scale = np.maximum(self.opening, t["assets"] + t["loans"])
        # Proposition 1. Reconstruct the three recursions from exit payments.
        g = 1 + t["declared"]
        start = self.reserve + t["premium"]
        base = self.guaranteed + t["premium"]
        exits = t["death"] + t["maturity"] + t["surrender"] / self.p.theta
        self.check(
            "guaranteed",
            t["guaranteed"] + t["guaranteed_exits"] - self.p.guaranteed_growth * base,
        )
        self.check(
            "bonus",
            t["bonus"]
            + exits
            - t["guaranteed_exits"]
            - g * (self.reserve - self.guaranteed)
            - (g - self.p.guaranteed_growth) * base,
        )
        self.check("reserve", t["reserve"] + exits - g * start)
        # Theorem 2.1, equation 37 and Corollary 5.5.
        own = t["free"] + t["equity"]
        self.check(
            "balance",
            t["stock"] + t["cash"] + t["bonds"] - own - t["reserve"] - t["loans"],
        )
        self.check("own_funds", own - self.own - t["surplus"] - t["contribution"])
        self.check(
            "surplus",
            t["surplus"]
            + t["benefits"]
            - start
            + t["reserve"]
            - t["market_gain"]
            + t["debt_gain"],
        )
        self.reserve, self.guaranteed, self.own = t["reserve"], t["guaranteed"], own
        if not self.outer:
            self.bank += t["discount"] * t["repayment"] - before * t["new_loan"]
            self.gains += (
                t["discount"] * (t["invested"] + t["market_gain"])
                - before * t["invested"]
            )

    def finish(self, direct, indirect, discount, debt):
        estimates = {}
        if not self.outer:
            # Remark 5.3, Corollary 5.7 and Theorem 5.8 concern expectations.
            gap = direct - indirect
            self.check("terminal_reserve", self.reserve)
            self.scale = np.maximum(
                self.opening, np.maximum(np.abs(direct), np.abs(indirect))
            )
            self.check("capital_reconciliation", gap + self.gains)
            estimates = {
                "bank_error": Estimate.from_paths(self.bank + discount * debt),
                "discounted_gain": Estimate.from_paths(self.gains),
                "capital_gap": Estimate.from_paths(gap),
            }
        return Diagnostics(self.n, self.errors, self.scaled, estimates)
