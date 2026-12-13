"""Historical initialization and conditional simulations. No process-global state."""

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .alm import Balance, opening, project, revalue
from .contracts import Parameters, Portfolio, outer_year, runoff
from .inputs import DATA, historical, parse_day
from .market import Market, scenarios
from .risk import NAMES, sample_risks, stress_market


def positive_int(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"Expected a positive integer, got {n!r}")
    return int(n)


def ordered_map(fn, items, workers):
    if positive_int(workers) == 1:
        yield from map(fn, items)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(fn, items)


def batches(n):
    # Fixed stream partition independent of scheduling.
    for j in range(0, positive_int(n), 2048):
        yield j // 2048, min(2048, n - j)


@dataclass(frozen=True)
class Valuation:
    day: date
    parameters: Parameters
    book: Portfolio
    balance: Balance
    market: Market
    flows: list
    start: int = 0
    initial: tuple = (0.0, 0.0, 100.0)
    initial_contribution: float = 0.0

    def run(
        self, n, *, seed=42, scheme="exact", method="both", trace=False, row=0, batch=0
    ):
        """One Q batch. Set trace=True for the per-period audit arrays."""
        p = self.parameters
        rng = np.random.default_rng(
            [seed, self.day.toordinal(), 2 + self.start, row, batch]
        )
        paths = scenarios(
            self.market,
            rng,
            positive_int(n),
            len(self.flows),
            p.dt,
            p.term,
            scheme=scheme,
            start=self.start,
            initial=self.initial,
        )
        return project(
            self.balance, self.book, self.flows, paths, p, method=method, trace=trace
        )

    def sample(self, n, *, workers=1, method="both", **kwargs):
        def simulate(spec):
            batch, size = spec
            result = self.run(size, method=method, batch=batch, **kwargs)
            return result.direct, result.indirect

        results = ordered_map(simulate, batches(n), workers)
        direct, indirect = zip(*results)
        return {
            key: np.concatenate(values)
            for key, values in (("direct", direct), ("indirect", indirect))
            if values[0] is not None
        }


@dataclass(frozen=True)
class Model:
    day: date
    parameters: Parameters
    book: Portfolio
    balance: Balance
    market: Market
    ratios: dict

    @classmethod
    def load(cls, trading_day, parameters=None, market_inputs=DATA):
        day = parse_day(trading_day)
        p = parameters or Parameters()
        market = Market.load(day, market_inputs)
        accounts, baskets, ratios = historical(day)
        accounts[-1] *= 365 * p.dt
        book = Portfolio(*accounts)
        prices = market.bond(0, np.arange(1, p.term) * p.dt)
        balance = opening(book, ratios, baskets, prices, p)
        return cls(day, p, book, balance, market, ratios)

    def at_zero(self, *, target=0.20):
        # The supplied AC0 parameter file uses a 20% target versus 10% in P/Q.
        p = replace(self.parameters, target=target)
        flows = runoff(self.book, self.day.year, p, 65)
        return Valuation(self.day, p, self.book, self.balance, self.market, flows)

    def business(self):
        p = self.parameters
        rng = np.random.default_rng([self.day.toordinal(), 0])
        return outer_year(
            self.book,
            self.day.year,
            p,
            rng,
            p.growth(self.balance.free, self.book.reserve),
        )

    def outer(self, n, *, seed=42, scheme="exact", workers=1):
        """Yield one CSV-compatible row per P path, including the eight shocks."""
        p = self.parameters
        flows, book = self.business()

        def simulate(spec):
            batch, size = spec
            rng = np.random.default_rng([seed, self.day.toordinal(), 0, batch])
            paths = scenarios(
                self.market,
                rng,
                size,
                p.periods,
                p.dt,
                p.term,
                measure="P",
                scheme=scheme,
            )
            result = project(self.balance, self.book, flows, paths, p, outer=True)
            risks = sample_risks(
                np.random.default_rng([seed, self.day.toordinal(), 1, batch]),
                size,
                self.market.vola,
            )
            return result, risks

        reserve = book.reserve
        for result, risks in ordered_map(simulate, batches(n), workers):
            end, b = result.prices, result.closing
            loans = b.bridge + (b.issued * end.bonds[:, :-1]).sum(axis=1)
            assets = b.stock + b.cash + (b.bonds * end.bonds[:, :-1]).sum(axis=1)
            for j, risk in enumerate(risks):
                row = {
                    "calib_date": self.day.isoformat(),
                    "initial_x": end.x[j],
                    "initial_y": end.y[j],
                    "initial_s": end.stock[j],
                    "zeta_psi": (b.free[j] + b.equity[j]) / assets[j] / p.psi,
                    "zeta_gamma": b.free[j] / (reserve + b.free[j]) / p.gamma,
                    "L_initial": loans[j],
                    "L_prior_initial": b.bridge[j],
                    "piinitial": b.stock[j] / assets[j],
                    "cashinitial": b.cash[j] / assets[j],
                }
                for name, values in (
                    ("bonds", result.purchases),
                    ("liabs", result.issues),
                ):
                    row.update(
                        {f"p_sim_{name}{k}": v for k, v in enumerate(values[j], 1)}
                    )
                row.update(zip(NAMES, risk))
                row.update(projection_dt=p.dt, technical_reserve_1y=reserve)
                yield row

    def legacy_book(self, source):
        """Read the fixed year-one cohort snapshot belonging to a MATLAB P file."""
        if source is None:
            raise ValueError(
                "A MATLAB risk file requires legacy_source pointing to the original openirm directory"
            )
        file = Path(source) / "matlab_src/irm/data/cohorts_after_1y" / f"{self.day}.mat"
        raw = loadmat(file, squeeze_me=True)
        fields = ("g", "xcurrent", "xexit", "delta0", "A0", "B0", "P0")
        book = Portfolio(*(raw[key] for key in fields))
        return replace(book, premium=book.premium * 4 * self.parameters.dt)

    def at_one(self, row, book):
        """Rebuild the time-one ladder, apply shocks and prepare one Q valuation."""
        p = self.parameters
        native = "technical_reserve_1y" in row
        if native and (
            not np.isclose(float(row["technical_reserve_1y"]), book.reserve, rtol=1e-12)
            or float(row["projection_dt"]) != p.dt
        ):
            raise ValueError("The P portfolio does not match the Q model or dt")
        initial = tuple(float(row["initial_" + key]) for key in "xys")
        if not np.isfinite(initial).all() or initial[2] <= 0:
            raise ValueError("Invalid initial market state")
        tenors = np.arange(1, p.term) * p.dt
        prices = self.market.bond(1, tenors, *initial[:2])
        ratios = {k: float(row[k]) for k in self.ratios}

        # Only the most recent year's purchases and issues are in a P row.
        # Reconstruct the surviving part of the opening ladder in issue order.
        def roll(old, name):
            trades = [float(row[f"p_sim_{name}{k}"]) for k in range(1, p.periods + 1)]
            values = np.concatenate((old, trades))[-(p.term - 1) :]
            if not np.all(np.isfinite(values) & (values >= 0)):
                raise ValueError("Invalid bond quantities")
            return values

        held = roll(self.balance.bonds, "bonds")
        issued = roll(self.balance.issued, "liabs")
        state = opening(book, ratios, np.zeros((2, 1)), prices, p)

        def reconcile(ladder, expected):
            value = ladder @ prices
            if np.isclose(value, expected, rtol=1e-10, atol=1e-4):
                return ladder
            if native:
                raise ValueError("P bond quantities disagree with balance sheet")
            warnings.warn(
                "Reweighting inconsistent legacy bond ladder to its reported value",
                stacklevel=2,
            )
            if value == 0:
                return np.full_like(ladder, expected / prices.sum())
            return ladder * (expected / value)

        state = replace(
            state,
            bonds=reconcile(held, state.bonds @ prices),
            issued=reconcile(issued, state.issued @ prices),
        )
        risks = [float(row[k]) for k in NAMES]
        stressed = stress_market(self.market, risks)
        new_prices = stressed.bond(1, tenors, *initial[:2])
        state, cost = revalue(state, prices, new_prices, risks[4], p)
        flows = runoff(
            book,
            self.day.year + 1,
            p,
            70,
            mortality=risks[5],
            lapse=risks[6],
            mass=risks[7],
        )
        return Valuation(self.day, p, book, state, stressed, flows, 1, initial, cost)
