"""Historical initialization and conditional simulations. No process-global state."""

import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .alm import Balance, opening, project, revalue
from .config import Parameters, load_parameters
from .contracts import Portfolio, outer_year, runoff, synthetic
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
        p = load_parameters(parameters)
        market = Market.load(day, market_inputs, p.calib_source)
        if p.stock_drift is not None:
            market = replace(market, drift=p.stock_drift)
        if p.stock_volatility is not None:
            market = replace(market, vola=p.stock_volatility)
        if p.portfolio_size is None:
            accounts, baskets, ratios = historical(day)
            accounts[-1] *= 365 * p.dt
            book = Portfolio(*accounts)
        else:
            rng = np.random.default_rng([day.toordinal(), 1])
            book = synthetic(rng, p.portfolio_size, p)
            baskets = np.zeros((2, 1))
            ratios = {
                "cashinitial": 0.0,
                "piinitial": p.target,
                "L_initial": 0.0,
                "L_prior_initial": 0.0,
                "zeta_gamma": 1.0,
                "zeta_psi": 1.0,
            }
        for name in ratios:
            if getattr(p, name) is not None:
                ratios[name] = getattr(p, name)
        prices = market.bond(0, np.arange(1, p.term) * p.dt)
        balance = opening(book, ratios, baskets, prices, p)
        return cls(day, p, book, balance, market, ratios)

    def at_zero(self, *, target=None):
        # The supplied AC0 parameter file uses a 20% target versus 10% in P/Q.
        p = self.parameters
        p = replace(p, target=p.ac0_target if target is None else target)
        flows = runoff(self.book, self.day.year, p, p.ac0_years)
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
                p.risks,
            )
            return result, risks

        reserve = book.reserve
        settings = p.settings(changed_only=True)
        encoded = json.dumps(settings, separators=(",", ":"))
        # Ratios alone cannot represent negative equity or an empty book.
        save_amounts = not p.contributions or reserve == 0
        for result, risks in ordered_map(simulate, batches(n), workers):
            end, b = result.prices, result.closing
            loans = b.bridge + (b.issued * end.bonds[:, :-1]).sum(axis=1)
            assets = b.stock + b.cash + (b.bonds * end.bonds[:, :-1]).sum(axis=1)
            for j, risk in enumerate(risks):
                total = reserve + b.free[j]
                row = {
                    "calib_date": self.day.isoformat(),
                    "initial_x": end.x[j],
                    "initial_y": end.y[j],
                    "initial_s": end.stock[j],
                    "zeta_psi": (b.free[j] + b.equity[j]) / assets[j] / p.psi
                    if assets[j]
                    else 0.0,
                    "zeta_gamma": b.free[j] / total / p.gamma if total else 0.0,
                    "L_initial": loans[j],
                    "L_prior_initial": b.bridge[j],
                    "piinitial": b.stock[j] / assets[j] if assets[j] else 0.0,
                    "cashinitial": b.cash[j] / assets[j] if assets[j] else 0.0,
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
                if settings:
                    row["model_parameters"] = encoded
                if save_amounts:
                    row.update(
                        assets_1y=assets[j], free_1y=b.free[j], equity_1y=b.equity[j]
                    )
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
        if p.q_target is not None:
            p = replace(p, target=p.q_target)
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
        if native and "assets_1y" in row:
            assets, free, equity = (
                float(row[key]) for key in ("assets_1y", "free_1y", "equity_1y")
            )
            loan = ratios["L_initial"]
            bridge = ratios["L_prior_initial"]
            stock, cash = assets * ratios["piinitial"], assets * ratios["cashinitial"]
            if (
                not np.isfinite([assets, free, equity, loan, bridge, stock, cash]).all()
                or min(assets, free, stock, cash, bridge, loan - bridge) < 0
                or not np.isclose(
                    assets, book.reserve + free + equity + loan, rtol=1e-10, atol=1e-4
                )
            ):
                raise ValueError("Invalid P closing amounts")
            state = Balance(stock, cash, held, issued, bridge, free, equity)
            held_value, issued_value = assets - stock - cash, loan - bridge
        else:
            state = opening(book, ratios, np.zeros((2, 1)), prices, p)
            held_value, issued_value = state.bonds @ prices, state.issued @ prices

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
            bonds=reconcile(held, held_value),
            issued=reconcile(issued, issued_value),
        )
        risks = [float(row[k]) for k in NAMES]
        stressed = stress_market(self.market, risks)
        new_prices = stressed.bond(1, tenors, *initial[:2])
        state, cost = revalue(state, prices, new_prices, risks[4], p)
        flows = runoff(
            book,
            self.day.year + 1,
            p,
            p.q_years,
            mortality=risks[5],
            lapse=risks[6],
            mass=risks[7],
        )
        return Valuation(self.day, p, book, state, stressed, flows, 1, initial, cost)
