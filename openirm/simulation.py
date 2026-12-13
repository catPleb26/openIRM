"""Historical initialization and conditional simulations. No process-global state."""

import json
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .alm import Balance, opening, project, revalue
from .config import Parameters, load_parameters
from .contracts import (
    Portfolio,
    cohort_indices,
    outer_year,
    runoff,
    runoff_cohorts,
    synthetic,
)
from .experiment import BATCH_SIZE, Batch, scenario_stream
from .history import as_history, projection_base, valuation_opening
from .inputs import DATA, historical, parse_day
from .market import Market, scenarios
from .pca import YieldPCA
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
            # Bound outstanding batches even on Python versions where map
            # eagerly submits the entire input (including nested SCR rows).
            pending = deque()
            for item in items:
                pending.append(pool.submit(fn, item))
                if len(pending) >= workers:
                    yield pending.popleft().result()
            for future in pending:
                yield future.result()


def batches(n):
    # Fixed stream partition independent of scheduling.
    n = positive_int(n)
    for j in range(0, n, BATCH_SIZE):
        yield j // BATCH_SIZE, min(BATCH_SIZE, n - j)


def _project_batches(simulate, n, workers, stage, day, analysis, checkpoint):
    specs = batches(n)
    done = offset = 0
    if checkpoint is not None:
        for batch in checkpoint.restore(stage):
            if next(specs, None) != (offset, batch.size):
                raise ValueError(f"Invalid {stage} checkpoint batch size")
            yield batch
            offset += 1
            done += batch.size
    results = ordered_map(simulate, specs, workers)
    if analysis is not None:
        results = analysis.reporting.track(
            results, stage, day, n, batches=True, initial=done
        )
    for idx, batch in enumerate(results, offset):
        if checkpoint is not None:
            checkpoint.commit(stage, idx, batch)
        yield batch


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
    decrements: tuple = (1.0, 1.0, None)
    scenario_id: str | int = 0

    def run(
        self,
        n,
        *,
        seed=42,
        scheme="exact",
        method="both",
        trace=False,
        row=None,
        batch=0,
        diagnostics=False,
        mean_only=False,
        cohorts=(),
    ):
        """One Q batch. Set trace=True for the per-period audit arrays."""
        p = self.parameters
        if row is None:
            row = scenario_stream(self.scenario_id)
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
        indices = cohort_indices(self.book, cohorts)
        history = runoff_cohorts(
            self.book, indices, self.day.year + self.start, p, self.decrements
        )
        return project(
            self.balance,
            self.book,
            self.flows,
            paths,
            p,
            method=method,
            trace=trace,
            mean_only=mean_only,
            diagnostics=diagnostics,
            cohorts=indices,
            cohort_history=history,
        )

    def sample(
        self, n, *, workers=1, method="both", analysis=None, _checkpoint=None, **kwargs
    ):
        """Return capital samples and optionally populate an Analysis collector."""
        if analysis is not None:
            analysis.start()
            kwargs.update(analysis.reporting.options())

        def simulate(spec):
            batch, size = spec
            result = self.run(size, method=method, batch=batch, **kwargs)
            values = {
                k: getattr(result, k)
                for k in ("direct", "indirect")
                if getattr(result, k) is not None
            }
            return Batch(
                size, samples=values, trace=result.trace, diagnostics=result.diagnostics
            )

        results = _project_batches(
            simulate,
            n,
            workers,
            "AC1" if self.start else "AC0",
            self.day,
            analysis,
            _checkpoint,
        )
        samples = {}
        for result in results:
            if analysis is not None:
                analysis.add(result, result.size)
            for name, values in result.samples.items():
                samples.setdefault(name, []).append(values)
        return {key: np.concatenate(values) for key, values in samples.items()}


@dataclass(frozen=True)
class Model:
    day: date
    parameters: Parameters
    book: Portfolio
    balance: Balance
    market: Market
    ratios: dict
    pca: YieldPCA | None = None
    history_id: str | None = None
    history_replay: bool = False

    @classmethod
    def load(
        cls, trading_day, parameters=None, market_inputs=DATA, *, history_inputs=None
    ):
        history = as_history(history_inputs)
        day = parse_day(trading_day, history)
        p = load_parameters(parameters, base=projection_base(history))
        market = Market.load(day, market_inputs, p.calib_source, history=history)
        pca = None
        if p.pca_sha256 is not None:
            pca = YieldPCA.from_json(
                Path(market_inputs) / "pca.json", sha256=p.pca_sha256
            )
            if p.curve_stress == "nss_legacy" and len(pca.tenors) < 6:
                raise ValueError("NSS stress fitting needs at least six tenors")
        if p.stock_drift is not None:
            market = replace(market, drift=p.stock_drift)
        if p.stock_volatility is not None:
            market = replace(market, vola=p.stock_volatility)
        if history is not None:
            if p.portfolio_size is not None:
                raise ValueError(
                    "Cannot combine synthetic portfolio_size and history_inputs"
                )
            book, balance, ratios = valuation_opening(history, day, p, market)
            return cls(
                day,
                p,
                book,
                balance,
                market,
                ratios,
                pca,
                history.identifier,
                history.info["spec"]["replay"],
            )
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
        return cls(day, p, book, balance, market, ratios, pca)

    def at_zero(self, *, target=None):
        # The supplied AC0 parameter file uses a 20% target versus 10% in P/Q.
        p = self.parameters
        p = replace(p, target=p.ac0_target if target is None else target)
        flows = runoff(self.book, self.day.year, p, p.ac0_years)
        return Valuation(self.day, p, self.book, self.balance, self.market, flows)

    def business(self, *, cohorts=()):
        p = self.parameters
        rng = np.random.default_rng([self.day.toordinal(), 0])
        return outer_year(
            self.book,
            self.day.year,
            p,
            rng,
            p.growth(self.balance.free, self.book.reserve),
            cohorts=cohorts,
        )

    def outer(
        self, n, *, seed=42, scheme="exact", workers=1, analysis=None, _checkpoint=None
    ):
        """Yield one CSV-compatible row per P path, including the eight shocks."""
        p = self.parameters
        options = {}
        if analysis is not None:
            analysis.start()
            options = analysis.reporting.options()
        flows, book = self.business(cohorts=options.get("cohorts", ()))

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
            result = project(
                self.balance, self.book, flows, paths, p, outer=True, **options
            )
            risks = sample_risks(
                np.random.default_rng([seed, self.day.toordinal(), 1, batch]),
                size,
                self.market.vola,
                p.risks,
            )
            rows = list(format_rows(result, risks, batch * BATCH_SIZE))
            return Batch(
                size, rows=rows, trace=result.trace, diagnostics=result.diagnostics
            )

        reserve = book.reserve
        settings = p.settings(changed_only=True)
        # Older P files omit these keys and used the NSS refit implicitly.
        settings.update(
            curve_stress=p.curve_stress, forward_decay_years=p.forward_decay_years
        )
        encoded = json.dumps(settings, separators=(",", ":"))
        # Ratios alone cannot represent negative equity or an empty book.
        save_amounts = not p.contributions or reserve == 0

        def format_rows(result, risks, offset):
            end, b = result.prices, result.closing
            loans = b.bridge + (b.issued * end.bonds[:, :-1]).sum(axis=1)
            assets = b.stock + b.cash + (b.bonds * end.bonds[:, :-1]).sum(axis=1)
            for j, risk in enumerate(risks):
                total = reserve + b.free[j]
                row = {
                    "calib_date": self.day.isoformat(),
                    "scenario_id": offset + j,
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
                if self.history_id:
                    row["history_id"] = self.history_id
                row["model_parameters"] = encoded
                if save_amounts:
                    row.update(
                        assets_1y=assets[j], free_1y=b.free[j], equity_1y=b.equity[j]
                    )
                yield row

        for batch in _project_batches(
            simulate, n, workers, "P", self.day, analysis, _checkpoint
        ):
            if analysis is not None:
                analysis.add(batch, batch.size)
            yield from batch.rows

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

    def stressed_market(self, risks):
        """Apply one scenario's risk factors to the original market."""
        return stress_market(
            self.market,
            risks,
            pca=self.pca,
            curve_stress=self.parameters.curve_stress,
            forward_decay_years=self.parameters.forward_decay_years,
        )

    def at_one(self, row, book):
        """Rebuild the time-one ladder, apply shocks and prepare one Q valuation."""
        p = self.parameters
        if p.q_target is not None:
            p = replace(p, target=p.q_target)
        if row.get("history_id") != self.history_id:
            raise ValueError("Different history than the P scenario")
        native = "technical_reserve_1y" in row
        if native:
            settings = json.loads(row.get("model_parameters", "{}"))
            if settings.get("pca_sha256") != p.pca_sha256:
                raise ValueError("The PCA fit does not match the P configuration")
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
        stressed = self.stressed_market(risks)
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
        return Valuation(
            self.day,
            p,
            book,
            state,
            stressed,
            flows,
            1,
            initial,
            cost,
            tuple(risks[5:]),
            row.get("scenario_id", 0),
        )
