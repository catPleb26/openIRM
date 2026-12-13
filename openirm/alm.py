"""Self-financing portfolios, shareholder contributions and available capital."""

from dataclasses import dataclass

import numpy as np

from .contracts import cohort_values
from .diagnostics import Audit, Diagnostics
from .reporting import trace_fields


@dataclass(frozen=True)
class Balance:
    stock: float
    cash: float
    bonds: np.ndarray  # face amounts ordered by increasing remaining maturity
    issued: np.ndarray
    bridge: float
    free: float
    equity: float

    def liabilities(self, prices):
        return self.bridge + self.issued @ prices

    def assets(self, prices):
        return self.stock + self.cash + self.bonds @ prices


def allocation(free, equity, gain, p):
    """Split surplus and call capital only after both buffers are exhausted."""
    next_free = np.maximum(0.0, free + np.minimum(gain, p.alpha * gain))
    next_equity = equity + np.minimum(
        np.maximum(0.0, (1 - p.alpha) * gain), free + gain
    )
    injection = (
        np.maximum(0.0, -next_equity) if p.contributions else np.zeros_like(next_equity)
    )
    return next_free, next_equity + injection, injection


def opening(book, ratios, baskets, prices, p):
    """Reconstruct opening amounts from the historical reserve and buffer ratios."""
    psi = ratios["zeta_psi"] * p.psi
    gamma = ratios["zeta_gamma"] * p.gamma
    stock, cash = ratios["piinitial"], ratios["cashinitial"]
    loan, bridge = ratios["L_initial"], ratios["L_prior_initial"]
    if (
        not 0 <= gamma < 1
        or not 0 <= psi < 1
        or not np.isfinite(list(ratios.values())).all()
        or min(stock, cash) < 0
        or stock + cash > 1
        or not 0 <= bridge <= loan
    ):
        raise ValueError("Invalid balance sheet ratios or debt")
    assets = (book.reserve + loan) / (1 - psi)
    # Gamma excludes debt from its denominator, psi includes it. Only cap
    # the free reserve if the resulting shareholder equity would be negative.
    free = min(book.reserve * gamma / (1 - gamma), assets * psi)
    equity = assets * psi - free

    # Original daily baskets run from long to short maturity.
    def ladder(values, target):
        amounts = np.array(
            [chunk.sum() for chunk in np.array_split(values, p.term - 1)]
        )[::-1]
        if amounts.sum() == 0:
            return np.full(p.term - 1, target / prices.sum())
        return amounts * (target / amounts.sum()) / prices

    return Balance(
        stock * assets,
        cash * assets,
        ladder(baskets[0], assets * (1 - stock - cash)),
        ladder(baskets[1], loan - bridge),
        bridge,
        free,
        equity,
    )


def revalue(balance, prices, stressed, retention, p):
    """Reprice assets and debt before Q starts. Default affects held bonds only."""
    held = balance.bonds * retention
    gain = (
        held @ stressed - balance.bonds @ prices - balance.issued @ (stressed - prices)
    )
    free, equity, cost = allocation(balance.free, balance.equity, gain, p)
    return Balance(
        balance.stock,
        balance.cash + cost,
        held,
        balance.issued,
        balance.bridge,
        free,
        equity,
    ), cost


@dataclass
class Projection:
    direct: np.ndarray | None
    indirect: np.ndarray | None
    closing: Balance
    prices: object
    purchases: np.ndarray | None
    issues: np.ndarray | None
    trace: dict | None
    diagnostics: Diagnostics | None = None


def _ratio(value, base):
    return np.divide(value, base, out=np.zeros_like(base, dtype=float), where=base != 0)


def project(
    balance,
    book,
    flows,
    paths,
    p,
    *,
    outer=False,
    method="both",
    trace=False,
    mean_only=False,
    diagnostics=False,
    cohorts=(),
    cohort_history=None,
    declared_growth=None,
):
    """Project one vectorized batch. Trace arrays have shape (periods, paths).

    Direct PV uses policyholder and explicit bank cash flows (eqs. 54–55).
    Indirect PV uses only shareholder cash flows (eqs. 64–65).
    """
    if method not in ("direct", "indirect", "both"):
        raise ValueError("Expected direct, indirect or both")
    fields = trace_fields(trace, p.term)
    if mean_only and not fields and not len(cohorts):
        raise ValueError("mean_only requires trace fields or cohorts")
    ladders = {
        name: (key, int(index) - 1)
        for name in fields
        for key, _, index in [name.rpartition("_")]
        if index.isdigit()
    }
    prev = next(paths)
    n = len(prev.stock)
    stock, cash, bridge, free, equity = (
        np.full(n, v, float)
        for v in (
            balance.stock,
            balance.cash,
            balance.bridge,
            balance.free,
            balance.equity,
        )
    )
    held, issued = (np.tile(v, (n, 1)) for v in (balance.bonds, balance.issued))
    assets = stock + cash + (held * prev.bonds[:, :-1]).sum(axis=1)
    loans = bridge + (issued * prev.bonds[:, :-1]).sum(axis=1)
    reserve = np.full(n, book.reserve)
    scale = np.maximum(1.0, assets)
    if np.any(np.abs(assets - reserve - free - equity - loans) > 1e-10 * scale):
        raise ValueError("Unbalanced opening positions")
    direct = (
        assets - bridge if not outer and (diagnostics or method != "indirect") else None
    )
    costs = np.zeros(n) if not outer and (diagnostics or method != "direct") else None
    purchases = np.empty((n, len(flows))) if outer else None
    issues = np.empty_like(purchases) if outer else None
    cumulative = np.ones(n)
    annuity = np.zeros(n)
    records = {} if fields or len(cohorts) else None
    audit = Audit(book, balance, loans, p, outer) if diagnostics else None

    def record(key, value):
        if key not in records:
            shape = (len(flows),) if mean_only else (len(flows), n)
            records[key] = np.empty(shape)
        records[key][k] = np.mean(value) if mean_only else value

    for k, (flow, end) in enumerate(zip(flows, paths, strict=True)):
        if k % p.periods == 0:
            growth = (
                p.growth(free, reserve) if declared_growth is None else declared_growth
            )
        if not outer:
            cumulative *= growth
            annuity = (annuity + 1) * growth
        death, surrender_base, maturity, next_reserve = (
            cumulative * flow.initial[:, None] + annuity * flow.recurring[:, None]
        )
        surrender = p.theta * surrender_base
        benefits = death + surrender + maturity
        premium = flow.premium

        # Settle the prior bridge before investing. Borrow any shortfall.
        new_loan = np.maximum(bridge - premium, 0.0)
        net_premium = np.maximum(premium - bridge, 0.0)
        liquid = stock + cash + net_premium
        invested = assets + net_premium
        # The protected fraction applies to existing shares. The cap applies
        # to total invested assets. Never sell unmatured bonds to hit a target.
        protected = p.pimin * stock
        desired = min(p.target, p.pimax) * invested
        stock_plus = np.minimum(liquid, np.maximum(protected, desired))
        buy = (liquid - stock_plus) / prev.bonds[:, -1]
        issue = new_loan / prev.bonds[:, -1]
        if outer:
            purchases[:, k], issues[:, k] = buy, issue
        held = np.column_stack((held, buy))
        issued = np.column_stack((issued, issue))
        redeemed, repayment = held[:, 0], issued[:, 0]
        held, issued = held[:, 1:], issued[:, 1:]

        # Mark survivors to market and settle expiring positions at par.
        bond_value = (held * end.bonds[:, :-1]).sum(axis=1)
        debt_value = (issued * end.bonds[:, :-1]).sum(axis=1)
        stock_end = stock_plus * (end.stock / prev.stock)
        market_gain = stock_end + bond_value + redeemed - invested
        debt_gain = debt_value + repayment - (loans - bridge + new_loan)
        surplus = (
            market_gain
            - debt_gain
            + (1 - p.theta) * surrender_base
            - (growth - 1) * (reserve + premium)
        )
        next_free, next_equity, injection = allocation(free, equity, surplus, p)
        due = benefits + repayment - redeemed
        saleable = (1 - p.pimin) * stock_end
        sold = np.minimum(np.maximum(due, 0.0), saleable)
        stock_change = stock_plus - stock if records is not None else None
        stock = stock_end - sold
        cash = np.maximum(-due, 0.0) + injection
        bridge = np.maximum(due - saleable, 0.0)
        next_loans = debt_value + bridge
        next_assets = stock + cash + bond_value
        error = next_assets - next_loans - next_free - next_equity - next_reserve
        allowed = 1e-10 * np.maximum(scale, next_assets + next_loans)
        if not np.all(np.abs(error) <= allowed):
            raise ArithmeticError(f"Balance sheet equation failed at period {k + 1}")

        if direct is not None:
            direct += prev.discount * (premium + new_loan) - end.discount * (
                benefits + repayment
            )
        if costs is not None:
            costs += end.discount * injection
        if records is not None or audit:
            values = {
                "assets": next_assets,
                "stock": stock,
                "stock_plus": stock_plus,
                "stock_sold": sold,
                "protected_stock": protected,
                "stock_before_sale": stock_end,
                "cash": cash,
                "bonds": bond_value,
                "loans": next_loans,
                "bridge": bridge,
                "free": next_free,
                "equity": next_equity,
                "reserve": next_reserve,
                "guaranteed": flow.guaranteed[3],
                "bonus": next_reserve - flow.guaranteed[3],
                "declared": growth - 1,
                "death": death,
                "surrender": surrender,
                "maturity": maturity,
                "guaranteed_exits": flow.guaranteed[:3].sum(),
                "premium": premium,
                "benefits": benefits,
                "repayment": repayment,
                "new_loan": new_loan,
                "contribution": injection,
                "surplus": surplus,
                "market_gain": market_gain,
                "debt_gain": debt_gain,
                "invested": invested,
                "discount": end.discount,
                "balance_error": error,
            }
            if audit:
                audit.step(values, prev.discount)
            if fields:
                bond_plus = invested - stock_plus
                stock_gain = stock_end - stock_plus
                bond_gain = bond_value + redeemed - bond_plus
                values.update(
                    own_funds=next_free + next_equity,
                    gamma=_ratio(next_free, next_free + next_reserve),
                    psi=_ratio(next_free + next_equity, next_assets),
                    lives=flow.lives,
                    entrants=flow.entrants,
                    liquid=liquid - protected,
                    restricted=invested - liquid + protected,
                    bond_plus=bond_plus,
                    allocation=_ratio(stock_plus, invested),
                    shares_bought=np.maximum(stock_change, 0.0) / prev.stock,
                    shares_sold=np.maximum(-stock_change, 0.0) / prev.stock
                    + sold / end.stock,
                    bonds_bought=buy,
                    bonds_issued=issue,
                    bond_purchase=liquid - stock_plus,
                    redeemed=redeemed,
                    discounted_gain=end.discount * (invested + market_gain)
                    - prev.discount * invested,
                    stock_gain=stock_gain,
                    bond_gain=bond_gain,
                    stock_return=end.stock / prev.stock - 1,
                    bond_return=_ratio(bond_gain, bond_plus),
                    portfolio_return=_ratio(market_gain, invested),
                    x=end.x,
                    y=end.y,
                    rate=end.rate,
                    stock_price=end.stock,
                    integrated_rate=np.log(prev.discount / end.discount),
                )
                if ladders:
                    quantities = {
                        "bond_price": end.bonds,
                        "held_face": held,
                        "issued_face": issued,
                    }
                    for name, (key, index) in ladders.items():
                        values[name] = quantities[key][:, index]
                for key in fields:
                    record(key, values[key])
            if len(cohorts):
                snapshot = flow.cohorts
                if not outer:
                    counts, base, initial, premium_per_life = next(cohort_history)
                    wealth = (
                        initial[:, None] * cumulative
                        + premium_per_life[:, None] * annuity
                    )
                    snapshot = cohort_values(cohorts, counts, base, wealth)
                for name, value in snapshot.items():
                    record(name, value)
        prev, assets, loans, reserve, free, equity = (
            end,
            next_assets,
            next_loans,
            next_reserve,
            next_free,
            next_equity,
        )

    if not outer and np.any(reserve != 0):
        raise ValueError("Incomplete runoff: nonzero terminal reserve")
    if direct is not None:
        # The final bridge already financed benefits or repayments in the PV.
        # Only outstanding issued bonds still need to be settled.
        direct -= prev.discount * debt_value
    indirect = prev.discount * (free + equity) - costs if costs is not None else None
    closing = Balance(stock, cash, held, issued, bridge, free, equity)
    return Projection(
        direct if method != "indirect" else None,
        indirect if method != "direct" else None,
        closing,
        prev,
        purchases,
        issues,
        records,
        audit.finish(direct, indirect, prev.discount, debt_value) if audit else None,
    )
