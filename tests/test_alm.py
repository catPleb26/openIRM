from dataclasses import replace

import numpy as np
import pytest

from openirm import Model
from openirm.alm import Balance, opening, project, revalue
from openirm.contracts import Parameters, Portfolio, outer_year, runoff
from openirm.inputs import historical
from openirm.market import Market, scenarios


def check_identities(t, book, balance, p):
    def previous(initial, series):
        return np.vstack([np.full(series.shape[1], initial), series[:-1]])

    def equal(left, right):
        np.testing.assert_allclose(
            left, right, atol=2e-12 * max(1, book.reserve), rtol=2e-12
        )

    v = t["reserve"]
    start = previous(book.reserve, v) + t["premium"]
    exits = t["death"] + t["maturity"] + t["surrender"] / p.theta
    # Proposition 1, all three recursions, from independently aggregated exits
    a = t["guaranteed"]
    a_start = previous(book.count @ book.guaranteed, a) + t["premium"]
    equal(a, p.guaranteed_growth * a_start - t["guaranteed_exits"])
    b = t["bonus"]
    growth = 1 + t["declared"]
    equal(
        b,
        growth * previous(book.count @ book.bonus, b)
        + (growth - p.guaranteed_growth) * a_start
        - (exits - t["guaranteed_exits"]),
    )
    equal(v, growth * start - exits)
    # Theorem 2.1, equation 37, and Corollary 5.5
    own = t["free"] + t["equity"]
    equal(t["stock"] + t["cash"] + t["bonds"], own + v + t["loans"])
    equal(
        own,
        previous(balance.free + balance.equity, own) + t["surplus"] + t["contribution"],
    )
    equal(t["surplus"] + t["benefits"], start - v + t["market_gain"] - t["debt_gain"])
    assert np.all(t["declared"] >= p.guaranteed_growth - 1)
    assert np.min(t["free"]) >= 0 and np.min(t["equity"]) >= 0


def check_capital(result, book):
    t = result.trace
    discount = t["discount"]
    before = np.vstack([np.ones(discount.shape[1]), discount[:-1]])
    # Pathwise difference = discounted trading error. This also catches
    # mistakes in premium, loan, contribution and terminal settlement timing.
    residual = (
        (t["invested"] + t["market_gain"]) * discount - t["invested"] * before
    ).sum(axis=0)
    np.testing.assert_allclose(
        result.indirect - result.direct, residual, atol=book.reserve * 1e-10, rtol=1e-11
    )


@pytest.mark.parametrize("dt", [1, 0.25, 1 / 12])
def test_annual_declaration_and_credit(dt):
    p = Parameters(dt=dt, target=0)
    m = replace(Market.load("2022-10-15"), beta_x=0, beta_y=0, vola=0)
    book = Portfolio(*(np.array([x], float) for x in [0, 55, 55 + dt, 1, 100, 0, 1]))
    prices = m.bond(0, np.arange(1, p.term) * dt)
    held = np.zeros(p.term - 1)
    held[-1] = 110 / prices[-1]
    bs = Balance(0, 0, held, held * 0, 10, 0, 0)
    flows = runoff(book, 2022, p, 4)
    result = project(
        bs,
        book,
        flows,
        scenarios(m, np.random.default_rng(42), 1, len(flows), dt, p.term),
        p,
        trace=True,
    )
    t = result.trace
    check_identities(t, book, bs, p)
    check_capital(result, book)
    assert t["bridge"][0] > 0 and t["new_loan"][0] == 9
    assert t["repayment"].max() > 0
    assert t["surrender"].max() == 0
    # Eq. 58, including the opening bridge and start-of-period premium.
    expected = 100 + 1 - m.bond(0, dt) * 101 * p.guaranteed_growth
    np.testing.assert_allclose(result.direct, expected, atol=1e-10)
    np.testing.assert_allclose(result.indirect, expected, atol=1e-10)


def test_outer_and_stressed_runoff():
    m = Market.load("2020-01-03")
    p = Parameters()
    accounts, baskets, ratios = historical("2020-01-03")
    accounts[-1] *= 365 * p.dt
    book = Portfolio(*accounts)
    prices = m.bond(0, np.arange(1, p.term) * p.dt)
    bs = opening(book, ratios, baskets, prices, p)
    rng = np.random.default_rng(23)
    flows, book1 = outer_year(book, 2020, p, rng, p.growth(bs.free, book.reserve))
    outer = project(
        bs,
        book,
        flows,
        scenarios(m, rng, 25, len(flows), p.dt, p.term, measure="P"),
        p,
        outer=True,
        trace=True,
    )
    check_identities(outer.trace, book, bs, p)
    np.testing.assert_allclose(outer.trace["reserve"][-1], book1.reserve)
    stressed, cost = revalue(bs, prices, prices, 0.1, p)
    assert cost > 0
    flows = runoff(book, 2020, p, 65, mortality=1.2, lapse=1.5, mass=0.6)
    result = project(
        stressed,
        book,
        flows,
        scenarios(m, rng, 64, len(flows), p.dt, p.term),
        p,
        trace=True,
    )
    check_identities(result.trace, book, stressed, p)
    check_capital(result, book)
    assert result.trace["contribution"].max() > 0
    assert np.all(result.trace["reserve"][-1] == 0)
    with pytest.raises(ValueError, match="maturities"):
        runoff(book, 2020, p, 1)


def test_bank_value_and_discounted_trading_gains():
    """Remark 5.3 and Corollary 5.7 on a book with rolling debt."""
    p = Parameters(dt=0.5, target=0.10)
    m = Market.load("2022-10-15")
    book = Portfolio(*(np.array([x], float) for x in [0, 55, 56, 1, 100, 0, 1]))
    prices = m.bond(0, np.arange(1, p.term) * p.dt)
    debt = np.full(p.term - 1, 20 / prices.sum())
    held = np.zeros_like(debt)
    held[-1] = 125 / prices[-1]
    bs = Balance(10, 0, held, debt, 5, 5, 5)
    flows = runoff(book, 2022, p, 4)
    n = 16384
    result = project(
        bs,
        book,
        flows,
        scenarios(m, np.random.default_rng(108), n, len(flows), p.dt, p.term),
        p,
        trace=True,
    )
    t = result.trace
    check_identities(t, book, bs, p)
    check_capital(result, book)
    discount = t["discount"]
    before = np.vstack([np.ones(n), discount[:-1]])
    bank = (
        bs.bridge
        + (discount * t["repayment"] - before * t["new_loan"]).sum(axis=0)
        + discount[-1] * (t["loans"][-1] - t["bridge"][-1])
    )
    assert t["new_loan"].max() > 50
    assert abs(bank.mean() - bs.liabilities(prices)) < 4 * bank.std() / np.sqrt(n)
    policy = (discount * t["benefits"] - before * t["premium"]).sum(axis=0)
    np.testing.assert_allclose(
        result.direct, bs.assets(prices) - bank - policy, atol=1e-10
    )
    gains = discount * (t["invested"] + t["market_gain"]) - before * t["invested"]
    assert np.all(np.abs(gains.mean(axis=1)) < 5 * gains.std(axis=1) / np.sqrt(n))


@pytest.mark.parametrize(("target", "expected"), [(0, 10), (0.6, 25)])
def test_protected_shares_and_cap(target, expected):
    p = Parameters(dt=1, target=target, pimin=0.2, pimax=0.25)
    m = replace(Market.load("2022-10-15"), beta_x=0, beta_y=0, vola=0)
    book = Portfolio(*(np.array([x], float) for x in [0, 55, 56, 1, 100, 0, 0]))
    prices = m.bond(0, np.arange(1, p.term))
    held = np.array([0.0, 50 / prices[-1]])
    bs = Balance(50, 0, held, held * 0, 0, 0, 0)
    flows = runoff(book, 2022, p, 4)
    result = project(
        bs,
        book,
        flows,
        scenarios(m, np.random.default_rng(42), 1, len(flows), 1, p.term),
        p,
        trace=True,
    )
    t = result.trace
    assert t["stock_plus"][0, 0] == pytest.approx(expected)
    assert t["protected_stock"][0, 0] == 10
    assert t["stock"][0, 0] == pytest.approx(0.2 * t["stock_before_sale"][0, 0])
    assert t["bridge"][0, 0] == pytest.approx(
        t["benefits"][0, 0] - t["stock_sold"][0, 0]
    )
    check_identities(t, book, bs, p)
    check_capital(result, book)
    np.testing.assert_allclose(result.direct, result.indirect, atol=1e-10)


def test_configured_capital_equality():
    p = Parameters(
        dt=0.5,
        portfolio_size=2000,
        pimin=0.12,
        pimax=0.18,
        target=0.22,
        q_target=0.14,
        ac0_target=0.24,
        bond_years=2,
        ac0_years=66,
        q_years=66,
        prob_female=0.7,
        arrival_alpha=2,
        arrival_beta=3,
        guarantee=0.005,
    )
    m = Model.load("2020-01-03", p)
    for v in (m.at_zero(), m.at_one(next(m.outer(1)), m.business()[1])):
        result = v.run(32, trace=True)
        check_identities(result.trace, v.book, v.balance, v.parameters)
        check_capital(result, v.book)
        assert np.all(result.trace["stock_plus"] <= p.pimax * result.trace["invested"])
        draws = v.sample(4096)
        gap = draws["direct"] - draws["indirect"]
        assert abs(gap.mean()) < 4 * gap.std(ddof=1) / np.sqrt(gap.size)
