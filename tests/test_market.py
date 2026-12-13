from dataclasses import replace

import numpy as np
import pytest

from openirm.inputs import historical, trading_days
from openirm.market import Market, loading, scenarios
from openirm.risk import CORRELATION, sample_risks, stress_market


def test_history():
    assert len(trading_days()) == 2676
    for date in (trading_days()[0], trading_days()[-1], "2022-01-03"):
        (_, _, _, count, a, b, _), baskets, row = historical(date)
        assets = (count @ (a + b)) / (1 - 0.1 * row["zeta_psi"])
        np.testing.assert_allclose(
            baskets.sum(),
            assets * (1 - row["cashinitial"] - row["piinitial"]),
            rtol=1e-12,
        )
    with pytest.raises(ValueError):
        historical("2023-12-30")


@pytest.mark.parametrize(
    "date", ["2016-09-01", "2022-06-01", "2022-10-15", "2023-12-29"]
)
def test_market_identities(date):
    m = Market.load(date)
    t = np.array([0.0, 0.25, 1.0, 10.0, 50.0])
    np.testing.assert_allclose(m.bond(0, t), np.exp(-t * m.yield_rate(t)), rtol=1e-12)
    np.testing.assert_allclose(m.bond(t, 0, 0.03, 0.01), 1)
    np.testing.assert_allclose(
        m.shift(t),
        (m.integrated_shift(t + 1e-5) - m.integrated_shift(t - 1e-5)) / 2e-5,
        atol=1e-8,
    )
    cov = m.covariance(0.25)
    np.testing.assert_allclose(
        cov[0, 1], m.rho_xy * m.beta_x * m.beta_y * loading(m.alpha_x + m.alpha_y, 0.25)
    )
    np.testing.assert_allclose(cov[2, 2], m.variance(0.25), atol=1e-13)
    # Discounted one-step bond price, integrating all three innovations.
    weights = np.array([loading(m.alpha_x, 2.75), loading(m.alpha_y, 2.75), 1])
    mean = m.bond(1.25, 2.75) * np.exp(
        m.integrated_shift(1) - m.integrated_shift(1.25) + 0.5 * weights @ cov @ weights
    )
    np.testing.assert_allclose(mean, m.bond(1, 3), rtol=1e-11)


def test_conditional_martingales():
    m = Market.load("2022-10-15")
    first, end = scenarios(
        m,
        np.random.default_rng(42),
        40000,
        1,
        0.25,
        12,
        start=1,
        initial=(0.08, -0.09, 85),
    )
    for delta in (
        end.discount * end.stock - first.stock,
        end.discount * end.bonds[:, 10] - first.bonds[:, 11],
        end.discount - first.bonds[:, 0],
    ):
        assert abs(delta.mean()) < 4 * delta.std() / np.sqrt(delta.size)


@pytest.mark.parametrize("scheme", ["euler", "OUexact", "exact"])
def test_physical_drift(scheme):
    m = replace(Market.load("2022-06-01"), beta_x=0, beta_y=0, vola=0)
    _, end = scenarios(
        m, np.random.default_rng(1), 1, 1, 0.25, 3, scheme=scheme, measure="P"
    )
    for x, a, level in ((end.x, m.alpha_x, m.lambd_x), (end.y, m.alpha_y, m.lambd_y)):
        np.testing.assert_allclose(
            x, level * (0.25 * a if scheme == "euler" else -np.expm1(-0.25 * a))
        )
    np.testing.assert_allclose(end.stock * end.discount, 100 * np.exp(m.drift * 0.25))


def test_copula_and_stress():
    m = Market.load("2020-01-03")
    risks = sample_risks(np.random.default_rng(7), 40000)
    assert (risks[:, 4:] >= 0).all() and (risks[:, [4, 7]] <= 1).all()
    np.testing.assert_allclose(np.corrcoef(risks.T), CORRELATION, atol=0.055)
    assert stress_market(m, [0, 0, 0, 0, 1, 1, 1, 1]) == m
    assert stress_market(m, risks[0], curve_stress="nss_legacy").nss != m.nss
    assert stress_market(m, risks[0]).yield_rate(5) != m.yield_rate(5)


@pytest.mark.parametrize("measure", ["P", "Q"])
def test_market_expectations(measure):
    m = Market.load("2022-10-15")
    _, end = scenarios(m, np.random.default_rng(128), 20000, 1, 1.0, 2, measure=measure)
    rate, log_return = m.expectations(1.0, measure)
    for deviation in (end.rate - rate, np.log(end.stock / 100) - log_return):
        assert abs(deviation.mean()) < 4 * deviation.std() / np.sqrt(deviation.size)


def test_vasicek_pricing():
    from openirm.vasicek import Vasicek

    m = Vasicek()
    start, end = m.scenarios(np.random.default_rng(78), 30000, 1, 0.25, 3)
    for deviation in (
        end.discount * end.stock - start.stock,
        end.discount * end.bonds[:, 1] - start.bonds[:, 2],
        end.discount - start.bonds[:, 0],
    ):
        assert abs(deviation.mean()) < 4 * deviation.std() / np.sqrt(deviation.size)
