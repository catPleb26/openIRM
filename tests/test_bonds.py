"""Maturity order, separate ledgers and numerical replay across batch layouts."""

import numpy as np
import pytest

from openirm import Model, Parameters, bonds, market
from openirm.bonds import BondLadder, use_maturity_vectors

DAY = "2022-10-15"


def test_default_and_tenor_conversion():
    p = Model.load(DAY).parameters
    assert (p.bond_years, p.dt, p.term) == (3, 0.25, 12)
    assert Parameters(dt=1 / 12).term == 36
    assert Parameters(dt=0.5, bond_years=2.5).term == 5


@pytest.mark.parametrize("n", [1, 512])
def test_redemption_at_par_and_valuation_of_survivors(n):
    # Three-period bonds. At the close, today's trade has two periods left.
    held = BondLadder(np.array([10.0, 20.0]), n)
    issued = BondLadder(np.array([3.0, 7.0]), n)
    prices = np.tile([0.98, 0.95, 0.91], (n, 1))
    np.testing.assert_array_equal(held.roll(np.full(n, 30.0)), 10)
    np.testing.assert_array_equal(issued.roll(np.full(n, 5.0)), 3)
    np.testing.assert_allclose(held.value(prices), 20 * 0.98 + 30 * 0.95)
    np.testing.assert_allclose(issued.value(prices), 7 * 0.98 + 5 * 0.95)
    np.testing.assert_array_equal(held.roll(np.zeros(n)), 20)
    np.testing.assert_array_equal(issued.roll(np.zeros(n)), 7)
    np.testing.assert_array_equal(held.closing(), np.tile([30, 0], (n, 1)))
    np.testing.assert_array_equal(issued.closing(), np.tile([5, 0], (n, 1)))


@pytest.mark.parametrize("width", [1, 2, 7, 8, 9, 11, 15, 16, 17, 35, 127, 128, 129])
def test_roll_and_reduction_match_path_major_matrix(width):
    rng = np.random.default_rng(42)
    n = 1025
    opening = rng.uniform(0, 1e9, width)
    ladder = BondLadder(opening, n)
    matrix = np.tile(opening, (n, 1))
    for _ in range(3):
        trade = rng.uniform(0, 1e10, n)
        prices = rng.uniform(0.5, 1.5, (width + 1, n)).T
        np.testing.assert_array_equal(ladder.roll(trade), matrix[:, 0])
        matrix = np.column_stack((matrix, trade))[:, 1:]
        expected = (matrix * prices[:, :-1]).sum(axis=1)
        np.testing.assert_array_equal(ladder.value(prices), expected)
        np.testing.assert_array_equal(ladder.closing(), matrix)


@pytest.mark.parametrize(
    "n, term, vectorized",
    [
        (511, 12, False),
        (512, 12, True),
        (1023, 36, False),
        (1024, 36, True),
        (2048, 130, False),
        (1, 1095, False),
    ],
)
def test_price_frames_are_independent(n, term, vectorized):
    assert use_maturity_vectors(n, term) == vectorized
    m = Model.load(DAY).market
    dt = 3 / term
    frames = list(market.scenarios(m, np.random.default_rng(12), n, 3, dt, term))
    tenors = np.arange(1, term + 1) * dt
    for k, frame in enumerate(frames):
        assert frame.bonds.shape == (n, term)
        if k:
            assert not np.shares_memory(frames[k - 1].bonds, frame.bonds)
        expected = m.bond(k * dt, tenors, frame.x[:, None], frame.y[:, None])
        np.testing.assert_allclose(frame.bonds, expected, rtol=2e-14)


@pytest.mark.parametrize(
    "dt, years, scheme",
    [(1, 2, "euler"), (0.5, 2.5, "OUexact"), (0.25, 3, "exact"), (1 / 12, 3, "exact")],
)
def test_p_and_q_replay_with_all_maturity_traces(monkeypatch, dt, years, scheme):
    p = Parameters(
        dt=dt,
        bond_years=years,
        portfolio_size=100,
        entry_min=60,
        entry_mean=61,
        entry_max=62,
        exit_min=63,
        exit_mean=65,
        exit_max=66,
        ac0_years=6,
        q_years=6,
    )
    model = Model.load(DAY, p)
    book = model.business()[1]
    n = 1024
    assert use_maturity_vectors(n, p.term)

    def run():
        rows = list(model.outer(n, scheme=scheme))
        valuation = model.at_one(rows[-1], book)
        result = valuation.run(
            n,
            scheme=scheme,
            trace="ladder,bonds,loans,redeemed,repayment",
            diagnostics=True,
        )
        result.diagnostics.assert_identities()
        return rows, result

    rows, actual = run()
    # Repeat the identical experiment using the small-batch matrix layout.
    for module in (bonds, market):
        monkeypatch.setattr(module, "use_maturity_vectors", lambda paths, term: False)
    reference, expected = run()
    assert rows == reference
    for key in ("direct", "indirect"):
        np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
    for key, values in expected.trace.items():
        np.testing.assert_array_equal(actual.trace[key], values, err_msg=key)
    for key, values in vars(expected.closing).items():
        np.testing.assert_array_equal(getattr(actual.closing, key), values)
    assert actual.diagnostics == expected.diagnostics
