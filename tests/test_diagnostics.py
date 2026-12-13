"""Independent checks for simulation reports, selection and batch reduction."""

import csv
import json
import sys
from dataclasses import replace
from threading import get_ident

import numpy as np
import pytest

from openirm import (
    AC0_simulation,
    Analysis,
    Estimate,
    Model,
    Parameters,
    Reporting,
    compute_SCR,
    p_simulation,
    q_simulation,
    trace_fields,
)
from openirm.__main__ import main

DAY = "2022-10-15"
SHORT = Parameters(
    dt=0.5,
    bond_years=2,
    portfolio_size=80,
    entry_min=60,
    entry_max=62,
    entry_mean=61,
    exit_min=63,
    exit_max=66,
    exit_mean=65,
    ac0_years=6,
    q_years=6,
    pimin=0.08,
    L_initial=10000,
    L_prior_initial=1500,
)


@pytest.fixture(scope="module")
def model():
    return Model.load(DAY, SHORT)


@pytest.mark.parametrize("conditional", [False, True])
def test_audit_and_trajectories(model, conditional):
    valuation = (
        model.at_one(next(model.outer(1)), model.business()[1])
        if conditional
        else model.at_zero()
    )
    baseline = valuation.run(100)
    assert baseline.trace is baseline.diagnostics is None
    r = valuation.run(100, trace="all", diagnostics=True)
    np.testing.assert_array_equal(baseline.direct, r.direct)
    np.testing.assert_array_equal(baseline.indirect, r.indirect)
    t = r.trace
    assert tuple(t) == trace_fields("all", SHORT.term)
    assert all(v.shape == (12, 100) for v in t.values())
    np.testing.assert_allclose(t["liquid"] + t["restricted"], t["invested"])
    np.testing.assert_allclose(t["stock_plus"], t["allocation"] * t["invested"])
    np.testing.assert_allclose(
        t["stock_gain"] + t["bond_gain"], t["market_gain"], atol=1e-8
    )
    np.testing.assert_allclose(
        t["portfolio_return"] * t["invested"], t["market_gain"], atol=1e-8
    )
    np.testing.assert_allclose(
        t["stock_return"] * t["stock_plus"], t["stock_gain"], atol=1e-8
    )
    np.testing.assert_allclose(
        t["bond_return"] * t["bond_plus"], t["bond_gain"], atol=1e-8
    )
    np.testing.assert_allclose(t["bonds_bought"], t["held_face_3"])
    np.testing.assert_allclose(t["bonds_issued"], t["issued_face_3"])
    held = sum(t[f"held_face_{j}"] * t[f"bond_price_{j}"] for j in range(1, SHORT.term))
    np.testing.assert_allclose(held, t["bonds"])
    previous_price = np.vstack(
        [np.full(100, valuation.initial[2]), t["stock_price"][:-1]]
    )
    previous_stock = np.vstack([np.full(100, valuation.balance.stock), t["stock"][:-1]])
    np.testing.assert_allclose(
        previous_stock / previous_price + t["shares_bought"] - t["shares_sold"],
        t["stock"] / t["stock_price"],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        np.exp(-np.cumsum(t["integrated_rate"], axis=0)), t["discount"]
    )
    np.testing.assert_allclose(t["x"][-1], r.prices.x)
    np.testing.assert_allclose(t["rate"][-1], r.prices.rate)
    d = r.diagnostics
    assert d.paths == 100
    d.assert_identities()
    with pytest.raises(ArithmeticError, match="surplus"):
        replace(d, max_scaled_errors={"surplus": 0.05}).assert_identities()
    with pytest.raises(ValueError):
        d.assert_identities(float("nan"))
    assert set(d.max_errors) == {
        "guaranteed",
        "bonus",
        "reserve",
        "own_funds",
        "balance",
        "surplus",
        "terminal_reserve",
        "capital_reconciliation",
    }
    assert max(d.max_errors.values()) < 1e-10 * valuation.book.reserve
    discount = t["discount"]
    before = np.vstack([np.ones(100), discount[:-1]])
    tenors = np.arange(1, SHORT.term) * SHORT.dt
    prices = valuation.market.bond(valuation.start, tenors, *valuation.initial[:2])
    bank = (
        valuation.balance.bridge
        - valuation.balance.liabilities(prices)
        + (discount * t["repayment"] - before * t["new_loan"]).sum(axis=0)
        + discount[-1] * (t["loans"][-1] - t["bridge"][-1])
    )
    for key, paths in (
        ("capital_gap", r.direct - r.indirect),
        ("bank_error", bank),
        ("discounted_gain", t["discounted_gain"].sum(axis=0)),
    ):
        estimate = d.estimates[key]
        se = paths.std(ddof=1) / 10
        assert estimate.mean == pytest.approx(paths.mean(), abs=1e-9)
        assert estimate.se == pytest.approx(se, abs=1e-9)
        assert estimate.z == pytest.approx(paths.mean() / se, abs=1e-8)
        np.testing.assert_allclose(
            estimate.ci95, paths.mean() + np.array([-1, 1]) * 1.95996398454 * se
        )


def test_selective_trace_and_single_draw(model):
    v = model.at_zero()
    r = v.run(
        1,
        method="direct",
        diagnostics=True,
        trace=["assets", "market", "bond_price_4", "assets"],
    )
    assert r.indirect is None
    assert set(r.trace) == {
        "assets",
        "x",
        "y",
        "rate",
        "stock_price",
        "discount",
        "integrated_rate",
        "bond_price_4",
    }
    gap = r.diagnostics.estimates["capital_gap"]
    assert gap.se is gap.ci95 is gap.z is None
    assert Estimate.from_paths(np.zeros(4)).z is None
    assert v.run(2, diagnostics=True).trace is None
    assert v.run(2, method="indirect", diagnostics=True).direct is None


@pytest.mark.parametrize("conditional", [False, True])
def test_cohort_accounts_sum_to_total(model, conditional):
    v = (
        model.at_one(next(model.outer(1)), model.business()[1])
        if conditional
        else model.at_zero()
    )
    indices = range(len(v.book.count))
    t = v.run(4, trace="accounts,reserve", cohorts=indices).trace

    def column(i, field):
        return t[f"cohort_{i}_{field}"]

    for field in ("lives", "reserve"):
        np.testing.assert_allclose(
            sum(column(i, field) for i in indices), t[field], atol=1e-9
        )
    for field in ("guaranteed", "bonus"):
        np.testing.assert_allclose(
            sum(column(i, field) * column(i, "lives") for i in indices),
            t[field],
            atol=1e-8,
        )
    assert not t["cohort_0_guaranteed"][-1].any()


@pytest.mark.parametrize("mean_only", [False, True])
def test_uneven_batches(model, mean_only):
    v = model.at_zero()
    events = []
    a = Analysis(
        Reporting(
            trace="assets,stock",
            mean_only=mean_only,
            diagnostics=True,
            progress=events.append,
        )
    )
    data = v.sample(2051, workers=2, analysis=a)
    expected = [
        v.run(n, batch=j, trace="assets,stock") for j, n in enumerate((2048, 3))
    ]
    for key in ("assets", "stock"):
        paths = np.hstack([r.trace[key] for r in expected])
        np.testing.assert_allclose(a.means[key], paths.mean(axis=1))
        if mean_only:
            assert not a.trace
        else:
            np.testing.assert_array_equal(a.trace[key], paths)
    for method, samples in data.items():
        np.testing.assert_array_equal(
            samples, np.concatenate([getattr(r, method) for r in expected])
        )
    gap = data["direct"] - data["indirect"]
    est = a.diagnostics.estimates["capital_gap"]
    assert est.n == a.paths == 2051
    assert est.mean == pytest.approx(gap.mean())
    assert est.se == pytest.approx(gap.std(ddof=1) / np.sqrt(2051))
    assert [(e["event"], e["completed"]) for e in events] == [
        ("start", 0),
        ("progress", 2048),
        ("progress", 2051),
        ("complete", 2051),
    ]
    with pytest.raises(ValueError, match="fresh"):
        v.sample(1, analysis=a)


def test_physical_aggregation_and_merged_cohorts():
    p = replace(SHORT, arrival_min=0.25, arrival_max=0.25, portfolio_size=2000)
    m = Model.load(DAY, p)
    a = Analysis(
        Reporting(trace="accounts,reserve,market", diagnostics=True, cohorts=(0,))
    )
    rows = list(m.outer(5, analysis=a))
    assert rows == list(m.outer(5))
    assert a.diagnostics.estimates == {}
    assert max(a.diagnostics.max_errors.values()) < 1e-10 * m.book.reserve
    assert a.means["entrants"].min() > 0
    book = m.business()[1]
    assert a.means["reserve"][-1] == pytest.approx(book.reserve)
    assert a.means["lives"][-1] == pytest.approx(book.count.sum())
    np.testing.assert_allclose(
        a.trace["stock_price"][-1], [r["initial_s"] for r in rows]
    )
    # The opening representative retains its fractional age through mergers.
    same = (book.age == m.book.age[0] + 1) & (book.sex == m.book.sex[0])
    assert same.sum() == 1
    assert a.means["cohort_0_lives"][-1] == pytest.approx(book.count[same][0])


def test_files_and_progress(tmp_path):
    events = []
    caller = get_ident()

    def notify(e):
        assert get_ident() == caller
        events.append(e)

    reporting = Reporting(
        trace="assets,market", diagnostics=True, mean_only=True, progress=notify
    )
    options = {
        "output_path": tmp_path,
        "parameters": SHORT,
        "reporting": reporting,
        "n_workers": 2,
    }
    path = p_simulation(DAY, 2, output_filename="outer", **options)
    AC0_simulation(DAY, 7, output_filename="zero", **options)
    q_simulation("both", path, n_inner=4, output_filename="one", **options)
    assert [e["stage"] for e in events if e["event"] == "complete"] == [
        "P",
        "AC0",
        "AC1",
    ]
    assert [e["completed"] for e in events if e["stage"] == "AC1"] == [0, 1, 2, 2]
    scr = compute_SCR(DAY, 2, 4, 7, output_filename="nested", **options)
    assert scr == compute_SCR(DAY, 2, 4, 7, parameters=SHORT)
    for stem, stage, n in (
        ("outer", "P", 2),
        ("zero", "AC0", 7),
        ("one_row0", "AC1_row0", 4),
        ("one_row1", "AC1_row1", 4),
    ):

        def report(name):
            return json.loads((tmp_path / f"{name}_diagnostics.json").read_text())

        d = report(stem)
        assert d == report(f"nested_{stage}")
        assert d["paths"] == n
        with (
            np.load(tmp_path / f"{stem}_trace.npz") as data,
            np.load(tmp_path / f"nested_{stage}_trace.npz") as other,
        ):
            assert "assets" not in data and "mean_assets" in data
            assert data["time"][0] == (0.5 if stage in ("P", "AC0") else 1.5)
            for key in data.files:
                np.testing.assert_array_equal(data[key], other[key])


def test_cli_logging_and_output(tmp_path, monkeypatch, capsys):
    log = tmp_path / "logs" / "run.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openirm",
            "AC0_simulation",
            "--trading-day",
            DAY,
            "--n-outer",
            "4",
            "--diagnostics",
            "--trace",
            "market,stock",
            "--cohorts",
            "0",
            "2",
            "--progress",
            "--log-file",
            str(log),
            "--output-path",
            str(tmp_path),
            "--output-filename",
            "run",
        ],
    )
    main()
    out, err = capsys.readouterr()
    assert "run_direct.csv" in out and "event" not in out
    assert log.read_text() == err
    assert json.loads(err.splitlines()[-1])["event"] == "complete"
    with np.load(tmp_path / "run_trace.npz") as data:
        assert data["cohort_2_bonus"].shape == (260, 4)
        np.testing.assert_allclose(data["stock"].mean(axis=1), data["mean_stock"])
    with (tmp_path / "run_direct.csv").open() as stream:
        assert "r4" in next(csv.DictReader(stream))


def test_reporting_errors(model):
    v = model.at_zero()
    for cohort in ((-1,), (1, 1), (len(v.book.count),)):
        with pytest.raises(ValueError, match="cohort"):
            v.run(1, cohorts=cohort)
    with pytest.raises(ValueError, match="mean_only"):
        Reporting(mean_only=True)
    with pytest.raises(ValueError, match="output_path"):
        compute_SCR(DAY, 1, 1, 1, reporting=Reporting(diagnostics=True))
    events = []
    with pytest.raises(ValueError, match="Unknown trace"):
        v.sample(
            4,
            analysis=Analysis(
                Reporting(trace="bond_price_100", progress=events.append)
            ),
        )
    assert [e["event"] for e in events] == ["start", "error"]
    assert "bond_price_100" in events[-1]["error"]
