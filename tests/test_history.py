"""Generate new histories without using archived daily portfolios."""

import csv
import json
import sys
from datetime import date, timedelta

import numpy as np
import pytest

from openirm import (
    Model,
    Portfolio,
    compute_SCR,
    generateData_openIRM,
    load_metadata,
    p_simulation,
    q_simulation,
    trading_days,
)
from openirm.__main__ import main
from openirm.alm import Balance
from openirm.history import History, HistoryConfig, generate_history
from openirm.inputs import historical


def levels(tmp_path, n=6, start=date(2024, 1, 29)):
    path = tmp_path / "levels.csv"
    path.write_text(
        "Date,stock\n"
        + "".join(f"{start + timedelta(days=k)},{100 + k}\n" for k in range(n))
    )
    return path


def config(**kwargs):
    return HistoryConfig.from_preset(portfolio_size=500, **kwargs)


def test_replay_one_day(tmp_path):
    path = tmp_path / "market.csv"
    path.write_text("Date,stock\n2016-09-01,100\n2016-09-02,100.16\n")
    h = generate_history(
        HistoryConfig(replay=True),
        observations=path,
        output_path=tmp_path / "reference",
    )
    book, b, price, row = h.snapshot("2016-09-01")
    a, baskets, ratios = historical("2016-09-01")
    assert row["observed"] == "2016-09-02" and row["entrants"] == 101
    np.testing.assert_allclose(
        np.stack(list(vars(book).values())), a, rtol=1e-11, atol=1e-9
    )
    np.testing.assert_allclose((b.bonds * price)[::-1], baskets[0], atol=1e-6)
    assert b.stock / row["assets"] == pytest.approx(ratios["piinitial"], abs=1e-13)


def test_calendar_causality_and_guarantee(tmp_path):
    path = levels(tmp_path, 34)
    h = generate_history(
        config(guarantee=0.015), observations=path, output_path=tmp_path / "first"
    )
    assert h.validate()["days"] == 34
    assert date(2024, 2, 29) in trading_days(h)
    day = "2024-01-30"
    m = Model.load(day, history_inputs=h)
    assert m.parameters.guarantee == 0.015
    book, b, prices, row = h.snapshot(day)
    assert row["curve"] <= row["observed"] == day
    assert m.balance.assets(m.market.bond(0, np.arange(1, 12) / 4)) == pytest.approx(
        b.assets(prices)
    )
    np.testing.assert_allclose(m.book.premium, book.premium * 365 / 4)
    path.write_text(path.read_text().replace(",102\n", ",152\n"))
    other = generate_history(
        config(guarantee=0.015), observations=path, output_path=tmp_path / "other"
    )
    assert other.snapshot(day)[3] == row
    assert (
        other.snapshot("2024-01-31")[3]["assets"]
        != h.snapshot("2024-01-31")[3]["assets"]
    )
    with pytest.raises(ValueError, match="portfolio_size"):
        Model.load(day, {"portfolio_size": 50}, history_inputs=h)


@pytest.mark.parametrize("start", [date(2024, 1, 31), date(2024, 1, 29)])
def test_resume(tmp_path, start):
    path = levels(tmp_path, 37, start)
    options = {
        "observations": path,
        "output_path": tmp_path / "split",
        "arrivals": [3] * 36,
    }

    def stop(day):
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        generate_history(config(), **options, progress=stop)
    with pytest.raises(ValueError, match="Incomplete"):
        History(options["output_path"])
    with pytest.raises(ValueError, match="Incompatible"):
        generate_history(config(guarantee=0.012), **options, resume=True)
    split = generate_history(config(), **options, resume=True)
    whole = generate_history(config(), **{**options, "output_path": tmp_path / "whole"})
    assert split.identifier == whole.identifier
    assert split.validate() == whole.validate()
    (split.path / "2024-02.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        generate_history(config(), **options, resume=True)


def test_explicit_maturity_and_bridge(tmp_path):
    path = levels(tmp_path, 3)
    p = config(guarantee=0.0, new_business=False, omega=0.0, bond_years=2 / 365)
    book = Portfolio(
        *(np.array([x]) for x in [0.0, 59.0, 59.0 + 1 / 365, 1.0, 100.0, 0.0, 0.0])
    )
    # No liquid assets. A claim due tomorrow must be bridged until
    # the newly bought two-day bond matures on the following day.
    b = Balance(0.0, 100.0, np.zeros(1), np.zeros(1), 0.0, 0.0, 0.0)
    h = generate_history(
        p, initial=(book, b), observations=path, output_path=tmp_path / "single"
    )
    m = h.snapshot(h.days[1])[3]
    assert m["reserve"] == 0 and m["lives"] == 0 and m["entrants"] == 0
    assert m["bridge"] > 70
    assert h.snapshot(h.days[2])[3]["loans"] > 0
    assert h.validate()["days"] == 3


def test_full_year_and_declared_rate(tmp_path):
    p = config(new_business=False, guarantee=0.0, omega=0.25, zeta_gamma=1.1)
    h = generate_history(
        p, observations=levels(tmp_path, 368), output_path=tmp_path / "year"
    )
    with (h.path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["growth"] for r in rows[1:366]}) == 1
    assert rows[365]["growth"] != rows[366]["growth"]
    assert float(rows[1]["growth"]) == pytest.approx(
        (1 + 0.25 * 0.015) ** (1 / 365), abs=1e-14
    )
    assert h.validate()["days"] == 368


def test_history_p_q_and_batch(tmp_path):
    path = levels(tmp_path)
    a, b = [
        generate_history(
            config(guarantee=g), observations=path, output_path=tmp_path / str(g)
        )
        for g in (0.015, 0.0025)
    ]
    day = "2024-01-30"
    outer = p_simulation(day, 1, history_inputs=a, output_path=tmp_path)
    with pytest.raises(ValueError, match="same history"):
        q_simulation("both", outer, n_inner=4, history_inputs=b, output_path=tmp_path)
    q_simulation(
        "both",
        outer,
        n_inner=4,
        history_inputs=a,
        output_path=tmp_path,
        output_filename="inner",
    )
    spec = load_metadata(tmp_path / "inner_metadata.json")["specification"]
    assert spec["inputs"]["history"]["id"] == a.identifier
    assert spec["parameters"]["guarantee"] == 0.015
    dates = tmp_path / "dates"
    dates.write_text(day + "\n2024-01-31\n")
    assert (
        len(generateData_openIRM(tmp_path / "batch", dates, 1, 1, 4, history_inputs=b))
        == 2
    )
    options = {
        "history_inputs": a,
        "output_path": tmp_path,
        "output_filename": "nested",
    }
    result = compute_SCR(day, 2, 4, 8, **options)
    assert np.isfinite(list(result.values())).all()
    assert result == compute_SCR(day, 2, 4, 8, **options, resume=True)
    with pytest.raises(ValueError):
        compute_SCR(day, 2, 4, 8, **{**options, "history_inputs": b}, resume=True)


def test_history_cli(tmp_path, monkeypatch, capsys):
    path = levels(tmp_path)
    dest = tmp_path / "work"
    config_path = tmp_path / "study.json"
    config_path.write_text('{"portfolio_size":100,"new_business":false}')

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["openirm", *map(str, args)])
        main()
        return capsys.readouterr().out

    cli(
        "history",
        "generate",
        "--config",
        config_path,
        "--observations",
        path,
        "--output-path",
        dest,
    )
    assert json.loads(cli("history", "validate", "--history-inputs", dest))["days"] == 6
    assert "direct" in cli(
        "scr",
        "--trading-day",
        "2024-02-01",
        "--history-inputs",
        dest,
        "--n-outer",
        2,
        "--n-inner",
        4,
        "--n-ac0",
        8,
    )


@pytest.mark.parametrize(
    "data",
    [
        "2020-01-01,1\n2020-01-03,1",
        "2020-01-01,1\n2020-01-02,0",
        "2015-01-01,1\n2015-01-02,1",
    ],
)
def test_bad_market(tmp_path, data):
    path = tmp_path / "market.csv"
    path.write_text("Date,stock\n" + data)
    with pytest.raises(ValueError):
        generate_history(config(), observations=path, output_path=tmp_path / "bad")
