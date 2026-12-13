import csv
import sys
from importlib.metadata import version

import numpy as np
import pytest

from openirm import (
    AC0_simulation,
    Model,
    Parameters,
    __version__,
    compute_SCR,
    p_simulation,
    q_simulation,
    scr_from_samples,
)
from openirm.__main__ import main
from openirm.api import _read_rows

DAY = "2022-10-15"


def test_installed_version(monkeypatch, capsys):
    assert __version__ == version("openirm")
    monkeypatch.setattr(sys, "argv", ["openirm", "--version"])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    assert capsys.readouterr().out.strip() == f"openirm {__version__}"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def samples(file, n):
    return np.array([[float(r[f"r{i + 1}"]) for i in range(n)] for r in read(file)])


def test_cli_and_nested_results(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openirm",
            "outer_simulation",
            "INPUT_trading_day",
            DAY,
            "INPUT_n_outer",
            "2",
            "--output-path",
            str(tmp_path),
            "--output-filename",
            "test",
        ],
    )
    main()
    p = tmp_path / "test_risk_factors.csv"
    ac1 = q_simulation("both", p, n_inner=5, n_workers=2, output_path=tmp_path)
    ac0 = AC0_simulation(DAY, 10, output_path=tmp_path)
    scr = compute_SCR(DAY, 2, 5, 10)
    factor = Model.load(DAY).market.bond(0, 1)
    for method, zero, one in zip(("direct", "indirect"), ac0, ac1, strict=True):
        expected = (
            samples(zero, 10).mean() - factor * samples(one, 5).mean(axis=1).min()
        )
        assert scr[method] == pytest.approx(expected)
    only = q_simulation(
        "direct", p, n_inner=5, output_path=tmp_path, output_filename="only"
    )
    assert not (tmp_path / "only_indirect.csv").exists()
    np.testing.assert_array_equal(samples(only, 5), samples(ac1[0], 5))


def test_checkpoints_and_legacy_name(tmp_path):
    p = p_simulation(DAY, 2, output_path=tmp_path)
    rows = read(p)
    for i, r in enumerate(rows):
        r["n_sim"] = i + 2
        r["credit_default_rf"] = r.pop("credit_default_risk_factor")
    write(p, rows)
    path = q_simulation(
        "indirect", p, n_inner=10, output_path=tmp_path, save_policy="final_only"
    )
    first, last = read(path)
    assert first["r3"] == "" and last["r3"] and "r4" not in first
    rows[1]["p_sim_bonds1"] = -1
    write(p, rows)
    for policy in ("periodic", "every_row"):
        with pytest.raises(ValueError, match="bond quantities"):
            q_simulation(
                "indirect",
                p,
                output_filename=policy,
                output_path=tmp_path,
                save_policy=policy,
                checkpoint_interval=1,
            )
        assert read(tmp_path / f"{policy}_indirect.csv") == [first]


def test_input_validation(tmp_path):
    with pytest.raises(ValueError):
        Parameters(dt=0.3)
    with pytest.raises(ValueError):
        Parameters(bond_years=0.25)
    with pytest.raises(ValueError):
        AC0_simulation(DAY, 2, "third")
    path = tmp_path / "p.csv"
    write(path, [{"n_inner": 1, "n_sim": 2}])
    with pytest.raises(ValueError, match="Multiple"):
        _read_rows(path, 5)
    write(path, [{"calib_date": DAY, "n_inner": 0}])
    with pytest.raises(ValueError, match="positive"):
        _read_rows(path, 5)


def test_scr_uses_loss_tail():
    # 1000 distinct losses, empirical 99.5% quantile is the 995th smallest.
    assert scr_from_samples([999, 1001], np.arange(1000), 0.9) == pytest.approx(
        1000 - 0.9 * 5
    )


def test_reproducibility_and_monthly_ordering():
    m = Model.load(DAY, Parameters(dt=1 / 12))
    left = list(m.outer(2))
    assert left == list(m.outer(2, workers=2))
    assert left != list(m.outer(2, seed=43))
    v = m.at_one(left[0], m.business()[1])
    expected = [
        left[0][f"p_sim_bonds{k}"] * left[0]["credit_default_risk_factor"]
        for k in range(1, 13)
    ]
    np.testing.assert_allclose(v.balance.bonds[-12:], expected)
    assert v.run(3, method="indirect").direct is None


@pytest.mark.parametrize("at_one", [False, True])
def test_theorem_5_8(at_one):
    m = Model.load("2019-10-15")
    v = m.at_one(next(m.outer(1)), m.business()[1]) if at_one else m.at_zero()
    data = v.sample(4096, workers=2)
    diff = data["direct"] - data["indirect"]
    se = diff.std(ddof=1) / np.sqrt(diff.size)
    assert se > 0 and abs(diff.mean()) < 4 * se


def test_batch_dates(tmp_path):
    from openirm import generateData_openIRM

    path = tmp_path / "days.txt"
    path.write_text("% sample\n\n2022-10-15\n2023-12-29\n")
    files = generateData_openIRM(tmp_path, path, 1, 1, 2, "OUexact")
    assert len(files) == 2
    for p, d, i in files:
        assert read(p)[0]["n_sim"] == "2"
        assert samples(d, 2).shape == samples(i, 2).shape == (1, 2)
