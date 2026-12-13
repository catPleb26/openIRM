"""Phase-one configuration and file-based round trips."""

import csv
import sys
from dataclasses import replace

import numpy as np
import pytest

from openirm import (
    AC0_simulation,
    Market,
    Model,
    Parameters,
    RiskParameters,
    compute_SCR,
    p_simulation,
    q_simulation,
    synthetic,
)
from openirm.__main__ import main
from openirm.risk import sample_risks

DAY = "2022-10-15"


def test_matlab_inputs(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text(
        "measure,model_choice,calib_source,alpha,dt,entmax,entmin,entmu,entvar,"
        "exmax,exmin,exmu,exvar,gammatar,ihatgar,new_costumers_switch,omega,"
        "pimax,pimin,pitarget,premmax,premmin,prob_female,psitar,"
        "shareholder_contributions_switch,simend,surrender_par,tau,theta,tau_unit\n"
        "P,2fhw,Sim,.9,.25,65,15,38,64,80,65,73,25,.15,.0025,1,.3,.35,0,"
        ".1,500,50,.5,.1,1,1,.03,3,.9,years\n"
    )
    assert Parameters.from_csv(path) == Parameters()
    with pytest.raises(ValueError, match="measure"):
        Parameters.from_csv(path, stage="q")
    path.write_text(
        "measure,simend,tau,dt,pitarget,new_costumers_switch\nQ,67,12,.25,.16,0\n"
    )
    assert Parameters.from_csv(path, stage="ac0") == Parameters(
        ac0_years=67, ac0_target=0.16
    )
    assert Parameters.from_csv(path, stage="q") == Parameters(q_years=67, q_target=0.16)


@pytest.mark.parametrize(
    "data",
    [
        "dt,dt\n.25,.25",
        "dt\n.25\n.5",
        "lapse,surrender_par\n.1,.2",
        "dt,alpha\n.25",
        "typo\n1",
        "tau,tau_unit\n12,months",
        "contributions\n2",
        "portfolio_size\n1.5",
        "measure,simend\nP,2",
        "model_choice\nother",
        "calib_source\nunknown",
        "risk_credit_df\n0",
        "risk_correlation\n[1]",
        "ac0_years\n0.1",
        "stock_volatility\n-1",
        "pimin,pimax\n.5,.4",
        "entry_max,exit_min\n68,65",
        "arrival_beta\n0",
        "entry_variance\n0",
        "prob_female\n1.1",
        "arrival_min\n-1",
        "lapse\nnan",
    ],
)
def test_bad_configuration(tmp_path, data):
    path = tmp_path / "bad.csv"
    path.write_text(data)
    with pytest.raises(ValueError):
        Parameters.from_csv(path)


def test_portfolio_and_business():
    p = Parameters(
        portfolio_size=1000,
        prob_female=1,
        entry_min=40,
        entry_max=48,
        entry_mean=45,
        entry_variance=1,
        exit_min=53,
        exit_max=55,
        exit_mean=54,
        exit_variance=0.25,
        premium_min=150,
        premium_max=150,
        dt=0.5,
        arrival_min=0.12,
        arrival_max=0.2,
        arrival_alpha=3,
        arrival_beta=2,
        cashinitial=0.1,
        piinitial=0.2,
    )
    entrants = synthetic(np.random.default_rng(42), 500, p, new=True)
    assert np.all(entrants.sex == 1)
    assert np.all((entrants.age >= 40) & (entrants.age <= 48))
    assert np.all((entrants.exit_age >= 53) & (entrants.exit_age <= 55))
    np.testing.assert_allclose(entrants.premium, 300)
    assert entrants.reserve == 0
    m = Model.load(DAY, p)
    assert m.book.count.sum() == 1000
    assert m.balance.stock == pytest.approx(2 * m.balance.cash)
    closed = Model.load(DAY, replace(p, new_business=False))
    assert closed.business()[1].count.sum() < 1000 < m.business()[1].count.sum()
    with pytest.raises(ValueError, match="maturities"):
        Model.load(DAY, replace(p, ac0_years=1)).at_zero()


def test_risk_parameters():
    corr = np.eye(8)
    corr[1, 2] = corr[2, 1] = -0.7
    p = RiskParameters(
        correlation=corr,
        pc2_mean=0.2,
        pc3_sd=0.1,
        mortality_shift=0.8,
        lapse_mean=2,
        volatility_mean=-0.05,
        credit_scale=0.1,
        credit_df=5,
        mass_scale=0.2,
        mass_df=7,
    )
    corr[1, 2] = 0
    with pytest.raises(ValueError, match="symmetric"):
        RiskParameters(correlation=corr)
    with pytest.raises(ValueError, match="positive definite"):
        RiskParameters(correlation=np.ones((8, 8)))
    values = sample_risks(np.random.default_rng(92), 8192, 0.15, p)
    assert np.corrcoef(values[:, 1:3].T)[0, 1] == pytest.approx(-0.7, abs=0.03)
    assert values[:, 1].mean() == pytest.approx(0.2, abs=0.001)
    assert values[:, 2].std() == pytest.approx(0.1, abs=0.005)
    assert values[:, 3].min() >= -0.15
    assert values[:, 5].min() >= 0.8
    assert values[:, 6].mean() == pytest.approx(2, abs=0.01)
    assert np.all((values[:, [4, 7]] >= 0) & (values[:, [4, 7]] <= 1))


def test_alternative_calibrations():
    sim = Market.load(DAY)
    eiopa = Market.load(DAY, source="EIOPA")
    ois1 = Market.load(DAY, source="OIS_1")
    ois2 = Market.load(DAY, source="OIS_2")
    assert eiopa.alpha_x != sim.alpha_x
    assert ois1.nss == ois2.nss != eiopa.nss
    assert ois1.lambd_x == pytest.approx(0.00232)
    assert ois2.lambd_x == pytest.approx(-0.0412)
    assert Market.load("2022-10-14", source="OIS_2") == ois2


def test_cli_config(tmp_path, monkeypatch):
    cfg = tmp_path / "config.csv"
    cfg.write_text(
        "calib_date,anzsim_total,measure,dt,tau,tau_unit,ins_port_size,pimin\n"
        f"{DAY},2,P,.25,4,dt,500,.05\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openirm",
            "p_simulation",
            "--config",
            str(cfg),
            "--dt",
            ".5",
            "--output-path",
            str(tmp_path),
            "--output-filename",
            "run",
        ],
    )
    main()
    with (tmp_path / "run_risk_factors.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and rows[0]["projection_dt"] == "0.5"
    assert "p_sim_bonds2" in rows[0] and "p_sim_bonds3" not in rows[0]


def test_custom_round_trip_and_scr(tmp_path):
    path = tmp_path / "model.csv"
    p = Parameters(
        dt=0.5,
        bond_years=2,
        ac0_years=66,
        q_years=67,
        ac0_target=0.25,
        q_target=0.15,
        pimin=0.05,
        pimax=0.2,
        portfolio_size=300,
        calib_source="OIS_1",
        contributions=False,
        stock_drift=0.02,
        stock_volatility=0.18,
        risks=RiskParameters(pc1_mean=-1.16, correlation=np.eye(8)),
    )
    p.to_csv(path)
    assert Parameters.from_csv(path) == p
    m = Model.load(DAY, path)
    assert m.market.vola == 0.18 and m.market.drift == 0.02
    assert len(m.at_zero().flows) == 132 and m.at_zero().parameters.target == 0.25
    row = next(m.outer(2))
    v = m.at_one(row, m.business()[1])
    assert len(v.flows) == 134 and v.parameters.target == 0.15
    outer = p_simulation(DAY, 2, parameters=path, output_path=tmp_path)
    ac1 = q_simulation("both", outer, n_inner=4, output_path=tmp_path)
    ac0 = AC0_simulation(DAY, 5, parameters=p, output_path=tmp_path)
    with pytest.raises(ValueError, match="conflicts"):
        q_simulation(
            "both", outer, parameters=replace(p, guarantee=0.1), output_path=tmp_path
        )
    scr = compute_SCR(
        DAY,
        2,
        4,
        5,
        parameters=path,
        n_workers=2,
        output_path=tmp_path,
        output_filename="run",
    )
    for j, key in enumerate(("direct", "indirect")):
        assert (tmp_path / f"run_AC0_{key}.csv").read_bytes() == ac0[j].read_bytes()
        assert (tmp_path / f"run_AC1_{key}.csv").read_bytes() == ac1[j].read_bytes()
        with ac1[j].open() as stream:
            first = next(csv.DictReader(stream))
        np.testing.assert_allclose(
            [float(first[f"r{i + 1}"]) for i in range(4)], v.sample(4)[key]
        )
    assert compute_SCR(DAY, 2, 4, 5, parameters=p) == scr
    assert (tmp_path / "run_risk_factors.csv").is_file()


def test_extreme_ois_fit():
    m = Model.load("2018-07-13", Parameters(calib_source="OIS_1"))
    for dt in (0.25, 1):
        assert m.market.variance(dt) == pytest.approx(
            m.market.covariance(dt)[2, 2], abs=1e-14
        )
    with pytest.raises(ValueError, match="calibration"):
        next(m.outer(1))


def test_empty_year_one_book(tmp_path):
    p = Parameters(
        portfolio_size=500,
        dt=0.5,
        entry_min=64.5,
        entry_max=65,
        entry_mean=64.8,
        exit_min=65,
        exit_max=65.5,
        exit_mean=65.25,
        new_business=False,
        ac0_years=2,
        q_years=2,
    )
    m = Model.load(DAY, p)
    assert m.business()[1].reserve == 0
    file = p_simulation(DAY, 1, parameters=p, output_path=tmp_path)
    assert q_simulation("direct", file, n_inner=4, output_path=tmp_path).is_file()
