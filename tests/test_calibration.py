"""Risk calibration, independent PCA baselines and use in file simulations."""

import hashlib
import json
import sys
from dataclasses import replace
from shutil import copyfile

import numpy as np
import pytest
from scipy.special import ndtri

from openirm import (
    Analysis,
    CalibrationTargets,
    Market,
    Model,
    Parameters,
    RiskParameters,
    YieldPCA,
    calibrate,
    fit_equity_volatility,
    fit_risk_factors,
    fit_source_pca,
    fit_targets,
    fit_yield_pca,
    load_metadata,
    p_simulation,
    q_simulation,
    risk_quantiles,
)
from openirm.__main__ import main
from openirm.inputs import DATA, tables
from openirm.market import CALIBRATIONS
from openirm.risk import NAMES, sample_risks, stress_market

DAY = "2022-10-15"


def test_targets_match_sampler_and_means():
    p = fit_targets()
    assert p == fit_targets()
    assert p.credit_df == 13 and p.mass_df == 11
    assert p.correlation == RiskParameters().correlation
    assert Parameters().risks.credit_scale == 0.0587
    low, high = risk_quantiles([0.005, 0.995], risks=p)
    np.testing.assert_allclose(
        low[[0, 4, 5, 7]], [-0.15, 0.80, 0.85, 0.75], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        high[[0, 1, 2, 3, 5, 6]],
        [0.25, 0.05, 0.05, 0.15, 1.20, 1.50],
        atol=1e-10,
        rtol=0,
    )
    assert np.exp(
        p.mortality_mean + p.mortality_sd**2 / 2
    ) + p.mortality_shift == pytest.approx(1)
    assert np.exp(p.pc1_mean + p.pc1_sd**2 / 2) + p.pc1_shift == pytest.approx(0)


def test_custom_targets_and_truncation():
    base = RiskParameters(credit_df=3, mass_df=5)
    p = fit_targets(
        CalibrationTargets(credit_low=0.62, mass_low=0.42, lapse_high=2.0),
        base=base,
        volatility=0,
    )
    low, high = risk_quantiles([0.005, 0.995], 0, p)
    np.testing.assert_allclose(low[[4, 7]], [0.62, 0.42])
    np.testing.assert_allclose(high[[3, 6]], [0.15, 2.0])
    assert p.credit_df == 3 and low[3] > 0
    for changes in (
        {"credit_low": 0.0},
        {"pc1_high": 0.1},
        {"mortality_high": 20},
        {"lapse_high": np.nan},
    ):
        with pytest.raises(ValueError):
            fit_targets(CalibrationTargets(**changes))


def test_equity_target_includes_rate_variance():
    m = Market.load(DAY)
    sigma = fit_equity_volatility(m)
    _, mu = replace(m, vola=sigma).expectations(1.0, "P")
    assert np.exp(
        mu + ndtri(0.005) * np.sqrt(m.variance(1.0) + sigma**2)
    ) == pytest.approx(0.55)
    with pytest.raises(ValueError, match="exceeded"):
        fit_equity_volatility(replace(m, drift=-1))


def test_empirical_fit_recovers_marginals_and_copula():
    rng = np.random.default_rng(16)
    base = RiskParameters(
        volatility_mean=-0.03,
        lapse_mean=0.7,
        lapse_sd=0.4,
        credit_scale=0.24,
        mass_scale=0.3,
        pc2_mean=0.03,
    )
    x = sample_risks(rng, 30000, volatility=0.05, risks=base)
    p = fit_risk_factors(x, volatility=0.05)
    for name, value in vars(base).items():
        if name == "correlation":
            np.testing.assert_allclose(p.correlation, value, atol=0.025)
        else:
            assert getattr(p, name) == pytest.approx(value, rel=0.04, abs=0.003)
    x[:, 1] = x[:, 2]
    with pytest.raises(ValueError, match="full-rank"):
        fit_risk_factors(x)
    assert (
        fit_risk_factors(x, volatility=0.05, fit_correlation=False).correlation
        == base.correlation
    )


@pytest.mark.parametrize(
    ("column", "value"),
    [(0, -0.32), (1, np.inf), (3, -0.26), (4, 1.1), (5, 0), (6, -0.1), (7, -0.1)],
)
def test_bad_observations(column, value):
    x = sample_risks(np.random.default_rng(1), 100)
    x[0, column] = value
    with pytest.raises(ValueError):
        fit_risk_factors(x)


def test_ois_pca_matches_matlab():
    pca = fit_source_pca()
    assert (pca.observations, pca.start, pca.end) == (1877, "2016-09-01", "2023-12-29")
    np.testing.assert_allclose(pca.loadings, tables()[1], atol=2e-12, rtol=0)
    np.testing.assert_allclose(
        pca.explained_variance_ratio, [0.95347550, 0.04055142, 0.00551255], atol=1e-8
    )


def test_pca_transforms_and_validation(tmp_path):
    rng = np.random.default_rng(45)
    yields = rng.normal(size=(80, 3)) @ rng.normal(size=(3, 7)) + 0.04
    grid = np.arange(1, 8)
    fit = fit_yield_pca(yields, grid)
    np.testing.assert_allclose(
        fit.inverse_transform(fit.transform(yields)), yields, atol=1e-13
    )
    path = tmp_path / "pca.json"
    digest = fit.to_json(path)
    restored = YieldPCA.from_json(path, sha256=digest)
    np.testing.assert_array_equal(restored.mean, fit.mean)
    np.testing.assert_array_equal(restored.loadings, fit.loadings)
    with pytest.raises(ValueError, match="orthonormal"):
        replace(fit, loadings=fit.loadings * 2)
    with pytest.raises(ValueError, match="independent"):
        fit_yield_pca(np.ones((10, 7)), grid)
    with pytest.raises(ValueError, match="increasing"):
        fit_yield_pca(yields, grid[::-1])
    with pytest.raises(ValueError, match="four"):
        fit_source_pca("EIOPA", start="2023-12-01")


def test_additive_pca_preserves_curve_residual(monkeypatch):
    fit = fit_source_pca("Sim", end=DAY)
    m = Market.load(DAY)
    shifts = [0.04, -0.01, 0.02]
    expected = m.yield_rate(fit.tenors) + fit.loadings @ shifts

    def check_grid(tenors, yields, initial):
        np.testing.assert_array_equal(tenors, fit.tenors)
        np.testing.assert_allclose(yields, expected)
        return initial

    risks = [*shifts, 0, 1, 1, 1, 1]
    direct = stress_market(m, risks, pca=fit)
    np.testing.assert_allclose(direct.yield_rate(fit.tenors), expected, atol=1e-14)
    monkeypatch.setattr("openirm.risk.fit_nss", check_grid)
    stress_market(m, risks, pca=fit, curve_stress="nss_legacy")


def test_custom_source_and_observation_csv(tmp_path):
    for old, new in zip(
        (*CALIBRATIONS["Sim"], "stock_params.csv"),
        (*CALIBRATIONS["Custom"], "stock_params.csv"),
    ):
        copyfile(DATA / old, tmp_path / new)
    x = sample_risks(np.random.default_rng(23), 1000)
    path = tmp_path / "obs.csv"
    np.savetxt(
        path, x[:, ::-1], header=",".join(reversed(NAMES)), delimiter=",", comments=""
    )
    config = calibrate(
        tmp_path / "out",
        source="Custom",
        market_inputs=tmp_path,
        observations=path,
        start="2021-01-01",
        end=DAY,
    )
    model = Model.load(DAY, config, config.parent)
    assert model.market == Market.load(DAY)
    assert model.parameters.risks == fit_risk_factors(x)
    assert "2021-01-01" <= model.pca.start < model.pca.end <= DAY
    report = json.loads((config.parent / "calibration.json").read_text())
    assert (
        report["observations"]["sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    with pytest.raises(FileExistsError):
        calibrate(config.parent)


def test_source_dates_are_independent(tmp_path):
    rate, curve = CALIBRATIONS["Custom"]
    copyfile(DATA / "stock_params.csv", tmp_path / "stock_params.csv")
    for old, new, day in zip(
        CALIBRATIONS["Sim"], (rate, curve), ("2022-10-02", "2022-10-06")
    ):
        header, first, second, *_ = (DATA / old).read_text().splitlines()
        body = "\n".join(
            [
                header,
                "2022-10-31," + first.split(",", 1)[1],
                day + "," + second.split(",", 1)[1],
            ]
        )
        (tmp_path / new).write_text(body)
    market = Market.load(DAY, tmp_path, "Custom")
    assert (market.rate_date, market.curve_date) == ("2022-10-02", "2022-10-06")
    with pytest.raises(ValueError, match="on or before"):
        Market.load("2022-10-05", tmp_path, "Custom")
    path = tmp_path / rate
    path.write_text(path.read_text() + "\n" + path.read_text().splitlines()[-1])
    with pytest.raises(ValueError, match="Duplicate calibration date"):
        Market.load(DAY, tmp_path, "Custom")


def test_calibrated_cli_to_q_and_metadata(tmp_path, monkeypatch):
    folder = tmp_path / "fit"
    targets = tmp_path / "targets.json"
    targets.write_text('{"pc2_high":0.06}')
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openirm",
            "calibrate",
            "--output-path",
            str(folder),
            "--pca-source",
            "EIOPA",
            "--end",
            DAY,
            "--targets",
            str(targets),
            "--equity-day",
            DAY,
        ],
    )
    main()
    config = folder / "parameters.csv"
    p = Parameters.from_csv(config)
    report = json.loads((folder / "calibration.json").read_text())
    assert report["quantiles"]["0.995"][NAMES[1]] == pytest.approx(0.06)
    assert p.stock_volatility == fit_equity_volatility(Market.load(DAY))
    assert p.pca_sha256 == report["outputs_sha256"]["pca.json"]
    outer = p_simulation(
        DAY, 1, parameters=config, market_inputs=folder, output_path=tmp_path
    )
    options = {
        "market_inputs": folder,
        "output_path": tmp_path,
        "n_inner": 8,
        "output_filename": "inner",
    }
    q_simulation("both", outer, **options)
    spec = load_metadata(tmp_path / "inner_metadata.json", verify_outputs=True)[
        "specification"
    ]
    assert spec["inputs"]["market_files"]["pca.json"] == p.pca_sha256
    assert spec["inputs"]["market"]["curve_date"] == "2022-10-03"
    assert spec["parameters"]["risk_pc2_sd"] == p.risks.pc2_sd
    (folder / "pca.json").write_text("{}")
    with pytest.raises(ValueError, match="pca_sha256"):
        q_simulation("both", outer, **options)
    (folder / "pca.json").unlink()
    with pytest.raises(FileNotFoundError):
        Model.load(DAY, config, folder)


def test_fitted_available_capital(tmp_path):
    path = calibrate(tmp_path / "fit", end=DAY, equity_day=DAY)
    model = Model.load(DAY, path, path.parent)
    row = next(model.outer(1))
    book = model.business()[1]
    with pytest.raises(ValueError, match="PCA fit"):
        Model.load(DAY).at_one(row, book)
    for valuation in (model.at_zero(), model.at_one(row, book)):
        analysis = Analysis()
        samples = valuation.sample(2048, analysis=analysis)
        analysis.diagnostics.assert_identities()
        gap = samples["direct"] - samples["indirect"]
        assert abs(gap.mean()) < 4 * gap.std(ddof=1) / np.sqrt(len(gap))


def test_reject_unidentified_and_missing_calibrations(tmp_path):
    x = sample_risks(np.random.default_rng(16), 500)
    x[:, 4] = np.linspace(0.01, 0.2, len(x))
    with pytest.raises(ValueError, match="retention scale"):
        fit_risk_factors(x)
    path = tmp_path / "invalid.json"
    path.write_text('{"unknown": 1}')
    with pytest.raises(ValueError, match="targets"):
        calibrate(tmp_path / "out", targets=path)
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="pca_sha256"):
        Parameters(pca_sha256="bad")
    with pytest.raises(ValueError, match="probabilities"):
        risk_quantiles([0, 1])
