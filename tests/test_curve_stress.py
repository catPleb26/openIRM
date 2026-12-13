"""Grid, extrapolation, pricing and compatibility checks for AC1 stresses."""

import csv
import json
import sys
from dataclasses import replace
from shutil import copyfile

import numpy as np
import pytest

from openirm import Market, Model, Parameters, YieldPCA, p_simulation, q_simulation
from openirm.__main__ import main
from openirm.inputs import DATA, numeric_rows
from openirm.market import CALIBRATIONS, NSS_FIELDS
from openirm.pca import stress_grid
from openirm.risk import stress_market

DAY = "2022-10-15"


def small_grid():
    return YieldPCA(
        np.array([0.25, 1.5, 4.0]),
        np.zeros(3),
        np.eye(3),
        np.array([0.6, 0.3, 0.1]),
        20,
    )


@pytest.mark.parametrize("h", [5, 10, 20])
def test_parallel_shock_has_closed_form_prices_and_forwards(h):
    # Identity loadings and equal scores give H(t) = a*t on an uneven grid.
    # The natural spline must reproduce this exactly including the origin.
    m = Market.load(DAY)
    a = -0.015
    r = [a, a, a, 0.02, 1, 1, 1, 1]
    s = stress_market(m, r, pca=small_grid(), forward_decay_years=h)
    assert s.nss == m.nss and s.vola == m.vola + 0.02
    t = np.array([[0, 0.1, 1.0, 3.8], [4, 4.01, 4 + h, 74]])
    extra = np.maximum(0, t - 4)
    integral = a * (np.minimum(t, 4) + h * (1 - np.exp(-extra / h)))
    np.testing.assert_allclose(
        s.shift(t) - m.shift(t), a * np.exp(-extra / h), atol=1e-14
    )
    np.testing.assert_allclose(
        s.integrated_shift(t) - m.integrated_shift(t), integral, atol=1e-14
    )
    assert s.yield_rate(0) == pytest.approx(m.yield_rate(0) + a)
    np.testing.assert_allclose(
        t * (s.yield_rate(t) - m.yield_rate(t)), integral, atol=1e-14
    )
    np.testing.assert_allclose(s.bond(0, t), np.exp(-t * s.yield_rate(t)), atol=1e-14)
    # Reprice at absolute year one with nonzero realized P factors.
    args = (1, 3 + h, 0.012, -0.008)
    expected = np.exp(-a * (3 + h * (1 - np.exp(-1))))
    assert s.bond(*args) / m.bond(*args) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize(
    "scores", [(0.25, 0, 0), (0, -0.05, 0), (0, 0, 0.05), (-0.15, 0.05, -0.05)]
)
def test_pca_nodes_and_derivatives(scores, monkeypatch):
    def no_fit(*args):
        pytest.fail("Direct PCA must not call the optimizer")

    monkeypatch.setattr("openirm.risk.fit_nss", no_fit)
    m = Market.load("2020-01-03")
    stressed = stress_market(m, [*scores, 0, 1, 1, 1, 1])
    t, loadings = stress_grid(None)
    np.testing.assert_allclose(
        stressed.yield_rate(t) - m.yield_rate(t), loadings @ scores, atol=1e-14
    )
    u = t[-1]
    grid = np.array([0.08, 1.9, 10.25, u - 0.01, u, u + 0.01, 60])
    eps = 1e-5

    def diff(t):
        return stressed.integrated_shift(t) - m.integrated_shift(t)

    derivative = (diff(grid + eps) - diff(grid - eps)) / (2 * eps)
    np.testing.assert_allclose(
        derivative, stressed.shift(grid) - m.shift(grid), atol=2e-8
    )
    df = stressed.shift(u) - m.shift(u)
    assert stressed.shift(u + 10) - m.shift(u + 10) == pytest.approx(
        df / np.e, abs=1e-14
    )
    assert stressed.shift(u + 1000) == pytest.approx(m.shift(u + 1000), abs=1e-14)


def test_stressed_prices_across_bundled_simulation_curves():
    curves = numeric_rows(DATA / CALIBRATIONS["Sim"][1], NSS_FIELDS, dated=True)
    t, loadings = stress_grid(None)
    maturities = np.arange(0, 74.25, 0.25)
    for day in curves:
        m = Market.load(day)
        for scores in [(-0.15, 0.05, -0.05), (0.25, -0.05, 0.05)]:
            s = stress_market(m, [*scores, 0, 1, 1, 1, 1])
            np.testing.assert_allclose(
                s.yield_rate(t) - m.yield_rate(t), loadings @ scores, atol=1e-14, rtol=0
            )
            prices = s.bond(0, maturities)
            assert np.all(np.isfinite(prices) & (prices > 0))
            np.testing.assert_allclose(
                prices,
                np.exp(-s.yield_rate(maturities) * maturities),
                rtol=1e-12,
                atol=0,
            )


def test_short_custom_grid_is_supported_only_by_direct_method(tmp_path):
    for filename in (*CALIBRATIONS["Sim"], "stock_params.csv"):
        copyfile(DATA / filename, tmp_path / filename)
    p = Parameters(pca_sha256=small_grid().to_json(tmp_path / "pca.json"))
    model = Model.load(DAY, p, tmp_path)
    assert model.at_one(next(model.outer(1)), model.business()[1]).market.curve_shock
    with pytest.raises(ValueError, match="six tenors"):
        Model.load(DAY, replace(p, curve_stress="nss_legacy"), tmp_path)


@pytest.mark.parametrize("bad", [0, -5, False, np.nan, np.inf, None])
def test_invalid_curve_parameters(bad):
    with pytest.raises(ValueError, match="forward_decay_years"):
        Parameters(forward_decay_years=bad)
    with pytest.raises(ValueError, match="curve_stress"):
        Parameters(curve_stress="unknown")


def test_curve_config_inheritance_override_and_resume(tmp_path, monkeypatch):
    config = tmp_path / "settings.csv"
    p = Parameters(curve_stress="nss_legacy", forward_decay_years=7)
    p.to_csv(config)
    assert Parameters.from_csv(config) == p
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openirm",
            "p_simulation",
            "--trading-day",
            DAY,
            "--n-outer",
            "1",
            "--config",
            str(config),
            "--curve-stress",
            "pca_direct",
            "--forward-decay-years",
            "5",
            "--output-path",
            str(tmp_path),
            "--output-filename",
            "run",
        ],
    )
    main()
    path = tmp_path / "run_risk_factors.csv"
    with path.open() as stream:
        settings = json.loads(next(csv.DictReader(stream))["model_parameters"])
    assert settings == {"curve_stress": "pca_direct", "forward_decay_years": 5}
    opts = {"n_inner": 8, "output_path": tmp_path, "output_filename": "conditional"}
    q_simulation("both", path, **opts)
    meta = json.loads((tmp_path / "conditional_metadata.json").read_text())
    params = meta["specification"]["parameters"]
    assert params["curve_stress"] == "pca_direct" and params["forward_decay_years"] == 5
    for override in ({"curve_stress": "nss_legacy"}, {"forward_decay_years": 15}):
        with pytest.raises(ValueError, match="Resume conflicts"):
            q_simulation("both", path, **opts, parameters=override, resume=True)


def test_old_p_file_replays_legacy_and_can_be_revalued(tmp_path):
    path = p_simulation("2020-01-03", 1, output_path=tmp_path)
    with path.open() as f:
        row = next(csv.DictReader(f))
    assert json.loads(row.pop("model_parameters")) == {
        "curve_stress": "pca_direct",
        "forward_decay_years": 10,
    }
    old = tmp_path / "old.csv"
    with old.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)

    def result(file, name, parameters=None):
        output = q_simulation(
            "direct",
            file,
            n_inner=4,
            output_path=tmp_path,
            output_filename=name,
            parameters=parameters,
        )
        with output.open() as f:
            return next(csv.DictReader(f))["r1"]

    legacy = result(old, "legacy")
    direct = result(path, "direct")
    assert direct != legacy
    assert result(path, "refit", {"curve_stress": "nss_legacy"}) == legacy
    assert result(old, "upgrade", {"curve_stress": "pca_direct"}) == direct
