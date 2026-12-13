"""Build a portable simulation input directory and record its calibration."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from .config import Parameters
from .fitting import (
    TAIL,
    CalibrationTargets,
    fit_equity_volatility,
    fit_risk_factors,
    fit_targets,
)
from .inputs import DATA, numeric_rows
from .market import NSS_FIELDS, RATE_FIELDS, Market, source_files, stock_parameters
from .pca import fit_source_pca
from .risk import NAMES, risk_quantiles


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _coverage(path, fields):
    rows = numeric_rows(path, fields, dated=True)
    data = np.asarray(list(rows.values()))
    if fields == NSS_FIELDS:
        if np.any(data[:, 4:] <= 0):
            raise ValueError("Expected positive NSS times")
    elif (
        np.any(data[:, :2] <= 0)
        or np.any(data[:, 2:4] < 0)
        or np.any(abs(data[:, 4]) > 1)
    ):
        raise ValueError("Invalid mean reversion, volatility or correlation")
    return {
        "start": min(rows).isoformat(),
        "end": max(rows).isoformat(),
        "observations": len(rows),
    }


def _targets(path):
    if path is None:
        return CalibrationTargets()
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a JSON object of calibration targets")
    try:
        return CalibrationTargets(**data)
    except TypeError as exc:
        raise ValueError(f"Invalid calibration targets: {exc}") from exc


def calibrate(
    output_path,
    *,
    source="Sim",
    pca_source=None,
    market_inputs=DATA,
    start=None,
    end=None,
    observations=None,
    targets=None,
    equity_day=None,
    equity_loss=None,
):
    """Fit risk factors and PCA, writing a new simulation input directory.

    Use a CSV of joint observations or a JSON file of tail targets. The
    default matches the openIRM stresses. Dates restrict the PCA history.
    """
    folder = Path(market_inputs)
    dest = Path(output_path)
    if dest.exists():
        raise FileExistsError(f"Calibration destination already exists: {dest}")
    if observations is not None and targets is not None:
        raise ValueError("Choose observations or targets")
    if equity_day is None and equity_loss is not None:
        raise ValueError("An equity loss target requires an equity day")
    rates, curves = source_files(source)
    if pca_source is None:
        pca_source = "Custom" if source == "Custom" else "OIS_1"
    history = source_files(pca_source)[1]
    report = {
        "format": 1,
        "source": source,
        "rates": _coverage(folder / rates, RATE_FIELDS),
        "curves": _coverage(folder / curves, NSS_FIELDS),
        "inputs_sha256": {
            name: _digest(folder / name)
            for name in sorted({rates, curves, history, "stock_params.csv"})
        },
    }
    _, volatility = stock_parameters(folder)
    override = None
    if equity_day is not None:
        equity_loss = 0.45 if equity_loss is None else equity_loss
        market = Market.load(equity_day, folder, source)
        override = volatility = fit_equity_volatility(market, equity_loss)
        report["equity"] = {
            "day": str(equity_day),
            "rate_date": market.rate_date,
            "curve_date": market.curve_date,
            "loss": equity_loss,
        }
    report["stock_volatility"] = volatility
    if observations is None:
        chosen = _targets(targets)
        risks = fit_targets(chosen, volatility=volatility)
        report["targets"] = asdict(chosen)
    else:
        rows = numeric_rows(observations, NAMES)
        risks = fit_risk_factors(list(rows.values()), volatility=volatility)
        report["observations"] = {"count": len(rows), "sha256": _digest(observations)}
    tails = risk_quantiles([TAIL, 1 - TAIL], volatility, risks)
    report["quantiles"] = {
        str(p): dict(zip(NAMES, row)) for p, row in zip((TAIL, 1 - TAIL), tails)
    }
    pca = fit_source_pca(pca_source, market_inputs=folder, start=start, end=end)
    report["pca"] = {
        "source": pca_source,
        "start": pca.start,
        "end": pca.end,
        "observations": pca.observations,
        "explained_variance_ratio": pca.explained_variance_ratio.tolist(),
    }

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        for name in (rates, curves, "stock_params.csv"):
            copyfile(folder / name, stage / name)
        digest = pca.to_json(stage / "pca.json")
        parameters = Parameters(
            calib_source=source,
            stock_volatility=override,
            risks=risks,
            pca_sha256=digest,
        )
        parameters.to_csv(stage / "parameters.csv")
        report["outputs_sha256"] = {f.name: _digest(f) for f in stage.iterdir()}
        (stage / "calibration.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.rename(dest)
    return dest / "parameters.csv"
