"""Reproduce the two-date-stage AC checks and optional MATLAB stress checks."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from openirm import Model


def check(valuation, n, label):
    samples = valuation.sample(n)
    direct, indirect = samples["direct"], samples["indirect"]
    diff = direct - indirect
    se = diff.std(ddof=1) / np.sqrt(n)
    print(
        f"{label:40} {valuation.day} {n:5} {direct.mean() / 1e9:9.4f} "
        f"{indirect.mean() / 1e9:9.4f} {se / 1e9:9.4f} {diff.mean() / se:7.3f}",
        flush=True,
    )
    if not abs(diff.mean()) <= 4 * se:
        raise AssertionError(
            f"Paired difference outside four standard errors for {label}"
        )


def legacy_cases(source):
    fixtures = source / "matlab_src/tests/test_ac_equality/q_inputs_varying_rf"
    files = sorted(fixtures.glob("*_tau_3.csv"))
    if len(files) != 9:
        raise ValueError(f"Expected nine MATLAB 1.1.5 fixtures under {fixtures}")
    for path in files:
        with path.open() as handle:
            header, values = csv.reader(handle)
        if (
            path.name == "q_input_2020_yield_curve_pc_2_tau_3.csv"
            and len(header) == len(values) + 1
            and header[0] == "n_sim"
        ):
            header = header[1:]
        row = dict(zip(header, values, strict=True))
        row["credit_default_risk_factor"] = row.pop("credit_default_rf")
        model = Model.load(datetime.strptime(row["calib_date"], "%d.%m.%Y").date())
        check(model.at_one(row, model.legacy_book(source)), 4096, path.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-source", type=Path)
    args = parser.parse_args()
    print(
        "case                                     date       paths direct_bn indirect_bn paired_SE_bn z"
    )
    for year in range(2016, 2024):
        model = Model.load(f"{year}-10-15")
        check(model.at_zero(), 8192, "AC0")
        row = next(model.outer(1))
        check(model.at_one(row, model.business()[1]), 8192, "AC1")
    if args.legacy_source:
        legacy_cases(args.legacy_source)


if __name__ == "__main__":
    main()
