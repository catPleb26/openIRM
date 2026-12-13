"""Check capital equality on the nine MATLAB 1.1.5 stress fixtures."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from openirm import Model
from tools.validate_capital import check, print_header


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
        model = Model.load(
            datetime.strptime(row["calib_date"], "%d.%m.%Y").date(),
            {"curve_stress": "nss_legacy"},
        )
        check(model.at_one(row, model.legacy_book(source)), 4096, path.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing matlab_src")
    args = parser.parse_args()
    print_header()
    legacy_cases(args.source)


if __name__ == "__main__":
    main()
