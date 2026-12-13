"""Compare with the saved MATLAB 1.1.5 example for 2022-10-05."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from openirm import AC0_simulation, q_simulation


def samples(path):
    with path.open() as handle:
        return np.array(
            [
                [
                    float(v)
                    for k, v in row.items()
                    if k.startswith("r") and k[1:].isdigit()
                ]
                for row in csv.DictReader(handle)
            ]
        )


def compare(paths, folder, stamp):
    for method, path in zip(("direct", "indirect"), paths, strict=True):
        reference = samples(folder / f"tmp_2022_10_05_20260327_{stamp}_{method}.csv")
        new = samples(path)
        if reference.shape[0] != new.shape[0]:
            raise AssertionError("Mismatched scenario count")
        # Independent generators, so use a two-sample standard error here.
        se = np.sqrt(sum(x.var(axis=1, ddof=1) / x.shape[1] for x in (reference, new)))
        z = (new.mean(axis=1) - reference.mean(axis=1)) / se
        print(stamp, method, "standardized mean differences", z.round(3))
        if not np.all(np.abs(z) < 4):
            raise AssertionError("Difference exceeds four combined standard errors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source
    folder = source / "examples/results"
    with TemporaryDirectory() as output:
        zero = AC0_simulation("2022-10-05", 2048, output_path=output)
        compare(zero, folder, "183521_AC0")
        risk_file = folder / "tmp_2022_10_05_20260327_183229_risk_factors.csv"
        one = q_simulation(
            "both",
            risk_file,
            n_inner=1024,
            output_path=output,
            legacy_source=source,
            parameters={"curve_stress": "nss_legacy"},
        )
        compare(one, folder, "183303_AC1")


if __name__ == "__main__":
    main()
