"""Check AC0 and AC1 equality on eight dates using only bundled inputs."""

import argparse

import numpy as np

from openirm import Analysis, Model
from openirm.parallel import execution
from openirm.pca import CURVE_STRESSES, DEFAULT_CURVE_STRESS


def print_header():
    print(
        "case                                     date       paths direct_bn indirect_bn paired_SE_bn z"
    )


def check(valuation, n, label, pool="thread"):
    analysis = Analysis()
    samples = valuation.sample(n, analysis=analysis, backend=pool)
    analysis.diagnostics.assert_identities()
    direct, indirect = samples["direct"], samples["indirect"]
    diff = direct - indirect
    se = diff.std(ddof=1) / np.sqrt(n)
    paired = analysis.diagnostics.estimates["capital_gap"]
    np.testing.assert_allclose(
        [paired.mean, paired.se], [diff.mean(), se], rtol=1e-10, atol=1e-7
    )
    print(
        f"{label:40} {valuation.day} {n:5} {direct.mean() / 1e9:9.4f} "
        f"{indirect.mean() / 1e9:9.4f} {se / 1e9:9.4f} {diff.mean() / se:7.3f}",
        flush=True,
    )
    if not abs(diff.mean()) <= 4 * se:
        raise AssertionError(
            f"Paired difference outside four standard errors for {label}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--curve-stress", choices=CURVE_STRESSES, default=DEFAULT_CURVE_STRESS
    )
    parser.add_argument("--backend", choices=("thread", "process"), default="thread")
    parser.add_argument("--n-workers", type=int, default=1)
    args = parser.parse_args()
    print("Conditional curve method", args.curve_stress)
    print_header()
    with execution(args.n_workers, args.backend) as pool:
        for year in range(2016, 2024):
            model = Model.load(f"{year}-10-15", {"curve_stress": args.curve_stress})
            check(model.at_zero(), 8192, "AC0", pool)
            row = next(model.outer(1))
            check(model.at_one(row, model.business()[1]), 8192, "AC1", pool)


if __name__ == "__main__":
    main()
