"""Check AC0 and AC1 equality on eight dates using only bundled inputs."""

import argparse

import numpy as np

from openirm import Model


def print_header():
    print(
        "case                                     date       paths direct_bn indirect_bn paired_SE_bn z"
    )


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


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print_header()
    for year in range(2016, 2024):
        model = Model.load(f"{year}-10-15")
        check(model.at_zero(), 8192, "AC0")
        row = next(model.outer(1))
        check(model.at_one(row, model.business()[1]), 8192, "AC1")


if __name__ == "__main__":
    main()
