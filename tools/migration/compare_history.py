"""Compare every regenerated daily opening to the bundled MATLAB reference."""

import argparse

import numpy as np

from openirm.history import History
from openirm.inputs import historical, trading_days


def compare(history, archive=None):
    if archive:
        from scipy.io import loadmat

        amounts = loadmat(
            archive,
            variable_names=["C", "C_cash", "C_stock", "Q", "F", "A", "B"],
            squeeze_me=True,
        )
    if history.days != trading_days():
        raise ValueError("Expected the entire benchmark period")
    maxima = {}
    first = None

    def check(field, actual, expected, absolute, relative=1e-10):
        nonlocal first
        error = np.abs(actual - expected)
        scaled = error / np.maximum(1.0, np.abs(expected))
        old = maxima.get(field, (0.0, 0.0))
        maxima[field] = (
            max(old[0], float(np.max(error))),
            max(old[1], float(np.max(scaled))),
        )
        if (
            not np.all(error <= absolute + relative * np.abs(expected))
            and first is None
        ):
            first = (day, field, float(np.max(error)))

    for index, day in enumerate(history.days, 1):
        book, b, prices, _row = history.snapshot(day)
        accounts, baskets, ratios = historical(day)
        for (field, values), expected in zip(vars(book).items(), accounts, strict=True):
            check(field, values, expected, 1e-8)
        check("reserve", book.reserve, accounts[3] @ (accounts[4] + accounts[5]), 0.01)
        check("held", (b.bonds * prices)[::-1], baskets[0], 0.01)
        check("issued", (b.issued * prices)[::-1], baskets[1], 0.01)
        assets = b.assets(prices)
        if archive:
            for field, value in (
                ("C", assets),
                ("C_cash", b.cash),
                ("C_stock", b.stock),
                ("Q", b.equity),
                ("F", b.free),
                ("A", book.count @ book.guaranteed),
                ("B", book.count @ book.bonus),
            ):
                check(field, value, amounts[field][index], 0.01)
        for key, value in (
            ("piinitial", b.stock / assets),
            ("cashinitial", b.cash / assets),
            ("L_initial", b.liabilities(prices)),
            ("L_prior_initial", b.bridge),
            ("zeta_gamma", b.free / (b.free + book.reserve) / 0.15),
            ("zeta_psi", (b.free + b.equity) / assets / 0.1),
        ):
            check(key, value, ratios[key], 1e-10)
    for field, (error, scaled) in maxima.items():
        print(f"{field:20} {error:.5g} absolute {scaled:.5g} scaled")
    if first:
        raise AssertionError(f"First mismatch {first}")
    print(f"Matched {len(history.days)} historical states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--archive", help="Optional time_series_balance_sheets.mat")
    args = parser.parse_args()
    compare(History(args.folder), args.archive)
