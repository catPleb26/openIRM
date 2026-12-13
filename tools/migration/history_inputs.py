"""Prepare original daily market inputs and optionally recover benchmark draws."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from openirm.inputs import historical, trading_days


def recover(state_path, folder):
    import h5py

    with h5py.File(state_path) as f:
        state = f["same_rand_main/State"][()].ravel()
    np.savetxt(folder / "history_twister.csv", state, fmt="%d")
    # Day one has 101 entrants from comparing the regenerated initial
    # population with the first close. Later increments are integer multiples
    # of one life before the small daily decrement. Verify by full replay.
    counts = [101]
    days = trading_days()
    old = historical(days[0])[0]
    for day in days[1:]:
        w = historical(day)[0]
        lookup = dict(zip(old[2], old[3]))
        prev = np.array([lookup.get(e, 0) for e in w[2]])
        counts.append(int(np.rint(w[3] - prev).sum()))
        old = w
    np.savetxt(folder / "history_arrivals.csv", counts, fmt="%d")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="Original matlab_src/irm/data directory"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--recover-draws",
        action="store_true",
        help="Rebuild packaged replay inputs using h5py and the published history",
    )
    args = parser.parse_args()
    dates = (args.data / "dates.csv").read_text().splitlines()
    prices = (
        (args.data / "MSCI_investing_com_09-2016_12-2023.csv").read_text().splitlines()
    )
    rows = [
        f"{datetime.strptime(day, '%d.%m.%Y').date()},{float(price)}"
        for day, price in zip(dates, prices, strict=True)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "levels.csv").write_text("Date,stock\n" + "\n".join(rows) + "\n")
    if args.recover_draws:
        recover(args.data / "same_rand_main.mat", args.output)


if __name__ == "__main__":
    main()
