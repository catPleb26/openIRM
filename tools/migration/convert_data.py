"""Convert openIRM 1.1.5 historical inputs. No MATLAB installation required."""

import argparse
import csv
from datetime import datetime
from itertools import groupby
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy.io import loadmat


def convert_month(root, days):
    # Align cohorts across days using the representative's unique real exit age.
    # Retain row numbers so the source ordering can be recovered exactly.
    portfolios = [
        loadmat(root / "portfolio" / f"{d}.mat", squeeze_me=True) for d in days
    ]
    exits = np.unique(np.concatenate([v["xexit"] for v in portfolios]))
    fields = ("g", "xcurrent", "xexit", "delta0", "A0", "B0", "P0")
    data = np.zeros((len(fields), len(exits), len(days)), dtype="<f8")
    order = np.zeros((len(days), len(exits)), dtype=np.int32)
    baskets = []
    for j, (d, v) in enumerate(zip(days, portfolios)):
        idx = np.searchsorted(exits, v["xexit"])
        if len(np.unique(idx)) != len(idx):
            raise ValueError(f"Duplicated exit age on {d}")
        data[:, idx, j] = np.stack([v[k] for k in fields])
        order[j, idx] = np.arange(1, len(idx) + 1)
        b = loadmat(root / "anz_bonds" / f"{d}.mat", squeeze_me=True)
        baskets.append([b["bonds_baskets"], b["bonds_emitt_baskets"]])
    # Difference the bit patterns (lossless, including small account values).
    # Group bytes of equal significance for zip compression.
    bits = data.view("<u8")
    bits[..., 1:] = np.diff(bits, axis=-1)
    packed = bits.view("u1").reshape(*bits.shape, 8).transpose(3, 0, 1, 2).copy()
    return packed, order, np.stack(baskets)


def copy_market_inputs(source, dest):
    for path in (source / "market_inputs").glob("*.csv"):
        copyfile(path, dest / path.name)
    data = source / "matlab_src/irm/data"
    for name in (
        "twofhw_data/EIOPA_calibrations.csv",
        "twofhw_data/allCalibrations_ois_6mCaps_3m10yForwardAfter1y_neu.csv",
        "0_old/allCalibrations_ois_6mCaps_3m10yForwardAfter20y_neu.csv",
        "nss_data/filtered_NSS_EIOPA.csv",
        "nss_data/filtered_NSS_OIS.csv",
    ):
        copyfile(data / name, dest / Path(name).name)


def convert(source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    data = source / "matlab_src/irm/data"
    root = data / "historic_balance_sheet"
    copy_market_inputs(source, dest)
    copyfile(root / "complete_time_series.csv", dest / "history.csv")
    life = loadmat(data / "lifetable.mat")
    pca = loadmat(data / "pca_transform_data.mat")
    np.savez_compressed(
        dest / "tables.npz",
        life=np.stack([life["qm"], life["qf"]]),
        loadings=pca["pca_coeff"][:, :3],
    )
    with (dest / "history.csv").open() as f:
        dates = [
            datetime.strptime(r["calib_date"], "%d.%m.%Y").strftime("%Y%m%d")
            for r in csv.DictReader(f)
        ]
    for year, group in groupby(dates, lambda d: d[:4]):
        arrays = {}
        for month, rows in groupby(group, lambda d: d[:6]):
            days = list(rows)
            packed, order, bonds = convert_month(root, days)
            arrays[month] = packed
            arrays[month + "_order"] = order
            arrays[month + "_bonds"] = bonds
            arrays[month + "_days"] = days
        path = dest / f"{year}.npz"
        np.savez_compressed(path, **arrays)
        print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing matlab_src")
    parser.add_argument("--dest", type=Path, default=Path("openirm/data"))
    args = parser.parse_args()
    convert(args.source, args.dest)
