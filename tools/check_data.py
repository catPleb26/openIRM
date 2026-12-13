"""Compare every converted input with the corresponding MATLAB arrays."""

import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from openirm.inputs import historical, trading_days

root = Path(sys.argv[1]) / "matlab_src/irm/data/historic_balance_sheet"
for day in trading_days():
    file = day.strftime("%Y%m%d.mat")
    accounts, baskets, row = historical(day)
    raw = loadmat(root / "portfolio" / file, squeeze_me=True)
    bonds = loadmat(root / "anz_bonds" / file, squeeze_me=True)
    for value, name in zip(
        accounts, ("g", "xcurrent", "xexit", "delta0", "A0", "B0", "P0")
    ):
        np.testing.assert_array_equal(value, raw[name])
    np.testing.assert_array_equal(
        baskets, [bonds["bonds_baskets"], bonds["bonds_emitt_baskets"]]
    )
    reserve = accounts[3] @ (accounts[4] + accounts[5])
    assets = (reserve + row["L_initial"]) / (1 - 0.1 * row["zeta_psi"])
    np.testing.assert_allclose(
        baskets[0].sum(),
        assets * (1 - row["piinitial"] - row["cashinitial"]),
        rtol=1e-12,
    )
print(f"Verified {len(trading_days())} opening portfolios and bond ladders")
