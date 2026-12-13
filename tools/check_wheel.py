"""Exercise an installed wheel with python -I outside the source tree."""

import math
import shutil
import subprocess
import sysconfig
from importlib.metadata import distribution
from pathlib import Path

import openirm


def main():
    dist = distribution("openirm")
    installed = dist.locate_file("openirm/__init__.py")
    if not installed.is_file() or not installed.samefile(openirm.__file__):
        raise RuntimeError("Expected the installed wheel, not an editable checkout")
    cli = shutil.which("openirm", path=sysconfig.get_path("scripts"))
    if not cli:
        raise RuntimeError("Missing openirm console script")
    output = subprocess.check_output([cli, "--version"], text=True).strip()
    if output != f"openirm {dist.version}" or openirm.__version__ != dist.version:
        raise RuntimeError("Version mismatch between metadata, API and CLI")
    print(output, Path(openirm.__file__).resolve())

    # Access each annual archive and exercise both runoff and nested simulation.
    days = openirm.trading_days()
    if len(days) != 2676:
        raise RuntimeError("Incomplete opening history")
    for year in range(2016, 2024):
        model = openirm.Model.load(f"{year}-10-15")
        sample = model.at_zero().run(4, diagnostics=True)
        sample.diagnostics.assert_identities()

    scr = openirm.compute_SCR("2022-10-15", 2, 8, 32, seed=42)
    if set(scr) != {"direct", "indirect"} or not all(map(math.isfinite, scr.values())):
        raise RuntimeError(f"Unexpected SCR result {scr}")
    print(f"Verified {len(days)} dates, eight AC0 projections and a nested SCR run")


if __name__ == "__main__":
    main()
