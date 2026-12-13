"""Run the tutorial cells with the installed package and no notebook frontend."""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def check_outputs(directory, day):
    files = list((directory / "results").glob("*.csv"))
    assert len(files) == 5

    def read(stage, suffix):
        (path,) = [
            p
            for p in files
            if p.name.startswith(f"{day}_{stage}_") and p.name.endswith(suffix)
        ]
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    states = read("P", "_risk_factors.csv")
    ids = [str(i) for i in range(10)]
    assert [row["scenario_id"] for row in states] == ids
    assert {row["calib_date"] for row in states} == {day}
    for method in ("direct", "indirect"):
        (zero,) = read("AC0", f"_{method}.csv")
        one = read("AC1", f"_{method}.csv")
        assert [row["scenario_id"] for row in one] == ids
        for row in [zero, *one]:
            assert row["calib_date"] == day
            draws = [float(v) for key, v in row.items() if re.fullmatch(r"r\d+", key)]
            assert len(draws) == 100 and np.isfinite(draws).all()


def test_python_notebook(tmp_path):
    path = EXAMPLES / "python" / "how_to_openIRM.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    subprocess.run(
        [sys.executable, "-"], input=code, text=True, cwd=tmp_path, check=True
    )
    check_outputs(tmp_path, "2022-10-05")


@pytest.mark.skipif(not shutil.which("Rscript"), reason="Rscript is optional")
def test_r_markdown(tmp_path):
    path = EXAMPLES / "R" / "how_to_openIRM.Rmd"
    source = path.read_text(encoding="utf-8")
    chunks = re.findall(
        r"^```\{r [^}]*\}\n(.*?)^```$", source, re.MULTILINE | re.DOTALL
    )
    directory = tmp_path / "R example"
    directory.mkdir()
    subprocess.run(
        ["Rscript", "--vanilla", "-"],
        input="\n".join(chunks),
        text=True,
        cwd=directory,
        env={**os.environ, "OPENIRM_PYTHON": sys.executable},
        check=True,
    )
    check_outputs(directory, "2022-10-15")
