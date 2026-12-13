"""Interrupt file runs, then compare them with independent uninterrupted runs."""

import csv
import hashlib
import json
import sqlite3
import sys
from dataclasses import replace
from shutil import copyfile

import numpy as np
import pytest

from openirm import (
    AC0_simulation,
    Model,
    Parameters,
    Reporting,
    Valuation,
    __version__,
    compute_SCR,
    generateData_openIRM,
    load_metadata,
    p_simulation,
    process_pool,
    q_simulation,
)
from openirm.__main__ import main
from openirm.api import _read_rows
from openirm.inputs import DATA
from openirm.market import CALIBRATIONS

DAY = "2022-10-15"
SHORT = Parameters(
    dt=0.5,
    bond_years=2,
    portfolio_size=100,
    entry_min=60,
    entry_max=62,
    entry_mean=61,
    exit_min=63,
    exit_max=66,
    exit_mean=65,
    ac0_years=6,
    q_years=6,
)
REPORTS = Reporting(trace="stock,assets", diagnostics=True, cohorts=(0,))


class StopRun(Exception):
    pass


def interrupt(stage, after):
    def callback(event):
        if (
            event["stage"] == stage
            and event["event"] == "progress"
            and event["completed"] == after
        ):
            raise StopRun

    return callback


def metadata(root, name):
    return json.loads((root / f"{name}_metadata.json").read_text())


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare(root):
    left, right = metadata(root, "whole"), metadata(root, "split")
    assert left["experiment_id"] == right["experiment_id"]
    assert left["run_id"] != right["run_id"]
    assert left["status"] == right["status"] == "complete"
    assert left["units"] == right["units"]
    assert len(right["attempts"]) == 2 and right["attempts"][1]["resume"]
    assert not list(root.glob("*_checkpoint.sqlite3"))
    assert len(left["outputs"]) == len(right["outputs"]) > 0
    for name, digest in left["outputs"].items():
        other = name.replace("whole", "split", 1)
        assert digest == right["outputs"][other]
        assert hashlib.sha256((root / other).read_bytes()).hexdigest() == digest
        assert (root / name).read_bytes() == (root / other).read_bytes()


@pytest.mark.parametrize("stage", ["P", "AC0"])
def test_resume_batches(tmp_path, stage, monkeypatch):
    run = p_simulation if stage == "P" else AC0_simulation
    options = {"parameters": SHORT, "output_path": tmp_path}
    run(DAY, 2051, output_filename="whole", reporting=REPORTS, **options)
    with pytest.raises(StopRun):
        run(
            DAY,
            2051,
            output_filename="split",
            reporting=replace(REPORTS, progress=interrupt(stage, 2048)),
            **options,
        )
    assert metadata(tmp_path, "split")["units"] == {stage: 1}
    from openirm import simulation

    original = simulation.scenarios
    sizes = []

    def record(market, rng, n, *args, **kwargs):
        sizes.append(n)
        return original(market, rng, n, *args, **kwargs)

    monkeypatch.setattr(simulation, "scenarios", record)
    events = []
    paths = run(
        DAY,
        2051,
        output_filename="split",
        n_workers=2,
        resume=True,
        reporting=replace(REPORTS, progress=events.append),
        **options,
    )
    assert sizes == [3]
    assert events[0]["event"] == "resume" and events[0]["completed"] == 2048
    if stage == "P":
        assert [int(r["scenario_id"]) for r in read(paths)] == list(range(2051))
    compare(tmp_path)


@pytest.fixture
def physical(tmp_path):
    return p_simulation(
        DAY, 3, parameters=SHORT, output_filename="source", output_path=tmp_path
    )


def test_id_order_filter_and_legacy(physical, tmp_path):
    rows = read(physical)
    assert [r["scenario_id"] for r in rows] == ["0", "1", "2"]
    for i, r in enumerate(rows):
        r["n_inner"] = i + 3

    def calculate(entries):
        file = tmp_path / "input.csv"
        write(file, entries)
        result = q_simulation("direct", file, output_path=tmp_path, n_workers=2)
        return {
            r["scenario_id"]: [float(r[f"r{j + 1}"]) for j in range(int(r["n_inner"]))]
            for r in read(result)
        }

    baseline = calculate(rows)
    assert baseline == calculate(rows[::-1])
    assert calculate([rows[2]]) == {"2": baseline["2"]}
    legacy = [{k: v for k, v in r.items() if k != "scenario_id"} for r in rows]
    assert baseline == calculate(legacy)
    rows[1]["scenario_id"] = "custom-A"
    named = calculate(rows)
    assert named == calculate(rows[::-1])
    assert named["custom-A"] != baseline["1"]
    model = Model.load(DAY, SHORT)
    v = model.at_one(rows[1], model.business()[1])
    np.testing.assert_array_equal(named["custom-A"], v.sample(4)["direct"])


@pytest.mark.parametrize("bad", ["0", "", " 1", "01", "4294967296"])
def test_bad_ids(physical, bad):
    rows = read(physical)
    rows[1]["scenario_id"] = bad
    write(physical, rows)
    with pytest.raises(ValueError, match="scenario_id"):
        _read_rows(physical, 4)


@pytest.mark.parametrize("policy", ["periodic", "every_row", "final_only"])
def test_conditional_recovery(physical, tmp_path, monkeypatch, policy):
    rows = read(physical)[::-1]
    for i, r in enumerate(rows):
        r["anzsim_total"] = i + 3
    write(physical, rows)
    options = {"output_path": tmp_path, "save_policy": policy, "checkpoint_interval": 2}
    q_simulation(
        "both", physical, output_filename="whole", reporting=REPORTS, **options
    )
    with pytest.raises(StopRun):
        q_simulation(
            "both",
            physical,
            output_filename="split",
            reporting=replace(REPORTS, progress=interrupt("AC1", 2)),
            **options,
        )
    meta = metadata(tmp_path, "split")
    assert meta["units"] == {"AC1": 2} and meta["status"] == "interrupted"
    assert meta["specification"]["scenario_ids"] == ["2", "1", "0"]
    assert meta["specification"]["counts"]["inner"] == [3, 4, 5]
    assert (tmp_path / "split_direct.csv").exists() == (policy != "final_only")
    # Simulate a failure between publication of the two CSV snapshots.
    (tmp_path / "split_indirect.csv").write_text("truncated")
    original = Model.at_one
    ids = []

    def track(self, row, book):
        ids.append(row["scenario_id"])
        return original(self, row, book)

    monkeypatch.setattr(Model, "at_one", track)
    paths = q_simulation(
        "both",
        physical,
        output_filename="split",
        reporting=REPORTS,
        n_workers=2,
        resume=True,
        **options,
    )
    assert ids == ["0"]
    compare(tmp_path)
    assert (
        json.loads((tmp_path / "split_row0_diagnostics.json").read_text())[
            "scenario_id"
        ]
        == "2"
    )
    assert (
        q_simulation(
            "both",
            physical,
            output_path=tmp_path,
            output_filename="split",
            reporting=REPORTS,
            resume=True,
        )
        == paths
    )
    assert ids == ["0"]


def test_nested_recovery(tmp_path, monkeypatch):
    options = {"parameters": SHORT, "output_path": tmp_path}
    reports = replace(REPORTS, mean_only=True)
    expected = compute_SCR(
        DAY, 3, 4, 6, output_filename="whole", reporting=reports, **options
    )
    with pytest.raises(StopRun):
        compute_SCR(
            DAY,
            3,
            4,
            6,
            output_filename="split",
            reporting=replace(reports, progress=interrupt("AC1", 1)),
            **options,
        )
    assert metadata(tmp_path, "split")["units"] == {"P": 1, "AC0": 1, "AC1": 1}
    original = Valuation.run
    ids = []

    def track(self, *args, **kwargs):
        ids.append(self.scenario_id)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Valuation, "run", track)
    for _ in range(2):
        result = compute_SCR(
            DAY,
            3,
            4,
            6,
            output_filename="split",
            reporting=reports,
            n_workers=2,
            resume=True,
            **options,
        )
        assert result == expected
    assert sorted(ids) == [1, 2]
    compare(tmp_path)
    assert metadata(tmp_path, "split")["scr"] == expected


def test_process_resume_changes_schedule_and_backend(physical, tmp_path):
    rows = read(physical)[::-1]
    rows[1]["scenario_id"] = "custom"
    for row, size in zip(rows, (5, 2051, 2049), strict=True):
        row["n_inner"] = size
    write(physical, rows)
    options = {"output_path": tmp_path, "save_policy": "every_row", "seed": 21}
    q_simulation(
        "both", physical, output_filename="whole", reporting=REPORTS, **options
    )
    with pytest.raises(StopRun):
        q_simulation(
            "both",
            physical,
            output_filename="split",
            reporting=replace(REPORTS, progress=interrupt("AC1", 1)),
            **options,
        )
    # The two remaining rows now fit into a single queue of four batch tasks.
    with process_pool(3) as pool:
        q_simulation(
            "both",
            physical,
            output_filename="split",
            reporting=REPORTS,
            backend=pool,
            resume=True,
            **options,
        )
    compare(tmp_path)
    attempts = metadata(tmp_path, "split")["attempts"]
    assert [(a["backend"], a["workers"]) for a in attempts] == [
        ("serial", 1),
        ("process", 3),
    ]


def test_process_scr_interrupt_then_serial_resume(tmp_path):
    args = (DAY, 3, 5, 2051)
    opts = {"parameters": SHORT, "output_path": tmp_path, "seed": 3}
    reports = replace(REPORTS, mean_only=True)
    expected = compute_SCR(*args, output_filename="whole", reporting=reports, **opts)
    with pytest.raises(StopRun):
        compute_SCR(
            *args,
            output_filename="split",
            backend="process",
            n_workers=2,
            reporting=replace(reports, progress=interrupt("AC1", 1)),
            **opts,
        )
    assert metadata(tmp_path, "split")["units"] == {"AC0": 2, "P": 1, "AC1": 1}
    actual = compute_SCR(
        *args, output_filename="split", reporting=reports, resume=True, **opts
    )
    assert actual == expected
    compare(tmp_path)


def test_provenance_and_conflicts(physical, tmp_path):
    settings = {"output_path": tmp_path, "output_filename": "run", "n_inner": 3}
    with pytest.raises(StopRun):
        q_simulation(
            "direct",
            physical,
            reporting=Reporting(progress=interrupt("AC1", 1)),
            **settings,
        )
    meta = metadata(tmp_path, "run")
    spec = meta["specification"]
    assert (
        spec["inputs"]["p_csv_sha256"]
        == hashlib.sha256(physical.read_bytes()).hexdigest()
    )
    assert spec["software"]["openirm"] == __version__
    assert spec["software"]["numpy"] == np.__version__
    assert spec["parameters"]["portfolio_size"] == 100
    assert spec["streams"]["batch_size"] == 2048
    for override in (
        {"seed": 2},
        {"n_inner": 4},
        {"discretization_scheme": "euler"},
        {"reporting": REPORTS},
        {"parameters": replace(SHORT, q_years=7)},
    ):
        with pytest.raises(ValueError, match="conflicts"):
            q_simulation("direct", physical, resume=True, **(settings | override))
    with pytest.raises(ValueError, match="conflicts"):
        q_simulation("both", physical, resume=True, **settings)
    with pytest.raises(ValueError, match="Unfinished"):
        q_simulation("direct", physical, **settings)
    rows = read(physical)
    write(physical, rows[::-1])
    with pytest.raises(ValueError, match="conflicts"):
        q_simulation("direct", physical, resume=True, **settings)
    assert metadata(tmp_path, "run") == meta
    write(physical, rows)
    path = q_simulation("direct", physical, resume=True, **settings)
    path.write_text("changed")
    with pytest.raises(ValueError, match="modified"):
        q_simulation("direct", physical, resume=True, **settings)


def test_corrupt_checkpoint(physical, tmp_path):
    opts = {"output_path": tmp_path, "output_filename": "audit", "n_inner": 4}
    with pytest.raises(StopRun):
        q_simulation(
            "direct",
            physical,
            reporting=Reporting(progress=interrupt("AC1", 1)),
            **opts,
        )
    with sqlite3.connect(tmp_path / "audit_checkpoint.sqlite3") as db:
        db.execute("UPDATE units SET payload=x'01'")
    db.close()
    with pytest.raises(ValueError, match="Corrupt AC1 checkpoint"):
        q_simulation("direct", physical, resume=True, **opts)


@pytest.mark.parametrize("workers", [[], ["--backend", "process", "--n-workers", "2"]])
def test_cli_resume_and_missing_state(physical, tmp_path, monkeypatch, workers):
    with pytest.raises(ValueError, match="output_filename"):
        q_simulation("direct", physical, output_path=tmp_path, resume=True)
    with pytest.raises(ValueError, match="metadata"):
        q_simulation(
            "direct",
            physical,
            output_path=tmp_path,
            output_filename="absent",
            resume=True,
        )
    with pytest.raises(StopRun):
        q_simulation(
            "direct",
            physical,
            n_inner=4,
            output_path=tmp_path,
            output_filename="cli",
            reporting=Reporting(progress=interrupt("AC1", 1)),
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openirm",
            "inner_simulation",
            "--ac-method",
            "direct",
            "--p-sim-results-file",
            str(physical),
            "--n-inner",
            "4",
            "--output-path",
            str(tmp_path),
            "--output-filename",
            "cli",
            "--resume",
            *workers,
        ],
    )
    main()
    assert len(read(tmp_path / "cli_direct.csv")) == 3
    assert metadata(tmp_path, "cli")["status"] == "complete"
    assert metadata(tmp_path, "cli")["attempts"][-1]["backend"] == (
        "process" if workers else "serial"
    )


def test_batch_resume(tmp_path):
    dates = tmp_path / "dates.txt"
    dates.write_text("2022-10-15\n2022-10-16\n")
    args = (tmp_path, dates, 1, 2, 3)
    options = {"output_filename": "study", "parameters": SHORT}
    with pytest.raises(StopRun):
        generateData_openIRM(
            *args, reporting=Reporting(progress=interrupt("AC1", 1)), **options
        )
    runs = generateData_openIRM(*args, resume=True, **options)
    assert len(runs) == 2 and all(path.exists() for run in runs for path in run)
    assert len(metadata(tmp_path / "p_sim", "study_0_2022-10-15")["attempts"]) == 1
    dates.write_text("2022-10-16\n")
    with pytest.raises(ValueError, match="batch metadata"):
        generateData_openIRM(*args, resume=True, **options)


def test_external_inputs_and_manifest(tmp_path):

    for name in (*CALIBRATIONS["Sim"], "stock_params.csv"):
        copyfile(DATA / name, tmp_path / name)
    options = {
        "output_path": tmp_path,
        "output_filename": "run",
        "market_inputs": tmp_path,
        "parameters": SHORT,
    }
    AC0_simulation(DAY, 4, **options)
    path = tmp_path / "run_metadata.json"
    assert load_metadata(path, verify_outputs=True)["units"] == {"AC0": 1}
    (tmp_path / "stock_params.csv").write_text("drift,vola\n0.07,0.27\n")
    with pytest.raises(ValueError, match="conflicts"):
        AC0_simulation(DAY, 4, resume=True, **options)
    data = json.loads(path.read_text())
    data["outputs"] = {}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        load_metadata(path, verify_outputs=True)
