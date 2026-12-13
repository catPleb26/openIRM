"""Selectable trajectories and ordered batch reduction for P, AC0 and AC1."""

import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .diagnostics import Diagnostics

TRACE_GROUPS = {
    "balance_sheet": (
        "assets",
        "stock",
        "bonds",
        "cash",
        "loans",
        "bridge",
        "free",
        "equity",
        "reserve",
        "own_funds",
        "gamma",
        "psi",
        "balance_error",
    ),
    "accounts": (
        "lives",
        "entrants",
        "guaranteed",
        "bonus",
        "declared",
        "premium",
        "guaranteed_exits",
    ),
    "investments": (
        "invested",
        "liquid",
        "restricted",
        "protected_stock",
        "stock_plus",
        "bond_plus",
        "allocation",
        "stock_before_sale",
        "stock_sold",
        "shares_bought",
        "shares_sold",
        "bonds_bought",
        "bonds_issued",
        "bond_purchase",
        "redeemed",
        "stock_gain",
        "bond_gain",
        "stock_return",
        "bond_return",
        "portfolio_return",
        "market_gain",
        "discounted_gain",
        "debt_gain",
        "surplus",
    ),
    "disbursements": (
        "death",
        "surrender",
        "maturity",
        "benefits",
        "repayment",
        "new_loan",
        "contribution",
    ),
    "market": ("x", "y", "rate", "stock_price", "discount", "integrated_rate"),
}


def trace_fields(trace, term):
    """Expand named groups. True selects scalar fields without the maturity ladder."""
    scalar = tuple(key for group in TRACE_GROUPS.values() for key in group)
    if trace is True:
        return scalar
    if trace is False:
        return ()
    ladder = tuple(
        f"{name}_{j}"
        for name, width in (
            ("bond_price", term),
            ("held_face", term - 1),
            ("issued_face", term - 1),
        )
        for j in range(1, width + 1)
    )
    groups = {**TRACE_GROUPS, "ladder": ladder, "all": scalar + ladder}
    names = trace.split(",") if isinstance(trace, str) else trace
    selected = {}
    for raw in names:
        key = raw.strip()
        if key in groups:
            selected.update(dict.fromkeys(groups[key]))
        elif key in scalar or key in ladder:
            selected[key] = None
        else:
            raise ValueError(f"Unknown trace field or group {key!r}")
    return tuple(selected)


@dataclass(frozen=True)
class Reporting:
    """Optional file output and progress events for the simulation entry points."""

    trace: bool | str | tuple = False
    mean_only: bool = False
    diagnostics: bool = False
    cohorts: tuple = ()
    progress: Callable | None = None

    def __post_init__(self):
        if not isinstance(self.trace, (bool, str)):
            object.__setattr__(self, "trace", tuple(self.trace))
        object.__setattr__(self, "cohorts", tuple(self.cohorts))
        if self.mean_only and not (self.trace or self.cohorts):
            raise ValueError("mean_only requires trace fields or cohorts")
        if self.progress is not None and not callable(self.progress):
            raise TypeError("progress must be callable")

    @property
    def saves_files(self):
        return bool(self.trace or self.cohorts or self.diagnostics)

    def track(self, results, stage, day, total, *, batches=False, initial=0):
        """Notify on the consuming thread in input order, including failures."""
        if self.progress is None:
            yield from results
            return
        started = perf_counter()
        done = initial

        def emit(event, **details):
            self.progress(
                {
                    "stage": stage,
                    "day": str(day),
                    "event": event,
                    "unit": "paths" if batches else "rows",
                    "completed": int(done),
                    "total": int(total),
                    "elapsed_seconds": perf_counter() - started,
                    **details,
                }
            )

        emit("resume" if initial else "start")
        try:
            for result in results:
                yield result
                done += result.size if batches else 1
                emit("progress")
        except Exception as exc:
            emit("error", error=str(exc))
            raise
        emit("complete")

    def options(self):
        return {
            "trace": self.trace,
            "mean_only": self.mean_only,
            "diagnostics": self.diagnostics,
            "cohorts": self.cohorts,
        }


class Analysis:
    """One collector per valuation. Keep path counts for unequal last batches."""

    def __init__(self, reporting=Reporting(diagnostics=True)):
        self.reporting = reporting
        self.paths = 0
        self.means = {}
        self.diagnostics: Diagnostics | None = None
        self._parts = {}

    def start(self):
        if self.paths:
            raise ValueError("Use a fresh Analysis per valuation")

    def add(self, result, size):
        if result.diagnostics is not None:
            self.diagnostics = (
                self.diagnostics.merge(result.diagnostics)
                if self.diagnostics
                else result.diagnostics
            )
        for key, values in (result.trace or {}).items():
            if self.reporting.mean_only:
                mean = values
            else:
                self._parts.setdefault(key, []).append(values)
                mean = values.mean(axis=1)
            if self.paths:
                self.means[key] += (mean - self.means[key]) * (
                    size / (self.paths + size)
                )
            else:
                self.means[key] = mean.copy()
        self.paths += size

    @property
    def trace(self):
        return {
            k: v[0] if len(v) == 1 else np.concatenate(v, axis=1)
            for k, v in self._parts.items()
        }

    def save(self, prefix, stage, day, dt, scheme, row=None, scenario_id=None):
        """Write each artifact atomically. Use a distinct prefix per conditional row."""
        files = []
        root = Path(prefix).parent
        with tempfile.TemporaryDirectory(dir=root) as directory:
            if self.means:
                path = Path(f"{prefix}_trace.npz")
                temp = Path(directory) / path.name
                steps = len(next(iter(self.means.values())))
                arrays = {"time": int(stage == "AC1") + dt * np.arange(1, steps + 1)}
                arrays.update({f"mean_{k}": v for k, v in self.means.items()})
                arrays.update(self.trace)
                np.savez_compressed(temp, **arrays)
                temp.replace(path)
                files.append(path)
            if self.diagnostics:
                path = Path(f"{prefix}_diagnostics.json")
                temp = Path(directory) / path.name
                data = {
                    "day": str(day),
                    "stage": stage,
                    "row": row,
                    "scenario_id": str(scenario_id)
                    if scenario_id is not None
                    else None,
                    "dt": dt,
                    "scheme": scheme,
                    **self.diagnostics.to_dict(),
                }
                temp.write_text(
                    json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                temp.replace(path)
                files.append(path)
        return files
