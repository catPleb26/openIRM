"""File-based simulation entry points and nested SCR estimation."""

import csv
import json
import tempfile
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import load_parameters
from .inputs import DATA, parse_day
from .simulation import Model, ordered_map, positive_int


def _methods(method):
    if method == "both":
        return ("direct", "indirect")
    if method in ("direct", "indirect"):
        return (method,)
    raise ValueError("AC_method must be direct, indirect or both")


def _prefix(output_path, output_filename, default):
    root = Path(output_path)
    root.mkdir(exist_ok=True, parents=True)
    name = output_filename or f"{default}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if Path(name).name != str(name):
        raise ValueError("Provide a filename stem and use output_path for directories")
    return root / name


@contextmanager
def _atomic_csv(path):
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        temp = Path(stage) / path.name
        with temp.open("w", encoding="utf-8", newline="") as handle:
            yield csv.writer(handle)
        temp.replace(path)


def _save(prefix, methods, rows, results, width):
    files = []
    with ExitStack() as stack:
        for method in methods:
            path = Path(f"{prefix}_{method}.csv")
            writer = stack.enter_context(_atomic_csv(path))
            writer.writerow([*rows[0], *(f"r{i + 1}" for i in range(width))])
            for row, values in zip(rows, results, strict=True):
                data = values[method]
                writer.writerow([*row.values(), *data, *([""] * (width - len(data)))])
            files.append(path)
    return files if len(files) > 1 else files[0]


def p_simulation(
    trading_day,
    n_outer,
    *,
    n_workers=1,
    output_path="results",
    seed=42,
    output_filename=None,
    discretization_scheme="exact",
    dt=None,
    parameters=None,
    market_inputs=DATA,
):
    """Project one physical year and save sufficient state for q_simulation."""
    p = load_parameters(parameters, stage="p", dt=dt)
    model = Model.load(trading_day, p, market_inputs)
    prefix = _prefix(output_path, output_filename, f"{model.day}_P")
    path = Path(f"{prefix}_risk_factors.csv")
    with _atomic_csv(path) as writer:
        for i, row in enumerate(
            model.outer(
                n_outer, seed=seed, scheme=discretization_scheme, workers=n_workers
            )
        ):
            if i == 0:
                writer.writerow(row)
            writer.writerow(row.values())
    return path


def AC0_simulation(
    trading_day,
    n_outer,
    AC_method="both",
    *,
    n_workers=1,
    output_path="results",
    seed=42,
    output_filename=None,
    discretization_scheme="exact",
    dt=None,
    parameters=None,
    market_inputs=DATA,
):
    """Value today's in-force business and write one row of Q realizations."""
    methods = _methods(AC_method)
    p = load_parameters(parameters, stage="ac0", dt=dt)
    model = Model.load(trading_day, p, market_inputs)
    result = model.at_zero().sample(
        n_outer,
        seed=seed,
        workers=n_workers,
        method=AC_method,
        scheme=discretization_scheme,
    )
    prefix = _prefix(output_path, output_filename, f"{model.day}_AC0")
    row = {"calib_date": model.day.isoformat(), **model.ratios}
    return _save(prefix, methods, [row], [result], n_outer)


def _read_rows(path, n_inner):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields):
            raise ValueError("Duplicate column name")
        rows = list(reader)
    if not rows:
        raise ValueError("No P scenarios in input")
    counts = set(fields).intersection(("n_inner", "n_sim", "anzsim_total"))
    if len(counts) > 1:
        raise ValueError("Multiple simulation count columns")
    count = next(iter(counts), None)
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("Invalid CSV row length")
        if "credit_default_rf" in row:
            if "credit_default_risk_factor" in row:
                raise ValueError("Duplicate credit default factors")
            row["credit_default_risk_factor"] = row.pop("credit_default_rf")
        day = row["calib_date"]
        if "." in day:
            day = datetime.strptime(day, "%d.%m.%Y").date().isoformat()
        row["calib_date"] = parse_day(day).isoformat()
        size = float(row[count]) if count else positive_int(n_inner)
        if int(size) != size:
            raise ValueError("Inner sample size must be an integer")
        row["anzsim_total"] = positive_int(int(size))
    if len({r["calib_date"] for r in rows}) != 1:
        raise ValueError("Use one trading day per P file")
    return rows


def q_simulation(
    AC_method,
    p_sim_results_file,
    *,
    n_workers=1,
    output_path="results",
    seed=42,
    n_inner=1000,
    output_filename=None,
    save_policy="periodic",
    checkpoint_interval=25,
    discretization_scheme="exact",
    dt=None,
    parameters=None,
    market_inputs=DATA,
    legacy_source=None,
):
    """Revalue each shocked P state. A count column overrides n_inner."""
    methods = _methods(AC_method)
    if save_policy not in ("periodic", "every_row", "final_only"):
        raise ValueError("Invalid save policy")
    positive_int(checkpoint_interval)
    rows = _read_rows(p_sim_results_file, n_inner)
    first = rows[0]
    recorded = first.get("model_parameters")
    if any(row.get("model_parameters") != recorded for row in rows):
        raise ValueError("Use one model configuration per P file")
    if recorded:
        settings = json.loads(recorded)
        if not isinstance(settings, dict):
            raise ValueError("Expected a JSON object in model_parameters")
        base = load_parameters(settings)
    else:
        base = load_parameters(dt=float(first.get("projection_dt", 0.25)))
    p = load_parameters(parameters, stage="q", dt=dt, base=base)
    if "technical_reserve_1y" in first:
        for name, value in vars(base).items():
            if (
                name not in ("ac0_target", "ac0_years", "q_target", "q_years")
                and getattr(p, name) != value
            ):
                raise ValueError(f"{name} conflicts with the P configuration")
    model = Model.load(first["calib_date"], p, market_inputs)
    book = (
        model.business()[1]
        if "technical_reserve_1y" in first
        else model.legacy_book(legacy_source)
    )
    prefix = _prefix(output_path, output_filename, f"{model.day}_AC1")
    width = max(r["anzsim_total"] for r in rows)

    def simulate(item):
        j, row = item
        valuation = model.at_one(row, book)
        return valuation.sample(
            row["anzsim_total"],
            method=AC_method,
            seed=seed,
            scheme=discretization_scheme,
            row=j,
        )

    results = []
    for result in ordered_map(simulate, enumerate(rows), n_workers):
        results.append(result)
        done = len(results)
        if (
            done == len(rows)
            or save_policy == "every_row"
            or (save_policy == "periodic" and done % checkpoint_interval == 0)
        ):
            paths = _save(prefix, methods, rows[:done], results, width)
    return paths


def scr_from_samples(ac0, ac1, discount):
    """Empirical 99.5% VaR of discounted one-year losses (eqs. 73–74)."""
    losses = np.mean(ac0) - discount * np.asarray(ac1, dtype=float)
    if losses.ndim != 1 or not losses.size or not np.isfinite(losses).all():
        raise ValueError("Expected finite conditional AC1 means")
    return float(np.quantile(losses, 0.995, method="inverted_cdf"))


def generateData_openIRM(
    results_path,
    dates_file,
    n_workers,
    n_outer,
    n_inner,
    discretization_scheme="exact",
    *,
    seed=42,
    dt=None,
    parameters=None,
    market_inputs=DATA,
):
    """Run P and both Q methods for each non-comment date in the input file."""
    root = Path(results_path)
    lines = Path(dates_file).read_text(encoding="utf-8-sig").splitlines()
    days = [
        parse_day(s.strip())
        for s in lines
        if s.strip() and not s.lstrip().startswith("%")
    ]
    positive_int(n_inner)
    options = {
        "n_workers": n_workers,
        "seed": seed,
        "parameters": load_parameters(parameters, stage="p", dt=dt),
        "market_inputs": market_inputs,
        "discretization_scheme": discretization_scheme,
    }
    files = []
    for day in days:
        path = p_simulation(day, n_outer, output_path=root / "p_sim", **options)
        with _atomic_csv(path) as writer, path.open(newline="") as f:
            reader = csv.reader(f)
            writer.writerow([*next(reader), "n_sim"])
            for row in reader:
                writer.writerow([*row, n_inner])

        outputs = q_simulation("both", path, output_path=root / "q_sim", **options)
        files.append((path, *outputs))
    return files


def compute_SCR(
    trading_day,
    n_outer,
    n_inner,
    n_AC0,
    AC_method="both",
    *,
    n_workers=1,
    seed=42,
    discretization_scheme="exact",
    dt=None,
    parameters=None,
    market_inputs=DATA,
    output_path=None,
    output_filename=None,
):
    """Compute nested SCR. Supply output_path to save P, AC0 and AC1 draws."""
    if output_filename and output_path is None:
        raise ValueError("Supply output_path to save SCR simulation files")
    methods = _methods(AC_method)
    positive_int(n_inner)
    p = load_parameters(parameters, stage="scr", dt=dt)
    model = Model.load(trading_day, p, market_inputs)
    options = {"method": AC_method, "seed": seed, "scheme": discretization_scheme}
    initial = model.at_zero().sample(n_AC0, workers=n_workers, **options)
    book = model.business()[1]

    def conditional(item):
        j, row = item
        samples = model.at_one(row, book).sample(n_inner, row=j, **options)
        if output_path is None:
            return None, {k: v.mean() for k, v in samples.items()}
        return row, samples

    rows = model.outer(n_outer, seed=seed, scheme=discretization_scheme)
    means = []
    with ExitStack() as stack:
        if output_path is not None:
            prefix = _prefix(output_path, output_filename, f"{model.day}_SCR")
            metadata = {"calib_date": model.day.isoformat(), **model.ratios}
            _save(f"{prefix}_AC0", methods, [metadata], [initial], n_AC0)
            outer = stack.enter_context(_atomic_csv(Path(f"{prefix}_risk_factors.csv")))
            inner = {
                k: stack.enter_context(_atomic_csv(Path(f"{prefix}_AC1_{k}.csv")))
                for k in methods
            }
        for row, samples in ordered_map(conditional, enumerate(rows), n_workers):
            if row is not None:
                row["anzsim_total"] = n_inner
                if not means:
                    outer.writerow(row)
                    for writer in inner.values():
                        writer.writerow([*row, *(f"r{i + 1}" for i in range(n_inner))])
                outer.writerow(row.values())
                for k, writer in inner.items():
                    writer.writerow([*row.values(), *samples[k]])
                samples = {k: v.mean() for k, v in samples.items()}
            means.append(samples)
    return {
        k: scr_from_samples(initial[k], [r[k] for r in means], model.market.bond(0, 1))
        for k in methods
    }
