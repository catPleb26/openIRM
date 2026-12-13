"""File-based simulation entry points and nested SCR estimation."""

import csv
import json
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import datetime
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np

from .config import load_parameters
from .experiment import (
    BATCH_SIZE,
    Batch,
    experiment,
    scenario_stream,
    specification,
    write_json,
)
from .history import as_history, projection_base
from .inputs import DATA, parse_day
from .parallel import execution, positive_int
from .reporting import Analysis, Reporting
from .simulation import Model, batches, collect_samples

_NO_REPORTS = Reporting()


def _methods(method):
    if method == "both":
        return ("direct", "indirect")
    if method in ("direct", "indirect"):
        return (method,)
    raise ValueError("AC_method must be direct, indirect or both")


def _prefix(output_path, output_filename, default, resume):
    if resume and not output_filename:
        raise ValueError("Supply the original output_filename to resume")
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


def _paths(prefix, methods):
    paths = [Path(f"{prefix}_{method}.csv") for method in methods]
    return paths if len(paths) > 1 else paths[0]


def _save(prefix, methods, rows, results, width):
    with ExitStack() as stack:
        for method in methods:
            path = Path(f"{prefix}_{method}.csv")
            writer = stack.enter_context(_atomic_csv(path))
            writer.writerow([*rows[0], *(f"r{i + 1}" for i in range(width))])
            for row, values in zip(rows, results, strict=True):
                data = values[method]
                writer.writerow([*row.values(), *data, *([""] * (width - len(data)))])
    return _paths(prefix, methods)


def p_simulation(
    trading_day,
    n_outer,
    *,
    n_workers=1,
    backend="thread",
    output_path="results",
    seed=42,
    output_filename=None,
    discretization_scheme="exact",
    dt=None,
    parameters=None,
    market_inputs=DATA,
    history_inputs=None,
    reporting=_NO_REPORTS,
    resume=False,
    n_inner=None,
):
    """Project one physical year and save sufficient state for q_simulation."""
    history_inputs = as_history(history_inputs)
    p = load_parameters(
        parameters, stage="p", dt=dt, base=projection_base(history_inputs)
    )
    model = Model.load(trading_day, p, market_inputs, history_inputs=history_inputs)
    prefix = _prefix(output_path, output_filename, f"{model.day}_P", resume)
    counts = {"outer": positive_int(n_outer)}
    if n_inner is not None:
        counts["inner"] = positive_int(n_inner)
    spec = specification(
        model, "P", seed, discretization_scheme, (), counts, market_inputs, reporting
    )
    path = Path(f"{prefix}_risk_factors.csv")
    with (
        execution(n_workers, backend) as pool,
        experiment(prefix, spec, pool, resume) as run,
    ):
        if run.complete:
            return path
        analysis = Analysis(reporting)
        with _atomic_csv(path) as writer:
            rows = model.outer(
                n_outer,
                seed=seed,
                scheme=discretization_scheme,
                backend=pool,
                analysis=analysis,
                _checkpoint=run,
            )
            for i, row in enumerate(rows):
                if n_inner is not None:
                    row["n_sim"] = n_inner
                if i == 0:
                    writer.writerow(row)
                writer.writerow(row.values())
        if reporting.saves_files:
            run.record(
                analysis.save(prefix, "P", model.day, p.dt, discretization_scheme)
            )
        run.record(path)
    return path


def AC0_simulation(
    trading_day,
    n_outer,
    AC_method="both",
    *,
    n_workers=1,
    backend="thread",
    output_path="results",
    seed=42,
    output_filename=None,
    discretization_scheme="exact",
    dt=None,
    parameters=None,
    market_inputs=DATA,
    history_inputs=None,
    reporting=_NO_REPORTS,
    resume=False,
):
    """Value today's in-force business and write one row of Q realizations."""
    methods = _methods(AC_method)
    history_inputs = as_history(history_inputs)
    p = load_parameters(
        parameters, stage="ac0", dt=dt, base=projection_base(history_inputs)
    )
    model = Model.load(trading_day, p, market_inputs, history_inputs=history_inputs)
    prefix = _prefix(output_path, output_filename, f"{model.day}_AC0", resume)
    spec = specification(
        model,
        "AC0",
        seed,
        discretization_scheme,
        methods,
        {"ac0": positive_int(n_outer)},
        market_inputs,
        reporting,
    )
    with (
        execution(n_workers, backend) as pool,
        experiment(prefix, spec, pool, resume) as run,
    ):
        if run.complete:
            return _paths(prefix, methods)
        analysis = Analysis(reporting)
        result = model.at_zero().sample(
            n_outer,
            analysis=analysis,
            seed=seed,
            backend=pool,
            method=AC_method,
            scheme=discretization_scheme,
            _checkpoint=run,
        )
        if reporting.saves_files:
            run.record(
                analysis.save(prefix, "AC0", model.day, p.dt, discretization_scheme)
            )
        row = {"calib_date": model.day.isoformat(), **model.ratios}
        paths = _save(prefix, methods, [row], [result], n_outer)
        run.record(paths)
    return paths


def _read_rows(path, n_inner, history=None):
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
    identifiers = set()
    for i, row in enumerate(rows):
        if None in row or None in row.values():
            raise ValueError("Invalid CSV row length")
        identifier = row.setdefault("scenario_id", str(i))
        key = scenario_stream(identifier)
        if key in identifiers:
            raise ValueError(f"Duplicate scenario_id {identifier}")
        identifiers.add(key)
        if "credit_default_rf" in row:
            if "credit_default_risk_factor" in row:
                raise ValueError("Duplicate credit default factors")
            row["credit_default_risk_factor"] = row.pop("credit_default_rf")
        day = row["calib_date"]
        if "." in day:
            day = datetime.strptime(day, "%d.%m.%Y").date().isoformat()
        row["calib_date"] = parse_day(day, history).isoformat()
        size = float(row[count]) if count else positive_int(n_inner)
        if int(size) != size:
            raise ValueError("Inner sample size must be an integer")
        row["anzsim_total"] = positive_int(int(size))
    if len({r["calib_date"] for r in rows}) != 1:
        raise ValueError("Use one trading day per P file")
    return rows


def _conditional(item, *, model, book, reporting, options, means_only):
    """Run an entire conditional law without starting any child executors."""
    j, row = item
    analysis = Analysis(reporting) if reporting.saves_files else None
    samples = model.at_one(row, book).sample(
        row["anzsim_total"], analysis=analysis, **options
    )
    if means_only:
        samples = {k: v.mean() for k, v in samples.items()}
    return j, row, samples, analysis


def _inner_batch(task, **options):
    valuation, spec = task
    return valuation._sample_batch(spec, **options)


def _split_rows(model, book, rows, pool, reporting, options, means_only):
    """Interleave indexed batches from a small number of expensive rows."""

    def tasks():
        for _, row in rows:
            valuation = model.at_one(row, book)
            for spec in batches(row["anzsim_total"]):
                yield valuation, spec

    simulate = partial(_inner_batch, **options, **reporting.options())
    results = pool.map(simulate, tasks())
    for j, row in rows:
        analysis = Analysis(reporting) if reporting.saves_files else None
        count = (row["anzsim_total"] + BATCH_SIZE - 1) // BATCH_SIZE
        samples = collect_samples(islice(results, count), analysis)
        if means_only:
            samples = {k: v.mean() for k, v in samples.items()}
        yield j, row, samples, analysis


def _schedule_rows(model, book, remaining, count, pool, reporting, options, means_only):
    # Do not pickle progress callbacks or invoke them outside the coordinator.
    reporting = replace(reporting, progress=None)
    if pool.backend == "process" and count < pool.workers:
        # At most workers - 1 rows. Avoid serial preparation for small rows.
        remaining = list(remaining)
        if any(row["anzsim_total"] > BATCH_SIZE for _, row in remaining):
            yield from _split_rows(
                model, book, remaining, pool, reporting, options, means_only
            )
            return
    simulate = partial(
        _conditional,
        model=model,
        book=book,
        reporting=reporting,
        options=options,
        means_only=means_only,
    )
    yield from pool.map(simulate, remaining)


def _conditional_rows(model, book, rows, total, pool, reporting, run, prefix, options):
    """Restore a prefix, then schedule only unseen scenarios in input order."""
    remaining = enumerate(rows)
    done = 0
    if run is not None:
        for unit in run.restore("AC1"):
            j, row = next(remaining)
            if unit.size != row["anzsim_total"]:
                raise ValueError(f"Invalid inner checkpoint size for row {j}")
            yield row, unit.samples, True
            done += 1

    completed = _schedule_rows(
        model, book, remaining, total - done, pool, reporting, options, run is None
    )
    for j, row, samples, analysis in reporting.track(
        completed, "AC1", model.day, total, initial=done
    ):
        if run is not None:
            unit = Batch(row["anzsim_total"], samples=samples)
            if analysis:
                paths = analysis.save(
                    f"{prefix}_row{j}",
                    "AC1",
                    model.day,
                    model.parameters.dt,
                    options["scheme"],
                    j,
                    row["scenario_id"],
                )
                unit.reports = run.record(paths)
            run.commit("AC1", j, unit)
        yield row, samples, False


def q_simulation(
    AC_method,
    p_sim_results_file,
    *,
    n_workers=1,
    backend="thread",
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
    history_inputs=None,
    reporting=_NO_REPORTS,
    resume=False,
    legacy_source=None,
):
    """Revalue each shocked P state. A count column overrides n_inner."""
    methods = _methods(AC_method)
    if save_policy not in ("periodic", "every_row", "final_only"):
        raise ValueError("Invalid save policy")
    positive_int(checkpoint_interval)
    history_inputs = as_history(history_inputs)
    rows = _read_rows(p_sim_results_file, n_inner, history_inputs)
    expected = history_inputs.identifier if history_inputs else None
    if any(row.get("history_id") != expected for row in rows):
        raise ValueError("Supply the same history_inputs used for P")
    first = rows[0]
    recorded = first.get("model_parameters")
    if any(row.get("model_parameters") != recorded for row in rows):
        raise ValueError("Use one model configuration per P file")
    if recorded:
        settings = json.loads(recorded)
        if not isinstance(settings, dict):
            raise ValueError("Expected a JSON object in model_parameters")
        settings.setdefault("curve_stress", "nss_legacy")
        base = load_parameters(settings)
    else:
        base = load_parameters(
            {"curve_stress": "nss_legacy"}, dt=float(first.get("projection_dt", 0.25))
        )
    p = load_parameters(parameters, stage="q", dt=dt, base=base)
    if "technical_reserve_1y" in first:
        for name, value in vars(base).items():
            if (
                name
                not in (
                    "ac0_target",
                    "ac0_years",
                    "q_target",
                    "q_years",
                    "curve_stress",
                    "forward_decay_years",
                )
                and getattr(p, name) != value
            ):
                raise ValueError(f"{name} conflicts with the P configuration")
    model = Model.load(
        first["calib_date"], p, market_inputs, history_inputs=history_inputs
    )
    book = (
        model.business()[1]
        if "technical_reserve_1y" in first
        else model.legacy_book(legacy_source)
    )
    prefix = _prefix(output_path, output_filename, f"{model.day}_AC1", resume)
    counts = [r["anzsim_total"] for r in rows]
    spec = specification(
        model,
        "AC1",
        seed,
        discretization_scheme,
        methods,
        {"outer": len(rows), "inner": counts},
        market_inputs,
        reporting,
        p_file=p_sim_results_file,
        book=book,
    )
    spec["scenario_ids"] = [r["scenario_id"] for r in rows]
    options = {"method": AC_method, "seed": seed, "scheme": discretization_scheme}
    with (
        execution(n_workers, backend) as pool,
        experiment(prefix, spec, pool, resume) as run,
    ):
        if run.complete:
            return _paths(prefix, methods)
        run.meta["attempts"][-1].update(
            save_policy=save_policy, checkpoint_interval=int(checkpoint_interval)
        )
        results = []
        width = max(counts)
        completed = _conditional_rows(
            model, book, rows, len(rows), pool, reporting, run, prefix, options
        )
        for _, result, restored in completed:
            results.append(result)
            done = len(results)
            if done == len(rows) or (
                not restored
                and (
                    save_policy == "every_row"
                    or (save_policy == "periodic" and done % checkpoint_interval == 0)
                )
            ):
                paths = _save(prefix, methods, rows[:done], results, width)
        run.record(paths)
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
    backend="thread",
    seed=42,
    dt=None,
    parameters=None,
    market_inputs=DATA,
    history_inputs=None,
    reporting=_NO_REPORTS,
    resume=False,
    output_filename=None,
):
    """Run P and both Q methods for each non-comment date in the input file."""
    root = Path(results_path)
    lines = Path(dates_file).read_text(encoding="utf-8-sig").splitlines()
    history_inputs = as_history(history_inputs)
    days = [
        parse_day(s.strip(), history_inputs)
        for s in lines
        if s.strip() and not s.lstrip().startswith("%")
    ]
    positive_int(n_inner)
    options = {
        "seed": seed,
        "parameters": load_parameters(
            parameters, stage="p", dt=dt, base=projection_base(history_inputs)
        ),
        "history_inputs": history_inputs,
        "market_inputs": market_inputs,
        "reporting": reporting,
        "discretization_scheme": discretization_scheme,
    }
    if resume and not output_filename:
        raise ValueError("Supply the original batch output_filename to resume")
    if output_filename:
        prefix = _prefix(root, output_filename, "batch", resume)
        index_file = Path(f"{prefix}_batch.json")
        batch = {
            "days": [str(day) for day in days],
            "seed": int(seed),
            "history_id": history_inputs.identifier if history_inputs else None,
            "outer": positive_int(n_outer),
            "inner": positive_int(n_inner),
            "scheme": discretization_scheme,
        }
        if resume:
            if (
                not index_file.is_file()
                or json.loads(index_file.read_text(encoding="utf-8")) != batch
            ):
                raise ValueError("Missing or incompatible batch metadata")
        else:
            write_json(index_file, batch)
    files = []
    with execution(n_workers, backend) as pool:
        options["backend"] = pool
        for index, day in enumerate(days):
            stem = f"{output_filename}_{index}_{day}" if output_filename else None

            def stage_options(folder, stem=stem):
                exists = (root / folder / f"{stem}_metadata.json").is_file()
                return {
                    "output_path": root / folder,
                    "output_filename": stem,
                    "resume": resume and exists,
                }

            path = p_simulation(
                day, n_outer, n_inner=n_inner, **stage_options("p_sim"), **options
            )
            outputs = q_simulation("both", path, **stage_options("q_sim"), **options)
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
    backend="thread",
    seed=42,
    discretization_scheme="exact",
    dt=None,
    parameters=None,
    market_inputs=DATA,
    history_inputs=None,
    reporting=_NO_REPORTS,
    resume=False,
    output_path=None,
    output_filename=None,
):
    """Compute nested SCR. Supply output_path to save P, AC0 and AC1 draws."""
    if (output_filename or reporting.saves_files or resume) and output_path is None:
        raise ValueError("Supply output_path to save or resume SCR simulation files")
    methods = _methods(AC_method)
    counts = {
        "outer": positive_int(n_outer),
        "inner": positive_int(n_inner),
        "ac0": positive_int(n_AC0),
    }
    history_inputs = as_history(history_inputs)
    p = load_parameters(
        parameters, stage="scr", dt=dt, base=projection_base(history_inputs)
    )
    model = Model.load(trading_day, p, market_inputs, history_inputs=history_inputs)
    options = {"method": AC_method, "seed": seed, "scheme": discretization_scheme}
    prefix = None
    if output_path is not None:
        prefix = _prefix(output_path, output_filename, f"{model.day}_SCR", resume)
        spec = specification(
            model,
            "SCR",
            seed,
            discretization_scheme,
            methods,
            counts,
            market_inputs,
            reporting,
        )

    with (
        execution(n_workers, backend) as pool,
        (
            experiment(prefix, spec, pool, resume)
            if prefix is not None
            else nullcontext()
        ) as run,
    ):
        if run is not None and run.complete:
            return run.meta["scr"]
        zero = Analysis(reporting)
        physical = Analysis(reporting)
        initial = model.at_zero().sample(
            n_AC0, backend=pool, analysis=zero, _checkpoint=run, **options
        )
        book = model.business()[1]

        def outer_rows():
            for row in model.outer(
                n_outer,
                seed=seed,
                scheme=discretization_scheme,
                analysis=physical,
                _checkpoint=run,
            ):
                row["anzsim_total"] = counts["inner"]
                yield row

        means = []
        with ExitStack() as stack:
            if run is not None:
                if reporting.saves_files:
                    run.record(
                        zero.save(
                            f"{prefix}_AC0",
                            "AC0",
                            model.day,
                            p.dt,
                            discretization_scheme,
                        )
                    )
                metadata = {"calib_date": model.day.isoformat(), **model.ratios}
                run.record(
                    _save(f"{prefix}_AC0", methods, [metadata], [initial], n_AC0)
                )
                outer_path = Path(f"{prefix}_risk_factors.csv")
                outer = stack.enter_context(_atomic_csv(outer_path))
                paths = {k: Path(f"{prefix}_AC1_{k}.csv") for k in methods}
                inner = {
                    k: stack.enter_context(_atomic_csv(path))
                    for k, path in paths.items()
                }
            completed = _conditional_rows(
                model,
                book,
                outer_rows(),
                n_outer,
                pool,
                reporting,
                run,
                f"{prefix}_AC1",
                options,
            )
            for row, samples, _ in completed:
                if run is not None:
                    if not means:
                        outer.writerow(row)
                        for writer in inner.values():
                            writer.writerow(
                                [*row, *(f"r{i + 1}" for i in range(n_inner))]
                            )
                    outer.writerow(row.values())
                    for k, writer in inner.items():
                        writer.writerow([*row.values(), *samples[k]])
                    samples = {k: v.mean() for k, v in samples.items()}
                means.append(samples)
        scr = {
            k: scr_from_samples(
                initial[k], [r[k] for r in means], model.market.bond(0, 1)
            )
            for k in methods
        }
        if run is not None:
            if reporting.saves_files:
                run.record(
                    physical.save(
                        f"{prefix}_P", "P", model.day, p.dt, discretization_scheme
                    )
                )
            run.record([outer_path, *paths.values()])
            run.meta["scr"] = scr
        return scr
