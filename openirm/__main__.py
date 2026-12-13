"""Run openIRM from the command line."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

from ._version import __version__
from .api import AC0_simulation, compute_SCR, p_simulation, q_simulation
from .calibration import calibrate
from .config import read_config
from .history import History, HistoryConfig, generate_history
from .market import CALIBRATIONS
from .pca import CURVE_STRESSES
from .reporting import Reporting


def main():
    parser = argparse.ArgumentParser(prog="openirm")
    parser.add_argument("--version", action="version", version=f"openirm {__version__}")
    commands = parser.add_subparsers(required=True)
    for name, run, aliases in [
        ("p_simulation", p_simulation, ["outer_simulation"]),
        ("q_simulation", q_simulation, ["inner_simulation"]),
        ("AC0_simulation", AC0_simulation, ["ac0_simulation"]),
        ("compute_SCR", compute_SCR, ["scr"]),
    ]:
        cmd = commands.add_parser(name, aliases=aliases, help=run.__doc__)
        cmd.set_defaults(run=run)
        if run != q_simulation:
            cmd.add_argument("--trading-day")
            cmd.add_argument("--n-outer", type=int)
        if run != p_simulation:
            cmd.add_argument(
                "--ac-method",
                dest="AC_method",
                default="both",
                choices=["both", "direct", "indirect"],
            )
        if run in (p_simulation, q_simulation, compute_SCR):
            cmd.add_argument("--n-inner", type=int)
            cmd.add_argument(
                "--curve-stress",
                choices=CURVE_STRESSES,
                help="AC1 curve method. New simulations use pca_direct. Q inherits P.",
            )
            cmd.add_argument(
                "--forward-decay-years",
                type=float,
                help="Exponential time scale beyond the last PCA tenor (default 10 years)",
            )
        if run == q_simulation:
            cmd.add_argument("--p-sim-results-file", required=True)
            cmd.add_argument(
                "--save-policy",
                default="periodic",
                choices=["every_row", "periodic", "final_only"],
            )
            cmd.add_argument("--checkpoint-interval", type=int, default=25)
            cmd.add_argument("--legacy-source")
        if run == compute_SCR:
            cmd.add_argument("--n-ac0", dest="n_AC0", type=int, required=True)
        cmd.add_argument(
            "--output-path", default=None if run == compute_SCR else "results"
        )
        cmd.add_argument("--output-filename")
        cmd.add_argument(
            "--resume",
            action="store_true",
            help="Validate and resume the experiment named by --output-filename",
        )
        cmd.add_argument("--n-workers", type=int, default=1)
        cmd.add_argument(
            "--backend",
            choices=("thread", "process"),
            default="thread",
            help="Parallel backend for multiple workers. One worker always runs serially.",
        )
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument(
            "--config", dest="parameters", help="Single-row model parameter CSV"
        )
        cmd.add_argument(
            "--trace",
            help="Comma-separated fields or groups, e.g. balance_sheet,market",
        )
        cmd.add_argument(
            "--cohorts", type=int, nargs="+", help="Zero-based opening cohort indices"
        )
        cmd.add_argument(
            "--mean-only", action="store_true", help="Save only trajectory means"
        )
        cmd.add_argument(
            "--diagnostics",
            action="store_true",
            help="Write mathematical checks to JSON",
        )
        cmd.add_argument(
            "--progress",
            action="store_true",
            help="Stream JSON progress events to stderr",
        )
        cmd.add_argument(
            "--log-file", help="Append progress events to a JSON Lines file"
        )
        cmd.add_argument("--history-inputs")
        cmd.add_argument("--market-inputs", default=argparse.SUPPRESS)
        cmd.add_argument("--dt", type=float, default=argparse.SUPPRESS)
        cmd.add_argument(
            "--discretization-scheme",
            choices=["exact", "OUexact", "euler"],
            default="exact",
        )
    cmd = commands.add_parser(
        "calibrate", help="Fit risk factors and yield PCA to a new directory"
    )
    cmd.set_defaults(run=calibrate)
    cmd.add_argument(
        "--output-path", required=True, help="New directory for simulation inputs"
    )
    cmd.add_argument("--market-inputs", default=argparse.SUPPRESS)
    cmd.add_argument("--source", choices=CALIBRATIONS, default="Sim")
    cmd.add_argument("--pca-source", choices=CALIBRATIONS)
    cmd.add_argument("--start", help="First PCA observation date (inclusive)")
    cmd.add_argument("--end", help="Last PCA observation date (inclusive)")
    cmd.add_argument("--equity-day", help="Fit stock volatility for this date")
    cmd.add_argument(
        "--equity-loss",
        type=float,
        help="Equity loss at the 0.5th percentile (default 0.45)",
    )
    inputs = cmd.add_mutually_exclusive_group()
    inputs.add_argument("--observations", help="CSV of joint risk factor observations")
    inputs.add_argument("--targets", help="JSON overrides for marginal targets")

    history = commands.add_parser(
        "history", help="Generate or verify historical portfolios"
    )
    actions = history.add_subparsers(required=True)
    create = actions.add_parser("generate")
    create.set_defaults(run=generate_history)
    create.add_argument("--observations", required=True)
    create.add_argument("--output-path", required=True)
    create.add_argument("--config", help="JSON overrides to historical parameters")
    create.add_argument("--market-inputs", default=argparse.SUPPRESS)
    create.add_argument("--resume", action="store_true")
    verify = actions.add_parser("validate")
    verify.add_argument("--history-inputs", required=True)
    verify.set_defaults(run=History)
    # The published executable accepts INPUT_name value pairs.
    args = vars(
        parser.parse_args(
            [
                "--" + s[6:].lower().replace("_", "-") if s.startswith("INPUT_") else s
                for s in sys.argv[1:]
            ]
        )
    )
    run = args.pop("run")
    try:
        if run == History:
            print(json.dumps(History(args["history_inputs"]).validate()))
            return
        if run == generate_history:
            filename = args.pop("config")
            settings = (
                json.loads(Path(filename).read_text(encoding="utf-8-sig"))
                if filename
                else {}
            )
            try:
                config = HistoryConfig.from_preset(**settings)
            except TypeError as exc:
                parser.error(str(exc))
            print(generate_history(config, **args).path)
            return
        if run == calibrate:
            print(run(**args))
            return
        config = read_config(args["parameters"]) if args["parameters"] else {}
        for key in ("curve_stress", "forward_decay_years"):
            override = args.pop(key, None)
            if override is not None:
                config[key] = override
        args["parameters"] = config
        if run != q_simulation:
            if args["trading_day"] is None:
                args["trading_day"] = config.get("calib_date")
            if args["n_outer"] is None and "anzsim_total" in config:
                args["n_outer"] = int(config["anzsim_total"])
            if args["trading_day"] is None or args["n_outer"] is None:
                parser.error(
                    "Provide --trading-day and --n-outer or calib_date and anzsim_total in --config"
                )
        if run in (q_simulation, compute_SCR) and args["n_inner"] is None:
            args["n_inner"] = (
                int(config.get("anzsim_total", 1000)) if run == q_simulation else 1000
            )
        with ExitStack() as stack:
            outputs = [sys.stderr] if args.pop("progress") else []
            log_file = args.pop("log_file")
            if log_file:
                Path(log_file).parent.mkdir(parents=True, exist_ok=True)
                outputs.append(
                    stack.enter_context(open(log_file, "a", encoding="utf-8"))
                )

            def log(event):
                for stream in outputs:
                    print(json.dumps(event), file=stream, flush=True)

            reporting = Reporting(
                trace=args.pop("trace") or False,
                cohorts=args.pop("cohorts") or (),
                mean_only=args.pop("mean_only"),
                diagnostics=args.pop("diagnostics"),
                progress=log if outputs else None,
            )
            result = run(**args, reporting=reporting)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if isinstance(result, dict):
        for method, value in result.items():
            print(f"{method} {value:.10g}")
    elif isinstance(result, list):
        print(*result, sep="\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
