"""Generate three full histories and validate the paper replay and capital."""

import argparse
from pathlib import Path
from time import perf_counter

from openirm import Model
from openirm.history import HistoryConfig, generate_history
from tools.migration.compare_history import compare
from tools.validate_capital import check, print_header


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for name, config in [
        ("replay", HistoryConfig(replay=True)),
        ("baseline", HistoryConfig()),
        ("changed", HistoryConfig.from_preset(guarantee=0.015)),
    ]:
        root = args.destination / name
        start = perf_counter()
        h = generate_history(config, observations=args.observations, output_path=root)
        print(
            name,
            round(perf_counter() - start, 2),
            "seconds",
            sum(x.stat().st_size for x in root.iterdir()),
            "bytes",
            h.validate(),
            flush=True,
        )
        if config.replay:
            compare(h)
        print_header()
        for day in ("2016-10-15", "2020-10-15", "2023-10-15"):
            model = Model.load(day, history_inputs=h)
            check(model.at_zero(), 8192, name + " AC0")
            check(
                model.at_one(next(model.outer(1)), model.business()[1]),
                8192,
                name + " AC1",
            )


if __name__ == "__main__":
    main()
