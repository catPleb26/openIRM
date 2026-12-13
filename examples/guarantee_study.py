"""Separate changes to the insurer's history from changes to future guarantees."""

import argparse
import csv
from datetime import date, timedelta
from pathlib import Path

from openirm import Model
from openirm.history import HistoryConfig, generate_history


def study(root, observations=None, day="2022-10-15", size=5000, paths=128):
    root.mkdir(parents=True, exist_ok=True)
    if observations is None:
        observations = root / "example.csv"
        with observations.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Date", "stock"])
            start = date.fromisoformat(day) - timedelta(days=365)
            for i in range(366):
                # Illustrative deterministic series, including a drawdown.
                writer.writerow(
                    [
                        start + timedelta(days=i),
                        100 + 0.02 * i - (12 if 90 <= i < 220 else 0),
                    ]
                )

    def build(name, rate):
        config = HistoryConfig.from_preset(portfolio_size=size, guarantee=rate)
        return generate_history(
            config, observations=observations, output_path=root / name
        )

    low = build("low", 0.0025)
    high = build("high", 0.015)
    with (root / "comparison.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "history_guarantee",
                "future_guarantee",
                "reserve",
                "bonus",
                "free",
                "equity",
                "stock_fraction",
                "direct_AC0",
                "indirect_AC0",
            ]
        )
        for name, history, override in [
            ("baseline", low, {}),
            ("prospective", low, {"guarantee": 0.015}),
            ("counterfactual", high, {}),
        ]:
            model = Model.load(day, override, history_inputs=history)
            row = history.snapshot(day)[3]
            samples = model.at_zero().sample(paths, seed=42)
            writer.writerow(
                [
                    name,
                    history.info["spec"]["parameters"]["guarantee"],
                    model.parameters.guarantee,
                    row["reserve"],
                    row["bonus"],
                    row["free"],
                    row["equity"],
                    row["stock"] / row["assets"],
                    samples["direct"].mean(),
                    samples["indirect"].mean(),
                ]
            )
    return root / "comparison.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--day", default="2022-10-15")
    parser.add_argument("--size", type=int, default=5000)
    parser.add_argument("--paths", type=int, default=128)
    print(study(**vars(parser.parse_args())))
