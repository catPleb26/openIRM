"""Reproduce the paired curve experiment in docs/curve-stress/."""

import argparse
import csv
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from time import perf_counter

import numpy as np

from openirm import Analysis, Model
from openirm.market import nss_basis
from openirm.pca import stress_grid
from openirm.risk import NAMES

SEED = 42
OUTER = 16
INNER = 1024


class FixedDecayModel(Model):
    """Study comparator only. Keep both NSS decay times fixed at baseline."""

    @cached_property
    def beta_changes(self):
        t, loadings = stress_grid(self.pca)
        basis = nss_basis(t, *self.market.nss[4:])
        return 100 * np.linalg.lstsq(basis, loadings, rcond=None)[0]

    def stressed_market(self, risks):
        beta = self.market.nss[:4] + self.beta_changes @ risks[:3]
        return replace(
            self.market,
            nss=(*beta, *self.market.nss[4:]),
            vola=self.market.vola + risks[3],
        )


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(x, y):
    difference = x - y
    return difference.mean(), difference.std(ddof=1) / np.sqrt(len(x))


def sample(model, rows, book, *, audit=False):
    draws = []
    markets = []
    prep = total = 0.0
    for row in rows:
        analysis = Analysis() if audit else None
        start = perf_counter()
        valuation = model.at_one(row, book)
        prep += perf_counter() - start
        result = valuation.sample(INNER, seed=SEED, analysis=analysis)
        total += perf_counter() - start
        if analysis is not None:
            analysis.diagnostics.assert_identities()
            gap, se = paired(result["direct"], result["indirect"])
            if not abs(gap) <= 4 * se:
                raise AssertionError(
                    f"Capital gap outside four SEs, row {row['scenario_id']}"
                )
        draws.append([result["direct"], result["indirect"]])
        markets.append(valuation.market)
    return np.array(draws), markets, prep, total


def compare(day, output, repeats):
    output.mkdir(parents=True, exist_ok=False)
    base = Model.load(day)
    rows = list(base.outer(OUTER, seed=SEED))
    book = base.business()[1]
    models = {
        "legacy": Model.load(day, {"curve_stress": "nss_legacy"}),
        "fixed": FixedDecayModel.load(day),
        **{
            f"pca{h}": Model.load(
                day, {"curve_stress": "pca_direct", "forward_decay_years": h}
            )
            for h in (10, 5, 20)
        },
    }
    # Build shared transforms outside timing. No fitting or scenarios are cached.
    risks = [float(rows[0][k]) for k in NAMES]
    for name in ("fixed", "pca10"):
        models[name].stressed_market(risks).yield_rate(1.0)
    timings = []
    timed = ("legacy", "fixed", "pca10")
    draws = {}
    for i in range(repeats):
        offset = i % len(timed)
        for name in timed[offset:] + timed[:offset]:
            values, _, prep, total = sample(models[name], rows, book)
            np.testing.assert_array_equal(draws.setdefault(name, values), values)
            timings.append(
                {"run": i + 1, "method": name, "prep_s": prep, "total_s": total}
            )
            print(
                f"{day} run {i + 1} {name} prep {prep:.3f}s total {total:.3f}s",
                flush=True,
            )
    write_rows(output / "timings.csv", timings)
    curves = {}
    for name, model in models.items():
        values, curves[name], _, _ = sample(model, rows, book, audit=True)
        np.testing.assert_array_equal(draws.setdefault(name, values), values)

    t, loadings = stress_grid(base.pca)
    grid = np.arange(1, 297) / 4
    example = {"years": grid}
    results = []
    for i, row in enumerate(rows):
        target = base.market.yield_rate(t) + loadings @ [row[k] for k in NAMES[:3]]
        record = {"scenario": row["scenario_id"]}
        for name, markets in curves.items():
            curve = markets[i]
            error = (curve.yield_rate(t) - target) * 1e4
            if name.startswith("pca"):
                np.testing.assert_allclose(error, 0, atol=1e-9)
            if i == 0:
                example[name] = (
                    curve.yield_rate(grid) - base.market.yield_rate(grid)
                ) * 1e4
            direct, indirect = draws[name][i]
            gap, se = paired(direct, indirect)
            record.update(
                {
                    f"{name}_rmse_bp": np.sqrt(np.mean(error**2)),
                    f"{name}_60y_bp": (
                        curve.yield_rate(60) - base.market.yield_rate(60)
                    )
                    * 1e4,
                    f"{name}_direct_m": direct.mean() / 1e6,
                    f"{name}_indirect_m": indirect.mean() / 1e6,
                    f"{name}_z": gap / se,
                }
            )
        for key, a, b in (("change", "pca10", "legacy"), ("tail", "pca20", "pca5")):
            delta, se = paired(draws[a][i, 0], draws[b][i, 0])
            record[key] = delta / 1e6
            record[key + "_se"] = se / 1e6
        results.append(record)
    write_rows(output / "scenarios.csv", results)
    write_rows(
        output / "example.csv", [dict(zip(example, x)) for x in zip(*example.values())]
    )
    for key in ("change", "tail"):
        print(
            key,
            "median absolute change (millions)",
            np.median([abs(r[key]) for r in results]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh output directory")
    parser.add_argument("--day", default="2022-10-15")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    compare(args.day, args.output, args.repeats)
