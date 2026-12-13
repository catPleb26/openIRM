"""Historical openIRM inputs. Read only the month being valued."""

import csv
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data")


@lru_cache(maxsize=1)
def _history():
    with (DATA / "history.csv").open() as f:
        return {
            datetime.strptime(r.pop("calib_date"), "%d.%m.%Y").date(): {
                k: float(v) for k, v in r.items()
            }
            for r in csv.DictReader(f)
        }


def trading_days(history_inputs=None):
    if history_inputs is None:
        return tuple(_history())
    from .history import as_history

    return as_history(history_inputs).days


def parse_day(day, history=None):
    if isinstance(day, str):
        day = date.fromisoformat(day)
    if day not in (_history() if history is None else history.days):
        raise ValueError(f"No historical portfolio for {day}")
    return day


@lru_cache(maxsize=2)
def _month(month):
    with np.load(DATA / f"{month[:4]}.npz") as f:
        # Invert the byte shuffle and modular first difference in convert_data.
        packed = f[month].transpose(1, 2, 3, 0).copy()
        bits = packed.view("<u8")[..., 0]
        np.cumsum(bits, axis=-1, out=bits)
        return (
            bits.view("<f8"),
            f[month + "_order"],
            f[month + "_bonds"],
            f[month + "_days"].tolist(),
        )


def historical(day):
    """Return original account rows, daily maturity baskets and opening ratios."""
    day = parse_day(day)
    key = day.strftime("%Y%m%d")
    values, order, baskets, days = _month(key[:6])
    j = days.index(key)
    idx = np.argsort(order[j])
    idx = idx[order[j, idx] > 0]
    return values[:, idx, j], baskets[j].copy(), _history()[day].copy()


@lru_cache(maxsize=1)
def tables():
    with np.load(DATA / "tables.npz") as f:
        return f["life"], f["loadings"]


def numeric_rows(path, fields, *, dated=False):
    """Read finite numeric fields by name, optionally indexed by unique ISO date."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        required = set(fields) | ({"Date"} if dated else set())
        if len(set(names)) != len(names) or not required.issubset(names):
            raise ValueError(
                f"Missing or duplicate columns in {path}, expected {sorted(required)}"
            )
        rows = {}
        for i, row in enumerate(reader):
            if None in row or None in row.values():
                raise ValueError(f"Invalid row length in {path} line {reader.line_num}")
            key = date.fromisoformat(row["Date"]) if dated else i
            if key in rows:
                raise ValueError(f"Duplicate calibration date {key} in {path}")
            rows[key] = tuple(float(row[k]) for k in fields)
    if not rows or not np.isfinite(list(rows.values())).all():
        raise ValueError(f"Expected nonempty finite data in {path}")
    return dict(sorted(rows.items()))


def calibration(path, day, fields):
    rows = numeric_rows(path, fields, dated=True)
    for when in reversed(rows):
        if when <= day:
            return when.isoformat(), rows[when]
    raise ValueError(f"No calibration in {path} on or before {day}")
