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


def trading_days():
    return tuple(_history())


def parse_day(day):
    if isinstance(day, str):
        day = date.fromisoformat(day)
    if day not in _history():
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


def calibration(path, day):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    valid = [r for r in rows if date.fromisoformat(r["Date"]) <= day]
    if not valid:
        raise ValueError(f"No calibration in {path} on or before {day}")
    row = max(valid, key=lambda r: r["Date"])
    return {k: float(v) for k, v in row.items() if k != "Date"}
