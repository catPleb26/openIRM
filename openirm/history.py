"""Streaming historical insurer development on a daily market calendar."""

import csv
import hashlib
import json
from bisect import bisect_right
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .alm import Balance, opening, project
from .config import Parameters
from .contracts import Flow, Portfolio, _ages, decrements
from .experiment import _hash_arrays, _hash_file, _software, write_json
from .inputs import DATA, numeric_rows, tables
from .market import NSS_FIELDS, Prices, nss_basis, source_files

_HISTORICAL = Parameters(
    dt=1 / 365,
    portfolio_size=600000,
    calib_source="OIS_1",
    premium_min=200,
    premium_max=2000,
    piinitial=0.15,
    cashinitial=0.01,
    target=0.2,
    omega=0.2,
    zeta_gamma=1.0,
    zeta_psi=1.7,
)


@dataclass(frozen=True)
class HistoryConfig:
    parameters: Parameters = _HISTORICAL
    seed: int = 2016
    replay: bool = False

    def __post_init__(self):
        if self.parameters.dt != 1 / 365 or not self.parameters.portfolio_size:
            raise ValueError(
                "History requires daily parameters and an initial population size"
            )
        if type(self.seed) is not int or self.seed < 0 or type(self.replay) is not bool:
            raise ValueError("Invalid history seed or replay flag")

    @classmethod
    def from_preset(cls, name="historical", *, seed=2016, replay=False, **settings):
        if name != "historical":
            raise ValueError("Unknown history preset")
        return cls(replace(cls().parameters, **settings), seed, replay)


def _prices(observations, p, market_inputs=DATA):
    """At each historical close x=y=0. The zero curve alone prices the ladder."""
    levels = numeric_rows(observations, ("stock",), dated=True)
    curves = numeric_rows(
        Path(market_inputs) / source_files(p.calib_source)[1], NSS_FIELDS, dated=True
    )
    dates = list(curves)
    tenors = np.arange(1, p.term + 1) * p.dt
    previous = last = None
    for day, (level,) in levels.items():
        if level <= 0 or (previous and day - previous != timedelta(days=1)):
            raise ValueError(
                "Expected positive daily stock levels on consecutive calendar dates"
            )
        index = bisect_right(dates, day) - 1
        if index < 0:
            raise ValueError(f"No historical curve on or before {day}")
        when = dates[index]
        if when != last:
            *beta, t1, t2 = curves[when]
            if min(t1, t2) <= 0:
                raise ValueError("Invalid NSS times")
            bonds = np.exp(-tenors * (nss_basis(tenors, t1, t2) @ beta) / 100)
            if not np.all(np.isfinite(bonds) & (bonds > 0)):
                raise ValueError("Invalid historical prices")
            last = when
        previous = day
        zero = np.zeros(1)
        yield (
            day,
            when,
            Prices(zero, zero, np.array([level]), bonds[None, :], np.ones(1), zero),
        )


@dataclass
class Population:
    book: Portfolio
    keys: np.ndarray
    birth: np.ndarray
    remaining: np.ndarray
    entered: np.ndarray


def _keys(sex, age, exit_age):
    # MATLAB rounds positive ages to nearest integer before grouping.
    return np.column_stack((sex, np.floor(age + 0.5), np.floor(exit_age + 0.5))).astype(
        int
    )


def _draw(rng, n, p, year, *, new=False):
    premium = rng.uniform(p.premium_min, p.premium_max, n) * (p.dt / 0.25)
    sex = (rng.random(n) < p.prob_female).astype(int)
    entry = _ages(
        rng, n, p.entry_mean, np.sqrt(p.entry_variance), p.entry_min, p.entry_max
    )
    exit_age = _ages(
        rng, n, p.exit_mean, np.sqrt(p.exit_variance), p.exit_min, p.exit_max
    )
    age = entry if new else rng.uniform(entry, exit_age)
    elapsed = np.floor((age - entry) / p.dt)
    g = p.guaranteed_growth
    guaranteed = (
        premium * elapsed if g == 1 else premium * g * (g**elapsed - 1) / (g - 1)
    )
    keys = _keys(sex, age, exit_age)
    keys, first, group, count = np.unique(
        keys, axis=0, return_index=True, return_inverse=True, return_counts=True
    )

    def mean(x):
        return np.bincount(group.ravel(), weights=x) / count

    book = Portfolio(
        sex[first],
        age[first],
        exit_age[first],
        count.astype(float),
        mean(guaranteed),
        np.zeros(len(first)),
        mean(premium),
    )
    return Population(
        book,
        keys,
        np.floor(year - book.age).astype(int),
        book.remaining(p),
        np.full(len(first), new),
    )


def _join(old, new, replay):
    """Retain old representatives, weight accounts and premium by lives."""
    a, b = old.book, new.book
    lookup = {tuple(key): i for i, key in enumerate(old.keys)}
    index = np.array([lookup.get(tuple(key), -1) for key in new.keys])
    join = index >= 0
    dest = index[join]
    if replay:
        # Legacy logical indexing paired matches in each table's row order.
        dest = np.sort(dest)
    count = a.count.copy()
    count[dest] += b.count[join]

    def average(x, y):
        result = x.copy()
        result[dest] = (a.count[dest] * x[dest] + b.count[join] * y[join]) / count[dest]
        return result

    book = replace(
        a,
        count=count,
        premium=average(a.premium, b.premium),
        guaranteed=average(a.guaranteed, b.guaranteed),
        bonus=average(a.bonus, b.bonus),
    )

    def append(x, y):
        return np.concatenate((x, y[~join]))

    book = Portfolio(
        *(append(x, y) for x, y in zip(vars(book).values(), vars(b).values()))
    )
    return Population(
        book,
        append(old.keys, new.keys),
        append(old.birth, new.birth),
        append(old.remaining, new.remaining),
        append(old.entered, new.entered),
    )


def _advance(pop, k, n, rng, year, p, growth, replay):
    keys = pop.keys.copy()
    if k % 365 == 0:
        keys[:, 1] += 1
    old = pop.book
    pop = replace(pop, keys=keys, book=replace(old, age=old.age + p.dt))
    if n:
        entry_year = year + (k if replay else k - 1) * p.dt
        entrants = _draw(rng, n, p, entry_year, new=True)
        if not replay:
            entrants.book = replace(entrants.book, age=entrants.book.age + p.dt)
        pop = _join(pop, entrants, replay)
    book = pop.book
    age = book.age - p.dt
    if replay:
        # MATLAB indexes mortality one day ahead for new representatives.
        age[pop.entered] += 2 * p.dt
    counts = decrements(book.count, book.sex, age, pop.birth, pop.remaining, p)
    guaranteed = (book.guaranteed + book.premium) * p.guaranteed_growth
    bonus = book.bonus * growth + (book.guaranteed + book.premium) * (
        growth - p.guaranteed_growth
    )
    flow = Flow(
        book.count @ book.premium,
        counts @ guaranteed,
        counts @ (guaranteed + bonus),
        np.zeros(4),
        counts[3].sum(),
        n,
    )
    live = counts[3] > 0
    updated = replace(book, count=counts[3], guaranteed=guaranteed, bonus=bonus)
    return Population(
        Portfolio(*(v[live] for v in vars(updated).values())),
        pop.keys[live],
        pop.birth[live],
        pop.remaining[live] - 1,
        pop.entered[live],
    ), flow


_FLOWS = (
    "premium",
    "death",
    "surrender",
    "maturity",
    "contribution",
    "new_loan",
    "repayment",
    "surplus",
)


def _step(pop, balance, prev, end, k, n, rng, year, p, growth, replay):
    if k % 365 == 1:
        growth = float(p.growth(balance.free, pop.book.reserve))
    updated, flow = _advance(pop, k, n, rng, year, p, growth, replay)
    result = project(
        balance,
        pop.book,
        [flow],
        iter([prev, end]),
        p,
        outer=True,
        declared_growth=growth,
        diagnostics=True,
        trace=_FLOWS,
    )
    closing = Balance(*(val[0] for val in vars(result.closing).values()))
    result.diagnostics.assert_identities()
    flows = {name: result.trace[name][0, 0] for name in _FLOWS}
    return updated, closing, growth, flows


def _snapshot(pop, b, prices, day, observed, curve, growth, n, flows=None):
    book = pop.book
    price = prices.bonds[0, :-1]
    assets = b.assets(price)
    loans = b.liabilities(price)
    error = assets - loans - book.reserve - b.free - b.equity
    if not abs(error) <= 1e-10 * max(1.0, assets + loans):
        raise ArithmeticError(f"Unbalanced historical positions on {day}")
    summary = {
        "day": str(day),
        "observed": str(observed),
        "curve": str(curve),
        "assets": assets,
        "stock": b.stock,
        "cash": b.cash,
        "loans": loans,
        "bridge": b.bridge,
        "free": b.free,
        "equity": b.equity,
        "reserve": book.reserve,
        "bonus": book.bonus @ book.count,
        "lives": book.count.sum(),
        "entrants": n,
        "growth": growth,
        "error": error,
        **(flows or dict.fromkeys(_FLOWS, 0.0)),
    }
    return (
        summary,
        np.stack(list(vars(book).values())),
        np.stack((b.bonds, b.issued, price)),
    )


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _manifest(root, complete=True):
    info = json.loads((root / "history.json").read_text())
    if info.pop("checksum") != _digest(info) or info["format"] != 1:
        raise ValueError("Invalid history manifest")
    if complete and not info["complete"]:
        raise ValueError("Incomplete history")
    return info


def _save(root, info):
    write_json(root / "history.json", {**info, "checksum": _digest(info)})


def _pack(arrays):
    # First differences of IEEE bits along the calendar axis, byte shuffled.
    data = np.zeros((len(arrays), 7, max(a.shape[1] for a in arrays)), dtype="<f8")
    for row, a in zip(data, arrays):
        row[:, : a.shape[1]] = a
    bits = data.view("<u8")
    bits[1:] = np.diff(bits, axis=0)
    return bits.view("u1").reshape(*bits.shape, 8).transpose(3, 0, 1, 2).copy()


def _chunk(root, name, digest):
    path = root / name
    if _hash_file(path) != digest:
        raise ValueError(f"Corrupt history chunk {name}")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    raw = data.pop("packed").transpose(1, 2, 3, 0).copy()
    bits = raw.view("<u8")[..., 0]
    np.cumsum(bits, axis=0, out=bits)
    data["books"] = bits.view("<f8")
    data["rows"] = json.loads(str(data["rows"]))
    return data


def _restore(data, j):
    row = data["rows"][j]
    book = Portfolio(*data["books"][j, :, : data["lengths"][j]])
    held, issued, price = data["bonds"][j]
    b = Balance(
        row["stock"],
        row["cash"],
        held,
        issued,
        row["bridge"],
        row["free"],
        row["equity"],
    )
    return book, b, price, row


class History:
    """A completed, content-addressed sequence of opening states."""

    def __init__(self, path):
        self.path = Path(path)
        self.info = _manifest(self.path)
        self.identifier = _digest(self.info)
        self.days = tuple(map(date.fromisoformat, self.info["days"]))
        self._index = {day: i for i, day in enumerate(self.days)}
        self._cached = None

    def snapshot(self, day):
        if isinstance(day, str):
            day = date.fromisoformat(day)
        if day not in self._index:
            raise ValueError(f"No historical portfolio for {day}")
        name = f"{day:%Y-%m}.npz"
        if self._cached is None or self._cached[0] != name:
            self._cached = (name, _chunk(self.path, name, self.info["chunks"][name]))
        data = self._cached[1]
        j = self._index[day] - self._index[date.fromisoformat(data["rows"][0]["day"])]
        book, b, prices, row = _restore(data, j)
        return (
            Portfolio(*(x.copy() for x in vars(book).values())),
            replace(b, bonds=b.bonds.copy(), issued=b.issued.copy()),
            prices.copy(),
            row.copy(),
        )

    def validate(self):
        if _hash_file(self.path / "summary.csv") != self.info["summary_sha256"]:
            raise ValueError("Corrupt history summary")
        self._cached = None
        maximum = 0.0
        for day in self.days:
            book, b, prices, row = self.snapshot(day)
            error = abs(
                b.assets(prices)
                - book.reserve
                - b.free
                - b.equity
                - b.liabilities(prices)
            )
            if not error <= 1e-10 * max(1.0, row["assets"] + row["loans"]):
                raise ValueError(f"Unbalanced history on {day}")
            maximum = max(maximum, error)
        return {
            "days": len(self.days),
            "max_balance_error": maximum,
            "history_id": self.identifier,
        }


def _publish_month(root, info, batch, pop, rng):
    rows, books, bonds = zip(*batch)
    name = rows[0]["day"][:7] + ".npz"
    tmp = root / "partial.npz"
    state = rng.get_state() if rng is not None else (None, [], 0)
    np.savez_compressed(
        tmp,
        rows=json.dumps(rows, allow_nan=False),
        packed=_pack(books),
        lengths=[a.shape[1] for a in books],
        bonds=np.stack(bonds),
        keys=pop.keys,
        birth=pop.birth,
        remaining=pop.remaining,
        entered=pop.entered,
        state=state[1],
        position=state[2],
    )
    tmp.replace(root / name)
    info["chunks"][name] = _hash_file(root / name)
    info["days"].extend(row["day"] for row in rows)
    _save(root, info)


def _business(config, k):
    p = config.parameters
    if not p.new_business:
        return 0
    rng = np.random.default_rng([config.seed, 1, k])
    u = rng.beta(p.arrival_alpha, p.arrival_beta)
    annual = p.portfolio_size * (p.arrival_min + (p.arrival_max - p.arrival_min) * u)
    return int(np.floor(4 * p.dt * rng.poisson(annual) + 0.5))


def _initial(config, initial, rng, year, prices):
    p = config.parameters
    if initial is None:
        pop = _draw(rng, p.portfolio_size, p, year)
        ratios = {
            name: getattr(p, name)
            for name in ("piinitial", "cashinitial", "zeta_gamma", "zeta_psi")
        }
        ratios.update(
            L_initial=p.L_initial or 0.0, L_prior_initial=p.L_prior_initial or 0.0
        )
        if None in ratios.values() or ratios["L_initial"] != ratios["L_prior_initial"]:
            raise ValueError(
                "Provide opening ratios and an explicit balance for issued bonds"
            )
        b = opening(
            pop.book, ratios, np.zeros((2, p.term - 1)), prices.bonds[0, :-1], p
        )
        return pop, b
    book, b = initial
    book = Portfolio(*(np.asarray(x, dtype=float) for x in vars(book).values()))
    values = np.stack(list(vars(book).values()))
    if (
        values.ndim != 2
        or not np.isfinite(values).all()
        or np.any(book.count <= 0)
        or np.any(book.age >= book.exit_age)
        or np.any(book.age < 0)
        or not np.isin(book.sex, [0, 1]).all()
        or np.any(values[4:] < 0)
        or b.bonds.shape != (p.term - 1,)
        or b.issued.shape != b.bonds.shape
        or any(
            np.any(x < 0)
            for x in (b.stock, b.cash, b.bonds, b.issued, b.free, b.bridge)
        )
    ):
        raise ValueError("Invalid historical opening state")
    keys = _keys(book.sex, book.age, book.exit_age)
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("Duplicate opening cohorts")
    return Population(
        book,
        keys,
        np.floor(year - book.age).astype(int),
        book.remaining(p),
        np.zeros(len(keys), bool),
    ), b


def generate_history(
    config,
    *,
    observations,
    output_path,
    market_inputs=DATA,
    initial=None,
    arrivals=None,
    resume=False,
    progress=None,
):
    """Generate calendar-day openings, committing a recovery point each month."""
    root = Path(output_path)
    p = config.parameters
    replay = config.replay
    rng = None
    if replay:
        if (
            initial is not None
            or arrivals is not None
            or config.seed != 2016
            or p.portfolio_size != 600000
            or not p.new_business
        ):
            raise ValueError(
                "Replay requires the original population and random inputs"
            )
        state = np.loadtxt(DATA / "history_twister.csv", dtype=np.uint32)
        rng = np.random.RandomState()
        rng.set_state(("MT19937", state[:-1], int(state[-1]), 0, 0))
        arrivals = np.loadtxt(DATA / "history_arrivals.csv", dtype=int)
    if arrivals is not None:
        if not p.new_business:
            raise ValueError("Arrival counts conflict with disabled new business")
        arrivals = np.asarray(arrivals)
        if (
            arrivals.ndim != 1
            or arrivals.dtype.kind not in "iu"
            or np.any(arrivals < 0)
        ):
            raise ValueError("Expected integer daily arrival counts")
    spec = {
        "parameters": json.loads(json.dumps(p.settings())),
        "seed": config.seed,
        "replay": replay,
        "observations": _hash_file(observations),
        "curve": _hash_file(Path(market_inputs) / source_files(p.calib_source)[1]),
        "life": _hash_arrays([tables()[0]]),
        "software": _software(),
        "initial": None
        if initial is None
        else _hash_arrays([*vars(initial[0]).values(), *vars(initial[1]).values()]),
        "arrivals": None if arrivals is None else _hash_arrays([arrivals]),
        "twister": _hash_arrays([state]) if replay else None,
    }
    if resume:
        info = _manifest(root, False)
        if info["spec"] != spec:
            raise ValueError("Incompatible history inputs")
        if info["complete"]:
            history = History(root)
            history.validate()
            return history
    else:
        root.mkdir(parents=True, exist_ok=False)
        info = {"format": 1, "spec": spec, "complete": False, "days": [], "chunks": {}}
        _save(root, info)

    iterator = _prices(observations, p, market_inputs)
    day, curve, prev = next(iterator)
    if replay and day != date(2016, 9, 1):
        raise ValueError("Replay begins on 2016-09-01")
    year = 2022 if replay else day.year
    batch = []
    growth = 1.0
    completed = len(info["days"])
    start = max(0, completed - int(not replay))
    if completed:
        for name, digest in sorted(info["chunks"].items()):
            last = _chunk(root, name, digest)
        book, b, _, row = _restore(last, -1)
        pop = Population(
            book, last["keys"], last["birth"], last["remaining"], last["entered"]
        )
        growth = row["growth"]
        if replay:
            rng.set_state(("MT19937", last["state"], int(last["position"]), 0, 0))
    else:
        pop, b = _initial(
            config,
            initial,
            rng if replay else np.random.default_rng([config.seed, 0]),
            year,
            prev,
        )
        opening_row = _snapshot(pop, b, prev, day, day, curve, growth, 0)
        if replay:
            # Number of uniforms consumed between initial policies and the
            # first entrant premium, recovered from the original stream.
            rng.random(72149)
        else:
            batch.append(opening_row)
            if (day + timedelta(days=1)).month != day.month:
                _publish_month(root, info, batch, pop, rng)
                batch = []
    k = 0
    for k, (tomorrow, when, end) in enumerate(iterator, 1):
        if k > start:
            if arrivals is not None and k > len(arrivals):
                raise ValueError("Missing daily arrival count")
            n = int(arrivals[k - 1]) if arrivals is not None else _business(config, k)
            draws = rng if replay else np.random.default_rng([config.seed, 2, k])
            pop, b, growth, flows = _step(
                pop, b, prev, end, k, n, draws, year, p, growth, replay
            )
            label = day if replay else tomorrow
            batch.append(
                _snapshot(pop, b, end, label, tomorrow, when, growth, n, flows)
            )
            if (label + timedelta(days=1)).month != label.month:
                _publish_month(root, info, batch, pop, rng)
                batch = []
                if progress:
                    progress(label)
        day, prev = tomorrow, end
    if not k or (not replay and arrivals is not None and len(arrivals) != k):
        raise ValueError(
            "Expected one arrival count per daily transition and at least two dates"
        )
    if batch:
        _publish_month(root, info, batch, pop, rng)
    with (root / "summary.tmp").open("w", newline="", encoding="utf-8") as f:
        writer = None
        for name, digest in sorted(info["chunks"].items()):
            rows = _chunk(root, name, digest)["rows"]
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
    (root / "summary.tmp").replace(root / "summary.csv")
    info.update(complete=True, summary_sha256=_hash_file(root / "summary.csv"))
    _save(root, info)
    return History(root)


def as_history(value):
    if value is None or isinstance(value, History):
        return value
    return History(value)


def projection_base(history):
    if history is None:
        return None
    return Parameters(guarantee=history.info["spec"]["parameters"]["guarantee"])


def valuation_opening(history, day, p, market):
    """Preserve saved amounts, aggregating daily market values to projection buckets."""
    book, b, price, row = history.snapshot(day)
    book = replace(book, premium=book.premium * 365 * p.dt)
    assets = row["assets"]
    total = b.free + book.reserve
    ratios = {
        "piinitial": b.stock / assets if assets else 0.0,
        "cashinitial": b.cash / assets if assets else 0.0,
        "L_initial": row["loans"],
        "L_prior_initial": b.bridge,
        "zeta_gamma": b.free / total / p.gamma if total else 0.0,
        "zeta_psi": (b.free + b.equity) / assets / p.psi if assets else 0.0,
    }
    values = (np.stack([b.bonds, b.issued]) * price)[:, ::-1]
    prices = market.bond(0, np.arange(1, p.term) * p.dt)
    updates = {
        name: getattr(p, name) for name in ratios if getattr(p, name) is not None
    }
    if updates:
        ratios.update(updates)
        b = opening(book, ratios, values, prices, p)
    else:

        def aggregate(ladder):
            return (
                np.array([chunk.sum() for chunk in np.array_split(ladder, p.term - 1)])[
                    ::-1
                ]
                / prices
            )

        b = replace(b, bonds=aggregate(values[0]), issued=aggregate(values[1]))
    return book, b, ratios
