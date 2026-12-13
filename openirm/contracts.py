"""Policyholder accounts, decrement probabilities and premium cohorts."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from .config import Parameters
from .inputs import tables


@dataclass(frozen=True)
class Portfolio:
    sex: np.ndarray
    age: np.ndarray
    exit_age: np.ndarray
    count: np.ndarray
    guaranteed: np.ndarray
    bonus: np.ndarray
    premium: np.ndarray  # per period, per policy

    def __reduce__(self):
        # Historical accounts are columns of one C-order matrix. Pickling
        # them individually makes them contiguous and changes the reduction
        # order in reserve and the guaranteed-account audit.
        columns = tuple(vars(self).values())
        if all(
            c.dtype == self.count.dtype and c.strides == (len(columns) * c.itemsize,)
            for c in columns
        ):
            return _portfolio_from_rows, (np.column_stack(columns),)
        return type(self), columns

    @property
    def reserve(self):
        return self.count @ (self.guaranteed + self.bonus)

    def remaining(self, p):
        return np.maximum(
            1, np.ceil((self.exit_age - self.age) * p.periods - 1e-10)
        ).astype(int)


def _portfolio_from_rows(rows):
    return Portfolio(*rows.T)


def _ages(rng, n, mean, sd, low, high):
    lo, hi = ndtr((low - mean) / sd), ndtr((high - mean) / sd)
    if lo == hi:
        raise ValueError(
            "Age distribution has no representable mass in the specified range"
        )
    probabilities = np.maximum(np.nextafter(0.0, 1.0), rng.uniform(lo, hi, n))
    return np.clip(mean + sd * ndtri(probabilities), low, high)


def _merge(book, *, return_groups=False):
    # A representative supplies ages. Weight accounts and premium by lives,
    # including zero initial accounts for entrants (eqs. 19 and 20).
    keys = np.stack((book.sex, np.floor(book.age), np.floor(book.exit_age)), axis=1)
    _, first, groups = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    groups = groups.ravel()
    counts = np.bincount(groups, weights=book.count)

    def average(values):
        return np.bincount(groups, weights=values * book.count) / counts

    merged = Portfolio(
        book.sex[first],
        book.age[first],
        book.exit_age[first],
        counts,
        average(book.guaranteed),
        average(book.bonus),
        average(book.premium),
    )
    return (merged, groups) if return_groups else merged


def synthetic(rng, n, p: Parameters, *, new=False):
    """Build the artificial portfolio or a batch of new contracts (Table 2)."""
    premium = rng.uniform(p.premium_min, p.premium_max, n) * 4 * p.dt
    # Preserve the original stream for the default symmetric distribution.
    sex = (
        rng.integers(2, size=n)
        if p.prob_female == 0.5
        else rng.binomial(1, p.prob_female, n)
    )
    entry = _ages(
        rng, n, p.entry_mean, np.sqrt(p.entry_variance), p.entry_min, p.entry_max
    )
    exit_age = _ages(
        rng, n, p.exit_mean, np.sqrt(p.exit_variance), p.exit_min, p.exit_max
    )
    age = entry if new else rng.uniform(entry, exit_age)
    elapsed = np.floor((age - entry) * p.periods)
    growth = p.guaranteed_growth
    value = (
        premium * elapsed
        if growth == 1
        else premium * growth * np.expm1(elapsed * np.log(growth)) / (growth - 1)
    )
    return _merge(
        Portfolio(sex, age, exit_age, np.ones(n), value, np.zeros(n), premium)
    )


def decrements(
    count, sex, age, birth, remaining, p, mortality=1.0, lapse=1.0, mass=None
):
    """Rows are deaths, surrenders, maturities and continuing contracts."""
    age_idx = np.clip(np.floor(age).astype(int), 0, 100)
    annual = tables()[0][sex.astype(int), age_idx, np.clip(birth - 1920, 0, 100)]
    alive = count * (1 - np.minimum(1.0, annual * mortality)) ** p.dt
    mature = remaining == 1
    retention = np.exp(-p.lapse * lapse * p.dt) if mass is None else mass
    continuing = np.where(mature, 0.0, alive)
    return np.stack(
        (
            count - alive,
            continuing * (1 - retention),
            np.where(mature, alive, 0.0),
            continuing * retention,
        )
    )


@dataclass(frozen=True)
class Flow:
    premium: float
    guaranteed: np.ndarray  # deaths, surrenders before haircut, maturities, survivors
    initial: np.ndarray
    recurring: np.ndarray
    lives: float = 0.0
    entrants: int = 0
    cohorts: dict | None = None


def cohort_indices(book, cohorts):
    indices = tuple(cohorts)
    if any(
        isinstance(i, bool)
        or not isinstance(i, (int, np.integer))
        or not 0 <= i < len(book.count)
        for i in indices
    ) or len(set(indices)) != len(indices):
        raise ValueError("Expected distinct zero-based opening cohort indices")
    return np.asarray(indices, dtype=int)


def cohort_values(indices, counts, guaranteed, total):
    """Closing lives and per-survivor accounts, zero after the last exit."""
    values = {}
    for i, count, base, wealth in zip(indices, counts, guaranteed, total, strict=True):
        prefix = f"cohort_{i}_"
        values[prefix + "lives"] = count
        values[prefix + "guaranteed"] = base if count else 0.0
        values[prefix + "bonus"] = wealth - base if count else 0.0
        values[prefix + "reserve"] = count * wealth
    return values


def runoff_cohorts(book, indices, year, p, shocks):
    """Only track requested rows, using the same stressed decrements as runoff."""
    mortality, lapse, mass = shocks
    age = book.age[indices]
    birth = np.floor(year - age).astype(int)
    remaining = book.remaining(p)[indices]
    count = book.count[indices]
    guaranteed = book.guaranteed[indices]
    initial = guaranteed + book.bonus[indices]
    premium = book.premium[indices]
    k = 0
    while True:
        count = decrements(
            count,
            book.sex[indices],
            age + k * p.dt,
            birth,
            remaining - k,
            p,
            mortality,
            lapse,
            mass if k == 0 else None,
        )[3]
        guaranteed = (guaranteed + premium) * p.guaranteed_growth
        yield count, guaranteed, initial, premium
        k += 1


def outer_year(book, year, p, rng, growth, *, cohorts=()):
    """Common year-one business. The rate is fixed before market paths diverge."""
    flows = []
    size = book.count.sum()
    indices = cohort_indices(book, cohorts)
    positions = indices.copy()
    for k in range(p.periods):
        n = 0
        if p.new_business:
            if p.arrival_alpha == p.arrival_beta == 1:
                rate = rng.uniform(p.arrival_min, p.arrival_max)
            else:
                draw = rng.beta(p.arrival_alpha, p.arrival_beta)
                rate = p.arrival_min + (p.arrival_max - p.arrival_min) * draw
            n = rng.poisson(rate * size * 4 * p.dt)
        if n:
            entrants = synthetic(rng, n, p, new=True)
            book, groups = _merge(
                Portfolio(
                    *(
                        np.concatenate((getattr(book, name), getattr(entrants, name)))
                        for name in vars(book)
                    )
                ),
                return_groups=True,
            )
            # Track the representative pool even when entrants join it.
            active = positions >= 0
            positions[active] = groups[positions[active]]
        remaining = book.remaining(p)
        birth = np.floor(year + k * p.dt - book.age).astype(int)
        counts = decrements(book.count, book.sex, book.age, birth, remaining, p)
        guaranteed = (book.guaranteed + book.premium) * p.guaranteed_growth
        total = (book.guaranteed + book.bonus + book.premium) * growth
        live = counts[3] > 0
        snapshot = None
        if indices.size:
            active = positions >= 0
            current = positions[active]

            selected = np.zeros((3, len(indices)))
            selected[:, active] = (
                counts[3, current],
                guaranteed[current],
                total[current],
            )
            snapshot = cohort_values(indices, *selected)
            positions[active] = np.where(
                live[current], np.cumsum(live)[current] - 1, -1
            )
        # The outer year's values already include credited interest.
        flows.append(
            Flow(
                book.count @ book.premium,
                counts @ guaranteed,
                counts @ total,
                np.zeros(4),
                counts[3].sum(),
                n,
                snapshot,
            )
        )
        book = Portfolio(
            book.sex[live],
            book.age[live] + p.dt,
            book.exit_age[live],
            counts[3, live],
            guaranteed[live],
            (total - guaranteed)[live],
            book.premium[live],
        )
    return flows, book


def runoff(book, year, p, years, *, mortality=1.0, lapse=1.0, mass=None):
    """Precompute the deterministic parts of a closed-book Q projection.

    Each account is its initial wealth times cumulative credited growth
    plus its level premium times a common accumulated annuity factor. Only
    those two factors vary by market path. No paths × cohorts cube is needed.
    """
    remaining = book.remaining(p)
    steps = p.steps(years)
    if np.any(remaining > steps):
        raise ValueError("Valuation must cover all contract maturities")
    birth = np.floor(year - book.age).astype(int)
    count = book.count
    guaranteed = book.guaranteed
    wealth = guaranteed + book.bonus
    flows = []
    for k in range(steps):
        counts = decrements(
            count,
            book.sex,
            book.age + k * p.dt,
            birth,
            remaining - k,
            p,
            mortality,
            lapse,
            mass if k == 0 else None,
        )
        guaranteed = (guaranteed + book.premium) * p.guaranteed_growth
        flows.append(
            Flow(
                count @ book.premium,
                counts @ guaranteed,
                counts @ wealth,
                counts @ book.premium,
                counts[3].sum(),
            )
        )
        count = counts[3]
    return flows
