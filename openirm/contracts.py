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

    @property
    def reserve(self):
        return self.count @ (self.guaranteed + self.bonus)

    def remaining(self, p):
        return np.maximum(
            1, np.ceil((self.exit_age - self.age) * p.periods - 1e-10)
        ).astype(int)


def _ages(rng, n, mean, sd, low, high):
    lo, hi = ndtr((low - mean) / sd), ndtr((high - mean) / sd)
    if lo == hi:
        raise ValueError(
            "Age distribution has no representable mass in the specified range"
        )
    probabilities = np.maximum(np.nextafter(0.0, 1.0), rng.uniform(lo, hi, n))
    return np.clip(mean + sd * ndtri(probabilities), low, high)


def _merge(book):
    # A representative supplies ages. Weight accounts and premium by lives,
    # including zero initial accounts for entrants (eqs. 19 and 20).
    keys = np.stack((book.sex, np.floor(book.age), np.floor(book.exit_age)), axis=1)
    _, first, groups = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    groups = groups.ravel()
    counts = np.bincount(groups, weights=book.count)

    def average(values):
        return np.bincount(groups, weights=values * book.count) / counts

    return Portfolio(
        book.sex[first],
        book.age[first],
        book.exit_age[first],
        counts,
        average(book.guaranteed),
        average(book.bonus),
        average(book.premium),
    )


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


def outer_year(book, year, p, rng, growth):
    """Common year-one business. The rate is fixed before market paths diverge."""
    flows = []
    size = book.count.sum()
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
            book = _merge(
                Portfolio(
                    *(
                        np.concatenate((getattr(book, name), getattr(entrants, name)))
                        for name in vars(book)
                    )
                )
            )
        remaining = book.remaining(p)
        birth = np.floor(year + k * p.dt - book.age).astype(int)
        counts = decrements(book.count, book.sex, book.age, birth, remaining, p)
        guaranteed = (book.guaranteed + book.premium) * p.guaranteed_growth
        total = (book.guaranteed + book.bonus + book.premium) * growth
        # The outer year's values already include credited interest.
        flows.append(
            Flow(
                book.count @ book.premium,
                counts @ guaranteed,
                counts @ total,
                np.zeros(4),
            )
        )
        live = counts[3] > 0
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
            )
        )
        count = counts[3]
    return flows
