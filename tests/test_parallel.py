"""Use real spawned workers. Check streams, reduction order and pool lifetime."""

import os
import pickle
from threading import get_ident

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from openirm import Analysis, Model, Reporting, compute_SCR, process_pool
from openirm.experiment import BATCH_SIZE

DAY = "2022-10-15"


@pytest.fixture(scope="module")
def pool():
    with process_pool(3) as active:
        yield active


def _worker_info(index):
    threads = [
        lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"
    ]
    return index, os.getpid(), threads


def test_spawn_and_bounded_input(pool):
    before = _worker_info(0)
    consumed = []

    def inputs():
        for i in range(10):
            consumed.append(i)
            yield i

    results = pool.map(_worker_info, inputs())
    first = next(results)
    assert consumed == [0, 1, 2]
    for i, (index, pid, threads) in enumerate([first, *results]):
        assert i == index
        assert pid != os.getpid()
        assert all(n == 1 for n in threads)
    assert _worker_info(0) == before


def test_validation_and_lifetime():
    v = Model.load(DAY).at_zero()
    with pytest.raises(ValueError, match="backend"):
        v.sample(2, backend="invalid")
    with pytest.raises(ValueError, match="positive integer"):
        v.sample(2, backend="process", workers=False)
    with process_pool(1) as active:
        with pytest.raises(ValueError, match="conflicts"):
            v.sample(2, backend=active, workers=2)
        assert next(active.map(_worker_info, [0]))[1] == os.getpid()
    with pytest.raises(ValueError, match="closed"):
        v.sample(2, backend=active)


def test_historical_book_keeps_reduction_order(pool):
    model = Model.load(DAY)
    copy = pickle.loads(pickle.dumps(model.book))
    assert copy.count.strides == model.book.count.strides
    assert copy.reserve == model.book.reserve
    valuation = model.at_zero()
    serial, parallel = Analysis(), Analysis()
    expected = valuation.sample(8192, analysis=serial)
    actual = valuation.sample(8192, analysis=parallel, backend=pool)
    for key in ("direct", "indirect"):
        np.testing.assert_array_equal(expected[key], actual[key])
    assert parallel.diagnostics == serial.diagnostics
    parallel.diagnostics.assert_identities()


def test_ordered_p_and_prepared_q(pool):
    model = Model.load(DAY, {"portfolio_size": 80})
    n = BATCH_SIZE + 3
    expected = list(model.outer(n, seed=19))
    actual = list(model.outer(n, seed=19, backend=pool))
    assert actual == expected
    row = dict(actual[-1], scenario_id="custom-last")
    valuation = model.at_one(row, model.business()[1])
    opts = Reporting(trace="assets", mean_only=True, diagnostics=True, cohorts=(0,))
    serial, parallel = Analysis(opts), Analysis(opts)
    left = valuation.sample(n, seed=3, analysis=serial)
    right = valuation.sample(n, seed=3, analysis=parallel, backend=pool)
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])
    for key in serial.means:
        np.testing.assert_array_equal(serial.means[key], parallel.means[key])
    assert parallel.diagnostics == serial.diagnostics
    parallel.diagnostics.assert_identities()


@pytest.mark.parametrize("outer,inner", [(4, 9), (2, BATCH_SIZE + 3)])
def test_scr_uses_one_pool_and_preserves_means(pool, monkeypatch, outer, inner):
    # More rows than workers uses one task per row. With two long rows the
    # same pool handles four batches. A short last batch must not get half the weight.
    args = (DAY, outer, inner, BATCH_SIZE + 1)
    options = {"seed": 19, "parameters": {"portfolio_size": 80}}
    expected = compute_SCR(*args, **options)
    counts = []
    original = pool.map

    def track(fn, items):
        counts.append(0)
        for result in original(fn, items):
            counts[-1] += 1
            yield result

    monkeypatch.setattr(pool, "map", track)
    caller = get_ident()
    events = []

    def notify(e):
        assert get_ident() == caller
        events.append(e)

    actual = compute_SCR(
        *args, backend=pool, reporting=Reporting(progress=notify), **options
    )
    assert actual == expected
    assert counts == [2, 4]
    assert [
        e["completed"]
        for e in events
        if e["stage"] == "AC1" and e["event"] == "progress"
    ] == list(range(1, outer + 1))


def test_worker_failure_keeps_pool_usable(pool):
    valuation = Model.load(DAY, {"portfolio_size": 60}).at_zero()
    events = []
    collector = Analysis(Reporting(progress=events.append))
    with pytest.raises(ValueError, match="Expected direct, indirect or both"):
        valuation.sample(8, method="unknown", backend=pool, analysis=collector)
    assert events[-1]["event"] == "error" and collector.paths == 0
    actual = valuation.sample(8, backend=pool, method="direct")
    np.testing.assert_array_equal(actual["direct"], valuation.sample(8)["direct"])
