"""Bounded, ordered execution of independent simulation units."""

import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
from threadpoolctl import threadpool_limits


def positive_int(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"Expected a positive integer, got {n!r}")
    return int(n)


def _initialize_worker():
    # NumPy and SciPy have already loaded their native libraries. Only change
    # the child, never the caller or another pool in the same interpreter.
    threadpool_limits(limits=1, user_api="blas")


class _Execution:
    def __init__(self, workers, backend):
        self.workers = workers
        self.backend = backend if workers > 1 else "serial"
        self.closed = False
        self.executor = None

    def map(self, fn, items):
        """Bound pending inputs and out-of-order results, including on Python 3.10."""
        if self.closed:
            raise ValueError("The simulation pool is closed")
        if self.backend == "serial":
            yield from map(fn, items)
            return
        if self.executor is None:
            if self.backend == "process":
                self.executor = ProcessPoolExecutor(
                    max_workers=self.workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize_worker,
                )
            else:
                self.executor = ThreadPoolExecutor(max_workers=self.workers)
        pending = deque()
        try:
            for item in items:
                pending.append(self.executor.submit(fn, item))
                if len(pending) >= self.workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


@contextmanager
def execution(workers, backend):
    """Borrow an active pool or own one for the duration of a simulation."""
    workers = positive_int(workers)
    if isinstance(backend, _Execution):
        if backend.closed:
            raise ValueError("The simulation pool is closed")
        if workers not in (1, backend.workers):
            raise ValueError("Worker count conflicts with the simulation pool")
        yield backend
        return
    if backend not in ("thread", "process"):
        raise ValueError("Expected backend='thread', 'process' or an active pool")
    pool = _Execution(workers, backend)
    try:
        yield pool
    finally:
        pool.closed = True
        if pool.executor is not None:
            pool.executor.shutdown(wait=True, cancel_futures=True)


def process_pool(workers):
    """Reuse spawned workers across calls with 'with process_pool(n) as pool'.

    Pass backend=pool to each simulation inside the block. The pool owns the
    worker count. One worker always uses the calling process.
    """
    return execution(workers, "process")
