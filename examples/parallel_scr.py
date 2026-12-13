"""Time a fixed nested workload and verify both SCR estimates against serial."""

import argparse
from statistics import median
from time import perf_counter

from openirm import Parameters, compute_SCR, process_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--outer", type=int, default=16)
    parser.add_argument("--inner", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dt", type=float, default=Parameters.dt, help="Step in years")
    parser.add_argument(
        "--bond-years",
        type=float,
        default=Parameters.bond_years,
        help="Bond tenor in years",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    settings = Parameters(dt=args.dt, bond_years=args.bond_years)
    reference = None

    def measure(backend):
        nonlocal reference
        start = perf_counter()
        result = compute_SCR(
            "2022-10-15",
            args.outer,
            args.inner,
            4096,
            seed=42,
            backend=backend,
            parameters=settings,
        )
        elapsed = perf_counter() - start
        if reference is None:
            reference = result
        elif result != reference:
            raise AssertionError(f"SCR mismatch {result} vs {reference}")
        return elapsed

    serial = [measure("thread") for _ in range(args.repeats)]
    with process_pool(args.workers) as pool:
        first = measure(pool)
        reused = [measure(pool) for _ in range(args.repeats)]
    print(f"{args.outer} x {args.inner} conditional paths, {args.workers} workers")
    print(f"{settings.bond_years:g}-year bonds, {settings.term} steps to maturity")
    for label, times in (
        ("Serial", serial),
        ("First call", [first]),
        ("Reused", reused),
    ):
        print(
            f"{label:12} {median(times):.3f} s  ({min(times):.3f} to {max(times):.3f})"
        )
    print(f"Speedup with reuse {median(serial) / median(reused):.2f}x")


if __name__ == "__main__":
    main()
