# Performance and parallelization plan

The first goal is to reduce the time per nested SCR calculation while
preserving the published benchmark. A separate research question is how
to extend interest rate shocks beyond the maturities covered by PCA.
Changing this assumption can move capital even when all accounting checks
pass. Direct PCA with a 10-year forward shock decay is now the default
for new simulations. The original refit is available as `nss_legacy`.
The [research note](curve-stress/curve-stress.pdf) and
[experiment](curve-stress/README.md) document this part of step 6.3.
The [process backend](../openirm/parallel.py) implements step 6.2.
The simulator still defaults to one worker.

## What already saves time

* [Runoff](../openirm/contracts.py) precomputes decrement-weighted cash
  flows once per closed book and stress. Only two accumulation factors
  vary by market path. Both estimators use the same paths.
* [Simulation](../openirm/simulation.py) streams market dates, vectorizes
  across paths and uses batches of up to 2,048. Threads or processes work on
  batches or independent conditional valuations. A single batch cannot
  use additional batch workers.
* [SCR](../openirm/api.py) can retain just the conditional means when
  running in memory. [Checkpoints](REPRODUCIBILITY.md) let file-based runs
  recover completed work. Use detailed traces only when needed.

Start with one worker for nested runs and benchmark the intended workload.
On the [pilot workload](VALIDATION.md#performance-and-curve-stress-pilots),
two threads helped AC0, while eight threads slowed conditional AC1.
The best choice depends on the number of paths, curve and hardware.

## Bond pricing and portfolio rollover

The [market generator](../openirm/market.py) computes the deterministic
log-price coefficients and the two factor loadings once per batch. With
enough paths, it prices one row per maturity across paths. Subtraction
and exponentiation reuse the new matrix product. A transposed view keeps
the public shape `(paths, term)`. Each date owns its price storage, so
retaining one date while the generator advances is safe.

The two [bond ladders](../openirm/bonds.py) store face amounts separately.
At the start of a period, purchases and new debt use the longest quoted
price. At the close, the oldest positions settle at par and each new
trade has one period less to maturity. The survivors use the first
`term - 1` closing prices. The vector layout removes the shortest vector
and appends the trade by reference. Traces can read a single maturity
directly. Only the closing balance needs full face matrices.

The [configured tenor](CONFIGURATION.md#bond-maturities) determines the
width. The layout is selected for each actual batch, including a short
final batch, independently of worker count.

| Quoted maturities | Use maturity vectors starting at |
| --- | ---: |
| 2–16 | 512 paths |
| 17–129 | 1,024 paths |
| 130 or more | Use the path-by-maturity matrix at all batch sizes |

These are execution heuristics. For small batches, one matrix reduction
is cheaper than many short vector operations. The matrix path also covers
very wide portfolios, including daily history. For up to 128 surviving
positions the vector calculation follows NumPy's contiguous reduction
order. It sums short rows in sequence, or combines eight partial sums
pairwise and adds the remainder. Wider rows use NumPy's native recursive
reduction. This avoids changes in later trades caused by rounding in a
different summation order. Exact replay across all numerical libraries
and hardware is still implementation-dependent.

Use the [timing example](../examples/parallel_scr.py) to compare a default
run with another supported grid on your machine. Changing the grid also
changes the model, so compare implementations on the same grid.

```sh
python examples/parallel_scr.py --workers 8
python examples/parallel_scr.py --workers 8 --dt 0.5 --bond-years 2.5
```

See the [comparison with the previous implementation](VALIDATION.md#bond-portfolio-validation)
for timing and numerical checks. The optimization requires only NumPy
and leaves the estimator, random streams and accounting equations unchanged.

## Running with processes

Use the [guarded Python example](../README.md#parallel-simulations) or
`--backend process --n-workers 4` on any simulation CLI command. The
backend is an execution setting, independent of the model parameter CSV.

| API | Worker arguments | Units of work |
| --- | --- | --- |
| `Model.outer`, `Valuation.sample` | `workers=4, backend="process"` | Physical P batches or prepared Q batches |
| `p_simulation`, `AC0_simulation` | `n_workers=4, backend="process"` | P or AC0 batches, with optional reports and checkpoints |
| `q_simulation` | `n_workers=4, backend="process"` | Whole AC1 scenarios or a queue of inner batches |
| `compute_SCR` | `n_workers=4, backend="process"` | One pool shared by AC0 and AC1. The coordinator generates P serially |
| `generateData_openIRM` | Existing `n_workers` argument and `backend="process"` | One pool across P, Q and all dates |

Inside a `with process_pool(4) as pool:` block, pass `backend=pool` to
reuse the same workers across calls. Omit the optional worker count. For
`generateData_openIRM` pass the matching count. Workers start lazily.
One worker always runs serially. With several workers, omitting the
backend retains threads. The process backend uses Python's spawn method
on all platforms. Run from an importable script with a guarded entry point
or the CLI. Interactive interpreters can fail to start workers.

### Scheduling and reproducibility

* With at least as many unfinished AC1 rows as workers, a task prepares and
  values one entire row. In-memory SCR returns only the conditional means
  to the coordinator. File runs transfer samples and any requested reports.
* If fewer rows remain at dispatch and at least one needs multiple native
  batches, the coordinator prepares each valuation once. It submits
  `(scenario, batch)` work to one queue shared across those rows. This
  avoids nested pools. The choice is made once per stage or resume.
  Uneven row sizes can still leave workers idle.
* A native batch has up to 2,048 paths. Subdividing it would change how the
  generator consumes random numbers. Ordered collection preserves the
  original scenario IDs, batch indices and final short batch. Each row's
  actual draws are concatenated before taking its mean. A single batch in
  isolation cannot benefit from more workers.
* Workers receive the caller's model or prepared valuation. The bundled
  historical portfolio retains its strided columns during serialization so
  reserve calculations keep the same reduction order. Each child limits
  supported BLAS libraries to one thread with `threadpoolctl`. The caller's
  BLAS settings are unchanged.
* At most one task per worker is outstanding on each map. Only the
  coordinator writes checkpoints and reports, in input order. See
  [recovery](REPRODUCIBILITY.md#what-survives-an-interruption). Processes
  have separate memory. Budget for model copies, serialization, traces and
  retained output samples. Full reports and frequent Q CSV rewrites can
  dominate a large run.

### Choosing a worker count

Start with serial execution for short jobs. Try four processes for longer
runs, then benchmark the physical and logical core counts with your real
outputs. Standalone P is often faster serially because moving its records
between processes is relatively expensive. Compare first-call and reused
pool timings separately. The [measurements](VALIDATION.md#process-backend)
include both whole-row and inner-batch scheduling.

## Phase 6. Faster execution

| Step | Work | Evidence to collect |
| --- | --- | --- |
| 6.1 | Build a reproducible benchmark suite for AC0, P, AC1 and full SCR. | Separate curve stress, runoff, projection and output. Record time, peak memory, attempts per fit and objective evaluations. |
| 6.2 | Implemented a process pool across scenarios and inner batches. | Extend the measurements to large file-based studies, peak memory and additional platforms. |
| 6.3 | Reduce the cost of the benchmark NSS refit and evaluate direct PCA stresses separately. | Check fitted curves, the long end and capital using the [comparison below](#how-to-stress-the-curve). |
| 6.4 | Reuse prepared valuations for repeated conditional studies. | Measure the break-even point for saving, validating and reloading prepared states. |
| 6.5 | Implemented [NumPy bond pricing and portfolio rollover](#bond-pricing-and-portfolio-rollover). | Profile again before considering compiled kernels. Include compilation time, numerical drift, installation cost and performance across platforms. |
| 6.6 | Partition independent scenarios or dates across machines. | Verify complete, duplicate-free scenario coverage, deterministic aggregation, failure recovery and transfer cost. |

Start 6.1 with the pilot settings, then vary dates, seeds, sample sizes,
calibration sources, reporting and checkpoint use. Include studies with
many more inner paths. Curve fitting is paid once per outer scenario.
Projection time grows with the inner sample count. Report repeated runs
and dispersion on the same machine, including CPU, software versions,
power mode, BLAS settings and worker count. Avoid timing assertions in CI.

For 6.2, measure the cost of serializing inputs per task before adding a
worker-local input cache. Such a cache would need to distinguish changes
of date, book, calibration and parameters across uses of the same pool.

For 6.4, callers can already reuse the valuation returned by
`model.at_one(row, book)` for new inner samples with different seeds.
The outer scenario remains the same. A persistent cache would need the
complete P state, book, calibration, stresses, settings, curve policy
and implementation version in its key. Reject stale entries. Reuse
never increases the number of independent outer observations.

## How to stress the curve

[Sections 3.1, 6.1 and 6.7.2 of the EAJ paper](https://link.springer.com/article/10.1007/s13385-025-00435-6)
describe the continuous initial curve, the three PCA shocks and bond
revaluation at year one. On the [Python grid](CALIBRATION.md#yield-curve-pca),
the target at maturity $T_i$ is

$$
y^*(T_i) = y_0(T_i) + \sum_{k=1}^3 L_{ik} z_k .
$$

Here $y_0$ is the initial NSS zero yield in decimal units, $L$ contains
the loading columns and $z$ is the vector of score shocks. Keep the whole
base curve, including its residual outside the first three components.
With the bundled data, the last grid point is 27 years. The default
conditional projection uses absolute times out to year 71 and requests
bond maturities up to year 74. That leaves much of the curve unspecified
by the shocks.

### Preserve the benchmark

[The current fit](../openirm/risk.py) approximates the target by optimizing
four NSS betas and two log decay times. The restart rule can trigger up to
five searches per scenario. The interval from 0.1 to 50 years for each
decay time is an early-exit test. The returned best candidate can be
outside it.

First, reuse the positive-tenor basis calculations and reduce temporary
allocations while preserving the original zero-tenor handling elsewhere.
Keep the objective, search order, restarts and tolerances fixed. Check
both the fitted nodes and extrapolated curve. A faster solver can change
the selected minimum substantially, as the [migration log](MIGRATION.md)
shows. Treat a change in fitted curves as a model comparison.

### Direct PCA shocks in Python

Use the base NSS curve and precompute three smooth shock functions once
per PCA input. For each loading, interpolate $H_k(T_i)=T_i L_{ik}$ with
$H_k(0)=0$. A natural cubic spline was used in the pilot. Define
$H(T)=\sum_k z_k H_k(T)$. The stressed discount factor and instantaneous
forward then satisfy

$$
D^*(0,T)=D_0(0,T)\exp[-H(T)], \qquad f^*(0,T)=f_0(0,T)+H'(T).
$$

Deriving both from one function keeps discounting and forwards consistent.
For background on interpolation and forward stability, see
[Hagan and West (2006)](https://bank.uni-hohenheim.de/uploads/media/Hagan_and_West__2006__-_Interpolation_Methods_for_Curve_Construction.pdf).
At positive maturities the yield change is $H(T)/T$. At zero use the
derivative limit. This reproduces the shock at each grid point and needs
no per-scenario optimizer. In [G2++](../openirm/market.py), add $H$ to
the integrated deterministic shift and $H'$ to the instantaneous shift.
Use the same curve to revalue both ladders at year one and to project Q,
preserving the realized P factors. The log price change for a bond from
time $t$ to $T$ at fixed factors is $H(t)-H(T)$.

**The main economic choice is the long end.** Let $U$ be the last PCA
maturity. For $s>0$ the direct method uses

$$
H(U+s)=H(U)+h H'(U)\left(1-\exp(-s/h)\right).
$$

The forward shock joins continuously and decays towards zero. The base
long-run forward is preserved. The zero yield shock fades more slowly.
The default $h=10$ is the middle of the tested 5, 10 and 20 year cases.
Future comparisons could include a persistent forward
shock and, where credible long-maturity data exist, an empirically
estimated extension. These are sensitivity cases. Choose a policy using
the intended economic assumptions and independent evidence. Assess the
endpoint derivative and forward smoothness, especially for custom grids.

The study script also fixes both NSS decay times at their original values
as a comparator.
With NSS basis matrix $B$, solve $B A \approx 100 L$ once by least squares
and update the four betas by $A z$ for each scenario. The factor 100
converts decimal yields to percentage points. Check conditioning and
the short end. This keeps the six-parameter interface but can distort
the intended grid shocks and still extrapolates implicitly.

### Acceptance checks

1. For performance-only changes, compare samples, both capital estimates,
   scenario ordering and resumed runs against the serial benchmark for
   identical seeds and path counts. Preserve random stream boundaries.
2. For alternative curves, test zero shock, single-component and combined
   stresses, extreme quantiles, near-zero rates and nonstandard grids.
   Check node errors, short and long forwards, discount factors, bond
   prices and continuity through the last maturity. Verify the forward
   is the derivative of the negative log discount factor.
3. Use paired paths to compare year-one revaluation, AC1, loss ranks and
   the 99.5% quantile, reporting sampling uncertainty across dates and
   seeds. Validate tail estimates on appropriately sized studies.
   Passing capital identities alone cannot select an extrapolation.
4. Keep alternative assumptions explicit in Python, CLI, CSV, experiment
   fingerprints and checkpoint validation. Keep the benchmark available.
   Run the [test suite and capital checks](VALIDATION.md#reproduce) and
   the applicable [MATLAB comparisons](../tools/migration/README.md).

## Phases 7 and 8

**7. Statistical efficiency.** Compare antithetic and control variates,
quasi-Monte Carlo, importance sampling, adaptive inner allocation near
the loss quantile and multilevel methods. Evaluate bias, variability,
coverage and runtime at fixed precision against independent reference
runs. Preserve the baseline estimator for reproducibility.

**8. Optional GPU execution.** Revisit once profiling shows that path
generation or projection dominates. Include device transfers, precision,
memory, compilation and the cost of maintaining a portable CPU fallback.
Measure end-to-end benefit for large inner batches.
