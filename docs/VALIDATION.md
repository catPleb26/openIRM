# Validation results

The migration was tested with CPython 3.12 and 3.14 on Windows using NumPy
2.5.5 and SciPy 1.18.1. The original Python 3.14 run passed 26 tests. A wheel
installation loaded all 2,676 dates and ran a nested simulation from an
isolated import directory. All 89 calibration dates completed a smoke test
of AC0, P and conditional AC1. The three schemes were also exercised with
annual, half-yearly, tenth-year and monthly steps on 2022-10-15.

The model configuration branch passed all 59 tests on CPython 3.14,
including the original suite. The added cases cover a deterministic
benefit payment with protected stock and a binding cap, a synthetic book
with custom management and arrival settings, and paired AC0 and AC1 checks
on 4,096 paths each. With matching sample counts and seeds, the saved
SCR draws match the standalone AC files byte for byte. All 16 date-based
comparisons below, nine MATLAB stress cases and 22 archived estimates
passed again. The largest absolute paired statistic was 1.576 across the
16 dates and stages, below the four-standard-error threshold.

## Python 2.0.0 distribution

On 13 December 2026, all 177 tests passed on Windows with Python 3.14.7,
NumPy 2.5.5 and SciPy 1.18.1, including the Python and R tutorials.
The [eight-date checks](#available-capital) used 8,192 paired draws per
stage, exact sampling and seed 42. The serial and four-process reports
were identical with direct PCA. The largest absolute paired statistic
was 1.632 with direct PCA and 1.576 with legacy NSS, both below the
unchanged four-standard-error threshold. The nine MATLAB stress cases,
22 archived estimates and 2,676 opening portfolio comparisons passed.

The [release checks](RELEASING.md) verified the source archive and wheel
at about 84.5 MB each, including byte comparisons of all 20 model inputs
with the checkout. The wheel ran outside the checkout on Linux with
Python 3.10 and on Windows and macOS with Python 3.14. These checks cover
the installed version and CLI, all eight annual archives, accounting
identities and execution of a small nested calculation. The nested sample
size serves only to exercise the installed code.

## Simulation diagnostics

All 70 tests passed on CPython 3.14, including the 59 pre-existing tests.
The [diagnostics tests](../tests/test_diagnostics.py) reconstruct the
discounted bank and trading flows independently, reconcile the stock
trades and bond ladder, and sum selected cohort accounts back to the
portfolio. They check means and standard errors with unequal batches of
2,048 and three paths and verify the same capital samples with and without
reporting. Additional tests cover file output, ordered callbacks and errors.

Both capital validators now call `assert_identities()` for the
[scaled pathwise checks](DIAGNOSTICS.md#interpret-the-mathematical-checks).
They independently recompute the mean and standard error of paired differences
from the capital samples and compare both with the online estimates.
The 16 date-based runs and nine stress cases passed again, as did the 22
archived MATLAB comparisons. The largest absolute paired statistic in the
date-based runs remained 1.576.

## Checkpoint recovery and reproducibility

All 87 tests passed on CPython 3.14. The 17 new
[recovery tests](../tests/test_reproducibility.py) cover P and AC0 runs
with unequal batches, conditional rows with different inner counts, all
three Q publication policies, nested SCR, date batches and CLI recovery.
They compare saved CSVs, diagnostic reports and NumPy archives byte for
byte with uninterrupted runs. They also check scenario reordering, named
IDs, older positional inputs, incompatible settings, changed market files
and corrupt checkpoints or metadata.

In a separate process test, a nested run exited abruptly after its first
AC1 row. A new process resumed it with two workers. Both SCR values and
the SHA-256 digests of all ten output files matched a fresh run. The
[experiment manifest](REPRODUCIBILITY.md#experiment-records) records
attempt times and worker counts, so the manifests themselves differ.
All 16 date-based capital checks, nine legacy stress cases and 22 archived
comparisons passed. The largest absolute paired statistic for the eight
dates was 1.576. The Python and CLI examples from an isolated wheel
installation produced matching experiment IDs and SCR values.

## Risk fitting and yield PCA

All 106 tests passed on CPython 3.14. The 19 new
[calibration tests](../tests/test_calibration.py) cover tail matching,
empirical recovery, equity return variance, custom sources, date selection,
PCA reconstruction and calibrated P and Q file runs. The 1,877 OIS curves
reproduce the bundled MATLAB loadings to within 2e-12 in absolute value.
The first three components explain 99.954% of total sample variance.
The [guide](CALIBRATION.md) produced byte-identical calibration files via
the CLI and Python from an isolated wheel installation.

All 16 standard capital comparisons, nine MATLAB stress cases and
22 archived estimates passed again. The largest absolute paired statistic
for the standard comparisons was 1.576. For a separate run on 2022-10-15
with the PCA cutoff and equity fit both set to that date, the paired
statistics were 0.179 for AC0 and -1.620 for AC1 at 8,192 paths each.
Both runs also passed the pathwise diagnostics.

## Daily history generation

See the [full-period comparison](HISTORY_VALIDATION.md) for reproduction
of the paper path, generated-history capital checks, source data and timings.
The [history tests](../tests/test_history.py) run in the standard Python CI
job. The complete historical study uses the original stock series separately.

## What is checked

| Paper result | Evidence |
| --- | --- |
| Equations 2–10 | Initial curve fit, integrated variance, physical drift, mean short rate and log return, and conditional discounted stock and bond values |
| Proposition 1 | Guaranteed, bonus and total reserve recursions using independently aggregated exits |
| Theorem 2.1 and equation 37 | Assets equal technical reserve plus free reserve, equity and debt. Own funds change by surplus plus capital injections |
| Remark 5.3 | Discounted bank flows recover opening debt in expectation. A deterministic refinancing example also matches the closed-form direct and indirect values |
| Corollary 5.5 | Surplus plus benefits equals opening reserve less closing reserve plus premium and net market gains |
| Corollary 5.7 | Analytical one-step bond expectation and empirical martingale checks for stock, bonds and a dynamically rebalanced portfolio |
| Theorem 5.8 | Full runoff, pathwise reconciliation of the two PVs through discounted trading gains, and paired comparisons of conditional means |
| Equations 73–74 | A known empirical loss distribution distinguishes the 99.5% quantile from the old tail choice |

Each projection independently computes assets and liabilities. At each step
the absolute imbalance must be at most 1e-10 times the larger of opening
assets, current assets plus debt, and one unit. The direct and indirect PVs
are computed independently. Neither is used to set or correct the other.

## Direct PCA validation

All 138 tests passed on Windows with Python 3.14.7. The
[curve tests](../tests/test_curve_stress.py) include a constant yield
shift with closed-form bond prices, irregular grids, the origin, the
forward derivative, CLI overrides, legacy P files and resume conflicts.
Two combined stresses on each of the 89 bundled simulation curves
reproduced the PCA nodes and positive, finite initial discount factors
through year 74. Both AC1 methods passed the checks below. The nine
legacy stress fixtures, 22 archived estimate comparisons and all 2,676
opening portfolio comparisons passed again.

In the [integrated study](curve-stress/README.md), median conditional
runtime over three repeats fell from 16.163 seconds with `nss_legacy`
to 3.949 seconds with `pca_direct`. Median absolute changes in direct
conditional capital were 147.8 million for that switch and 39.1 million
when varying just the decay time from 5 to 20 years. All 80 diagnostic
valuations passed. The [paper](curve-stress/curve-stress.pdf) reports
the assumptions, paired standard errors and sample limitations.

On the same machine with one OpenBLAS thread, `nss_legacy` reproduced
all 32,768 pre-change AC1 draws exactly (16 states, 1,024 paths, two
estimators). For direct PCA the largest absolute path difference from
the initial prototype was 0.0000344 model currency units, rounded up.
Restoring the prototype's multiplication order in the integral of the
forward shock eliminated the difference. The tables and paper use the
integrated implementation.

## Process backend

All 148 tests passed locally on Windows. The
[process tests](../tests/test_parallel.py) use spawned workers and
check bounded submission, ordered P records, both AC0 and AC1 sample
arrays, diagnostics, unequal batch sizes and worker failures. A historical
opening portfolio exposed a rounding issue during development. Serializing
the columns separately changed the stride of the count array and the
order of the reserve dot product. The packaged implementation transfers
the interleaved accounts together. The 8,192-path AC0 regression for
2022-10-15 checks exact agreement of both arrays and the diagnostics.

The [recovery tests](../tests/test_reproducibility.py) interrupt a file
run and change backend and worker count when resuming. They compare the
hashes and bytes of saved draws, traces and diagnostics with uninterrupted
serial output. These cover a named scenario, mixed inner counts and
switching from whole scenarios to indexed inner batches.

On Windows, the serial and four-process capital validators produced
identical printed results on all eight dates with direct PCA. The largest
absolute paired statistic across AC0 and AC1 was 1.632. The four-process
legacy run reached 1.576. All cases passed the same pathwise identities
and four-standard-error check. The nine MATLAB stress cases, 22 archived
estimate comparisons and 2,676 opening portfolios also passed.

### End-to-end timing

On 13 December 2026 the [timing example](../examples/parallel_scr.py) ran
on Windows, Ryzen AI 7 350 (eight physical cores, battery power), CPython
3.14.7, NumPy 2.5.5 and SciPy 1.18.1. It used eight spawned workers and one
OpenBLAS thread per process, including the caller. Each in-memory SCR used
the bundled 2022-10-15 opening, seed 42, 4,096 AC0 paths, quarterly exact
sampling, direct PCA with 10-year forward shock decay and both estimators.
Both SCR results matched the serial calculation exactly on every repeat.

| Outer × inner | Serial seconds | First process call | Reused pool seconds | Speedup with reuse |
| --- | ---: | ---: | ---: | ---: |
| 16 × 1,024 | 5.266 (5.256–5.312) | 5.526 | 1.155 (1.149–1.251) | 4.56× |
| 2 × 8,192 | 3.575 (3.557–3.750) | 4.650 | 1.106 (1.071–1.209) | 3.23× |
| 64 × 1,024 | 18.168 (18.050–18.326) | 7.279 | 3.013 (3.009–3.036) | 6.03× |

Serial and reused times are medians and ranges of three runs. Each first
call is one observation including worker startup and excluding shutdown.
The two-row case distributes eight inner batches. The others distribute
whole AC1 scenarios. No files or traces were requested. The first call
was slower than serial on both smaller jobs. CPU power, BLAS settings,
reporting and memory pressure can change these comparisons. The small
counts test execution and cannot establish the accuracy of the tail estimate.

Set `OPENBLAS_NUM_THREADS=1` before starting Python to repeat the timings.

```sh
python examples/parallel_scr.py --workers 8
python examples/parallel_scr.py --workers 8 --outer 2 --inner 8192
python examples/parallel_scr.py --workers 8 --outer 64
```

## Bond portfolio validation

The [bond tests](../tests/test_bonds.py) cover redemption at par, purchase
and issue amounts, every maturity in the trace, independent price frames
and the [layout selection boundaries](OPTIMIZATION.md#bond-pricing-and-portfolio-rollover).
All 174 tests passed on Windows, including 26 bond cases.

On 13 December 2026 a separate comparison against `b4d111c` checked bond
terms from 2 through 131 steps. Prices for 2022-10-15 agreed exactly at
512, 1,024, 1,027 and 2,048 paths (seed 333, three quarterly steps).
Three successive rolls and valuations per term also agreed (seed 42).
Eleven grid configurations from annual to 24 steps per year reproduced
the P records, AC0 and AC1 draws, selected traces and AC1 closing balances.
Each used a synthetic book on 2022-10-15, seed 42, 1,025 P paths, 2,051
AC0 paths and 1,025 AC1 paths conditional on the last P record.

For the [eight dates below](#available-capital) the default three-year
quarterly structure reproduced all 262,144 individual estimates bit for
bit on this machine (eight dates × two stages × two estimators × 8,192
paths). This compares each estimator with its own previous output.
The separate paired comparison of direct and indirect means passed
without changing the four-standard-error threshold. The largest absolute
statistic was 1.632 with direct PCA and 1.576 with the legacy NSS fit.
Serial and four-process direct PCA reports were identical. The nine MATLAB
stress cases and 22 archived estimate comparisons passed. The full
[daily replay](HISTORY_VALIDATION.md) matched all 2,676 published states
within the existing tolerances, including both maturity baskets.

### Time saved on a complete SCR calculation

The before and after runs used the same Windows machine and software
as the [process benchmark](#end-to-end-timing), with one OpenBLAS thread
per process. Each run used the 2022-10-15 opening, seed 42, exact sampling,
4,096 AC0 paths, three-year quarterly bonds, direct PCA and both estimators.
For each worker count, both versions first ran a 16 × 128 warm-up. Timed
pairs alternated which version ran first. All SCR results agreed exactly.

| Workers | Outer × inner | Before, seconds | After, seconds | Time saved |
| ---: | --- | ---: | ---: | ---: |
| Serial | 16 × 1,024 | 5.254 (5.017–5.414) | 4.588 (4.434–4.720) | 12.7% |
| Serial | 2 × 8,192 | 3.821 (3.764–4.227) | 3.096 (3.030–3.712) | 19.0% |
| 8 | 16 × 1,024 | 1.243 (1.129–1.319) | 1.093 (1.078–1.127) | 12.0% |
| 8 | 2 × 8,192 | 1.223 (1.201–1.313) | 1.077 (1.018–1.163) | 11.9% |
| 8 | 64 × 1,024 | 3.310 (3.235–3.540) | 2.820 (2.710–2.899) | 14.8% |
| 16 | 64 × 1,024 | 2.129 (2.100–2.422) | 1.843 (1.804–2.041) | 13.4% |

Times are medians with observed ranges over four pairs in serial and six
pairs with a reused process pool. Savings use unrounded medians. These
in-memory runs exclude worker startup, checkpoints and reports. The
observed savings depend on batch size, maturity count and hardware.
Small runs measure performance and give limited information about the
99.5% quantile.

## Available capital

The table shows means in billions of model currency units. Each AC0 run and
each AC1 run uses 8,192 Q paths, seed 42, exact sampling and quarterly steps.
AC1 conditions on one P state per date, the result of `next(model.outer(1))`.
It is not the mean over the outer distribution. The z columns divide the
mean paired difference (direct minus indirect) by its sample standard error.

### Direct PCA with 10-year forward decay

| Date | AC0 direct | AC0 indirect | z | AC1 direct | AC1 indirect | z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2016-10-15 | 2.8922 | 2.8401 | 0.477 | 2.2813 | 2.2729 | 0.210 |
| 2017-10-15 | 4.6766 | 4.6582 | 0.163 | 3.6426 | 3.6624 | −0.464 |
| 2018-10-15 | 4.8340 | 4.8057 | 0.254 | 4.7162 | 4.6897 | 0.433 |
| 2019-10-15 | 3.7009 | 3.8550 | −1.355 | 2.9966 | 2.9779 | 0.400 |
| 2020-10-15 | 4.6040 | 4.4679 | 1.154 | 1.2108 | 1.1716 | 0.779 |
| 2021-10-15 | 6.0990 | 6.0291 | 0.568 | 0.9764 | 1.0083 | −1.421 |
| 2022-10-15 | 6.7037 | 6.6812 | 0.183 | 6.3601 | 6.5044 | −1.632 |
| 2023-10-15 | 8.0125 | 7.9086 | 0.809 | 7.8767 | 7.8496 | 0.367 |

The largest absolute paired statistic was **1.632**. AC0 is unchanged.

### Legacy NSS refit

| Date | AC0 direct | AC0 indirect | z | AC1 direct | AC1 indirect | z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2016-10-15 | 2.8922 | 2.8401 | 0.477 | 1.2578 | 1.2479 | 0.247 |
| 2017-10-15 | 4.6766 | 4.6582 | 0.163 | 4.3498 | 4.3692 | −0.450 |
| 2018-10-15 | 4.8340 | 4.8057 | 0.254 | 4.5028 | 4.4763 | 0.435 |
| 2019-10-15 | 3.7009 | 3.8550 | −1.355 | 2.6729 | 2.6537 | 0.412 |
| 2020-10-15 | 4.6040 | 4.4679 | 1.154 | 1.6393 | 1.5995 | 0.790 |
| 2021-10-15 | 6.0990 | 6.0291 | 0.568 | 0.2294 | 0.2613 | −1.419 |
| 2022-10-15 | 6.7037 | 6.6812 | 0.183 | 8.4819 | 8.6226 | −1.576 |
| 2023-10-15 | 8.0125 | 7.9086 | 0.809 | 8.0512 | 8.0240 | 0.074 |

Nine additional checks used the MATLAB 2020-01-03 baseline and eight
single-factor stress files with 4,096 Q paths each. The largest absolute
z across the 25 legacy comparisons was **1.576**. The regression threshold is
four standard errors. These finite samples support the conditional equality
under the tested assumptions. They cannot establish it for every possible
calibration or quantify the uncertainty of a production SCR estimate.

## Source comparisons

* All seven consumed portfolio fields and both maturity baskets matched
  the MATLAB arrays exactly on every date. Opening bond values matched
  the balance sheet at relative tolerance 1e-12.
* The archived MATLAB example for 2022-10-05 provides 100 draws per
  estimate. The Python comparison uses 2,048 draws at time zero and 1,024
  draws for each of the ten saved P states. Across both methods and all
  11 states, the largest difference was 2.436 combined standard errors.
  This comparison uses the square root of the sum of the two estimated
  mean variances, since the generators differ. It uses saved MATLAB
  outputs. A live MATLAB installation was unavailable.

## Performance and curve stress pilots

These exploratory measurements for the [optimization plan](OPTIMIZATION.md)
predate the integrated study. Here, “current” refers to the original NSS
implementation at the pilot revision. The process pool and prototype
curve variants ran outside the package. See [direct PCA validation](#direct-pca-validation)
for the new default.

The pilot used revision `e6ea1f1` on Windows with a Ryzen AI 7 350
(eight physical cores), CPython 3.14.7, NumPy 2.5.5 and SciPy 1.18.1.
Unless specified, the trading day was 2022-10-15 with the bundled simulation
inputs, seed 42, quarterly exact sampling, both capital estimates and no
file output or tracing. This sample is too small to estimate a 99.5% loss
quantile. Timings depend on hardware, date and sample counts.

### Execution with unchanged model assumptions

With the system BLAS defaults, 8,192 prepared AC0 paths took 1.26, 0.93
and 1.26 seconds with one, two and four threads (medians of three).
For 16 outer rows with 1,024 inner draws each, preparing and sampling AC1
took 15.69, 17.80, 25.80 and 28.61 seconds with one, two, four and eight
threads (one run each). The samples matched across worker counts.

With one BLAS thread, a separate serial profile of those 16 AC1 rows
took 16.95 seconds. Market stressing, dominated by NSS fitting, took
12.78 seconds (75.4% of **conditional AC1**). Runoff preparation took
0.78 seconds, sampling and projection 3.35 seconds and other work 0.04
seconds. The fit ran 43 searches. All 16 first attempts passed the
residual test. Eight missed the decay-time window, causing 27 retries
and 80,026 of the 123,997 objective evaluations. Dropping those retries
would have moved at least one 60-year yield by 49 basis points.

The full SCR timing added 4,096 AC0 paths and the P simulation. Separate
processes handled only AC1. The optimized basis reused intermediate
values for positive maturities with the same optimizer and restart rule.

| Full SCR configuration, one BLAS thread per process | Seconds | Speedup |
| --- | ---: | ---: |
| Current serial calculation | 16.95 | 1.00× |
| Serial with optimized NSS basis | 11.93 | 1.42× |
| Four processes including startup | 7.36 | 2.30× |
| Four processes already running | 5.34 | 3.17× |
| Four processes already running and optimized basis | 4.00 | 4.24× |

Warm pool times are medians of three runs. Other rows are single timings
from the same comparison. The direct and indirect SCR values each matched
their serial counterparts exactly on this workload.

### Changes to the stress model

For a separate serial comparison, take the year-one book and the rows
from `Model.load("2022-10-15").outer(16, seed=42)`. For each row, prepare
the valuation and draw 1,024 paired paths. Use the same scenarios and
random numbers for each method. The comparison used one BLAS thread.
The [curve definitions](OPTIMIZATION.md#how-to-stress-the-curve) include
the spline boundary condition and the long-end rule. The grid error is
the median across rows of each curve's root mean squared difference from
the 108 target zero yields, in basis points (bp).

| Method | AC1 time, one run | Grid error | Median absolute 60-year yield difference from current |
| --- | ---: | ---: | ---: |
| Current NSS refit | 17.62 s | 0.79 bp | 0 bp |
| Fixed NSS decay times, linear beta update | 4.48 s | 3.10 bp | 100.56 bp |
| Direct PCA, forward shock decay time of 10 years | 3.90 s | < 0.000001 bp | 34.10 bp |

The timings include scenario preparation and projection. The common
loading transforms were built once before timing. In scenario 0, the
current refit and direct PCA changed the 27-year yield by −65.6 and
−67.9 bp respectively. At 60 years the changes were +353.0 and −32.8 bp.
The latter maturity is outside the grid. Neither extrapolation is an
observed market target.

In a separate diagnostic run, direct PCA with a 10-year decay changed
mean direct AC1 by a median absolute 147.8 million model currency units
relative to the refit. Changing **only** the forward shock decay time
from 5 to 20 years gave a median absolute change of 39.1 million.
Scenario 6 had the largest such change, +501.6 million with a paired
standard error of 8.2 million. This error measures inner sampling noise
for one fixed outer scenario. It excludes outer sampling and model risk.

All 80 valuations (16 scenarios across the refit, fixed decay times and
three direct PCA variants) passed the pathwise identity checks with
1,024 draws each. The largest absolute mean direct-minus-indirect gap was
2.12 paired standard errors. These checks cover one date and do not
establish which extrapolation is economically appropriate.

## Reproduce

After an editable install, run the tests and the 16 date-based comparisons
for each method from the repository root. They use only the bundled inputs.

```sh
python -m pytest -q
python tools/validate_capital.py
python tools/validate_capital.py --curve-stress nss_legacy
python tools/validate_capital.py --backend process --n-workers 4
python tools/validate_capital.py --backend process --n-workers 4 --curve-stress nss_legacy
```

For the nine stress cases, input checks and archived output comparisons,
follow the [migration tools guide](../tools/migration/README.md).
A warning about reweighting inconsistent legacy ladders is expected for
the hand-edited stress inputs. See [migration notes](MIGRATION.md).
