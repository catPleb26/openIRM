# Historical generation validation

The reference is the published MATLAB opening data and the stored balance
sheet time series. The [migration tools](../tools/migration/README.md)
describe the inputs and commands. The comparison uses the full daily
trajectory. No MATLAB execution is required.

## Replay of the original path

On Windows with CPython 3.14.7, generation began with 600,000 policy draws,
the recovered random stream and the original market observations. The first
day added 101 policies, leaving 1,784 representative cohorts. The first
reserve was about 47.219 billion. The opening stock fraction after the
first transition was 0.160331476987838. This value uses the move from
100 to 100.16 and has the archived label 2016-09-01.

All 2,676 labeled states matched within tolerance through 2023-12-29.
The program compared each representative in order, both daily maturity
baskets and the six opening fields. A separate comparison with archived run
20250327_120052 checked asset, liability and own fund components after each
transition. The table shows maximum absolute errors over the whole run.

| Quantity | Maximum absolute error |
| --- | ---: |
| Sex | 0 |
| Current age and exit age | 2.85e-14 |
| Cohort size | 5.81e-11 |
| Guaranteed account per policy | 2.48e-9 |
| Bonus account per policy | 3.42e-11 |
| Premium per policy | 1.07e-13 |
| Total technical reserve | 0.000184 |
| Held bond basket per maturity | 0.0000135 |
| Issued bond basket, total debt and bridge | 0 |
| Cash and stock fractions | 6.67e-16 |
| Free fund and own fund multipliers | 4.73e-13 |
| Aggregate assets, stock and cash | 0.000100 |
| Aggregate guaranteed and bonus accounts | 0.000145 |
| Shareholder equity | 0.000106 |
| Free funds | 0.002404 |

The comparison adds a relative allowance of 1e-10 to absolute tolerances
of 1e-8 for individual cohort values, 0.01 for aggregate amounts and
baskets, and 1e-10 for the six opening fields. Floating-point differences
remain. The largest absolute balance residual in replay was 0.002317
currency units. Every daily step passed the scaled accounting diagnostics.
Stopping after the January 2019 commit and resuming produced the same
identifier, including the monthly and summary checksums, as uninterrupted
generation.

The exact path depends on recovered random inputs. For independent
research, generation uses new streams and a corrected timeline. The
[history tests](../tests/test_history.py) check arrival rates across 32 seeds,
weighted cohort merges, month boundaries, a leap day, annual rate resets,
a single maturing policy with bridge financing, alternate curves and
causality. Changing a future price left earlier states unchanged.

## Capital comparisons

Each entry is the paired direct minus indirect mean divided by its estimated
standard error. There were 8,192 paths per cell. AC1 uses the first seeded
P scenario. The absolute limit was four standard errors. All 18 comparisons
and the underlying accounting checks passed.

| Generated history | October 15 | AC0 | AC1 |
| --- | --- | ---: | ---: |
| Replay | 2016 | 0.477 | 0.247 |
| Replay | 2020 | 1.154 | 0.790 |
| Replay | 2023 | 0.809 | 0.368 |
| Independent 0.25% | 2016 | 0.498 | 0.272 |
| Independent 0.25% | 2020 | 1.151 | 0.611 |
| Independent 0.25% | 2023 | 0.819 | 0.487 |
| Independent 1.50% | 2016 | 0.571 | 0.404 |
| Independent 1.50% | 2020 | 1.190 | 0.625 |
| Independent 1.50% | 2023 | 0.712 | 0.572 |

The 16 standard capital comparisons, nine MATLAB stress cases and 22
archived estimates also passed. All 121 tests passed locally, including
the previous 106. An isolated wheel produced identical CLI and Python history
identifiers and SCR estimates with the packaged daily portfolios, historical
summary and replay inputs disabled. The three-case example ran in that
installation as well.

## Resource use

These measurements include monthly archives and the daily summary. They
are observations from one machine, with other tests running concurrently.

| Run | Saved states | Generation time | Output bytes |
| --- | ---: | ---: | ---: |
| Replay | 2,676 | 30.15 s | 94,173,319 |
| Independent 0.25% | 2,677 | 31.78 s | 93,508,604 |
| Independent 1.50% | 2,677 | 28.26 s | 73,192,358 |

A separate replay took 30.51 s with a peak process working set of 188.1 MiB.
The additional independent state is the initial opening before the first
observed price move.

## Reference provenance

The original distribution checkout was at `aa9573988cb884a849de3521155db7c3b97b62e8`.
The historical research checkout was at `ed3592b43c195828e3a141be51cb79eea1cc5850`
with generation scripts from `0653662`. SHA-256 values below normalize
CSV line endings to LF. Generated manifests hash actual file bytes.

| Input | SHA-256 |
| --- | --- |
| 20160901_input_OIS_1_time_series.csv | `697b11041f072c3202b3c6f5443447c4f6eba97bcdc2d5bc57f8374dcf45bbee` |
| dates.csv | `300c7b7ca73c5c80306b8ffb57f98af8ea1cc10a118b986484b33fdce49b4866` |
| MSCI_investing_com_09-2016_12-2023.csv | `71418b3f4018689528daaaea9865791cd650903a3e7b36fb33755182b7bbd0ec` |
| filtered_NSS_OIS.csv | `fe6467a3b8675dc07a2140633038a14c7ecfe608afed0a8df3a1a56ace32994d` |
| tables.npz | `a8b6a61c8617c2abc228641933eee8d8eaeb69ac292772204e8455ea08f1facd` |
| same_rand_main.mat | `c40b655e2460291851a5d6f5d2797698a6c5af22e04868ba97f8ad707402e8c4` |
| time_series_balance_sheets.mat | `99890d3912e0dca9f06082c399a80086c0238dc029e494b6bad282ecc7b0758b` |
