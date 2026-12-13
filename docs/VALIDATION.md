# Checking openIRM

## Reproduce

From an [editable install](../README.md#development-and-validation) at the
repository root, run the tests and the [capital validator](../tools/validate_capital.py).
Put `Rscript` on PATH to include the R tutorial. The validator uses only
the data distributed with openIRM.

```sh
python -m pytest -q
python tools/validate_capital.py
python tools/validate_capital.py --backend process --n-workers 4
python tools/validate_capital.py --curve-stress nss_legacy
```

## Available capital

Theorem 5.8 concerns **conditional expectations**. At time zero (AC0) and
after one physical year (AC1), both methods value the same closed portfolio
on the same risk-neutral paths. AC1 conditions on a single outer scenario
for each date. An individual path can have a large gap.

For `gap = direct - indirect`, the validator requires
`abs(mean(gap)) <= 4 * std(gap, ddof=1) / sqrt(n)`. It also checks
the [pathwise accounting identities](DIAGNOSTICS.md#interpret-the-mathematical-checks),
including complete runoff and reconciliation of the gap with discounted
trading gains. If a check fails, keep the date, stage, seed, curve method
and sample size fixed while inspecting the diagnostics.

On 13 December 2026, the Windows checks for 2.0.0 used 8,192 paired draws
per stage on 15 October of each year from 2016 through 2023, seed 42,
exact sampling and quarterly steps. The largest absolute mean gap in
standard errors was 1.632 with direct PCA and 1.576 with the original NSS
refit. Serial and four-process PCA reports agreed. These comparisons
measure sampling consistency and do not establish precision in the SCR tail.

A separate smoke test of the PyPI installation on Python 3.14.7 loaded all
2,676 opening dates. Each date passed the accounting checks for one physical
projection and two paths per AC0 and conditional AC1 valuation. This small
sample checks data coverage and execution only.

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

## Reference material

The [migration tools](../tools/migration/README.md) compare against external
MATLAB 1.1.5 inputs. The [2.0.0 archive](https://github.com/catPleb26/openIRM/tree/v2.0.0/docs)
preserves the [model correction log](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/MIGRATION.md),
[full validation tables](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/VALIDATION.md),
[historical replay results](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/HISTORY_VALIDATION.md) and
[curve stress study](https://github.com/catPleb26/openIRM/tree/v2.0.0/docs/curve-stress)
with the code used to reproduce them.
