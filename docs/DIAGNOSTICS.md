# Simulation diagnostics

Reporting is opt-in. The same seed, sample counts, grid and input rows
produce the same capital draws with reporting enabled. Use a single batch
to inspect a few paths, or collect summaries across the batches of a
larger valuation.

## Inspect one valuation

```python
from openirm import Model

model = Model.load("2022-10-15")
valuation = model.at_zero()
result = valuation.run(
    64, trace="balance_sheet,market,allocation,bond_price_1",
    cohorts=(0, 3), diagnostics=True,
)
print(result.trace["assets"][-1, 0])         # final assets on path zero
print(result.trace["cohort_3_lives"][:, 0])  # surviving lives by period
report = result.diagnostics
report.assert_identities()
print(report.max_scaled_errors)
gap = report.estimates["capital_gap"]
print(gap.mean, gap.se, gap.ci95)
```

Each trace array has shape `(periods, paths)`. The first row describes the
first period and its **closing** state. Opening positions and the market
are available separately as `valuation.balance`, `valuation.initial` and
`valuation.market`. Use `mean_only=True` to return a one-dimensional array
of path means for each requested field. With only `diagnostics=True`,
`result.trace` stays empty (`None`).

## Collect batches

```python
from openirm import Analysis, Model, Reporting

model = Model.load("2022-10-15")
options = Reporting(trace=("assets", "reserve", "equity"),
                    mean_only=True, diagnostics=True)
physical = Analysis(options)
rows = list(model.outer(2, analysis=physical))
print(physical.means["assets"])

valuation = model.at_one(rows[0], model.business()[1])
conditional = Analysis(options)
samples = valuation.sample(4096, workers=2, analysis=conditional)
print(conditional.means["reserve"][-1])
print(conditional.diagnostics.estimates["capital_gap"].to_dict())
```

Use a fresh `Analysis` for each P simulation or Q valuation. Consume the P
iterator fully to finish the report. `Analysis()` alone requests diagnostic
checks. `Analysis(Reporting(...))` follows the supplied switches.
`sample` still returns the usual dictionary of capital samples.
`analysis.means` contains path-weighted means across batches, including a
short last batch. With full tracing, `analysis.trace` also contains the
individual paths in sample order.

A full trace of one field costs about `8 × periods × paths` bytes before
compression, with extra memory needed when concatenating batches. At
260 periods and 10,000 paths that is about 21 MB per field. For large
runs use `mean_only=True` or request diagnostics alone. The collector
then retains no individual trajectory arrays across batches. AC1 reports
remain separate for each conditional distribution.

## Choose fields

Use a comma-separated string or a sequence of names. Groups and fields can
be mixed. `trace=True` includes the five scalar groups. `trace="all"` also
includes the maturity ladder. Select cohorts explicitly in either case.
Inspect `openirm.TRACE_GROUPS` or call `openirm.trace_fields("all", model.parameters.term)`
for the complete list on the current grid.

| Group | Quantities |
| --- | --- |
| `balance_sheet` | Assets, stock, bonds, cash, loans, bridge, free reserve, equity, technical reserve, own funds, gamma, psi and balance error |
| `accounts` | Surviving lives, entrants, guaranteed and bonus reserves, declared step rate, premiums and guaranteed exits |
| `investments` | Rebalancing amounts, allocation, share and bond trades, redemptions, returns, gains and surplus |
| `disbursements` | Death, surrender and maturity payments, benefits, repayments, refinancing and contributions |
| `market` | Rate factors `x` and `y`, short rate, stock price, cumulative discount and integrated short rate over the step |
| `ladder` | `bond_price_j` for maturities 1 through `term`, `held_face_j` and `issued_face_j` for the surviving 1 through `term - 1` periods |

The following conventions matter when reconciling the accounts.

- `liquid` excludes protected stock. `restricted` includes that stock
  and existing bonds. Their sum is `invested`. The post-trade amounts
  `stock_plus` and `bond_plus` add to the same value. `allocation` is the
  achieved post-trade stock fraction.
- `shares_bought` and `shares_sold` count shares. Sales include rebalancing
  at the starting price and settlement at the closing price. The older
  `stock_sold` field measures only settlement sales in currency.
  `bonds_bought` and `bonds_issued` are face amounts. `bond_purchase`
  is the price paid. `redeemed` is the amount maturing at par.
- `stock_return` is the price return. `bond_return` includes redemptions.
  `portfolio_return` is market gain divided by invested assets. Returns
  cover one step. Holdings-based ratios use zero for an empty denominator.
  `discounted_gain` is the change in discounted value of the investments
  held over that step, including maturing bonds.
- `cohorts=(0, 3)` selects zero-based rows of the **opening book for
  that stage**. Each yields `cohort_3_lives`, `cohort_3_guaranteed`,
  `cohort_3_bonus` and `cohort_3_reserve` with the corresponding index.
  The two account balances are per surviving policy. The reserve is their
  sum times surviving lives. All four series become zero after exit.
  In P, a tracked row follows its representative pool through mergers,
  including entrants. Two tracked rows can then describe the same pool.
  AC1 starts from the regrouped year-one book and applies the row's
  mortality, lapse and mass-lapse shocks.

## Interpret the mathematical checks

`max_errors` reports maximum absolute residuals in model currency.
`max_scaled_errors` scales each residual before taking the maximum. The
scale is at least one and at least opening assets. Within the projection it
also covers current assets plus debt. For the final capital reconciliation
it covers both absolute capital estimates. `assert_identities()` raises
`ArithmeticError` above a scaled tolerance of `1e-10`. Pass a different
`tolerance` if needed.

| Result in the [paper](https://doi.org/10.1007/s13385-025-00435-6) | Report field |
| --- | --- |
| Proposition 1 | `guaranteed`, `bonus` and `reserve` recursions using exit payments |
| Theorem 2.1 | `balance` for the closing balance sheet |
| Equation 37 | `own_funds` change after surplus and contributions |
| Corollary 5.5 | `surplus` from reserve changes, cash flows and gains |
| Closed-book runoff | `terminal_reserve` and `capital_reconciliation` for the pathwise gap plus cumulative discounted trading gains |
| Remark 5.3 | `bank_error` for discounted net bank payments less opening debt, including opening bridge and terminal issued debt |
| Corollary 5.7 | `discounted_gain` summed over all periods on each path |
| Theorem 5.8 | `capital_gap` for direct minus indirect capital on paired paths |

P reports the first four rows. Q adds terminal checks and three
**statistical estimates**. For each estimate the report gives the mean,
sample standard error, standardized mean relative to zero and approximate
95% normal confidence interval. One draw leaves uncertainty fields
undefined. A zero standard error leaves the standardized mean undefined.
These appear as `None` in Python and `null` in JSON.

The deterministic assertion excludes the statistical estimates. Direct
and indirect capital agree in conditional expectation, and the paired
difference fluctuates with the sampled paths. Use exact sampling for the
martingale checks. The approximate schemes can introduce discretization
bias. With diagnostics enabled, a single-method Q run computes the paired
estimate internally and returns only the requested method. The
[validation program](../tools/validate_capital.py) also checks the paired
mean and standard error independently from the draws and applies its
four-standard-error criterion.

## Save reports and follow progress

```sh
python -m openirm AC0_simulation --trading-day 2022-10-15 --n-outer 256 --output-path results --output-filename study --trace balance_sheet,market --mean-only --diagnostics --cohorts 0 3 --progress --log-file results/study.jsonl
```

This example writes the normal capital CSVs plus `study_trace.npz`,
`study_diagnostics.json` and the selected event log. Read the arrays with
NumPy, without enabling pickle.

```python
import numpy as np
with np.load("results/study_trace.npz") as data:
    print(data["time"][-1], data["mean_assets"][-1])
```

In Python, pass `reporting=Reporting(...)` to `p_simulation`, `AC0_simulation`,
`q_simulation`, `generateData_openIRM` or `compute_SCR`. Use
`Reporting(progress=print)` for a callback example. SCR needs
`output_path` for file reports and can stream progress without saving files.

- Each archive includes closing `time` in years from the trading day,
  starting at `dt` for P and AC0 or `1 + dt` for AC1. Keys prefixed
  `mean_` hold the trajectory means. Unprefixed fields hold individual
  paths when requested.
- Standalone P and AC0 use the specified output stem. Q adds `_row0`,
  `_row1` and so on in P input order. SCR adds `_P`, `_AC0` or
  `_AC1_row0` and so on. Reports are replaced atomically per file, so a
  failed run may leave completed rows. AC1 JSON includes the stable
  `scenario_id` as well as the current row position. Keep these reports
  for [recovery](REPRODUCIBILITY.md) and use a fresh stem for each study.
- `--progress` sends JSON events to stderr and keeps stdout for results.
  `--log-file` appends the same events as JSON Lines. The callback receives
  dictionaries with stage, day, event, unit, completed count, total and
  elapsed seconds. Stages emit `start`, `progress` and `complete`, or
  `error` on simulation failure. Stages with committed work emit `resume`
  with the recovered count in place of `start`. Events track computation, excluding final
  file writes. P and AC0 report batches of paths. File-based AC1 reports
  completed rows. Nested P and AC1 stages can overlap. Callbacks run in
  input order on the consuming thread.
