# Configuring openIRM

Use a frozen `Parameters` object or a single-row CSV as `parameters=` in
`Model.load`, `p_simulation`, `AC0_simulation`, `q_simulation`, `compute_SCR` and
`generateData_openIRM`. All command-line simulations accept `--config PATH`.
For a complete editable template, run this code in the repository root.

```python
import numpy as np
from openirm import Parameters, RiskParameters, compute_SCR

settings = Parameters(
    pimin=0.05, pimax=0.25, target=0.15, ac0_target=0.20,
    portfolio_size=2000, prob_female=0.6,
    risks=RiskParameters(pc2_sd=0.02, correlation=np.eye(8)),
)
settings.to_csv("study.csv")
assert Parameters.from_csv("study.csv") == settings
print(compute_SCR("2022-10-15", 2, 8, 32, parameters=settings))
```

The example uses independent shocks and tiny sample sizes for a smoke test.
To save intermediate results from the same calculation, run

```sh
python -m openirm scr --config study.csv --trading-day 2022-10-15 --n-outer 2 --n-inner 8 --n-ac0 32 --output-path results --output-filename study
```

This writes `study_risk_factors.csv` and the direct and indirect
`study_AC0_*.csv` and `study_AC1_*.csv`. Without `output_path`, SCR keeps the
calculation in memory. Selecting one method saves only that method's draws.

Use [simulation diagnostics](DIAGNOSTICS.md) for trajectory selection,
mean balance sheets, identity checks and progress events. These are run
options and are kept separate from the model parameter CSV.

## CSV rules and simulation stages

A minimal file contains only the settings to change. This example uses a
historical opening book, half-yearly steps and no new policies.

```csv
dt,bond_years,pimin,pimax,target,ac0_target,q_target,new_business
0.5,3,0.05,0.25,0.15,0.2,0.12,false
```

* Use a header and one data row in UTF-8. Omitted or empty values inherit
  the defaults, or the recorded P settings when running Q. Use decimal
  fractions for rates. Switches accept true, false, 1 or 0. Unknown settings,
  duplicate parameters, invalid grids and malformed rows raise errors.
* An explicit `dt` argument overrides the file. For the CLI, `calib_date`
  (ISO) and `anzsim_total` can supply the day and simulation count. Explicit
  flags take precedence. The count is the outer count for P, AC0 or SCR and
  the fallback inner count for Q. Q uses the date and any per-row counts from
  its P file. In Python pass dates and sample counts as function arguments.
* P is the single physical year of the SCR calculation. AC0 and AC1 are
  closed-book valuations. Each horizon must cover all maturities and contain
  a whole number of steps. A shorter projection fails before valuation.
* Native P files store both curve settings and other changed parameters
  as JSON in `model_parameters`.
  Run `q_simulation("both", p_file)` to inherit them. A Q file may override
  `q_target`, `q_years`, `curve_stress` and `forward_decay_years`.
  Changing shared settings requires a new P run.
  Use the same external `market_inputs` directory if you supplied one.
  Previous Python files with only `projection_dt` still work. For a MATLAB
  risk file follow the [legacy instructions](../README.md#csv-and-restart-behavior).
* To compare stages using a single file, use Python names and omit
  `measure`. The original MATLAB 1.1.5 files in `matlab_src/irm/data/inputs`
  work with their corresponding commands. For explicit conversion use
  `Parameters.from_csv(path, stage="ac0")`, `stage="p"` or `stage="q"`.
  Both AC0 and AC1 files specify `measure=Q`, so the reader defaults to
  AC1 for Q unless the caller selects AC0. The supported asset model is
  `model_choice=2fhw`.

## Bond maturities

The default is a three-year zero-coupon bond and a quarterly projection.
Set `bond_years` and `dt` in Python or a parameter CSV. The model converts
years to steps after applying any `dt` override. The ratio must be an
integer of at least two. P and Q must use the same grid.

| Projection | `dt` | `bond_years` | Prices per path | Surviving positions per portfolio |
| --- | ---: | ---: | ---: | ---: |
| Annual | 1 | 2 | 2 | 1 |
| Half-yearly | 0.5 | 2.5 | 5 | 4 |
| Quarterly (default) | 0.25 | 3 | 12 | 11 |
| Monthly | 1/12 | 3 | 36 | 35 |

For example, to change only the projection frequency in Python, use

```python
from openirm import Parameters

quarterly = Parameters()
monthly = Parameters(dt=1 / 12)
assert quarterly.term == 12 and monthly.term == 36
```

In CSV, use a decimal such as `0.08333333333333333` for the monthly step.
Legacy `tau` counts steps unless `tau_unit=years`. A three-year quarterly
bond therefore corresponds to `tau=12` in steps. The
[historical generator](#alternative-opening-histories) retains its daily grid.

## Conditional yield curve stress

| Python or CSV field | CLI option | Default for new runs |
| --- | --- | --- |
| `curve_stress` | `--curve-stress` | `pca_direct` |
| `forward_decay_years` | `--forward-decay-years` | `10.0` |

These settings affect AC1. P records them for Q. They leave the P shocks,
time-zero valuation and opening portfolio unchanged. CLI options on P,
Q and SCR override the CSV. Use a finite, positive decay time in years.

* **Direct PCA** keeps the original NSS curve and adds the PCA changes
  using [integrated loadings](CALIBRATION.md#yield-curve-pca). Beyond the
  final maturity, the instantaneous forward shock decays exponentially.
  After one decay time, 36.8% of the final forward shock remains. Ten
  years is a modeling assumption. Use other values for sensitivity tests.
* **Legacy NSS** selects the original nonlinear refit and its extrapolation.
  It ignores the decay time. Use this method for comparisons to the
  published MATLAB results. Random generators differ between languages.

To reproduce scenario 0 in the [research note](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/curve-stress/curve-stress.pdf),
draw the original batch of 16 P states and revalue the first state with
common random numbers. The outer batch size matters for reproducing P.

```python
from openirm import Model

day = "2022-10-15"
base = Model.load(day)
row = next(base.outer(16, seed=42))
book = base.business()[1]
for settings in ({"forward_decay_years": 10}, {"curve_stress": "nss_legacy"}):
    valuation = Model.load(day, settings).at_one(row, book)
    print(settings, valuation.sample(1024, seed=42)["direct"].mean())
```

For new P files, Q inherits the recorded method unless explicitly
overridden. For older P files without a method, file-based Q assumes
`nss_legacy`. Low-level `Model.at_one` always uses its model's settings.
For a new P or SCR run using an old parameter CSV, explicitly request
`nss_legacy` to reproduce the earlier behavior. For example, run

```sh
python -m openirm scr --trading-day 2022-10-15 --n-outer 2 --n-inner 8 --n-ac0 32 --curve-stress nss_legacy
```

## Management and portfolio settings

| Python field | Default | MATLAB CSV field or meaning |
| --- | --- | --- |
| `dt`, `bond_years` | 0.25, 3 | Step in years dividing one year. `tau` counts steps unless `tau_unit=years`. A bond spans at least two steps |
| `target`, `ac0_target`, `q_target` | 0.10, 0.20, inherit `target` | `pitarget` maps to the calling stage. SCR uses P for this alias |
| `pimin`, `pimax` | 0, 0.35 | Stock protection and allocation cap, with 0 ≤ pimin ≤ pimax ≤ 1 |
| `ac0_years`, `q_years` | 65, 70 | `simend` for the relevant Q stage. P requires 1 |
| `guarantee`, `lapse` | 0.0025, 0.03 | `ihatgar`, `surrender_par`, annual guarantee and lapse intensity |
| `gamma`, `psi` | 0.15, 0.10 | `gammatar`, `psitar`, free reserve and own funds targets |
| `omega`, `alpha`, `theta` | 0.30, 0.90, 0.90 | Crediting sensitivity, surplus share and surrender payout fraction |
| `contributions` | true | `shareholder_contributions_switch` |
| `portfolio_size` | historical | `ins_port_size` generates this many initial policies before grouping |
| `entry_min`, `entry_max`, `entry_mean`, `entry_variance` | 15, 65, 38, 64 | `entmin`, `entmax`, `entmu`, `entvar` |
| `exit_min`, `exit_max`, `exit_mean`, `exit_variance` | 65, 80, 73, 25 | `exmin`, `exmax`, `exmu`, `exvar` |
| `premium_min`, `premium_max` | 50, 500 | `premmin`, `premmax`, uniform quarterly premium |
| `prob_female` | 0.5 | Probability of drawing the female mortality table |
| `new_business` | true | P only. MATLAB spells the switch `new_costumers_switch` and sets it to 0 under Q |
| `arrival_min`, `arrival_max` | 0.005, 0.022 | `lambdamin`, `lambdamax`, quarterly intensity bounds |
| `arrival_alpha`, `arrival_beta` | 1, 1 | `alphapar`, `betapar`, positive beta shapes |

At rebalancing, the protected amount is `pimin × opening stock`. The target
is capped at `pimax × invested assets` and funded from stock, cash and net
premiums. Existing bonds stay in the ladder. At settlement the insurer can
sell up to `(1 − pimin) × marked stock` after bond redemptions. It borrows
any remaining shortfall. Thus a price move can take the allocation above
the cap between rebalances. Inspect `stock_plus`, `protected_stock`,
`stock_before_sale`, `stock_sold` and `bridge` with `run(..., trace=True)`.

Historical books keep their accounts. The distribution settings govern new
entrants and synthetic initial books. Entry and exit ages use truncated
normals with the stated underlying **variances** and non-overlapping ranges.
Each P step draws a scaled beta intensity, then a Poisson count with mean
equal to that intensity times starting lives times `4 × dt`. Premiums use
the same time scaling. Portfolio and arrival streams depend on date and are
shared across paths so the same book can be rebuilt in Q.

Opening overrides are `piinitial`, `cashinitial` (asset fractions),
`L_initial`, `L_prior_initial` (total debt and its bridge component),
`zeta_gamma` and `zeta_psi` (target multipliers). Synthetic books start with
the P stock target, no cash or debt, unit multipliers and equal bond face
amounts by maturity. The opening free reserve is capped by own funds.

## Alternative opening histories

The default simulation uses the published opening portfolio. To change
how the insurer developed before valuation, supply daily stock levels.
The package includes yield curves and a life table. Save this illustrative
series as `levels.csv`.

```csv
Date,stock
2022-10-13,100
2022-10-14,99.5
2022-10-15,99.5
```

Use at least two consecutive calendar dates, one positive finite level per
day. Carry the last known close over weekends when appropriate. The first
date initializes a new insurer. Use a fresh directory for each history.

```sh
python -m openirm history generate --observations levels.csv --output-path results/my-history
python -m openirm history validate --history-inputs results/my-history
python -m openirm scr --trading-day 2022-10-15 --history-inputs results/my-history --n-outer 3 --n-inner 8 --n-ac0 32
```

To change the assumptions, add `--config study.json` to `history generate`.
For example, use `{"portfolio_size": 5000, "guarantee": 0.015, "seed": 2016}`.
The [guarantee study](../examples/guarantee_study.py) compares a prospective
change with one applied from inception. The same workflow in Python starts
with `levels.csv` and a different output directory.

```python
from openirm import Model
from openirm.history import HistoryConfig, generate_history

config = HistoryConfig.from_preset(portfolio_size=5000, guarantee=0.015, seed=2016)
history = generate_history(config, observations="levels.csv", output_path="results/custom")
history.validate()
model = Model.load("2022-10-15", history_inputs=history)
print(model.parameters.guarantee)
```

Supply the same history to P and Q. Omit prospective `portfolio_size`,
which requests a synthetic opening. The prospective guarantee inherits
the historical value unless explicitly overridden. To restart interrupted
generation, repeat the command with `--resume` and unchanged inputs.
See [recovery](REPRODUCIBILITY.md#generated-histories) for identity checks.
Only the [original MATLAB replay](../tools/migration/README.md) labels
closes one day early. Use actual observation dates for new studies.

## Markets and shocks

`calib_source` selects published inputs. `Sim` uses the top-level MATLAB
simulation files. `EIOPA` uses the separate research fit. `OIS_1` and
`OIS_2` use the OIS curve with the one-year and twenty-year forward
calibrations respectively. Each table uses its latest row on or before the
requested date. A custom directory needs the selected
[rate and curve files](../openirm/market.py) plus `stock_params.csv`.
`stock_drift` and `stock_volatility` override the latter's annual values.

Use `calib_source=Custom` with `rate_params.csv`, `nss_params.csv` and
`stock_params.csv` for external fits. A nonempty `pca_sha256` selects
`pca.json` in the same market directory and verifies its contents.
The [calibration guide](CALIBRATION.md) covers the input schemas,
time windows and the command to generate an entire configuration.

Some original OIS fits have extreme physical drifts. For example, both
2018-07-13 fits produce prices outside floating-point range. P raises an
error for such prices. Check the fit before using a research source.
See the [correction log](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/MIGRATION.md).

Use `Parameters(risks=RiskParameters(...))` to change the eight marginals.
Prefix the following field names with `risk_` in CSV. The table gives
the row and column order of the Gaussian copula.

| Factor | Distribution | Fields |
| --- | --- | --- |
| Yield PC1 | Shifted lognormal | `pc1_mean`, `pc1_sd`, `pc1_shift` |
| Yield PC2 | Normal | `pc2_mean`, `pc2_sd` |
| Yield PC3 | Normal | `pc3_mean`, `pc3_sd` |
| Stock volatility change | Normal, truncated to keep resulting volatility nonnegative | `volatility_mean`, `volatility_sd` |
| Credit retention | Student t centered at 1, truncated to [0, 1] | `credit_scale`, `credit_df` |
| Mortality multiplier | Shifted lognormal | `mortality_mean`, `mortality_sd`, `mortality_shift` |
| Ordinary lapse multiplier | Positive truncated normal | `lapse_mean`, `lapse_sd` |
| Mass lapse retention | Student t centered at 1, truncated to [0, 1] | `mass_scale`, `mass_df` |

For shifted lognormals the mean and standard deviation apply before
exponentiation, then the shift is added. `correlation` must be a symmetric
positive definite 8 × 8 matrix with unit diagonal. The CSV column
`risk_correlation` contains a quoted JSON array of rows. Use `to_csv` to
handle quoting. See [RiskParameters](../openirm/risk.py) for the numerical
defaults.
