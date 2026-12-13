# Calibrating openIRM

The published marginal parameters and MATLAB PCA loadings remain the simulation
defaults. New conditional valuations apply the shocks directly by default.
Use `calibrate` to fit a separate set of inputs. This example restricts PCA to
curves available by the valuation date and fits the equity level stress on that
date. Omit `--equity-day` to keep the source stock volatility.

```sh
python -m openirm calibrate --source Sim --pca-source OIS_1 --end 2022-10-15 --equity-day 2022-10-15 --output-path results/fit
python -m openirm scr --trading-day 2022-10-15 --config results/fit/parameters.csv --market-inputs results/fit --n-outer 3 --n-inner 8 --n-ac0 32
```

These counts are for a smoke test. Use a new directory for each fit.
The Python equivalent returns the path of the new configuration.

```python
from openirm import calibrate, compute_SCR

day = "2022-10-15"
config = calibrate("results/python-fit", end=day, equity_day=day)
print(compute_SCR(day, 3, 8, 32, parameters=config, market_inputs=config.parent))
```

## What to keep

- `parameters.csv` contains the fitted risk parameters, source, optional
  stock volatility override and SHA-256 digest of `pca.json`.
- `pca.json` holds the tenor grid, mean curve, three loading vectors,
  explained variance fractions, observation count and actual date range.
- The two selected market tables and `stock_params.csv` allow simulations
  to load the fit independently of the original directory.
- `calibration.json` records sources, date coverage, input and output hashes,
  targets or observation count and hash, marginal tail quantiles and PCA
  diagnostics. Keep original training files for refitting, including any
  separate PCA history or observation CSV.

Pass both the configuration and directory when starting P, AC0 or SCR. A
separate Q run inherits the settings from the P CSV and still needs
`--market-inputs results/fit`. The loader checks the PCA digest. A missing
or changed fit fails before simulation. Each experiment records the hashes
of the simulation inputs and the effective rate and curve dates. See
[reproducibility](REPRODUCIBILITY.md).

## Market and PCA sources

`--source` selects the simulation tables. `--pca-source` independently
selects a curve history. For the published sources the defaults are
`Sim` for the market and `OIS_1` for PCA, following the MATLAB simulation.
`Custom` defaults to its own PCA history.

| Source | Interest rate fit | Curve history |
| --- | --- | --- |
| `Sim` | MATLAB simulation | EIOPA simulation |
| `EIOPA` | EIOPA research | EIOPA research |
| `OIS_1` | OIS one-year forward calibration | OIS |
| `OIS_2` | OIS twenty-year forward calibration | OIS |
| `Custom` | `rate_params.csv` | `nss_params.csv` |

For external inputs use `--market-inputs my_data --source Custom`. Provide
the following comma-separated files with headers. When combining sources,
all requested tables must be in the same directory. The [file mapping](../openirm/market.py)
lists the published filenames.

| File | Required columns | Units |
| --- | --- | --- |
| `rate_params.csv` | `Date,alpha_x,alpha_y,beta_x,beta_y,rho_xy,lambd_x,lambd_y` | Annual model parameters in decimal units |
| `nss_params.csv` | `Date,beta0,beta1,beta2,beta3,tau1,tau2` | Betas in percentage points, times in years |
| `stock_params.csv` | `drift,vola` | One row of annual decimal values |

Use unique ISO dates and finite values. For each of the two dated tables,
valuation takes the latest observation on or before the trading day,
regardless of file order. The day still needs a historical opening portfolio.
Raw cap quote fitting is outside this interface. Review the
[OIS drift warning](CONFIGURATION.md#markets-and-shocks) before running P.

### Yield curve PCA

`--start` and `--end` are inclusive and affect only PCA. Omitting both
uses the entire history, including later curves if you simulate an earlier
date. **Set an end date for historical backtests.** The default grid has 108
quarterly tenors from 0.25 to 27 years. PCA centers decimal yield levels
without standardizing tenors. It requires at least four observations and
three independent components. The largest absolute coefficient of each
component is positive, fixing the sign for asymmetric shocks.

```python
from openirm import Market, fit_source_pca

fit = fit_source_pca("OIS_1", end="2022-10-15")
yields = Market.load("2022-10-15").yield_rate(fit.tenors)
scores = fit.transform(yields)
approximation = fit.inverse_transform(scores)
print(fit.explained_variance_ratio, abs(yields - approximation).max())
```

For your own matrix use `fit_yield_pca(yields, tenors)` with one curve per
row and tenors in years. To use the result in simulations, save it with
`digest = fit.to_json(folder / "pca.json")` in a market input directory and
set `Parameters(pca_sha256=digest)`. Both methods target the original yield
plus `loadings @ shock`, retaining the residual outside the three components.
The [choice of method](CONFIGURATION.md#conditional-yield-curve-stress)
controls how the target becomes a continuous curve.

* `pca_direct` accepts three or more maturities. Each column of loadings
  is multiplied by maturity, anchored at zero and interpolated by a
  natural cubic spline. The resulting score-weighted sum changes the
  negative log discount factor. Its derivative changes the instantaneous
  forward rate. The forward shock decays exponentially after the last
  maturity of the supplied grid. Inspect the terminal slope and the
  implied forward curve when using custom loadings.
* `nss_legacy` needs six or more maturities. It fits a new six-parameter
  curve to the targets and uses that fit at all maturities.

For the effective stressed curve call `valuation.market.yield_rate(t)`.
Under direct PCA, `valuation.market.nss` still holds the base curve.
See the [derivation and comparison](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/curve-stress/curve-stress.pdf).

## Fitting risk factors

### Tail targets

The default fit uses the following one-year targets. To override a subset,
pass a JSON object such as `{"credit_low": 0.78, "pc2_high": 0.06}` via
`--targets targets.json`. All values use the simulation's decimal units.

| Factor | 0.5th percentile | 99.5th percentile | Constraint |
| --- | --- | --- | --- |
| PC1 | `pc1_low` −0.15 | `pc1_high` 0.25 | Mean 0 |
| PC2 | | `pc2_high` 0.05 | Center 0 |
| PC3 | | `pc3_high` 0.05 | Center 0 |
| Stock volatility change | | `volatility_high` 0.15 | Center 0, resulting volatility ≥ 0 |
| Credit retention | `credit_low` 0.80 | | 13 degrees of freedom |
| Mortality | `mortality_low` 0.85 | `mortality_high` 1.20 | Mean 1 |
| Ordinary lapse | | `lapse_high` 1.50 | Center 1, nonnegative |
| Mass lapse retention | `mass_low` 0.75 | | 11 degrees of freedom |

For the two shifted lognormals the solver takes the lower-dispersion solution
with the specified arithmetic mean. Normal centers apply before truncation.
The Student t distributions are centered at one and conditioned on [0, 1].
One tail target identifies the scale with degrees of freedom held fixed.
The fit preserves the supplied Gaussian copula. See the [correction log](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/MIGRATION.md#market-and-risk-factors).

```python
from openirm import CalibrationTargets, RiskParameters, fit_targets, risk_quantiles

targets = CalibrationTargets(credit_low=0.78)
risks = fit_targets(targets, volatility=0.25, base=RiskParameters(credit_df=9))
print(risk_quantiles([0.005, 0.995], risks=risks))
```

The optional equity level fit is separate from the volatility change shock.
`fit_equity_volatility(market, loss=0.45)` solves for annual stock volatility
so the one-year physical stock return has a 0.5th percentile of −45%.
It holds drift fixed and includes integrated short-rate variance. The CLI
accepts `--equity-day` and an optional `--equity-loss`. The resulting volatility
also determines the lower bound of the volatility change shock.

### Joint observations

Use `--observations factors.csv` in place of target fitting. A native P CSV
is suitable for a recovery experiment. For a new empirical fit supply
joint one-year observations in the units of the model, with the following
column names in any order. Additional columns are ignored.

```csv
yield_curve_pc1_risk_factor,yield_curve_pc2_risk_factor,yield_curve_pc3_risk_factor,stock_vola_risk_factor,credit_default_risk_factor,mortality_risk_factor,base_lapse_risk_factor,mass_lapse_risk_factor
```

Use additive PC changes in the selected PCA basis and retention fractions
for credit and mass lapse. The observation file is used in full. Apply any
date filters before fitting. Check that the stock volatility used for fitting
matches the observations.

`fit_risk_factors(matrix, volatility=0.25, base=RiskParameters())` takes
the same columns in the order shown. Marginal maximum likelihood fixes
the two lognormal shifts and Student degrees of freedom at their base
values and accounts for truncation. Rank-based normal scores estimate
the Gaussian copula. This needs at least nine rows and full column rank
after scoring and centering. Use `fit_correlation=False` in Python to keep
the base matrix. Constant factors, support violations and failed fits
raise errors. Inspect the tails and sample coverage before using a fit.
