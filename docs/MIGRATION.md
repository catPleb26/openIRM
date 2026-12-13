# Migration notes and corrections

The baseline is openIRM MATLAB 1.1.5 by Mark-Oliver Wolf, Benedict Nikolaus Meyer,
Philipp Mahler and Maximilian Diehl. Equation numbers refer to the
[EAJ paper](https://doi.org/10.1007/s13385-025-00435-6).

## Inputs

* The MATLAB date list ends on 2023-12-30 but there is no opening portfolio for
  that date. Use the 2,676 actual balance sheets, 2016-09-01 through 2023-12-29.
  Use the last published calibration on or before each day.
* The annual archives contain the seven fields used from the opening cohorts
  and both original daily maturity baskets. No rounding is applied. The life
  table, first three PCA loadings, stock parameters, EIOPA calibrations and
  balance sheet history come from the same distribution.
* From the repository root, run `python tools/migration/convert_data.py SOURCE`
  to rebuild from the directory containing `matlab_src` and `market_inputs`.
  After an editable install, `python tools/migration/check_data.py SOURCE`
  compares each array with the originals and checks the opening bond valuation.
  See the [migration tools](../tools/migration/README.md) for all commands.

## Generating historical opening states

The historical MATLAB workflow was located in the separate
`openirm-bias-error-analysis` checkout under `code/historic_time_series`.
The original distribution contains its output. [History generation](HISTORY.md)
offers independent research runs and a compatibility replay.

* The MATLAB program overrides the CSV step with 1/365. The archived tenor
  is 1,095 days. Premium bounds are quarterly and scaled by 4/365.
* The historical asset model starts each observation at zero factors.
  This makes bond prices depend only on the current zero curve. The rate
  parameter lookup issue for descending OIS tables has no impact here.
  Python uses the maximum eligible curve date and rejects a missing
  initial curve. It never silently swallows market input exceptions.
* MATLAB labels the position after the move from k to k+1 with date k.
  Replay preserves this to compare all 2,676 published openings. Research
  histories store the initial opening and every close on its observation
  date, avoiding the use of future prices in the opening.
* MATLAB fixes the mortality reference year to 2022, leaves newly formed
  representatives at entry age on their first close and indexes their
  mortality one step ahead. Research runs use the starting year, beginning
  ages for mortality and end-of-day ages at the close. Both modes use
  rounded grouping keys and separately retain real ages. Replay pairs
  matching cohort masks in table order, as in MATLAB. Research runs pair
  entrants with their actual keys.
* The launcher selects 2016, then Load_SEED restores a saved Twister state
  marked seed 0. The file contains 624 state words and a position. For
  replay, the first 3,000,000 uniforms generate the initial population.
  Matching the changes in total premium by cohort locates the first new
  business draw after another 72,149 uniforms. The first day has 101
  entrants. Subsequent arrival counts are recovered from rounded changes
  in surviving representative counts matched by real exit age. This is a
  reconstruction specific to the published run. It is checked against
  every daily portfolio, rather than assumed valid for arbitrary inputs.
  Independent studies sample their own arrival counts and policies.
* Generation uses the shared ALM projection and passes in the rate set
  at the beginning of each 365-step period. Recomputing it every day would
  change accounts and surplus. The history-specific arrival convention
  rounds a scaled Poisson draw. The prospective simulation continues
  to sample with its existing scaled intensity.

## Configurable projections

* MATLAB's `reallocation_of_assets.m` subtracts protected stock from
  liquid capital, then adds it back before applying the target. For a low
  target this can sell protected shares. For a high target the formula
  can exceed `pimax`. Python enforces the protected amount and the cap
  at reallocation, with purchases limited by available funds. Settlement
  preserves the same fraction of marked shares as MATLAB. The published
  settings use zero protection and targets below the cap.
* The historical P ratios alone cannot represent negative shareholder
  equity reliably, or a zero reserve with remaining free funds. For disabled
  contributions or an empty year-one book, native P rows also record assets,
  free funds and equity. Q checks these amounts against the balance sheet
  and surviving bond quantities.
* The one-year SCR horizon and complete closed-book runoff remain mandatory.
  See [configuration](CONFIGURATION.md) for the stage-specific meaning of
  `pitarget`, `simend` and the new business switch.

## Market and risk factors

* The additional OIS input tables run in reverse date order. Select each
  fit by date. At mean reversion speeds below 0.001 the variance formula
  loses precision through cancellation. Integrate the same covariance
  kernel by Gauss–Legendre quadrature in this case. The archived OIS
  parameters for 2018-07-13 include opposing levels of order 10¹⁷ for
  OIS_1. P stops on unrepresentable prices and leaves the fit unchanged.

* The MATLAB credit and truncated mass lapse fitting scripts optimize
  both the scale and rounded degrees of freedom against one simulated
  quantile. The [target fit](CALIBRATION.md#tail-targets) fixes the degrees
  of freedom at 13 and 11 by default and solves the conditional CDF on
  both bounds of the sampler. Credit and mass lapse scales are about
  0.059304 and 0.071498. The archived defaults remain 0.0587 and 0.0714.
* The mortality research scripts include a shift equation in
  `explicit_solution.m` that does not enforce the required arithmetic
  mean. For a shifted lognormal with shift c, use
  `mu = log(mean - c) - sigma**2 / 2` together with both quantiles.
  The same constraint applies to PC1 with mean zero.
* PCA uses centered yield levels on the original quarterly grid. Fix
  each column's sign by its largest absolute loading before applying
  asymmetric shocks. Specify the last training date for backtests to
  avoid incorporating later observations.
* Section 6.1 of the [paper](https://link.springer.com/article/10.1007/s13385-025-00435-6)
  specifies a last PCA maturity of 25 years. MATLAB 1.1.5 uses
  `0.25:0.25:27` in `apply_interest_rate_risk_factor.m`. The bundled
  loadings have 108 rows. Keep all 108 for replication. Using 25 years
  would remove eight maturities and require a separate PCA calibration.
  The [optimization plan](OPTIMIZATION.md) discusses what happens beyond
  the last maturity.

* In `exact_joint_interest_sampling.m`, the P drift is volatility times lambda.
  Equation 2 and the Euler and OUexact routines use lambda as the long-run level.
  Use mean reversion times lambda and integrate that same drift for the stock.
* `exact_ornstein_process_2FHW.m` applies the Brownian correlation directly to
  the two endpoint normals. Their covariance is instead
  rho × sigma_x × sigma_y × C(alpha_x + alpha_y, 0, dt). The block exponential
  computes this and the integral covariances together. A semidefinite square
  root also works for zero volatilities and perfectly correlated drivers.
* Use equation 10 with the integrated short rate. Equation 11 as printed has
  a rate difference. The approximate schemes use MATLAB's trapezoidal sum
  times the step length. Exact joint sampling is now the default so a time
  discretization bias does not enter the martingale tests.
* The copula sampler could make stock volatility negative. Truncate at zero
  as in the standalone volatility routine. For curve stresses, add the first
  three loading vectors directly. The `nss_legacy` setting retains the
  source simplex search and restart rule. A two-variable least-squares
  optimization improved the fit on the 27-year grid but changed 60-year
  yields by up to 184 basis points in the saved example. That altered
  the valuation of long contracts, so it was discarded. Zero shocks
  preserve the original curve exactly.
* **Python model change after migration.** Equations 79–81 specify changes
  in score space and inversion to the yield grid. The nonlinear refit in
  MATLAB 1.1.5 approximates those targets and supplies an implicit long
  end. New Python runs use `pca_direct`, which matches the grid directly
  and adds a continuous forward shock with exponential decay after the
  last maturity. Both G2++ shifts and both bond ladders use this curve.
  At 2022-10-15, changing the method moved mean direct AC1 by a median
  absolute 147.8 million across 16 paired states. This is a new economic
  assumption. Use `nss_legacy` for replication. The
  [research note](curve-stress/curve-stress.pdf) gives the derivation,
  alternatives and sensitivity to the 10-year decay time.

## Projection and capital

* `Load_Date_Measure_Market.m` fixes the calendar year at 2022 and new
  entrants in `Simulate_New_Business.m` use end-of-period ages. Use the actual
  calendar year and age at the start of the period (eq. 15). Use the floor
  of ages to group contracts as in section 2.3.1, with count-weighted
  accounts. Scale the Poisson intensity with dt, so nonquarterly cohorts
  remain Poisson and do not require rounding a scaled draw.
* For dt = 1, the remainder in `declare_interest_rate.m` never equals one.
  Declare at zero-based steps divisible by periods per year (eq. 13).
  Use the defined guarantee for the empty-book case. Convert the three-year
  bond term after applying dt overrides, instead of freezing it at 12 steps.
* `available_capital_direct.m` omits any opening bridge and adds the entire
  closing loan balance to the last cash flow. A bridge created on the last
  date already finances a benefit or repayment included at that date.
  Deduct an opening bridge at par and settle only outstanding issued bonds
  at the end. Intermediate bridge creation and settlement cancel at the
  same instant. A deterministic test with bridging, refinancing and a
  closing shortfall failed before this change and passes with it.
* The direct estimator uses explicit policyholder and bank cash flows. The
  indirect estimator independently values terminal equity plus free reserve
  net of future contributions. An initial injection after stress is already
  in opening assets. It is not a future contribution. Theorem 5.8 assumes
  in-force business, zero cost of capital, ANAV = NAV and full runoff.
  The implementation refuses early truncation. Remark 5.9 allows different
  pathwise values. Their difference equals the realized discounted trading
  error when the terminal technical reserve is zero.

## Nested simulation and SCR

* `compute_SCR.m` takes the 5% lower capital tail. Equation 74 instead
  defines the 99.5% quantile of losses. Compute that empirical inverse CDF
  directly. This also resolves the order direction and finite-sample rounding
  ambiguity in equation 78. Discount conditional AC1 means with the same
  initial market curve used in the simulation. Use only actual draws when
  inner counts differ.
* Use independent, date-keyed NumPy streams for business, P market, copula,
  AC0 and each Q scenario. Python now retains the original zero-based
  row number as `scenario_id` so filtering and sorting preserve the
  conditional streams. Older inputs without IDs retain positional seeding.
  MATLAB random numbers are not reproduced. Business is
  common to P paths on each date, as the first year's declaration is fixed.
  Recreate it for native Q and verify the reserve and the two bond ladders.
  The source uses precomputed quarterly snapshots even after a dt change.
  Read these only for legacy CSVs, rescaling quarterly premiums to the step.
* Read purchases and issues in numeric order. MATLAB's alphabetical lookup
  placed column 10 before 2 on monthly grids. Fail on inconsistent native
  holdings. Some legacy test inputs provide placeholder quantities inconsistent
  with the reported balance. Warn and rescale their maturity weights at
  pre-stress prices before applying the shocks. Use uniform face amounts
  only when no weights are available.
* The PC2 stress fixture in `q_inputs_varying_rf` has a leading n_sim
  header without a corresponding value. The [stress checker](../tools/migration/validate_stresses.py) removes only
  that extra header in memory. The general CSV reader rejects malformed rows.
  The original stress test comments out its assertion. The Python check
  fails if a paired difference exceeds four estimated standard errors.

## Other MATLAB entry points

* `generateData_openIRM` retains ordered date batches and writes the inner
  count into each P file. Blank lines and lines beginning with % are skipped.
* `twofhw_shortrate_stock_expectation.m` describes an expected log return but
  omits the Ito term. `Market.expectations` returns the expected short rate
  and cumulative log return including minus half the stock variance times
  elapsed time. It integrates the expected OU factors analytically.
* The optional research Vasicek branch previously ignored the measure when
  simulating rates and equity. Use the same risk-adjusted intercept as the
  bond formula under Q, and risk-neutral carry for equity. Use the physical
  intercept and absolute stock drift under P.
* In the presence of debt, gamma and psi use different denominators. Capping
  gamma by psi can change a valid balance. Cap the free reserve at available
  own funds instead.
