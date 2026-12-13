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
* Run `python tools/convert_data.py SOURCE` to rebuild from the directory
  containing `matlab_src` and `market_inputs`. After installing the package
  in editable mode, `python tools/check_data.py SOURCE` compares each array
  with the originals and checks the opening bond valuation.

## Market and risk factors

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
  three loading vectors directly and fit NSS by linear least squares conditional
  on two positive decay times (0.05 to 100 years). This replaces a six-variable
  simplex search. Zero curve shocks preserve the calibration exactly.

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
