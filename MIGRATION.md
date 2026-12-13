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
