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
