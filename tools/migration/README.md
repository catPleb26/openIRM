# MATLAB migration tools

These utilities read the original openIRM 1.1.5 distribution using Python.
Run the commands from the repository root after an [editable install](../../README.md#development-and-validation).
Replace `SOURCE` with the directory containing `matlab_src`, `market_inputs`
and `examples`. No MATLAB installation is needed.

## Check the migration

```sh
python tools/migration/check_data.py SOURCE
python -m tools.migration.validate_stresses SOURCE
python tools/migration/compare_matlab.py SOURCE
```

* `check_data.py` compares the bundled opening portfolios and bond ladders
  against the source arrays.
* `validate_stresses` runs the baseline and eight individual shocks using
  the original year-one cohorts. Use the module command above to import
  the same paired statistical check as the native validator. The PC2
  fixture has an extra `n_sim` header. Only this checker removes it in
  memory. The native reader rejects malformed inputs.
* `compare_matlab.py` compares AC0 and AC1 estimates against saved results
  for 2022-10-05.

Both conditional migration checks explicitly select `nss_legacy` to
preserve the original yield curve method. New Python experiments use
[direct PCA](../../docs/CONFIGURATION.md#conditional-yield-curve-stress).

The [native capital checks](../../docs/VALIDATION.md#reproduce) run separately
with `python tools/validate_capital.py` and require only bundled data.

## Interpreting differences

The Python estimator deducts the opening bridge at par, counts the final
issued bond liability once and uses the empirical 99.5% loss quantile
for SCR. The MATLAB SCR routine used the lower 5% capital tail. Check
the [original correction log](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/MIGRATION.md)
for equation references, incompatible legacy bond ladders and the
conditions for comparing estimates.

## Rebuild the inputs

```sh
python tools/migration/convert_data.py SOURCE
```

This overwrites the generated files in `openirm/data/`. Supply
`--dest PATH` to write a separate copy. The input checker always reads
the data from the installed package.

## Rebuild and compare daily histories

The original stock series is an external input. Import the dated levels and
run the full validation from the repository root with a new output directory.

```sh
python -m tools.migration.history_inputs SOURCE/matlab_src/irm/data results/inputs
python -m tools.validate_history results/inputs/levels.csv results/full-study
```

This generates the MATLAB-compatible path and two independent histories.
It compares the replay with all published daily portfolios and checks paired
AC0 and AC1 estimates on three dates for each history. For a separate copy of
the original research output, pass its time_series_balance_sheets.mat file
to compare the seven aggregate accounts as well.

```sh
python -m tools.migration.compare_history results/full-study/replay --archive ARCHIVE/time_series_balance_sheets.mat
```

To audit the two packaged random inputs, run the following with h5py
installed and the original research data directory containing same_rand_main.mat,
dates.csv and the MSCI series. The optional reconstruction reads the
published daily portfolio data. Check both numeric vectors against
openirm/data before replacing any inputs.

```sh
python -m tools.migration.history_inputs RESEARCH/code/irm/data results/recovered --recover-draws
```

See [historical generation](../../docs/CONFIGURATION.md#alternative-opening-histories) and the
[reference comparison](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/HISTORY_VALIDATION.md).
