# MATLAB migration tools

These utilities read the original openIRM 1.1.5 distribution using Python.
Run the commands from the repository root after an [editable install](../../README.md#start-here).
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
  the same paired statistical check as the native validator. See the
  [correction log](../../docs/MIGRATION.md) for the PC2 fixture repair
  and the warning about inconsistent legacy bond ladders.
* `compare_matlab.py` compares AC0 and AC1 estimates against saved results
  for 2022-10-05.

The [native capital checks](../../docs/VALIDATION.md#reproduce) run separately
with `python tools/validate_capital.py` and require only bundled data.

## Rebuild the inputs

```sh
python tools/migration/convert_data.py SOURCE
```

This overwrites the generated files in `openirm/data/`. Supply
`--dest PATH` to write a separate copy. The input checker always reads
the data from the installed package.
