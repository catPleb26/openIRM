# openIRM for Python

Simulate the balance sheet of an artificial life insurer, value available capital
from two perspectives, and estimate the one-year Solvency Capital Requirement.
This is a native NumPy/SciPy port of openIRM MATLAB 1.1.5, based on the
[European Actuarial Journal paper](https://doi.org/10.1007/s13385-025-00435-6).

## Start here

Install [openIRM from PyPI](https://pypi.org/project/openirm/) in a
Python 3.10+ virtual environment. The package includes historical portfolios
and market data, so you can run it without Git or MATLAB. Use
`openirm.trading_days()` to list the 2,676 bundled dates from 2016-09-01
through 2023-12-29, including weekends.

```sh
python -m pip install openirm
python -m openirm --version
```

To reproduce the [2.0.0 release](https://pypi.org/project/openirm/2.0.0/),
use `python -m pip install "openirm==2.0.0"`. See the [changelog](CHANGELOG.md)
for compatibility with earlier versions. The examples below use
`python -m openirm` so the command runs with the same interpreter as pip.
This also works when the `openirm` launcher is missing from PATH or
Windows application control blocks the generated `openirm.exe`.

For a guided first run, open the [Python notebook](examples/python/how_to_openIRM.ipynb)
or the [R Markdown example](examples/R/how_to_openIRM.Rmd). Both start from
a historical portfolio and compare the two capital estimates for each
year-end scenario. The [example guide](examples/README.md) covers setup,
output files and how to reproduce the same run in both languages.

### Compare the two capital estimates

This example values today's available capital on 8,192 shared market paths.

```python
import numpy as np
from openirm import Model

model = Model.load("2022-10-15")
values = model.at_zero().sample(8192, seed=42)
d, i = values["direct"], values["indirect"]
gap = d - i
print("Direct and indirect means", d.mean(), i.mean())
print("Paired standard error", gap.std(ddof=1) / np.sqrt(len(gap)))
```

The direct method values opening assets less discounted policyholder and bank
cash flows. The indirect method values terminal free reserve and equity less
discounted shareholder contributions. Under Theorem 5.8 these agree **in
conditional expectation**. Individual paths can differ substantially. See
[how to check the estimates](docs/VALIDATION.md#available-capital).

**Reproducing the original interest rate stress.** New Python runs apply
the three PCA shocks directly, with a 10-year forward shock decay beyond
the final PCA maturity. To use the paper implementation's NSS refit, pass
`Parameters(curve_stress="nss_legacy")` as `parameters=` or use
`--curve-stress nss_legacy`. See [curve settings](docs/CONFIGURATION.md#conditional-yield-curve-stress)
for the assumptions and how to compare them.

## Citation

Please cite the model paper and report the software version from
`python -m openirm --version`. The [citation file](CITATION.cff) supplies
both the software record and the preferred article citation.

Mark-Oliver Wolf, Benedict Nikolaus Meyer, Philipp Mahler and Maximilian Diehl
(2026). [openIRM: publicly accessible internal risk model of an artificial life
insurer for analyzing and benchmarking actuarial methods in the solvency II
setting](https://doi.org/10.1007/s13385-025-00435-6).
*European Actuarial Journal*, **16**(1), 225–282. First published online in 2025.

## Nested simulation

```python
from openirm import p_simulation, q_simulation, AC0_simulation, compute_SCR

day = "2022-10-15"
p = p_simulation(day, 5, seed=42, output_filename="example")
ac1_files = q_simulation("both", p, n_inner=128, seed=42, n_workers=2)
ac0_files = AC0_simulation(day, 512, "both", seed=42)

# A separate in-memory run, with small counts to demonstrate the API.
scr = compute_SCR(day, n_outer=5, n_inner=128, n_AC0=512)
print(scr)
```

These counts are for trying the software. Five outer scenarios cannot resolve
a 0.5% tail. For research, assess both outer sampling uncertainty and inner
simulation error before interpreting the SCR.

| Operation | What it computes | Return value |
| --- | --- | --- |
| `p_simulation` | One physical year with new business and eight correlated shocks | P CSV path |
| `q_simulation` | Conditional risk-neutral runoff from each shocked year-one state | AC1 CSV path or pair |
| `AC0_simulation` | Risk-neutral runoff from today's portfolio | AC0 CSV path or pair |
| `compute_SCR` | Empirical 99.5% quantile of AC0 less discounted conditional AC1 | Dictionary keyed by method |
| `generateData_openIRM` | P and Q batches for a text file of ISO dates, one per line | List of path triples |

Select `"direct"`, `"indirect"` or `"both"`. With both, files are returned
in direct, indirect order. Python returns `pathlib.Path` objects. Output goes
to `results/` by default. Choose a directory with `output_path` and an
optional filename stem with `output_filename`. Use a separate stem for each
run. Reusing a completed stem can replace its files.

### Parallel simulations

The default is serial. With multiple workers, `backend="thread"` preserves
the previous behavior. Choose `backend="process"` for CPU-heavy simulations.
For example, run a nested calculation from the command line with

```sh
python -m openirm scr --trading-day 2022-10-15 --n-outer 16 --n-inner 1024 --n-ac0 4096 --backend process --n-workers 4
```

In Python, pass `backend="process", n_workers=4` to a single call, or
reuse workers across calls as below. Save this example as a standalone Python file.
Guard all simulation calls and file writes with `if __name__ == "__main__"`
so spawned workers can safely import it.

```python
from openirm import compute_SCR, process_pool

if __name__ == "__main__":
    with process_pool(4) as pool:
        for day in ("2022-10-15", "2022-10-16"):
            print(day, compute_SCR(day, 16, 1024, 4096, backend=pool))
```

One pool handles both AC0 batches and conditional AC1 valuations. When
there are fewer scenarios than workers, large inner simulations can use
the spare workers. Startup can outweigh the saving on a small job. Compare worker
counts on your machine with the [timing example](examples/parallel_scr.py).
For `model.outer` and `valuation.sample`, the worker argument is `workers`.

### Command-line examples

```sh
python -m openirm p_simulation --trading-day 2022-10-15 --n-outer 5 --output-filename example
python -m openirm q_simulation --ac-method both --p-sim-results-file results/example_risk_factors.csv --n-inner 128 --output-filename example_q
python -m openirm AC0_simulation --trading-day 2022-10-15 --n-outer 512 --ac-method both
python -m openirm scr --trading-day 2022-10-15 --n-outer 5 --n-inner 128 --n-ac0 512
```

The CLI also accepts the MATLAB `INPUT_name value` syntax and
`outer_simulation` and `inner_simulation` aliases.

### CSV and restart behavior

File-based runs checkpoint P and AC0 batches and completed AC1 scenarios.
To save intermediate files for SCR, set `output_path` or `--output-path`.
The default SCR run is in memory. To resume, use the same inputs, settings,
output directory and stem with `resume=True` or `--resume`.

* Keep `scenario_id` when selecting or reordering P rows for a new Q run.
  It selects the random stream for each scenario. Resume requires the
  original file unchanged.
* For different numbers of inner draws per scenario, add one of `n_inner`,
  `n_sim` or `anzsim_total` to a P file. Use one valuation date per file.
  Count nonempty draw columns when averaging each AC1 row.
* Pass the same `market_inputs` and `history_inputs` to every stage.
  Q inherits the recorded P settings. For MATLAB risk files, pass
  `legacy_source` pointing to the directory containing `matlab_src` so
  SciPy can read the original `cohorts_after_1y` snapshot.
* Check saved outputs with
  `openirm.load_metadata("results/example_metadata.json", verify_outputs=True)`.

## Guides

| Task | Guide |
| --- | --- |
| Change assumptions, bond maturities or the projection grid | [Model configuration](docs/CONFIGURATION.md) |
| Generate your own opening portfolios and balance sheets | [Alternative opening histories](docs/CONFIGURATION.md#alternative-opening-histories) |
| Fit risk factors or rebuild yield curve PCA | [Calibration](docs/CALIBRATION.md) |
| Inspect individual paths and check the accounts | [Diagnostics](docs/DIAGNOSTICS.md) |
| Recover a study or verify its inputs and output files | [Reproducibility](docs/REPRODUCIBILITY.md) |
| Check the capital estimates against the paper | [Validation](docs/VALIDATION.md) |

## Development and validation

To change the model or run the repository tests, start in the root of
a source checkout with a separate virtual environment activated.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m openirm --help
```

With uv, you can instead install using `uv pip install -e ".[test]"` in the
active environment. On Windows, use `.venv\Scripts\python.exe` in place of
`python` to select the local environment without activating it.

Run `python tools/validate_capital.py` for the 16 date-based checks using
only the bundled inputs. Add `--backend process --n-workers 4` to repeat
them with spawned workers. [GitHub Actions](.github/workflows/ci.yml) runs
both configurations, the test suite and installed wheel checks on every
push and pull request. The [release guide](docs/RELEASING.md) explains
how to build, test and publish the package. The [migration tools](tools/migration/README.md)
cover conversion, archived MATLAB comparisons and nine additional stress cases.

## Attribution

This migration was done by Mark-Oliver Wolf and GPT-6.3 Astra High Thinking.

Based on openIRM by Mark-Oliver Wolf, Benedict Nikolaus Meyer, Philipp Mahler
and Maximilian Diehl. Distributed under the [MIT license](LICENSE).
