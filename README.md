# openIRM for Python

Simulate the balance sheet of an artificial life insurer, value available capital
from two perspectives, and estimate the one-year Solvency Capital Requirement.
This is a native NumPy/SciPy port of openIRM MATLAB 1.1.5, based on the
[European Actuarial Journal paper](https://doi.org/10.1007/s13385-025-00435-6).

## Start here

Install [openIRM from PyPI](https://pypi.org/project/openirm/) in a
Python 3.10+ virtual environment. The package includes historical portfolios
and market data, so you can run it without Git or MATLAB.

```sh
python -m pip install openirm
python -m openirm --version
```

To reproduce the [2.0.0 release](https://pypi.org/project/openirm/2.0.0/),
use `python -m pip install "openirm==2.0.0"`. See the [changelog](CHANGELOG.md)
for compatibility with earlier versions.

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
[validation results](docs/VALIDATION.md) and the [correction log](docs/MIGRATION.md).

**Reproducing the original interest rate stress.** New Python runs apply
the three PCA shocks directly, with a 10-year forward shock decay beyond
the final PCA maturity. To use the paper implementation's NSS refit, pass
`Parameters(curve_stress="nss_legacy")` as `parameters=` or use
`--curve-stress nss_legacy`. The [research note](docs/curve-stress/curve-stress.pdf)
and [reproducible comparison](docs/curve-stress/README.md) document the
runtime and capital effects.

## Abstract

We introduce `openIRM`, the Internal Risk Model of an artificial life insurer, designed to allow an easy benchmarking of nested simulation techniques for Solvency Capital Requirement (SCR) estimation under Solvency II and other actuarial methods. `openIRM` integrates an economic scenario generator and a cash flow projection model, enabling the computation of the available capital (basic own funds) through both the direct and indirect method. Leveraging a two-factor Gaussian model for stochastic short rates and a generalized Black-Scholes model for stock dynamics, the framework supports policyholder investments via guaranteed minimum-income benefit contracts. We extend the asset-liability management model by Diehl et al. (2022), and prove the theoretical convergence of the direct and indirect method under appropriate assumptions. Calibrated using interest rate caps from 2016 to the end of 2023, `openIRM` allows estimation of available capital distributions and SCR dynamics for each trading day in that range.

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
reuse workers across calls as below. Save the code in a Python file and
guard the entry point so spawned workers can safely import it.

```python
from openirm import compute_SCR, process_pool

if __name__ == "__main__":
    with process_pool(4) as pool:
        for day in ("2022-10-15", "2022-10-16"):
            print(day, compute_SCR(day, 16, 1024, 4096, backend=pool))
```

One pool handles both AC0 batches and conditional AC1 valuations. When
there are fewer scenarios than workers, large inner simulations can use
the spare workers. Startup can outweigh the saving on a small job. See
[worker selection and scheduling](docs/OPTIMIZATION.md#running-with-processes)
and the [runnable timing example](examples/parallel_scr.py).

### Command-line examples

```sh
python -m openirm p_simulation --trading-day 2022-10-15 --n-outer 5 --output-filename example
python -m openirm q_simulation --ac-method both --p-sim-results-file results/example_risk_factors.csv --n-inner 128 --output-filename example_q
python -m openirm AC0_simulation --trading-day 2022-10-15 --n-outer 512 --ac-method both
python -m openirm scr --trading-day 2022-10-15 --n-outer 5 --n-inner 128 --n-ac0 512
```

The CLI also accepts the MATLAB `INPUT_name value` syntax and
`outer_simulation` and `inner_simulation` aliases.

### Model configuration

Pass a `Parameters` object or a single-row CSV to any simulation. The
[configuration guide](docs/CONFIGURATION.md) covers MATLAB input columns,
allocation limits, portfolio assumptions, horizons, calibration sources
and the eight correlated shocks.

```python
from openirm import Parameters, p_simulation, q_simulation

settings = Parameters(pimin=0.05, pimax=0.25, target=0.15, new_business=False)
settings.to_csv("study.csv")
p = p_simulation("2022-10-15", 2, parameters="study.csv")
ac1 = q_simulation("both", p, n_inner=32)  # inherits the recorded P settings
```

The CLI accepts `--config study.csv`. To keep the intermediate P, AC0
and AC1 files from `compute_SCR`, supply `output_path` or `--output-path`.
The default SCR run writes no files.

### Generate alternative histories

[Historical generation](docs/HISTORY.md) builds daily portfolios and balance
sheets from a stock index, yield curves and editable insurer assumptions.
The default simulations still use the published openings. Run the
[guarantee study](examples/guarantee_study.py) to compare a prospective
change with a change applied throughout the insurer's history.

```sh
python examples/guarantee_study.py results/study
python -m openirm history validate --history-inputs results/study/high
python -m openirm scr --trading-day 2022-10-15 --history-inputs results/study/high --n-outer 3 --n-inner 8 --n-ac0 32
```

### Risk calibration and PCA

The [calibration guide](docs/CALIBRATION.md) shows how to fit the eight
shocks from tail targets or joint observations, estimate equity volatility
and rebuild yield PCA from published or custom curves. The
[curve settings](docs/CONFIGURATION.md#conditional-yield-curve-stress)
control how these loadings affect AC1. To create and use a separate fit, run

```sh
python -m openirm calibrate --end 2022-10-15 --output-path results/calibrated
python -m openirm scr --trading-day 2022-10-15 --n-outer 3 --n-inner 8 --n-ac0 32 --config results/calibrated/parameters.csv --market-inputs results/calibrated
```

### CSV and restart behavior

File-based runs automatically checkpoint P and AC0 batches and each
completed AC1 scenario. To continue an interrupted run, pass `resume=True`
or `--resume` with the original output directory, stem and simulation settings.
For example, after starting a named Q run, continue it with

```sh
python -m openirm q_simulation --p-sim-results-file results/example_risk_factors.csv --n-inner 128 --output-filename example_q --resume
```

A completed run verifies its saved outputs before returning them. See
[recovery and reproducibility](docs/REPRODUCIBILITY.md) for a start-to-finish
example, validation rules and the experiment metadata schema.

* AC files retain scenario metadata followed by `r1`, `r2`, …, one draw per
  column. An optional P column named `n_inner`, `n_sim` or `anzsim_total`
  overrides the Q count per row. Use at most one. Short rows have empty
  trailing result cells. Each file must contain one valuation date.
* Q saves completed rows every 25 scenarios and at completion. Use
  `save_policy="every_row"`, `"periodic"` with `checkpoint_interval`, or
  `"final_only"`. This controls CSV publication. Recovery uses a separate
  SQLite journal even with `"final_only"`.
* P assigns a `scenario_id` that selects the Q random stream. Retain the
  IDs to reproduce each scenario after filtering or reordering a P file
  for a **new** Q run. Resume requires the original file unchanged.
* Each file-based experiment produces `<stem>_metadata.json` with resolved
  settings, input hashes, software versions and checksums of the results.
  Use `openirm.load_metadata(path, verify_outputs=True)` to check a run.
* For a risk file created by MATLAB, pass `legacy_source` pointing to the
  original directory containing `matlab_src`. This reads its matching
  `cohorts_after_1y` snapshot via SciPy. Native P files instead carry
  `projection_dt` and `technical_reserve_1y` for reconstruction and checks.
  The legacy name `credit_default_rf` is accepted.
* Use the same `market_inputs` directory for all stages. The default
  `Sim` source uses the distribution's top-level simulation files.
  The bundle also includes `EIOPA`, `OIS_1` and `OIS_2` research fits.
  See [markets and shocks](docs/CONFIGURATION.md#markets-and-shocks) for
  file selection and numerical limitations.

### Simulation diagnostics

Use [simulation diagnostics](docs/DIAGNOSTICS.md) to trace selected market
prices, investments, policyholder accounts and balance-sheet values.
For a first check of the deterministic identities and the paired capital
gap, run

```python
from openirm import Model

result = Model.load("2022-10-15").at_zero().run(
    256, diagnostics=True, trace="assets,equity,rate", mean_only=True,
)
result.diagnostics.assert_identities()
print(result.diagnostics.estimates["capital_gap"].to_dict())
print(result.trace["equity"][-1])
```

All four CLI commands accept `--trace`, `--cohorts`, `--mean-only`,
`--diagnostics`, `--progress` and `--log-file`. Reporting is off by default.
Use `Reporting` for file-based runs and `Analysis` to collect statistics
across batches in memory.

### Model controls and audit

* G2++ and a generalized Black-Scholes stock use exact joint sampling by
  default. Set `discretization_scheme` to `"OUexact"` or `"euler"` for
  comparisons. Both approximate the integrated rate. The default `dt=0.25`
  can be changed to any reciprocal integer, with a matching P and Q grid.
* The default [bond portfolio](docs/CONFIGURATION.md#bond-maturities)
  uses three-year bonds with quarterly steps. A new trade has 12 quarters
  to maturity. At each close, 11 maturity buckets remain in each of the
  held and issued portfolios. NumPy selects the
  [array layout](docs/OPTIMIZATION.md#bond-pricing-and-portfolio-rollover)
  automatically for each batch.
* The default stock targets are 20% for AC0 and 10% for P and AC1, with
  65- and 70-year runoff horizons for AC0 and AC1 respectively.
  The first-period mass-lapse retention replaces ordinary retention for
  nonmaturing survivors. Base lapse applies in later periods.
* Use `Model.load(day, Parameters(...))` to change policy and management
  settings. Use `model.at_zero(target=...)` for the AC0 allocation. To
  inspect one conditional valuation, use the common year-one portfolio.

```python
from openirm import Model, Parameters

model = Model.load("2022-10-15", Parameters(dt=0.25, bond_years=3))
row = next(model.outer(1, seed=42))
_, book = model.business()
valuation = model.at_one(row, book)
result = valuation.run(32, trace=True)
print(abs(result.trace["balance_error"]).max())
print(result.trace["reserve"][-1])
```

Trace arrays are indexed by period, then path. Use `sample` for larger
valuations. It streams market dates in batches of up to 2,048 paths.
The closed-book projection precomputes decrement-weighted initial wealth
and premiums so it needs only two accumulation factors per path.
For `valuation.sample` and `model.outer`, use `workers=4, backend="process"`
or pass `backend=pool` inside the same guarded block.
The [optimization plan](docs/OPTIMIZATION.md) covers worker selection,
curve fitting and proposed performance experiments.

The lower-level modules expose synthetic cohorts, the optional Vasicek
research model and individual projection operations. MATLAB project files,
runtime installers, archived experiments, plotting notebooks and previously
generated result sets are outside the Python runtime. The Python package uses
precalibrated interest rate parameters. Fitting caps from raw quotes is
outside the current scope.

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
Please remember to cite the [European Actuarial Journal paper](https://doi.org/10.1007/s13385-025-00435-6) if you used openIRM for your research.

Based on openIRM by Mark-Oliver Wolf, Benedict Nikolaus Meyer, Philipp Mahler
and Maximilian Diehl. Distributed under the [MIT license](LICENSE).
