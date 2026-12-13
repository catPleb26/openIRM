# Generate and value a historical insurer

Use this workflow to change how the insurer developed **before** the valuation
date. Without `history_inputs`, openIRM continues to use the published opening
states. New histories run in Python with NumPy and SciPy. They need a dated
stock index, yield curves and a life table. The package supplies the last two.

## Run a small study

From the repository root, after installation, run

```sh
python examples/guarantee_study.py results/study
```

The [example](../examples/guarantee_study.py) creates an illustrative year of
stock levels, including a drawdown, and two histories with common random
inputs. It writes daily summaries and a comparison of the opening positions
and mean AC0 estimates in `results/study/comparison.csv`.

| Case | Historical guarantee | Prospective guarantee |
| --- | ---: | ---: |
| Baseline | 0.25% | 0.25% |
| Prospective | 0.25% | 1.50% |
| Counterfactual | 1.50% | 1.50% |

The first two cases have identical opening portfolios. The third changes
guaranteed accounts from inception, so the opening reserves and financing
can differ. The default 128 paths illustrate the workflow. Use larger samples
and inspect uncertainty for research. Supply `--observations levels.csv`,
`--day YYYY-MM-DD`, `--size` and `--paths` to change the study.

### Standalone Python

The following example works with the installed package alone. It uses
illustrative levels, a short window and small sample sizes.

```python
from pathlib import Path
from openirm import Model, compute_SCR, trading_days
from openirm.history import HistoryConfig, generate_history

levels = Path("levels.csv")
levels.write_text(
    "Date,stock\n2022-10-13,100\n2022-10-14,99.5\n2022-10-15,99.5\n"
)
config = HistoryConfig.from_preset(portfolio_size=5000, guarantee=0.015, seed=2016)
history = generate_history(config, observations=levels, output_path="my-history")
print(history.validate())
day = trading_days(history)[-1]
book, balance, prices, summary = history.snapshot(day)
print(summary["equity"], book.reserve, balance.assets(prices))
model = Model.load(day, history_inputs=history)
print(model.parameters.guarantee)
print(compute_SCR(day, 3, 8, 32, history_inputs=history))
```

### CLI

Use the same `levels.csv` and save the following as `study.json`.

```json
{"portfolio_size": 5000, "guarantee": 0.015, "seed": 2016}
```

```sh
python -m openirm history generate --config study.json --observations levels.csv --output-path cli-history
python -m openirm history validate --history-inputs cli-history
python -m openirm scr --trading-day 2022-10-15 --history-inputs cli-history --n-outer 3 --n-inner 8 --n-ac0 32
```

Start in a new directory for each study. To resume, repeat the generation
command with `--resume`, or use `resume=True` in Python. Use `History(path)`
to open a completed history. Pass a directory or History instance as
`history_inputs` to Model.load, p_simulation, q_simulation, AC0_simulation,
compute_SCR or generateData_openIRM. Separate Q runs need the same history
as P. P rows and experiment metadata identify the history by digest.
Checkpoints reject incompatible histories and modified inputs.

## Input conventions

- Supply a CSV with unique ISO `Date` and finite positive `stock` levels.
  Include every calendar day, carrying the last known close over non-trading
  days as appropriate for the study. Use at least two consecutive dates.
  Select the simulation period by trimming this file. The first date starts
  a newly initialized insurer. To inspect an insurer with an earlier history,
  generate from the original start and read the desired snapshot.
- `calib_source` selects a [curve history](CALIBRATION.md#market-and-pca-sources).
  For external curves use `Custom` and `market_inputs` or `--market-inputs`
  with `nss_params.csv`. The latest eligible date is recorded for each
  observation. The engine allows stale curves, including beyond the last
  published date. Check coverage in the summary.
- The observed zero curve prices the entire daily ladder. With zero initial
  factors, the integrated variance terms cancel. No simulated return or
  market price of risk enters this step. Prospective valuation independently
  selects a [market calibration](CONFIGURATION.md#markets-and-shocks),
  including its rate and stock tables.
- A new history stores the initial position and each close on the date of
  the observation used. A 365-day year fixes daily premium, interest and
  decrement units. Leap days count as days. The declared rate resets every
  365 steps. Realized market gains and insurer balances evolve daily.
- `HistoryConfig.from_preset` accepts Python parameter names as overrides.
  Use the same keys in the CLI JSON. Generation uses daily `dt=1/365`.
  Premium bounds are quarterly amounts multiplied by 4/365. Use annual
  decimals for guarantees and lapse rates. `bond_years` must correspond
  to a whole number of daily periods. See [configuration](CONFIGURATION.md)
  for age, sex, arrival and management assumptions.

| Historical preset | Value |
| --- | --- |
| Start population, seed | 600,000 policies, 2016 |
| Curve, bond tenor | OIS_1, 3 years |
| Stock and cash fractions at inception | 0.15 and 0.01 |
| Target stock fraction, maximum | 0.20 and 0.35 |
| Guarantee, omega | 0.0025 and 0.20 |
| Premium range | 200 to 2,000 |
| Free fund and own fund multipliers | 1 and 1.7 |

### Advanced controls

- Python accepts `initial=(book, balance)` with a Portfolio and an
  openirm.alm.Balance. Supply per-life daily premiums, aggregate lives,
  account values per life, and held and issued face amounts ordered from
  one day through tenor minus one day. The opening must reconcile at the
  first curve. Each sex and rounded age and exit-age combination must be
  unique. Set `portfolio_size` to the initial reference population for
  arrival intensities even when supplying the book.
- To supply entrants, pass `arrivals` as one nonnegative integer count per
  transition. Otherwise a beta draw interpolates the arrival bounds, scaled
  by the initial population. As in the historical MATLAB script, draw a
  Poisson count, multiply by 4/365 and round to the nearest integer.
  Small portfolios can consequently have very few entrants. Set
  `new_business=False` for closed business.
- Independent streams keyed by seed, purpose and step separate the opening
  population, entrant counts and entrant demographics. Keep inputs and seed
  fixed when comparing guarantees. Grouping retains a representative's ages
  and weights premiums and account values by the lives merged.
- Prospective parameters start with the usual simulation defaults and the
  generated guarantee. A partial mapping can explicitly override that
  guarantee. A full Parameters object or full CSV supplies its own values.
  Select prospective market, management and new business assumptions
  separately. A prospective `portfolio_size` conflicts with history selection.
- Valuation converts daily premiums to the projection step. It groups
  historical market values into the projection ladder in the same order as
  the published reader and divides by current prices. This preserves totals,
  including issued debt. Changing the tenor redistributes values over the
  new tenor. Saved cash, stock, free funds and equity are retained unless
  opening ratios are explicitly overridden.

## Files and recovery

`history.json` indexes dated states, hashes of input files, effective settings,
software and monthly archives. `summary.csv` includes observation and curve
dates, stock holdings, cash, assets, liabilities, reserve, bonus, free funds,
equity, premium, benefits by cause, contributions, surplus and balance error.
Each monthly NPZ contains the daily portfolios and bond ladders, with the
last cohort keys, remaining terms, mortality years and replay stream state
needed to continue. Bit differences and byte shuffling compress account
values losslessly. Only the current month is buffered during generation.

Each step checks account and cash flow identities. The manifest advances
after publishing each month. An interrupted month is recomputed. Keep inputs,
code and environment unchanged for resume. Validation reads the archived
states, verifies checksums and checks the balance sheet again. The optional
Python `progress` callback receives committed month-end dates.

## Reproduce the published path

For benchmark comparison only, use `{"replay": true}` as the JSON
configuration and the original equity series. The [migration tools](../tools/migration/README.md)
provide an importer. The full stock series is not redistributed here.

```sh
python -m tools.migration.history_inputs SOURCE/matlab_src/irm/data results/inputs
python -m openirm history generate --config replay.json --observations results/inputs/levels.csv --output-path results/replay
python -m tools.migration.compare_history results/replay
```

Replay restores the archived Twister state and supplied entrant counts.
These are compact random inputs recovered from the original experiment.
Generating a new research history uses independent Python draws and needs
neither file. The original implementation dates a close with the preceding
day and fixes the mortality reference year to 2022. **Do not use replay
labels as information dates for backtests.** See the [migration notes](MIGRATION.md)
and [validation results](VALIDATION.md) for the numerical comparison.
