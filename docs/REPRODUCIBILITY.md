# Recovering and reproducing simulations

A file-based run creates a JSON manifest and keeps a temporary SQLite
checkpoint until the final files are published. Use a distinct output stem
for each experiment. Keep the input files, checkpoint, metadata and any
reports together with their original names. SQLite is included with Python.

## Generated histories

A generated [history](CONFIGURATION.md#alternative-opening-histories) has its own month-end checkpoints.
P rows include `history_id`. The experiment records the selected digest
and date convention under `specification.inputs.history`. Use the same
history directory for Q and when resuming the experiment. A replacement
history for the same trading day will fail the identity check.

## Start and resume

This small SCR example produces both capital methods and
diagnostics. Use larger counts for a research run.

```python
from openirm import Reporting, compute_SCR, load_metadata

options = dict(
    trading_day="2022-10-15", n_outer=3, n_inner=8, n_AC0=32,
    output_path="results", output_filename="study", seed=42,
    reporting=Reporting(diagnostics=True),
)
scr = compute_SCR(**options)
print(scr)
```

If interrupted, repeat the call with the **same settings** and
`resume=True`. Worker count and backend can change. If the run already
finished, this verifies the outputs and returns the saved result.

```python
scr = compute_SCR(**options, resume=True, n_workers=2)
record = load_metadata("results/study_metadata.json", verify_outputs=True)
print(record["experiment_id"], record["units"], record["scr"])
```

The same workflow is available from the command line.

```sh
python -m openirm scr --trading-day 2022-10-15 --n-outer 3 --n-inner 8 --n-ac0 32 --output-path results --output-filename study_cli --diagnostics
python -m openirm scr --trading-day 2022-10-15 --n-outer 3 --n-inner 8 --n-ac0 32 --output-path results --output-filename study_cli --diagnostics --resume --n-workers 2
```

- `p_simulation`, `AC0_simulation`, `q_simulation` and file-based
  `compute_SCR` accept `resume=True` or `--resume`. Supply the original
  output directory and stem. For an automatically generated name, take the
  part before `_metadata.json`. In-memory SCR has no persistent state.
- `generateData_openIRM(..., output_filename="study")` creates
  `study_batch.json` and names each P/Q pair by date and zero-based
  position in the date list. Pass the same stem, dates and settings with
  `resume=True` to verify completed stages, resume interrupted stages and
  start the remaining stages.
- Resume can change worker count, backend, progress callback, logging destination
  and Q CSV publication frequency. A new seed, method, sample size, model,
  reporting selection, scheme, calibration, software fingerprint or P file
  requires a fresh run. The whole P CSV is fingerprinted, including order.
- A fresh run using the same stem can replace completed files. An unfinished
  checkpoint protects its stem from accidental reuse. Choose another stem
  to start an independent run. Use one writer per stem.

## What survives an interruption

| Stage | Transaction boundary | Reused on recovery |
| --- | --- | --- |
| P | One outer batch of up to 2,048 paths | Scenario rows, selected traces and diagnostic summaries |
| AC0 | One batch of up to 2,048 draws | Requested capital samples, selected traces and diagnostic summaries |
| AC1 | One complete input scenario | All requested inner samples together and hashes of its reports |
| SCR | The same three boundaries | AC0, P and conditional AC1 work. The final quantile is calculated from the combined samples |

The coordinator commits work in input order. In-flight paths and any
unfinished inner row are recomputed. Memory use for means and pooled
statistics follows the [diagnostics guide](DIAGNOSTICS.md). Reserve disk
space for the checkpoint alongside the final files, particularly when
saving full path traces.

With the [process backend](../README.md#parallel-simulations), only
the coordinator updates the journal, writes files and invokes progress
callbacks. Resume can switch between whole scenarios and inner batches as
the number of remaining rows changes. A partial AC1 row is always replayed
from its first batch. Use a fresh pool after a worker process crashes.
As with any code update, a checkpoint from a different source fingerprint
requires the original software to resume it.

The checkpoint contains numeric arrays and JSON with per-unit SHA-256
checksums. Resume checks the recorded settings, journal identity, unit
sequence, checksums and retained AC1 reports. Committed work is skipped.
New work uses the original batch indices and scenario keys. A stage with
restored work starts its progress events at the recovered count.

Q's `save_policy` controls **CSV publication**. `periodic` publishes every
`checkpoint_interval` rows, `every_row` after each row and `final_only`
at completion. All three journal each complete row. CSV snapshots can lag
the journal or be incomplete after a crash. Recovery rebuilds them from
committed data. Older snapshots without a journal cannot be resumed.

The manifest is marked `running` before simulation, `interrupted` after a
caught failure and `complete` after publication. An abrupt exit may leave
`running` in the manifest. The same resume command works in either
unfinished state. The journal is removed after successful completion.
A missing or corrupt checkpoint, a modified retained report or an edited
final file fails validation. Keep the original artifacts for investigation
and use a new stem if they cannot be restored.

## Replaying a curve stress

New P files record `curve_stress` and `forward_decay_years` even at their
defaults. File-based Q inherits these values. If an older file has no
curve method, Q uses `nss_legacy`. A fresh Q run can override either field
while retaining the original P state, PCA basis and scenario IDs. For
paired comparisons use a different output stem for each method and the
same seed and sample size. The Q manifest records the effective settings
under `specification.parameters`. The embedded P settings describe the
source scenario.

The method and time scale are part of the experiment fingerprint. Changing
either invalidates a resume. To reproduce a run from a previous code
revision, start a new experiment with the [legacy setting](CONFIGURATION.md#conditional-yield-curve-stress)
or use the original revision for its checkpoint.

## Scenario identifiers and random streams

Each new P row has a zero-based `scenario_id`. It is local to the outer
experiment and travels with the row into AC1 output and diagnostics.
Join a P scenario to its Q results by this ID. Identify an inner draw by
its scenario and its one-based `r1`, `r2`, … column. AC0 has one row.
For comparisons across independent experiments, also retain the parent
experiment ID or P file hash.

- **New Q run on a reordered or filtered P file.** Keep each scenario ID
  intact. With the same valuation date, state, seed, inner count, model,
  scheme and software, each retained scenario reproduces its original
  inner draws. Choose a new output stem. Report filenames still use the
  current row position.
- **Legacy files.** If the column is absent, Q assigns the original
  zero-based row positions on read. Add those IDs before filtering or
  sorting an older file to preserve its original streams.
- **Custom IDs.** Use unique canonical unsigned 32-bit integers or
  nonempty, case-sensitive text without surrounding whitespace. Numeric
  IDs like `01` are rejected. Named scenarios use a SHA-256-derived
  stream key. Changing an ID changes its inner stream. Reuse an ID across
  separate studies to pair scenarios with common random numbers.
- **Low-level API.** `model.at_one(row, book)` inherits the scenario ID
  for `run` and `sample`. An explicit numeric `row=` overrides the stream
  key for that call. Historical sequential IDs retain the earlier seeds.

Market, risk and valuation streams use NumPy's default generator with a
seed, date ordinal, stream discriminator and zero-based batch index.
Valuations also use the scenario key. Portfolio generation uses separate
date-based streams. Changing the size of a partially filled batch can
change draws in that batch. Keep counts fixed when comparing paths.
Floating-point libraries and hardware can also affect reproducibility.

## Experiment records

`load_metadata(path)` validates the manifest checksum. Add
`verify_outputs=True` to require a completed run and verify every listed
simulation file. The manifest contains the following fields.

| Field | Meaning |
| --- | --- |
| `experiment_id` | SHA-256 of the canonical specification, stable across workers and output locations |
| `run_id` | Unique execution identifier retained across recovery attempts |
| `specification` | Stage, valuation date, seed, counts, methods, scheme, resolved parameters, reporting options and stream conventions |
| `specification.inputs` | Effective market and selected rate and curve dates, hashes of calibration files (including [custom PCA](CALIBRATION.md) when configured), opening book, opening balance and tables. AC1 also records the input CSV and year-one book hashes |
| `specification.software` | Python, NumPy, SciPy, openIRM version, source hash, operating system and machine architecture |
| `attempts` | UTC start time, worker count, effective backend (`serial`, `thread` or `process`), resume flag, Git commit when available and Q publication settings |
| `units` | Counts of committed batches or rows when the attempt ended |
| `outputs` | File names and SHA-256 digests of completed CSVs and reports |
| `scr` | Final capital requirements for a completed SCR run |

The manifest records provenance. Keep the original input data and software
for replay. Checksums detect accidental changes and provide no signature
or authentication. External progress logs are outside the output inventory.
