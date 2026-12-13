# Working on openIRM

openIRM is a research model for a life insurer. Keep the published benchmark
reproducible and make alternative assumptions explicit and configurable.
Share accounting logic through `openirm.alm.project` across daily histories
and prospective simulations. Keep the NumPy/SciPy runtime independent of
MATLAB and local research checkouts.

For research attribution, use the preferred article in [CITATION.cff](CITATION.cff)
and report the actual installed software version. Keep the software version
and release date in that file synchronized with each release.

## Run and verify changes

Work from the repository root in a Python 3.10+ virtual environment. Reuse
`.venv` if available. On Windows, `.venv\Scripts\python.exe` selects it directly.
For a fresh checkout, install with `python -m pip install -e ".[test]"` or
`uv pip install -e ".[test]"`. The editable install matters for scripts in `tools/`.

Run focused tests while iterating, e.g. `python -m pytest -q tests/test_alm.py`.
For code or model input changes, run both [CI checks](.github/workflows/ci.yml).
Keep them runnable with bundled inputs and no MATLAB installation.

```sh
python -m pytest -q
python tools/validate_capital.py
python tools/validate_capital.py --backend process --n-workers 4
```

- Add a regression test for each fix. For new calculations, include a small
  independently computed case before relying on Monte Carlo comparisons.
- If Ruff is installed, run `python -m ruff check openirm tests tools examples`
  and `python -m ruff format --check openirm tests tools examples`.
- For documentation-only changes, check links and run affected examples.
  `python -m pytest -q tests/test_examples.py` executes the Python notebook
  cells and the R Markdown chunks. Put `Rscript` on PATH for the R test.
  CI installs base R in the test job.
  For packaging or data changes, install a wheel outside the checkout and
  exercise the affected workflow there to catch missing package data. Follow
  the [release checks](docs/RELEASING.md#build-and-check-locally) for both
  archives, including `tools/check_dist.py` and `tools/check_wheel.py`.
  Keep the version in `pyproject.toml` and use the installed metadata in code.
- For MATLAB comparisons and full history validation, follow the
  [migration commands](tools/migration/README.md). These need external inputs.
  Report any skipped checks and the missing inputs.

## Resolve mathematical questions

Consult the [EAJ paper](https://doi.org/10.1007/s13385-025-00435-6) and
[archived correction log](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/MIGRATION.md)
before changing model equations. Check
the [publisher correction](https://doi.org/10.1007/s13385-025-00440-9) if
an older PDF has ambiguous equation references or table alignment.
Compare against openIRM MATLAB 1.1.5 when available. If sources disagree, derive the
result under the stated assumptions, test it, and record the equation,
discrepancy, decision and numerical effect in the [changelog](CHANGELOG.md).

- P projects one physical year. AC0 and conditional AC1 use Q with closed
  business and complete runoff. Preserve the year-one portfolio, debt and
  both bond ladders when transferring P states to Q.
- Keep the estimators independent. Direct capital starts from assets and
  discounts policyholder and bank flows. Indirect capital discounts terminal
  free funds and equity and deducts discounted future contributions. Avoid
  double-counting bridge debt and injections.
- Check the [pathwise identities](docs/DIAGNOSTICS.md) with
  `analysis.diagnostics.assert_identities()`. Assets must equal technical
  reserve plus free funds, equity and debt. At the end of Q runoff, the
  technical reserve must vanish and the direct minus indirect capital gap
  plus cumulative discounted trading gains must be zero.
- **Theorem 5.8 concerns conditional expectations.** Use exact sampling and
  pair direct and indirect draws on the same paths. The capital validator
  checks `abs(mean(gap)) <= 4 * std(gap, ddof=1) / sqrt(n)`. Investigate
  failures by date, stage and seed. Never tune seeds, tolerances or reference
  data to obtain a pass.
- For SCR, average actual inner draws per scenario first. Use the empirical
  99.5% inverse CDF of losses `mean(AC0) - discount * conditional_mean_AC1`
  as in `openirm/api.py::scr_from_samples`. Small examples only test execution.

## Code Review Rules

- **Time and units.** Check [parameter conversions](docs/CONFIGURATION.md)
  when changing `dt`. Convert `bond_years` to steps after applying overrides.
  Scale quarterly premiums by `4 * dt` and daily premiums by `365 * dt`.
  NSS betas are in percentage points, yields in decimals.
- **Look-ahead.** Select the latest eligible rate and curve independently,
  even for descending tables. Bound [PCA training](docs/CALIBRATION.md) by
  the backtest date. [Historical replay](docs/CONFIGURATION.md#alternative-opening-histories) deliberately labels
  closes one day early. Keep that convention out of new research histories.
- **Reproducibility.** Preserve `scenario_id` across filtering and sorting.
  Keep Q draws tied to that ID. Include new model inputs in the
  [experiment fingerprint](docs/REPRODUCIBILITY.md). Reject mismatched
  histories, PCA files and checkpoints. For batching or parallelism changes,
  compare resumed and uninterrupted draws across worker counts at fixed
  seeds and sample sizes. Stream batches and months to bound memory use.
- **Compatibility.** Keep Python, CLI and CSV behavior aligned. Test
  configuration round trips and inherited P settings. Isolate legacy fixture
  repairs in `tools/migration/` and reject inconsistent native inputs.

## Protect data and deliver the work

- Use fresh output stems under `results/` or pytest's `tmp_path`. Keep raw
  external data, generated studies and checkpoints out of Git.
  `tools/migration/convert_data.py` overwrites `openirm/data/` by default.
  Use `--dest` for a separate copy. Preserve full precision, cohort order
  and input provenance.
- Check Git status and preserve unrelated work. For a new feature, branch
  from freshly fetched `origin/main` under `codex/` unless directed otherwise.
  Keep commits focused. When asked to publish, push milestones to the feature
  branch, open requested PRs as drafts by default and verify both CI jobs.
- Update the relevant guide and examples alongside behavior changes. Record
  measured results in [validation](docs/VALIDATION.md) with assumptions, dates,
  seeds, sample sizes and uncertainty. Distinguish observations from proofs.
  Keep this file in sync when commands or conventions change. Run
  `git diff --check` and summarize changes, checks and limitations.
