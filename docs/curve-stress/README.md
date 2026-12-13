# Yield curve stress in openIRM

The [four-page research note](curve-stress.pdf) describes the published
PCA stress, the MATLAB NSS refit, direct interpolation in the Python
model and the sensitivity of conditional capital to extrapolation.
The [LaTeX source](curve-stress.tex) and data are included.

## Reproduce the comparison

From the repository root in an [editable installation](../../README.md#development-and-validation),
use a fresh directory. In PowerShell, run

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python tools/compare_curve_stress.py results/curve-comparison
```

In a POSIX shell, run

```sh
OPENBLAS_NUM_THREADS=1 python tools/compare_curve_stress.py results/curve-comparison
```

The [script](../../tools/compare_curve_stress.py) uses the bundled inputs,
2022-10-15, seed 42, 16 P states and 1,024 exact quarterly Q draws per
state. Both methods of estimating capital use the same paths. Each
variant shares the same scenario IDs, portfolio, non-curve shocks and
random innovations. The script times three methods in rotating order,
then repeats the comparison with diagnostics and adds two decay times.
It checks sample repeatability, pathwise identities, the paired capital
gap and the directly interpolated grid. To explore another date use
`--day YYYY-MM-DD`. The timing repetition count defaults to three.

## Read the data

- [timings.csv](data/timings.csv) contains all nine timed measurements
  for Table 1, in seconds. Use each method's median preparation and median
  total separately. Total includes preparation. Machine load, hardware
  and library versions affect the result. The earlier profiling and
  search counts appear in the [pilot record](../VALIDATION.md#performance-and-curve-stress-pilots).
- [example.csv](data/example.csv) gives changes in zero yields relative
  to the base NSS curve in basis points for scenario 0, the source of
  Figure 1. Figure 2 evaluates the exponential decay formula directly.
- [scenarios.csv](data/scenarios.csv) gives the scenario-level inputs for
  Table 1 and Figure 3. Prefixes `legacy`, `fixed`, `pca5`, `pca10` and
  `pca20` identify the refit, the fixed-decay study comparator and the
  three direct PCA decay times. Suffixes `rmse_bp` and `60y_bp` denote
  root mean squared error over the target nodes and yield change from
  the base at 60 years. `direct_m` and `indirect_m` are mean AC1 in
  millions of model currency units. `z` is the paired direct-minus-indirect
  gap divided by its standard error.
- `change` is the direct AC1 change from legacy to direct PCA at 10 years.
  `tail` changes the time scale from 5 to 20 years with the same direct
  method. Both use millions. Each `_se` column is the sample standard
  deviation of the corresponding paired differences divided by 32.
  Take the median of absolute scenario differences for the reported
  displacements. The 16 states do not support an SCR tail estimate.

## Rebuild the paper

Run the following from this directory with a LaTeX installation that
includes PGFPlots 1.18, Latin Modern and the packages in the source.
The output goes to a new directory so the recorded PDF stays intact.

```sh
mkdir build
pdflatex -output-directory=build -interaction=nonstopmode -halt-on-error curve-stress.tex
pdflatex -output-directory=build -interaction=nonstopmode -halt-on-error curve-stress.tex
```

The plots use the accompanying CSV files. The narrative, labels and
table refer to the recorded run. If changing inputs or updating results,
review those numbers and the scenario selection before publishing.
The [configuration guide](../CONFIGURATION.md#conditional-yield-curve-stress)
lists the production settings. The fixed-decay comparator is available
only in the study script.
