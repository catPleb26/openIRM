# openIRM

Simulate the balance sheet of an artificial life insurer, estimate available
capital and study the one-year Solvency Capital Requirement (SCR) under
Solvency II. This native Python implementation includes market calibrations
and historical opening portfolios for 2016–2023. It runs without MATLAB.

## Install

Use Python 3.10 or later in a virtual environment.

```sh
python -m pip install openirm
python -m openirm --version
```

## Estimate today's available capital

```python
import numpy as np
from openirm import Model

model = Model.load("2022-10-15")
values = model.at_zero().sample(8192, seed=42)
direct, indirect = values["direct"], values["indirect"]
gap = direct - indirect
print("Direct and indirect means", direct.mean(), indirect.mean())
print("Paired standard error", gap.std(ddof=1) / np.sqrt(len(gap)))
```

The two methods agree in conditional expectation. They can differ on
individual paths. For a small nested run with both estimators, try

```sh
openirm scr --trading-day 2022-10-15 --n-outer 5 --n-inner 128 --n-ac0 512
```

Five outer scenarios illustrate the workflow but cannot resolve a 0.5%
tail. See the [simulation guide](https://github.com/catPleb26/openIRM#nested-simulation)
and [Python and R tutorials](https://github.com/catPleb26/openIRM/tree/main/examples)
for the physical projection, conditional runoff and output files.

## Reproducibility and citation

The default yield stress uses direct PCA. To select the paper's original
NSS curve fit, pass `--curve-stress nss_legacy` or use
`Parameters(curve_stress="nss_legacy")` in Python. Python and MATLAB
use different random streams. See the [validation results](https://github.com/catPleb26/openIRM/blob/main/docs/VALIDATION.md).

Please cite [Wolf, Meyer, Mahler and Diehl (2026), *European Actuarial Journal*, 16(1), 225–282](https://doi.org/10.1007/s13385-025-00435-6)
and report the software version. See [CITATION.cff](https://github.com/catPleb26/openIRM/blob/main/CITATION.cff)
for the authors and publication details. Distributed under the
[MIT license](https://github.com/catPleb26/openIRM/blob/main/LICENSE).
