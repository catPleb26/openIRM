# Run openIRM from Python or R

The original tutorials use two different dates. Both now run the native
Python model with its bundled data. Neither needs MATLAB or its runtime.

| Tutorial | Original author | Trading day | Interface |
| --- | --- | --- | --- |
| [Jupyter notebook](python/how_to_openIRM.ipynb) | Benedict Meyer | 2022-10-05 | Python functions |
| [R Markdown](R/how_to_openIRM.Rmd) | Mark-Oliver Wolf | 2022-10-15 | Base R calling `python -m openirm` |

## Install the model

Use a Python 3.10+ virtual environment. For a checkout, run
`python -m pip install -e .` or `uv pip install -e .` from the repository root.
Once 2.0.0 is published, you can also download either tutorial above
and run `python -m pip install "openirm==2.0.0"` without a checkout.
Keep that environment selected when opening the tutorial. The commands
below assume the repository layout. For a downloaded file, use its local
path. Notebook and rendering tools are separate from the model.

## Python

Open the notebook with a kernel from that environment and choose **Run All**.
To start JupyterLab from the repository root, run

```sh
python -m pip install jupyterlab
python -m jupyterlab examples/python/how_to_openIRM.ipynb
```

For a standalone HTML copy, use the same environment with `ipykernel`
and `nbconvert` installed.

```sh
python -m nbconvert --execute --to html examples/python/how_to_openIRM.ipynb
```

## R

Open the R Markdown file in RStudio and run the chunks in order. The
simulation and analysis chunks only use base R. For an HTML copy, install
`rmarkdown` and use **Knit** with Pandoc available.

The guide checks `OPENIRM_PYTHON` first, then a local `.venv` in the
working directory or the repository root, then Python on the search
path. If RStudio selects a different Python, run `python -c "import sys; print(sys.executable)"`
in the activated terminal. In R, set `Sys.setenv(OPENIRM_PYTHON = "/full/path/to/python")`
to that executable before running the chunks. On Windows, forward slashes
work in R strings. On Unix, keep the path inside the virtual environment.

Alternatively, from the repository root with `knitr` installed and
`Rscript` and Pandoc on the search path, run

```sh
Rscript -e "knitr::opts_chunk[['set']](error=FALSE); knitr::knit('examples/R/how_to_openIRM.Rmd', output='examples/R/how_to_openIRM.md')"
pandoc --standalone examples/R/how_to_openIRM.md -o examples/R/how_to_openIRM.html
```

## Read the results

Each run creates five timestamped CSV files and three experiment
[metadata files](../docs/REPRODUCIBILITY.md) in `results/` under the
execution directory. When opening the tutorials in their usual editors
this is typically the directory containing the notebook or R Markdown file.

| Call | CSV suffix | Content |
| --- | --- | --- |
| `p_simulation` | `_risk_factors.csv` | Ten physical year-end states with scenario IDs |
| `q_simulation` | `_direct.csv` and `_indirect.csv` for AC1 | 100 conditional draws per year-end state and method |
| `AC0_simulation` | `_direct.csv` and `_indirect.csv` for AC0 | 100 draws from today's opening portfolio per method |

To compare languages, use the same `trading_day` in both tutorials and
rerun from the start. Keep seed 42, the same sample sizes and the same
Python installation. Match rows by `scenario_id` and compare the draw
columns `r1` through `r100`. The two estimators agree in conditional
expectation. The final table reports the paired standard error of their
difference. These small examples illustrate the workflow. Use the
[capital checks](../docs/VALIDATION.md#available-capital) for validation.

The tutorials default to direct PCA. To reproduce the original curve
method, change `curve_stress` to `"nss_legacy"` before generating the P
file. This selects the paper's curve fit. The Python and MATLAB random
streams differ.

For further examples, see the [parallel SCR benchmark](parallel_scr.py)
and [guarantee study](guarantee_study.py).

## Test both tutorials

From an [editable test installation](../README.md#start-here), run
`python -m pytest -q tests/test_examples.py`. The tests execute the
code cells and check the CSV dates, scenario identifiers and draw counts.
They run without Jupyter or R Markdown rendering packages. The R test
requires `Rscript` on the search path and is skipped locally if it is
unavailable. The GitHub Actions test job installs base R.
