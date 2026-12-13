# Run openIRM from Python or R

Both tutorials use the [openirm package on PyPI](https://pypi.org/project/openirm/)
and its bundled data. Choose a tutorial below and use GitHub's **Download
raw file** button to save it in a writable folder. You can run either file
without cloning the repository or installing MATLAB.

| Tutorial | Original author | Trading day | Interface |
| --- | --- | --- | --- |
| [Jupyter notebook](python/how_to_openIRM.ipynb) | Benedict Meyer | 2022-10-05 | Python functions |
| [R Markdown](R/how_to_openIRM.Rmd) | Mark-Oliver Wolf | 2022-10-15 | Base R calling `python -m openirm` |

## Install the model

In a terminal, open the folder containing the downloaded file. Activate
a Python 3.10+ virtual environment and run

```sh
python -m pip install openirm
python -m openirm --version
```

For the exact 2.0.1 release, use `python -m pip install "openirm==2.0.1"`.
If you already have a checkout, run the commands below from
`examples/python` or `examples/R`, respectively.

## Python

Open the notebook with a kernel from that environment and choose **Run All**.
To start JupyterLab in that environment, run

```sh
python -m pip install jupyterlab
python -m jupyterlab how_to_openIRM.ipynb
```

For a standalone HTML copy, use the same environment with `ipykernel`
and `nbconvert` installed.

```sh
python -m nbconvert --execute --to html how_to_openIRM.ipynb
```

## R

Open the R Markdown file in RStudio and run the chunks in order. The
simulation and analysis chunks only use base R. For an HTML copy, install
`rmarkdown` and use **Knit** with Pandoc available.

To use the same Python installation in RStudio, run the following in
the terminal where you installed openIRM.

```sh
python -c "import sys; print(sys.executable)"
```

Copy the printed path into the R console command below before running the
chunks. On Windows, use forward slashes in R strings. On Unix, keep the
path inside the virtual environment.

```r
Sys.setenv(OPENIRM_PYTHON = "/full/path/to/python")
```

Alternatively, from the tutorial folder with `knitr` installed and
`Rscript` and Pandoc on the search path, run

```sh
Rscript -e "knitr::opts_chunk[['set']](error=FALSE); knitr::knit('how_to_openIRM.Rmd')"
pandoc --standalone how_to_openIRM.md -o how_to_openIRM.html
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

## Standalone Python scripts

The same pip installation runs the [parallel SCR benchmark](parallel_scr.py)
and [guarantee study](guarantee_study.py). From the folder containing
the downloaded scripts, try these small runs. Use a fresh output directory
each time for the guarantee study.

```sh
python parallel_scr.py --workers 2 --outer 2 --inner 32 --repeats 1
python guarantee_study.py results/guarantee-demo --size 500 --paths 32
```

## Test both tutorials

From an [editable test installation](../README.md#development-and-validation), run
`python -m pytest -q tests/test_examples.py`. The tests execute the
code cells and check the CSV dates, scenario identifiers and draw counts.
They run without Jupyter or R Markdown rendering packages. The R test
requires `Rscript` on the search path and is skipped locally if it is
unavailable. The GitHub Actions test job installs base R.
