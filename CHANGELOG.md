# Changelog

## 2.0.1

- Added a machine-readable citation for the Python package and journal article.
- Consolidated usage guides and linked previous studies to the 2.0.0 archive.
- Added an installed-package check for saving and resuming CLI experiments.

Model calculations and inputs are unchanged. Finish existing checkpoints
with version 2.0.0 because the software version is part of the experiment ID.

## 2.0.0

First Python distribution of openIRM, following the MATLAB 1.1.5 research model.

- Run P, AC0, conditional AC1 and nested SCR simulations from the Python API
  or the `openirm` command with bundled historical portfolios and calibrations.
- Inspect trajectories and pathwise identities, compare paired capital
  estimates and resume interrupted simulations with recorded scenario IDs.
- Configure calibration sources, generate alternative histories and reuse
  worker processes for outer scenarios and inner batches.
- Use the Python and R tutorials to reproduce the three-stage workflow.

### Compatibility

New runs use direct PCA with a 10-year forward shock decay. Select
`nss_legacy` for the paper's curve fitting method. See the
[model corrections](https://github.com/catPleb26/openIRM/blob/v2.0.0/docs/MIGRATION.md) and [validation](docs/VALIDATION.md)
for further differences from MATLAB. Random streams differ between
implementations.

Users of development checkouts marked `0.1.0` should finish or resume
existing checkpoints in the original environment. The recorded software
version and source fingerprint change in 2.0.0. Use a fresh output stem
for a new experiment.
