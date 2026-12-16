# atlas-higgs-hybrid

Signal vs background classification of simulated ATLAS $H\to\tau\tau$ events from four
inputs (tau and lepton transverse momenta, missing transverse energy, visible mass).
A multilayer perceptron, a rule-based expert system and a hybrid that sends uncertain
events to human review are compared on the same 4,000 held-out events.

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) (8 pages).

## Results

Test split, 4,000 events. Unweighted metrics. Recall* is accepted true signal divided by
all true signal, so reviewed signal counts as missed.

| System | Coverage | Accuracy on decided | Recall* | Reviews |
|---|---|---|---|---|
| Baseline MLP | 1.000 | 0.780 | 0.605 | 0 |
| Expert system | 0.609 | 0.814 | 0.292 | 1565 |
| Baseline hybrid | 0.644 | 0.857 | 0.339 | 1422 |
| Tuned MLP | 1.000 | 0.784 | 0.619 | 0 |
| Tuned hybrid | 0.637 | 0.861 | 0.333 | 1451 |

- The hybrid's accuracy on decided events is higher because it abstains on a third of
  the events. At equal coverage, the MLP's own confidence does slightly better (0.016 on
  validation; 0.007 on test, with a 95% interval that includes zero), as Chow's reject
  rule predicts for a calibrated model.
- Hyperparameter search made no difference in accuracy, only small Recall* and coverage
  shifts; most changes stay within the seed noise of 0.0027 macro-F1.
- The four inputs likely set the limit: the MLP's validation error (0.228, mean of 10
  seeds) reaches the upper end of an estimated Bayes-error bracket (0.185 to 0.228), and
  adding the other 26 columns of the dataset raises validation macro-F1 by 0.065.

These are classification metrics on a 20,000-event sample, not a discovery significance.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/), Python 3.12+, `make`, and network access for
the data download. [Tectonic](https://tectonic-typesetting.github.io/) is needed only to
build the paper.

```bash
make sync        # install locked dependencies
make check       # lint and tests, no data needed
make data        # download and verify the CERN Open Data file
make reproduce   # rerun every stage; fails if any tracked result changes
make paper       # build paper/paper.pdf
```

All settings are in `configs/default.toml`, with a fixed seed; tracked results are
byte-identical on rerun. [`notebooks/report.ipynb`](notebooks/report.ipynb) shows the
tables and figures already executed; its source, `notebooks/report.py`, opens as a
notebook in VS Code or Jupyter. Design choices and their reasons are in
[`docs/DECISIONS.md`](docs/DECISIONS.md), experiment results in
[`docs/FINDINGS.md`](docs/FINDINGS.md).

## Data

ATLAS Collaboration (2014). *Dataset from the ATLAS Higgs Boson Machine Learning
Challenge 2014.* CERN Open Data Portal. DOI:
[10.7483/OPENDATA.ATLAS.ZBP2.M5T8](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8)
