# Expert rules and an MLP on four ATLAS $H\to\tau\tau$ features

Filip Jarmuła, AGH University of Krakow, December 2026

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) (8 pages)

What do hand-written rules add to a neural network when the system may also send an event
to human review? We classify 20,000 simulated ATLAS events as $H\to\tau\tau$ signal or
background from four inputs, and compare a multilayer perceptron (MLP), a system of four
IF-THEN rules, and a hybrid of the two. The hybrid is right on 85.7% of the events it
decides, against 78.0% for the MLP on all events, but it decides only 64.4% of them. Almost
all of that gain comes from abstaining: at equal coverage, the MLP's own confidence does at
least as well as the hybrid.

## Method

The inputs are the transverse momenta of the hadronic tau and the lepton, the missing
transverse energy and the visible mass. The events are split 60/20/20 into training,
validation and test, stratified by label. Rule cuts come from training data, model selection
uses validation, and no choice uses test.

The MLP gives a signal probability *p*. The rules read the visible mass and the tau
transverse momentum, and answer signal, background or uncertain. A fixed policy combines
them:

| Rules | MLP | Hybrid |
|---|---|---|
| signal or background | same class | accept |
| signal or background | other class | review |
| uncertain | *p* ≤ 0.20 or *p* ≥ 0.80 | accept the MLP class |
| uncertain | 0.20 < *p* < 0.80 | review |

## Results

Test split, 4,000 events, 1,371 of them signal. Coverage is the share of events decided.
Recall* is accepted true signal divided by all true signal, so reviewed signal counts as
missed.

| System | Coverage | Accuracy on decided | Recall* | Reviews |
|---|---|---|---|---|
| Baseline MLP | 1.000 | 0.780 | 0.605 | 0 |
| Expert system | 0.609 | 0.814 | 0.292 | 1565 |
| Baseline hybrid | 0.644 | 0.857 | 0.339 | 1422 |
| Tuned MLP | 1.000 | 0.784 | 0.619 | 0 |
| Tuned hybrid | 0.637 | 0.861 | 0.333 | 1451 |

**The gain comes from abstaining.** At the hybrid's coverage, the MLP's own confidence is
more accurate by 0.016 on validation and 0.007 on test, where the 95% interval includes
zero. Chow's reject rule predicts this for a calibrated model. The rules contribute a
readable reason for each decision.

<p align="center">
  <img src="results/figures/c6_band_sweep.png" width="420"
       alt="Accuracy on decided events against coverage: the MLP confidence curve lies above the hybrid curve at every coverage">
</p>

*Figure 1. Accuracy on decided events against coverage, validation split, mean of 10 seeds.
The MLP deciding the same number of events (purple) stays above the hybrid (orange).*

**Tuning does not help.** Hyperparameter search made no difference in accuracy, only small
Recall* and coverage shifts.

**The inputs matter more than the model.** On four inputs, the MLP's validation error (0.228,
mean of 10 seeds) is at the upper end of an estimated Bayes-error bracket (0.185 to 0.228).
Adding the other 26 columns of the dataset raises validation macro-F1 by 0.065, about 24
times the seed standard deviation. With all 30 columns, the hybrid decides 73.4% of test
events with accuracy 0.892.

<p align="center">
  <img src="results/figures/c6c_feature_attribution.png" width="760"
       alt="Left: gain in macro-F1 from each of 26 extra columns, led by DER_pt_h. Right: macro-F1 rising as columns are added by forward selection">
</p>

*Figure 2. Left: gain in validation macro-F1 from adding one column to the four inputs (mean
and spread over 5 seeds). Right: greedy forward selection, mean of 3 seeds; this curve is
optimistic because validation chose the columns.*

## Limitations

- Metrics are unweighted counts on a 20,000-event sample. They are not a discovery
  significance.
- The 30-column test result is a single run at seed 42.
- One person wrote the rules from the training distributions; a physicist might choose
  others.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/), Python 3.12+, `make`, and network access for
the data download.

```bash
make sync        # install locked dependencies
make check       # lint and tests, no data needed
make data        # download and verify the CERN Open Data file
make reproduce   # rerun every stage (about 25 min); fails if any tracked result changes
```

All settings are in [`configs/default.toml`](configs/default.toml), with a fixed seed.
[`notebooks/report.py`](notebooks/report.py) opens as a notebook in VS Code and shows every
table and figure. Design choices are recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md) and
experiment results in [`docs/FINDINGS.md`](docs/FINDINGS.md).

## Citation

```bibtex
@techreport{jarmula2026atlas,
  author      = {Jarmu{\l}a, Filip},
  title       = {Expert rules and an {MLP} on four {ATLAS} {$H\to\tau\tau$} features},
  institution = {AGH University of Krakow},
  year        = {2026},
  month       = dec,
  url         = {https://github.com/fjarmula/atlas-higgs-hybrid}
}
```

Data: ATLAS Collaboration (2014). *Dataset from the ATLAS Higgs Boson Machine Learning
Challenge 2014.* CERN Open Data Portal. DOI:
[10.7483/OPENDATA.ATLAS.ZBP2.M5T8](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8)

## License

The code is released under the [MIT License](LICENSE). The dataset is not part of this
repository; see its CERN Open Data record for its terms.
