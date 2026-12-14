# atlas-higgs-hybrid

Signal vs background classification on events from the ATLAS Higgs Machine Learning
Challenge 2014. Three systems are compared on the same held-out events:

1. a multilayer perceptron (MLP),
2. a rule-based expert system with named physical facts,
3. a hybrid that accepts a label when both agree and sends the rest to review.

The MLP is then tuned and reused in the same hybrid. Individual project 7 for the
course *Introduction to Artificial Intelligence*, AGH University of Krakow.

> Metrics are unweighted classification metrics on a 20,000-event course sample.
> They are not an estimate of discovery significance.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
make sync    # create .venv from uv.lock
make check   # ruff + pytest
```

## Layout

```
src/atlas_hybrid/   library code, one module per stage
tests/              pytest suite
docs/PLAN.md        stages and checkpoints
docs/DECISIONS.md   design choices and the reason for each
SESSION.md          current state of the work, next step
```

## Data

ATLAS Collaboration (2014). *Dataset from the ATLAS Higgs Boson Machine Learning
Challenge 2014.* CERN Open Data Portal. DOI: 10.7483/OPENDATA.ATLAS.ZBP2.M5T8
