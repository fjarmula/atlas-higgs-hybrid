# Plan

Project 7 of the AGH "Introduction to AI" individual projects: signal vs background
classification on the ATLAS Higgs ML Challenge 2014 data, using an MLP, a rule-based
expert system, and a hybrid of the two.

Every stage ends at a **checkpoint**: the stage's commits are on a branch, `make check`
passes, `SESSION.md` is updated, and work stops until the user has reviewed it.

## Fixed requirements (from the course brief)

| Item | Requirement |
|---|---|
| Data | Up to 20,000 labelled events from the challenge training partition (`KaggleSet == "t"`). `s = 1`, `b = 0`. |
| Inputs | `PRI_tau_pt`, `PRI_lep_pt`, `PRI_met`, `DER_mass_vis`. `-999` is missing. |
| Excluded | `EventId`, `Weight`, `KaggleWeight`, `KaggleSet`, `Label` (from inputs). |
| Split | Stratified by label, ~60/20/20. Publish sizes and class counts. |
| Leakage | Scaler, quantiles and thresholds fitted on training data only. |
| MLP | Lab MLP: 1 hidden layer (16, ReLU), sigmoid output, BCE, Adam. Loss logged per epoch. |
| Expert | Named LOW/HIGH facts in original units, IF-THEN rules giving 0, 1 or uncertain, fired rule IDs saved. |
| Hybrid | Lab policy: agree, accept; disagree, review; expert uncertain, accept MLP if p >= 0.80 or p <= 0.20, else review. |
| Tuning | Grid 2 widths x 2 LRs x 2 batch sizes, select by validation macro-F1 at 0.50. Split, rules and hybrid thresholds frozen. |
| Report | Five-row table, loss figure, stacked bar figure, two worked cases, tuning summary. Unweighted metrics only; no discovery-significance claims. |
| Deliverables | Runnable notebook, paper (LaTeX, max 15 pages, PDF committed, `.tex` ignored). |

## Stages

### C0. Plan, scaffold, agent environment
`pyproject.toml` (uv), package skeleton, `Makefile`, ruff + pytest, `CLAUDE.md`,
`SESSION.md`, `docs/DECISIONS.md`, project skills. No science yet.

### C1. Data table
- Download script for the CERN Open Data file (record 328), checksum check.
- Load, filter training partition, stratified sample of 20,000, sentinel to NaN.
- Stratified 60/20/20 split saved as row indices (the split is frozen from here on).
- Data card: sizes, class counts, units, excluded columns, seed. Written to `results/`.
- Exploratory figures for rule design (train split only).
- Tests: split sizes, stratification, no index overlap, no excluded column in inputs.

### C2. Baseline MLP
- Port the lab PyTorch MLP; minibatch Adam, early stopping on validation loss.
- Save train/val loss per epoch, the frozen config, and test probabilities.
- Tests: determinism under a fixed seed, output in [0, 1].

### C3. Expert system
- Facts from training quantiles in GeV (LOW / MID / HIGH; MID gives no firm fact).
- Rules motivated by the physics (visible mass window for H to tau tau, hard tau pT).
- Document training class counts inside each rule's region (rule support table).
- Inference engine records fired rules and conflict status per event.
- Tests: rule firing on hand-built events, conflict gives uncertain.

### C4. Baseline hybrid and evaluation
- Hybrid policy, decision + reason per event.
- Metrics module: coverage, accuracy on decided, recall*, reviews, reviewed positives,
  positives labelled negative.
- First three rows of the results table. Two worked cases.

### C5. Tuning
- 8-config grid, every trial logged, ties broken by smaller width then trial order.
- Tuned MLP and tuned hybrid rows. Stacked bar figure for all five systems.

### C6. Findings beyond the brief
Candidate analyses, chosen at checkpoint C5 by what the data shows:
- Seed and bootstrap spread of every table entry (is a difference larger than noise?).
- What the review queue contains: signal fraction, kinematics, MLP confidence.
- Coverage vs accuracy as the uncertainty band (0.20 / 0.80) is varied (analysis only,
  the frozen thresholds stay in the main table).
- Cost of the 4-feature restriction: same MLP on all 30 features.

### C7. Notebook
Thin `notebooks/report.ipynb` that calls the package and reproduces every number and figure.

### C8. Paper
LaTeX, at most 15 pages. Edited with the `academic-humanizer` skill; checked against
Wikipedia's "Signs of AI writing" list.

## Model delegation

| Work | Model |
|---|---|
| Design, rules, science, review of delegated work, paper | Opus (main session) |
| Tests, plotting helpers, notebook wiring | Sonnet subagent |
| Mechanical edits, formatting tables, file surveys | Haiku subagent |

Delegated output is always reviewed before it is committed.
