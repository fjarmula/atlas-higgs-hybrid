# Session state

Living handoff note. Update it at every checkpoint; keep it short. History lives in git.

## Now

- **Stage:** C2 (baseline MLP), awaiting user review.
- **Branch:** `feat/c2-mlp`, stacked on `feat/c1-data` because the C1 pull request was
  not merged on GitHub when C2 started. Rebase onto `main` once C1 is merged.
- Reproduce: `make data && make eda && make baseline`.

## Next

C3, expert system: facts from training quantiles in GeV, rules on visible mass and tau pT,
rule support table, inference engine with fired-rule traces.
C5 tuning uses TPE with a random-search control, not grid (D14).

Notes for C3 (from the training-split EDA, `results/figures/eda_*`):
- `DER_mass_vis` separates best: signal is narrow around 80-90 GeV, background has a
  long tail above ~120 GeV where signal is nearly absent.
- `PRI_tau_pt` above ~40 GeV is signal-rich; below ~26 GeV is background-rich.
- `PRI_lep_pt` carries almost no separation; `PRI_met` little.
- Candidate rules: mass window x hard tau (signal); mass_vis > ~117 GeV or soft tau
  with low mass (background). Cut values must come from training quantiles.

## Open questions for the user

None.

## Log

| Date | Checkpoint | Result |
|---|---|---|
| 2026-12-14 | C0 | Approved; merged to `main`, remote attached |
| 2026-12-14 | C1 | Review: user replaced lab MLP and grid search (D13, D14) |
| 2026-12-14 | C2 | Submitted for review |
