# Session state

Living handoff note. Update it at every checkpoint; keep it short. History lives in git.

## Now

- **Stage:** C3 (expert system), awaiting user review.
- **Branch:** `feat/c3-expert`; C2 is merged into `main` (PR #2).
- Reproduce: `make data && make expert` (C2: `make baseline`).

## Next

C4, baseline hybrid and evaluation. Inputs are ready (git-ignored):
`results/runs/baseline/predictions.csv` (MLP p) and `results/runs/expert/predictions.csv`
(expert decision 1 / 0 / -1 uncertain, with facts, fired rules and status), both for val
and test, keyed by `EventId`. Reuse `metrics.decided_scores` and `tables.markdown`.
The rule base is frozen from here on (R1-R4, D20, D21).

## Open questions for the user

- The mass feature has three named levels (LOW / WINDOW / HIGH) instead of LOW / HIGH,
  because a resonance needs a window (D20). Accept, or prefer a |m - m0| distance fact?
- With R1-R4 no event can get both classes, so conflicts are 0 by construction (D21).
  Acceptable, or add an overlapping rule so the conflict path is exercised on data?
- Pending: the coordinating session asked to add a "one session per stage" bullet to
  `CLAUDE.md`; not done without your direct approval.

## Log

| Date | Checkpoint | Result |
|---|---|---|
| 2026-12-14 | C0 | Approved; merged to `main`, remote attached |
| 2026-12-14 | C1 | Review: user replaced lab MLP and grid search (D13, D14) |
| 2026-12-14 | C1 | Merged via PR #1 after reviewer-agent fix (PDF timestamps) |
| 2026-12-14 | C2 | Submitted for review |
| 2026-12-14 | C3 | Submitted for review |
