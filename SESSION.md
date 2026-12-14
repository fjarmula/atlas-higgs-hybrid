# Session state

Living handoff note. Update it at every checkpoint; keep it short. History lives in git.

## Now

- **Stage:** C5c, experiments E1 to E7. **Paused** (usage limit), mid-experiments.
- **Branch:** `feat/c5c-experiments` (pushed).
- Done and committed: PR #7 cleanup (notes 1, 2, 3, 5, 7; baseline outputs unchanged),
  `mlp` residual blocks + `pos_weight`, shared runner `experiments/common.py`,
  `[experiments]` config (E6 rules R5, R6), cli stages `atlas e1`..`e7`, Make targets.
- Partial, uncommitted and unreviewed in the working tree: all of E1 to E7
  (`src/atlas_hybrid/experiments/e*.py`, `tests/test_e*.py`, `hybrid.decide` low/high
  params from E1); D36, D37 drafted in `docs/DECISIONS.md`. Subagents were stopped mid-work.
- None of E1 to E7 is done: no `results/study/e*.{json,md}` committed, no F12+ entries.

## Next

Resume: for each of E1 to E7 in order, read its partial module and test, finish it
against the brief in the notes folder (`c5c-subagent-preamble.md`), run
`uv run pytest tests/test_eN_*.py` and `uv run atlas eN`, review, commit one at a
time with its results; then F12+ in FINDINGS, D36/D37 commit, checkpoint steps 1 to 7.

## Open questions for the user

None.

## Log

| Date | Checkpoint | Result |
|---|---|---|
| 2026-12-14 | C0 | Approved; merged to `main`, remote attached |
| 2026-12-14 | C1 | Review: user replaced lab MLP and grid search (D13, D14) |
| 2026-12-14 | C1 | Merged via PR #1 after reviewer-agent fix (PDF timestamps) |
| 2026-12-14 | C2 | Submitted for review |
| 2026-12-14 | C3 | Submitted for review |
| 2026-12-14 | C3 | Merged via PR #3 |
| 2026-12-14 | C4 | Submitted for review |
| 2026-12-14 | C4 | Merged via PR #4 |
| 2026-12-14 | agent env | Submitted for review (D27, D28) |
| 2026-12-14 | agent env | Merged via PR #5 |
| 2026-12-14 | C5 | Submitted for review (D29, D30) |
| 2026-12-14 | C5 | Merged via PR #6 |
| 2026-12-14 | C5b | Submitted for review (D31 to D35) |
| 2026-12-14 | C5b | Approved; D33 to D35 as recommended |
| 2026-12-14 | C5b | Merged via PR #7 |
