# Session state

Living handoff note. Update it at every checkpoint; keep it short. History lives in git.

## Now

- **Stage:** C5b, audit and ceiling study, awaiting user review.
- **Branch:** `feat/c5b-study`.
- Reproduce and check: `make reproduce` (about 10 min; `make tune` about 7, `make probe` about 2).

## Next

User decides D33 to D35 (derived inputs, class weighting, expert limit vs MET rules).
Then C6 runs the approved experiments from the C5b table in `docs/PLAN.md` (E1 to E7),
logging each in `docs/FINDINGS.md`. Probe numbers: `results/study/probes.md`.

## Open questions for the user

- D33: derived inputs (log1p, ratios) as a study row only, or also in the main table?
- D34: class weighting as a study row only (recommended), or reverse D17?
- D35: report the expert's limit (recommended), and run MET rules as a variant?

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
