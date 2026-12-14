# Session state

Living handoff note. Update it at every checkpoint; keep it short. History lives in git.

## Now

- **Stage:** C6c feature attribution (E8, E9), submitted for review.
- **Branch:** `feat/c6c-features`.
- Answer (FINDINGS C6c summary): the 4 inputs carry no direction; pT(H), transverse
  mass, MET centrality, MMC each add about +0.03 macro-F1; 5 columns recover 87%.

## Next

User review of C6c (F25 to F27, D40, D41); then PR and `pr-reviewer`. Then C7 notebook (port
probes A and B to a stage if the paper cites them, D39), C8 paper (figures and claims in
FINDINGS "C6 summary" and F24).

## Open questions for the user

- `make reproduce` took 36.6 min wall on this run (E8 4.3 min, E9 0.25 min when run
  alone), past the 20-min budget. Keep, or cut E8 seeds (5 to 3) and forward steps?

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
| 2026-12-14 | C5c | Paused (usage limit), resumed |
| 2026-12-14 | C5c | Submitted for review (D36, D37) |
| 2026-12-14 | C5c | Merged via PR #8 |
| 2026-12-14 | C6 | Submitted for review (D38) |
| 2026-12-14 | C6 | Merged via PR #9 |
| 2026-12-14 | C6b | Submitted for review (F22 to F24, D39) |
| 2026-12-14 | C6b | Merged via PR #10 |
| 2026-12-14 | C6c | Submitted for review (F25 to F27, D40, D41) |
