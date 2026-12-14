# Decisions

One entry per choice the course brief does not dictate. Newest last.
Format: what was chosen, the alternatives, and why.

## D1. Package layout: `src/` with one module per stage
Alternatives: a single notebook; flat scripts.
Why: the brief asks for a runnable notebook, but four stages share a split, a scaler and
an evaluation table. A library imported by a thin notebook keeps one implementation of
each step, makes it testable, and keeps the notebook readable.

## D2. Tooling: uv, ruff, pytest, Make
Alternatives: pip + requirements.txt; black + flake8 + isort; tox or nox.
Why: uv gives a lockfile and one command for the environment (user requirement). Ruff
replaces three linters with one fast tool. Make gives agents and humans one entry point
(`make check`) without another dependency.

## D3. No pre-commit hooks
Alternative: the `pre-commit` framework.
Why: one developer, and `make check` is part of the checkpoint skill. Hooks would add a
config file and a second environment for no gain at this size. Revisit if checks are
skipped in practice.

## D4. Dependencies added per stage
Alternative: declare everything up front.
Why: each dependency then appears in the commit that needs it, so `git log` shows why it
exists. The scaffold depends only on pytest and ruff.

## D5. MLP framework: PyTorch, ported from the lab
Alternative: scikit-learn `MLPClassifier`.
Why: the brief says "reuse your lab implementation". The lab MLP (labs 2 to 4) is a
PyTorch `Linear(16) -> ReLU -> Linear(1) -> Sigmoid` with BCE loss. PyTorch also gives
per-epoch train and validation loss and explicit early stopping, both required.
**Partly superseded by D13 (2026-12-14):** PyTorch stays; the lab architecture is no
longer required.

## D6. Paper sources not tracked
By user request `paper/*.tex` is ignored and only the PDF is committed.
Consequence: the PDF is the only versioned record of the paper. Figures it uses are
regenerated from `results/`, which is tracked.

## D7. Agent environment: CLAUDE.md, SESSION.md, one project skill
Alternatives: no agent files; many skills (one per stage).
Why: `CLAUDE.md` holds stable rules, `SESSION.md` holds volatile state, so neither goes
stale. Only one workflow repeats (closing a stage), so only one skill: `checkpoint`.
Both `CLAUDE.md` ("Lessons") and the skill ("Changelog") are updated after each review.

## D8. Branch per stage, merged by pull request on GitHub
Remote: `github.com/fjarmula/atlas-higgs-hybrid`. C0 went to `main` directly, because
`main` did not exist yet. From C1 on, each stage branch is pushed and merged through a
pull request after review, so each checkpoint has one reviewable diff.

## D9. Sample first, then split; both stratified with exact sizes
Alternative: split the full partition, then subsample each split.
Why: sampling 20,000 events first and splitting with integer sizes gives exactly
12,000 / 4,000 / 4,000 rows with the same signal fraction (0.343) in each, which keeps the
reported counts simple. Events are independent simulations, so no grouping is needed.

## D10. `EventId` kept in the table as an identifier only
It is needed to trace worked cases back to the source file. `load_partition` drops every
other excluded column, and no model or rule reads `EventId`.

## D11. Checksum check on download
CERN Open Data publishes an adler32 for the file (`e4717bbe`). The download is rejected
if it does not match, so every result traces back to a known input.

## D12. LaTeX built locally with Tectonic at C8
Alternative: Overleaf (the user offered both).
Why: a local build lets the page limit (15) be checked and the PDF be committed in the
same workflow as the code. Overleaf stays the fallback.

## D13. MLP architecture is ours; the baseline is a fixed, untuned default
User override (2026-12-14): the lab MLP need not be reused, only PyTorch.
Choice: a configurable MLP (depth, width, activation, dropout). The baseline is
2 hidden layers x 32 ReLU units, Adam lr 1e-3, batch 64, early stopping on validation loss.
Alternatives: the lab's 1 x 16 net; picking the baseline by a validation sweep.
Why: two layers of 32 is a common small default for a handful of tabular inputs and
is fixed before any validation score is seen, so the baseline stays an honest
"no tuning" reference. A sweep would make the baseline already tuned and leave stage 4
nothing to measure. Whether depth or width matters is answered separately, by the
architecture study in C6 and by the tuning search space.

## D14. Tuning: Bayesian search (TPE), random search as a control
User override (2026-12-14): no grid search.
Choice: Optuna's TPE sampler selects the tuned model. Random search over the same space
with the same trial budget runs as a control. Both are seeded; trial 0 is the baseline.
Alternatives: random search alone; a hand-written Gaussian-process optimizer (as in lab 5);
grid search (excluded by the user).
Why: the space mixes log-scaled continuous (lr, weight decay), integer (width, depth) and
categorical (batch size) parameters. TPE handles that mix directly, while a GP needs
encodings for the categorical part. Optuna's seeded samplers make trials reproducible and
log every trial. The random-search control tells whether the model-based sampler earned
its extra complexity on this problem; "it did not" is a valid result.
Optuna is added as a dependency in C5, the stage that first uses it.
