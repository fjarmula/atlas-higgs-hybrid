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
