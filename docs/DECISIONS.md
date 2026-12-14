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
