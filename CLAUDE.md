# CLAUDE.md

Rules for agents working in this repo. Read `SESSION.md` first: it says where the work stands.

## Project

ATLAS Higgs ML Challenge 2014 events, signal (`s = 1`) vs background (`b = 0`).
Four stages from the course brief: baseline MLP, expert system, hybrid, tuning.
Full requirements: `docs/PLAN.md`. Design choices and their reasons: `docs/DECISIONS.md`.

## Commands

```bash
make sync     # install from uv.lock
make check    # ruff lint + format check + pytest; must pass before every commit
make format   # auto-fix formatting and safe lint issues
uv add <pkg>  # runtime dependency; uv add --dev <pkg> for tooling
```

Never use `pip` or edit `uv.lock` by hand.

## Invariants (do not break without the user's approval)

- Test data is touched only for final evaluation. Thresholds, quantiles, scalers and
  rule cut values come from the training split; model selection uses validation.
- After C1 the split is frozen. After C3 the rule base is frozen. Hybrid thresholds
  (0.50, 0.20, 0.80) never change in the main results table.
- Excluded from every input: `EventId`, `Weight`, `KaggleWeight`, `KaggleSet`, `Label`.
- `-999.0` is missing, never a value.
- All randomness goes through the seed in the config. Same seed, same numbers.
- Files tracked under `results/` are byte-identical on rerun: no timestamps, no timings.
- Metrics are unweighted. Never claim discovery significance.

## Code conventions

- Library code in `src/atlas_hybrid/`, one module per concern. Scripts and the notebook
  only call library functions; no logic lives there.
- Type hints on public functions. Frozen dataclasses for configs and records.
- Pure functions where possible: data in, data out; file I/O at the edges.
- Comments explain *why*, not *what*. No commented-out code.
- A dependency is added in the commit that first uses it, with a reason in the message
  if it is not obvious.
- Tests next to each feature, in `tests/test_<module>.py`. Use small synthetic frames;
  tests never download data.

## Git

- Conventional commits: `type(scope): summary` in the imperative, lower case, no period.
  Types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `perf`.
- One logical change per commit. Code and its tests may share a commit.
- One branch per stage (`feat/c1-data`, ...). Never commit to `main` directly.
- Merging: user approves the branch, then open a PR, run the `pr-reviewer` agent
  (`.claude/agents/`), which comments and merges with a merge commit.
- Every commit ends with the `Co-Authored-By` trailer the harness provides.

## Working style

- Work in small batches. Stop at each checkpoint (see `.claude/skills/checkpoint`).
- Run each stage (C0–C8) or task in its own new Claude Code session, started from the
  coordinating session. The stage session reads `SESSION.md` and `CLAUDE.md` first, stops
  at the checkpoint and reports back; the coordinator relays it, opens the PR after the
  user approves, and runs `pr-reviewer`. The coordinator starts each stage with the
  `stage-brief` skill.
- One writer per branch: only the session that owns a branch commits to it. The
  coordinator passes the user's requests on, quoting them, and edits nothing itself.
- Delegate by model: Sonnet for tests, plotting, notebook wiring; Haiku for mechanical
  edits and surveys. Review every delegated diff before committing it. A subagent working
  beside you runs only its own tests (`uv run pytest tests/test_<module>.py`), not
  `make check`, which would lint your half-finished edit.
- When a choice is not dictated by the brief, record it in `docs/DECISIONS.md`.
- Ask the user before: downloading data, adding a large dependency, changing an invariant.

## Writing (docs, report, paper)

Plain, specific, evidence-bound. Every claim points to a number, table or figure.
No em-dashes. No "delve", "pivotal", "showcase", "leverage", "robust" without a number,
no "not only X but also Y", no rule-of-three padding. The paper goes through the
`academic-humanizer` skill before it is final.

## Lessons

Append a dated one-line rule here whenever the user corrects the work, so the mistake
does not repeat. Remove a lesson once it is enforced by a test or a rule above.

- 2026-12-14: Items the brief marks as examples ("for example", lab code, "one manageable
  grid") are defaults to argue for or against, not requirements. Record the choice in
  `docs/DECISIONS.md` with a reason.
