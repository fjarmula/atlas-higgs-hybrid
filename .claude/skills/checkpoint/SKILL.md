---
name: checkpoint
description: Close a project stage (C0-C8) for user review. Use when a stage in docs/PLAN.md is finished, or the user asks for a checkpoint or a review handoff.
---

# Checkpoint

A stage is not done until every step below is true. Work stops after step 7.

1. `make check` passes. Fix failures; never skip or weaken a test to pass.
2. Every commit on the stage branch follows the convention in `CLAUDE.md`, one logical
   change each. Delegated work has been read and reviewed before its commit.
3. Each choice not dictated by the brief has an entry in `docs/DECISIONS.md`.
4. Numbers produced in this stage are written to `results/` by code, not typed by hand.
5. `SESSION.md` is updated: stage, branch, next stage, open questions, a log row.
6. Push the stage branch (`git push -u origin <branch>`) and give the user the
   pull-request link `https://github.com/fjarmula/atlas-higgs-hybrid/compare/<branch>`.
7. Report to the user in this order:
   - commits on the branch (`git log --oneline main..HEAD`, or all commits if `main` is empty),
   - key numbers or figures produced,
   - decisions made and their reasons,
   - what is ready to review first, and the open questions.

## Self-improvement

After the user's review:
- A correction that applies beyond this stage becomes a dated line under
  "Lessons" in `CLAUDE.md`.
- A step of this skill that was missing or wrong is fixed here, and the change is
  logged below.

## Changelog
- 2026-12-14: created.
- 2026-12-14: added push and pull-request step (remote attached, D8).
