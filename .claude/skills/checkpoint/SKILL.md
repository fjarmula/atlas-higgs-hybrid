---
name: checkpoint
description: Close a project stage (C0-C8) for user review. Use when a stage in docs/PLAN.md is finished, or the user asks for a checkpoint or a review handoff.
---

# Checkpoint

A stage is not done until every step below is true. Work stops after step 7.

After the user approves the branch:

8. Open the PR: `gh pr create --base main --head <branch>` with a summary of the stage.
9. Run the `pr-reviewer` subagent on it. It posts a review comment and merges when
   nothing blocks. If it blocks, fix on the branch, push, and run it again.
10. `git switch main && git pull --ff-only`; start the next stage from there.

1. `make check` passes. Fix failures; never skip or weaken a test to pass.
2. Every commit on the stage branch follows the convention in `CLAUDE.md`, one logical
   change each. Delegated work has been read and reviewed before its commit.
3. Each choice not dictated by the brief has an entry in `docs/DECISIONS.md`.
4. Numbers produced in this stage are written to `results/` by code, not typed by hand.
5. `SESSION.md` is updated: stage, branch, next stage, open questions, a log row.
6. Push the stage branch (`git push -u origin <branch>`). Tell the user the branch is
   done; do not open a pull request yet.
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
- 2026-12-14: user approves the branch first; then PR, `pr-reviewer` review, merge.
