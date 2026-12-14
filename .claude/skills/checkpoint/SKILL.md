---
name: checkpoint
description: Close a project stage (C0-C8) for user review. Use when a stage in docs/PLAN.md is finished, or the user asks for a checkpoint or a review handoff.
---

# Checkpoint

A stage is not done until steps 1 to 7 are true. Work stops after step 7.

1. `make check` passes. Fix failures; never skip or weaken a test to pass.
2. `make reproduce` passes: every stage reruns and `results/` matches git. A stage that
   adds a pipeline target adds it to `reproduce` in the Makefile.
3. Every commit on the stage branch follows the convention in `CLAUDE.md`, one logical
   change each. Delegated work has been read and reviewed before its commit.
4. Each choice not dictated by the brief has an entry in `docs/DECISIONS.md`.
5. Numbers produced in this stage are written to `results/` by code, not typed by hand.
6. Docs match the code:
   - `SESSION.md`: stage, branch, next stage, a log row. "Open questions" holds only
     questions still unanswered; an answered one moves to `docs/DECISIONS.md` or goes.
   - `docs/PLAN.md`: this stage's section uses the names the code uses (facts, rules,
     targets, file paths). Where the work deviated, the section points to the D entry.
7. Push the stage branch (`git push -u origin <branch>`); do not open a pull request.
   Report to the user in this order:
   - commits on the branch (`git log --oneline main..HEAD`),
   - key numbers or figures produced,
   - decisions made and their reasons,
   - what is ready to review first, and the open questions.

After the user approves the branch (coordinating session):

8. Open the PR: `gh pr create --base main --head <branch>` with a summary of the stage.
9. Run the `pr-reviewer` subagent on it. It posts a review comment and merges when
   nothing blocks. If it blocks, the stage session fixes it on its branch and pushes;
   then run the reviewer again.
10. Confirm the merge before anything builds on it:
    `gh pr view <n> --json state -q .state` prints `MERGED`, then
    `git switch main && git pull --ff-only`. The next stage starts from this `main`
    (`stage-brief` skill).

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
- 2026-12-14: steps put in run order (8-10 were listed above 1); added `make reproduce`
  (PR #1 blocked on PDF timestamps), the docs-match-code step (stale open questions and
  PLAN wording flagged on PR #3), and a merge check before the next stage (C2 was built
  on an unmerged C1 branch). See D27.
