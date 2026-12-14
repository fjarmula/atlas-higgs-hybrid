---
name: stage-brief
description: Start the next project stage (C0-C8) in its own session from the coordinating session. Use when the previous stage is merged and the user says to start the next one.
---

# Stage brief

The coordinating session runs this. The stage session gets a short brief; project rules
are already in `CLAUDE.md`, which every session loads, so the brief does not repeat them.

## Before writing the brief

1. The previous stage's PR is merged: `gh pr view <n> --json state -q .state` prints
   `MERGED`. If not, stop and tell the user; never branch from an unmerged stage.
2. `git switch main && git pull --ff-only`; `main` contains the merge commit.
3. Read the previous PR's reviewer notes (`gh pr view <n> --json comments`). Each
   non-blocking note goes into the brief as a cleanup item, or the brief says why it is
   declined.

## Brief template

Fill in only the stage-specific parts. Target: under 300 words.

```
Stage <Cn>: <name>. Branch `<type>/<cn>-<slug>` from `main` at <sha>.

State: <stages merged, PR numbers>. Read SESSION.md, then docs/PLAN.md section <Cn>
and the D entries it cites.

Task: <what the stage must produce, beyond PLAN.md; user choices made since the plan>.

Cleanup from the PR #<n> review: <items, or "none">.

First commit: `docs(session): record <C(n-1)> merge` (SESSION.md log row and "Now").

Ask the user before: <stage-specific risks, e.g. a new dependency, a long run>.

Done: checkpoint skill steps 1-7, then stop and report. Do not open a PR.
```

The shared notes folder paragraph and the reply style are added by the app or the
user's own words; do not duplicate them.

## Changelog
- 2026-12-14: created. C3 and C4 briefs were 740 and 644 words, mostly rules already in
  `CLAUDE.md`; C2 was branched from an unmerged C1; PR #1 reviewer notes were dropped
  between stages. See D28.
