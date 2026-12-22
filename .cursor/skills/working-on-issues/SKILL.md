---
name: working-on-issues
description: Runs the eu-pii-guard issue workflow end to end - picks a GitHub issue, creates an isolated git worktree, plans, implements with TDD, and opens a PR that closes the issue. Use when the user says "work on issue #N", "next ticket", "pick up the next task", or asks to implement a roadmap item.
---

# Working on issues

One issue → one worktree (`.worktrees/issue-<N>-<slug>`) → one PR with `Closes #N`.
Scripts live next to this file in `scripts/`; run them, don't re-implement them.

```
Progress:
- [ ] 1. Pick the issue
- [ ] 2. Start the worktree
- [ ] 3. Plan
- [ ] 4. Implement with TDD
- [ ] 5. Finish: PR
- [ ] 6. Clean up after merge
```

## 1. Pick the issue

If no number was given, pick the lowest open issue in the earliest open milestone whose
"Depends on" issues are closed:

```bash
gh issue list --state open --milestone "<milestone>" --json number,title,labels
gh issue view <N>        # read scope, acceptance criteria, depends-on
```

If a dependency is still open, say so and ask before starting.

## 2. Start the worktree

```bash
.cursor/skills/working-on-issues/scripts/start-issue.sh <N>
```

It branches from `origin/main`, symlinks the git-ignored `data/`, `models/` and `adapters/` from the main checkout,
runs `uv sync`, prints the baseline test result and assigns the issue. Do all further work
inside the printed worktree path. If the baseline is not green, stop and report.

## 3. Plan

- `type:experiment` issues: write a short run plan in the PR body (hypothesis, configs,
  metrics, stop criteria); code changes still follow TDD.
- `type:feature` issues touching more than ~2 files: use the superpowers `writing-plans`
  skill and save to `docs/superpowers/plans/<date>-issue-<N>-<slug>.md`, then execute it
  (subagent-driven-development is preferred).
- Everything else: a short checklist in the todo list is enough.

Re-read `AGENTS.md` invariants before planning anything in `data/`, `evaluation/` or training.

## 4. Implement with TDD

- Failing test first, then minimal code, then green. Commit small, conventional messages.
- Long runs (builds, training, benchmarks): run in the background, poll, and paste the key
  numbers into the PR body. Never paste raw logs into commits.
- If scope grows beyond the acceptance criteria, file a follow-up issue with the
  `creating-issues` skill instead of expanding this one.

## 5. Finish: PR

Write a PR body file (summary, results or test evidence, any gold-hash changes), then:

```bash
.cursor/skills/working-on-issues/scripts/finish-issue.sh <N> /tmp/pr-<N>.md
```

It refuses to run with uncommitted changes, re-runs tests + ruff, pushes and opens the PR with
`Closes #N`. Return the PR link to the user.

## 6. Clean up after merge

After the user merges:

```bash
.cursor/skills/working-on-issues/scripts/cleanup-issue.sh <N>
```

It refuses unless the PR is `MERGED`, then removes the worktree and branch and updates `main`.

## Parallel work

Independent issues (no shared files, no depends-on link) may run in separate worktrees at the
same time, one agent per worktree. Never run two training or benchmark jobs at once: the
16 GB machine has one GPU memory budget.
