#!/usr/bin/env bash
# Remove an issue's worktree and local branch once its PR is merged.
# Usage: cleanup-issue.sh ISSUE_NUMBER
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: cleanup-issue.sh ISSUE_NUMBER" >&2; exit 2; }
issue=$1

root=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
cd "$root"

path=$(git worktree list --porcelain | awk '/^worktree /{print $2}' | grep "/.worktrees/issue-${issue}-" || true)
[ -n "$path" ] || { echo "no worktree for issue #$issue" >&2; exit 1; }
branch=$(basename "$path")

state=$(gh pr view "$branch" --json state -q .state 2>/dev/null || echo NONE)
[ "$state" = "MERGED" ] || { echo "PR for $branch is $state, not MERGED; refusing to clean up" >&2; exit 1; }

git worktree remove "$path"
git worktree prune
git branch -D "$branch"
git checkout -q main && git pull -q
echo "removed $path and branch $branch; main is up to date"
