#!/usr/bin/env bash
# Create an isolated worktree for a GitHub issue, install deps and verify a green baseline.
# Usage: start-issue.sh ISSUE_NUMBER
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: start-issue.sh ISSUE_NUMBER" >&2; exit 2; }
issue=$1

root=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
cd "$root"

title=$(gh issue view "$issue" --json title -q .title)
slug=$(printf '%s' "$title" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-+|-+$//g' | cut -c1-40 | sed -E 's/-+$//')
branch="issue-${issue}-${slug}"
path="$root/.worktrees/$branch"

if [ -d "$path" ]; then
  echo "worktree already exists: $path"
  exit 0
fi

git check-ignore -q "$root/.worktrees/x" || { echo ".worktrees/ is not git-ignored" >&2; exit 1; }
git fetch -q origin main
git worktree add -q -b "$branch" "$path" origin/main

# Processed data is git-ignored and lives only in the main checkout; share it read-mostly.
if [ -d "$root/data" ]; then
  ln -s "$root/data" "$path/data"
fi

cd "$path"
uv sync -q
baseline=$(uv run pytest -q 2>&1 | tail -1)
gh issue edit "$issue" --add-assignee @me >/dev/null

echo "issue:    #$issue $title"
echo "branch:   $branch"
echo "worktree: $path"
echo "baseline: $baseline"
