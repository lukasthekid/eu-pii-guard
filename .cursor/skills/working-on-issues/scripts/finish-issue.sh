#!/usr/bin/env bash
# Verify, push and open a PR that closes the issue. Run from inside the issue worktree.
# Usage: finish-issue.sh ISSUE_NUMBER [PR_BODY_FILE]
set -euo pipefail

[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: finish-issue.sh ISSUE_NUMBER [PR_BODY_FILE]" >&2; exit 2; }
issue=$1
body_file=${2:-}

branch=$(git branch --show-current)
case "$branch" in
  issue-"$issue"-*) ;;
  *) echo "current branch '$branch' does not belong to issue #$issue" >&2; exit 1 ;;
esac

[ -z "$(git status --porcelain)" ] || { echo "uncommitted changes; commit first" >&2; exit 1; }

uv run pytest -q
uv run ruff check .
uv run ruff format --check src tests scripts

title=$(gh issue view "$issue" --json title -q .title)
body=$(
  if [ -n "$body_file" ]; then cat "$body_file"; fi
  printf '\n\nCloses #%s\n' "$issue"
)

git push -q -u origin "$branch"
gh pr create --base main --head "$branch" --title "$title" --body "$body"
