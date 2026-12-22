---
name: creating-issues
description: Files GitHub issues for eu-pii-guard using the project's template, labels and milestones. Use when the user asks to create a ticket, issue, feature, task or follow-up, or when work uncovers out-of-scope items that should be tracked.
---

# Creating issues

## Labels (use exactly these)

| Group | Labels |
|---|---|
| Type (one) | `type:feature`, `type:experiment`, `type:chore`, `type:docs` |
| Area (one or more) | `area:data`, `area:infer`, `area:eval`, `area:train`, `area:demo`, `area:launch` |
| Optional | `stretch` (only if time allows), `blocked` |

## Milestones

| Milestone | Due | Scope |
|---|---|---|
| `M2 Baselines & inference` | 2026-12-28 | predict(), benchmark runner, Presidio + zero-shot baselines, base-model choice |
| `M3 Fine-tuning` | 2027-01-04 | seq-length audit, LoRA configs, overfit check, sweep, fine-tuned eval |
| `M4 Quantization, demo & launch` | 2027-01-11 | quantization study, reference model, charts, CLI + Gradio demo, audit, write-up |

Check live state with `gh api repos/{owner}/{repo}/milestones --jq '.[].title'`.

## Body template

```markdown
## Context
Why this matters; link the spec section (docs/superpowers/specs/...#section).

## Scope
- Concrete deliverables (files, functions, CLI, results files)

## Acceptance criteria
- [ ] Verifiable outcome (test, command output, metric, file exists)

## Out of scope
- What this issue deliberately does not do

## Depends on
- #N (or "none")
```

## Create

```bash
gh issue create --title "<type>(<area>): <imperative summary>" \
  --label "type:feature,area:infer" --milestone "M2 Baselines & inference" \
  --body-file /tmp/issue.md
```

Rules: one deliverable per issue (a PR reviewable in one sitting); acceptance criteria must be
checkable by a command or file; experiments state the metric and the split (`valid` for
selection, `test` only for final scoring). Return the issue URL.
