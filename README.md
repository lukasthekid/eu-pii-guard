# eu-pii-guard

A sovereign European LLM, fine-tuned on a 16 GB MacBook Pro with Apple MLX (no cloud GPUs), that
detects and redacts GDPR-relevant personal data in German, French, Italian and Spanish text —
fully offline.

**Status:** work in progress (December 2026 – January 2027).

## What this project does

- Fine-tunes a small European open-weight model (Salamandra-2B or EuroLLM-1.7B) with QLoRA on Apple Silicon.
- Benchmarks it against Presidio, the un-tuned base model and a larger local model on span-level
  precision, recall and F1, per entity type and language.
- Measures what bf16, 8-bit and 4-bit quantization do to quality, speed and memory.

## Docs

- Design: [`docs/superpowers/specs/2026-12-22-eu-pii-guard-design.md`](docs/superpowers/specs/2026-12-22-eu-pii-guard-design.md)
- Plan 1 (data & metrics): [`docs/superpowers/plans/2026-12-22-plan-01-data-and-metrics.md`](docs/superpowers/plans/2026-12-22-plan-01-data-and-metrics.md)

## Contributing (humans and agents)

- Agent instructions: [`AGENTS.md`](AGENTS.md) (also read as `CLAUDE.md`), rules in `.cursor/rules/`,
  project skills in `.cursor/skills/` (`working-on-issues`, `creating-issues`, `mlx-finetuning`).
- Roadmap: [issues](https://github.com/lukasthekid/eu-pii-guard/issues) grouped into milestones M2–M4.
- Workflow: one issue → one git worktree in `.worktrees/` → one PR with `Closes #N`.

## Data licence note

Training and evaluation use [ai4privacy/pii-masking-400k](https://huggingface.co/datasets/ai4privacy/pii-masking-400k)
(custom licence, non-commercial use) plus synthetic data. Processed data is not committed to this repo.
