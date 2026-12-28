# AGENTS.md — eu-pii-guard

A sovereign EU LLM (Salamandra-2B / EuroLLM-1.7B) fine-tuned with Apple MLX on a 16 GB M1 Pro
to detect and redact GDPR personal data in German, French, Italian and Spanish, plus a
reproducible benchmark against Presidio, zero-shot models and quantized variants.

- Design spec: `docs/superpowers/specs/2026-12-22-eu-pii-guard-design.md` (source of truth)
- Roadmap: GitHub milestones and issues (`gh issue list`)
- Implementation plans: `docs/superpowers/plans/`

## Commands

```bash
uv sync                                  # install (Python 3.12, uv-managed)
uv run pytest -q                         # all tests, must stay green and warning-free
uv run ruff check . && uv run ruff format --check src tests scripts
uv run python scripts/build_dataset.py  # rebuild data/processed + docs/data-manifest.json
uv run python scripts/run_benchmark.py --system oracle --split test   # results/<system>/<split>.json
uv run python scripts/run_benchmark.py --system zeroshot-salamandra-2b-4bit-fewshot-prefill --split valid --limit 20   # -> results/scratch/
```

## Layout

| Path | Contents |
|---|---|
| `src/eu_pii_guard/schema.py` | `EntityType` (10 types), `Span`, `Example`, `LANGUAGES` |
| `src/eu_pii_guard/data/` | ai4privacy loader, synthetic generator, chat format, splits, build |
| `src/eu_pii_guard/infer/` | `parse_prediction`, `align`, `redact`; `predict` with `mlx_generator` / `transformers_generator`; `loading.load_generator` picks the backend and downloads Hub weights |
| `src/eu_pii_guard/cli.py`, `demo/app.py` | `eu-pii-guard redact` CLI and the local Gradio demo |
| `src/eu_pii_guard/evaluation/` | metrics (`Counts`, `match_counts`, `evaluate`), runner (`score_split`), systems (`SYSTEMS`, `weights_sha256`) |
| `scripts/` | thin CLIs; logic lives in the package and is unit-tested |
| `scripts/run_benchmark.py` | scores a registered system on a gold split into `results/` |
| `results/` | committed `<system>/<split>.json`; git-ignored `*.predictions.jsonl` and `scratch/` (limited and dirty runs) |
| `tests/` | flat, one file per module, unique names |
| `data/` | git-ignored processed data (never commit) |
| `docs/data-manifest.json` | dataset revision + sha256 of every gold split (committed) |

## Invariants (do not break)

- **Data licence:** ai4privacy is non-commercial. Never commit `data/`, processed JSONL, or
  weights to git. Weights trained on it are published only on the Hugging Face Hub, under
  CC-BY-NC-4.0 with attribution to AI4Privacy (owner's decision, #39), via
  `scripts/publish_hub.py`. Never label them with a licence that allows commercial use.
- **Frozen test sets:** `valid`, `test`, `test_synthetic` are fixed by `DATASET_REVISION`, the
  seed and the templates. Any change that alters their sha256 in `docs/data-manifest.json`
  invalidates published numbers — call it out explicitly in the PR.
- **Never tune on `test` / `test_synthetic`.** Model selection and sweeps use `valid` only.
- **Scoring:** `align` returns `(spans, unaligned)`; unaligned items are hallucinations and must
  be passed to `evaluate` as the 4th record element so they count as false positives.
  `parse_prediction` returns `None` on parse failure (report the rate) and `[]` for "no entities".
  `Prediction.invalid_items` counts emitted entities with an unknown type or empty text; report
  it (how to score it is decided in #3).
- **One training prompt:** training and fine-tuned inference both use
  `data.chat_format.prompt_messages` (the `example` variant in `infer.prompts.PROMPTS`).
  Other variants (`fewshot`, `fewshot-prefill`) exist only for zero-shot baselines.
- **Memory budget:** training peak ≤ 11 GB (GPU working-set limit is ~11.4 GB). See the
  `mlx-finetuning` skill.

## Conventions

- TDD: failing test first, then the minimal implementation. Pure functions; network only in
  `ai4privacy.iter_examples` and scripts.
- Conventional commits (`feat:`, `fix:`, `chore:`, `docs:`, `exp:` for experiments).
- Results go to `results/<system>/<split>.json` (committed, clean unlimited runs only);
  adapters/models are git-ignored.
- Keep files focused; match the surrounding style; comments only for non-obvious constraints.

## Workflow

One GitHub issue → one worktree under `.worktrees/` → one PR that says `Closes #N`.
Use the project skills in `.cursor/skills/`:

- `working-on-issues` — start, implement and finish an issue in a worktree
- `creating-issues` — file new tickets with the project's labels, milestones and template
- `mlx-finetuning` — mlx-lm commands and the 16 GB memory playbook
