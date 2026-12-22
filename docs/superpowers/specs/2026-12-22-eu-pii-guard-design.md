# eu-pii-guard — Design

**Date:** 2026-12-22
**Author:** Lukas Burtscher
**Status:** Draft, awaiting review

## 1. Goal

Fine-tune a small European open-weight LLM on a 16 GB MacBook Pro (Apple Silicon, MLX, no cloud GPUs)
to detect and redact GDPR-relevant personal data in German, French, Italian and Spanish text, and
publish a reproducible benchmark that shows how it compares to Presidio, the un-tuned base model and
a larger local model, and what quantization does to quality and speed.

Learning goals (the project exists as much for these as for the artifact):

- LLM fine-tuning internals: chat templates, prompt-masked loss, LoRA/QLoRA hyperparameters.
- Quantization: memory/speed/quality trade-offs of bf16 vs 8-bit vs 4-bit on Apple Silicon.
- Evaluation engineering: span-level metrics, baselines, frozen test sets, honest reporting.

LinkedIn headline target: *"A 2B sovereign EU model, fine-tuned on a 16 GB MacBook, redacts GDPR
PII in 4 languages — here's the benchmark and what quantization does to it."*

## 2. Constraints

- Hardware: MacBook Pro, 16 GB unified memory. Every training/inference run must fit with other
  apps closed. Target peak training memory ≤ 11 GB.
- Time: 3 weeks of vacation (2026-12-22 → ~2027-01-11).
- Zero data egress at inference time: the demo must work with Wi-Fi off.
- Base model must be a European open-weight model.
- Python ≥ 3.12, managed with `uv`. Core libraries: `mlx-lm`, `datasets`, `faker`, `pytest`.

## 3. Entity schema

Ten GDPR-oriented entity types (`EntityType`):

| Type | ai4privacy source labels | Synthetic source |
|---|---|---|
| `PERSON` | `GIVENNAME`, `SURNAME` | Faker `name()` |
| `EMAIL` | `EMAIL` | Faker `email()` |
| `PHONE` | `TELEPHONENUM` | Faker `phone_number()` |
| `ADDRESS` | `STREET`, `BUILDINGNUM`, `CITY`, `ZIPCODE` | street, postcode, city |
| `DATE_OF_BIRTH` | `DATEOFBIRTH` | Faker `date_of_birth()` in local format |
| `NATIONAL_ID` | `IDCARDNUM`, `SOCIALNUM`, `DRIVERLICENSENUM` | per-locale formatter |
| `TAX_ID` | `TAXNUM` | per-locale formatter (DE, FR, IT) |
| `FINANCIAL_ACCOUNT` | `ACCOUNTNUM`, `CREDITCARDNUMBER` | Faker `iban()` |
| `CREDENTIAL` | `USERNAME`, `PASSWORD` | Faker `user_name()` |
| `IP_ADDRESS` | — | Faker `ipv4_public()` |

Adjacent spans of the same mergeable type (`PERSON`, `ADDRESS`) separated by at most 2 characters
of spaces/commas are merged into one span (e.g. given name + surname → one `PERSON`).

Unknown ai4privacy labels raise an error (fail loudly; the public dataset has exactly the 17
labels above, verified on 2026-12-22).

## 4. Architecture

One Python package `eu_pii_guard` under `src/`, plus thin CLI scripts. Five units, one direction
of data flow:

```
data/  ──►  train/  ──►  infer/  ──►  eval/  ──►  README charts + LinkedIn
  │                                     ▲
  └──────── frozen gold test sets ──────┘
```

### 4.1 `data` — dataset builder
- `schema.py`: `EntityType`, `Span(start, end, type)`, `Example(uid, language, text, spans, source)`,
  JSON (de)serialisation.
- `spans.py`: `merge_adjacent`.
- `ai4privacy.py`: label mapping, row → `Example`, drops rows whose offsets don't match their
  values, trims whitespace at span edges, loads a pinned dataset revision, filters to `de/fr/it/es` and `len(text) ≤ 1500` chars (keeps sequences short for 16 GB).
- `synthetic.py`: per-language sentence templates with `{TYPE}` slots, filled by per-locale
  Faker formatters (`de_DE`, `de_AT`, `fr_FR`, `it_IT`, `es_ES`) with exact span tracking.
  The last two templates of each language are held out for the synthetic test set, so that set
  measures generalisation to unseen phrasing.
- `chat_format.py`: `Example` → mlx-lm chat record (system, user, assistant). Assistant target is
  `{"entities": [{"type": ..., "text": ...}, ...]}` in order of appearance.
- `splits.py`: deterministic hash-based val/test assignment, per-language reservoir sampling.
- `scripts/build_dataset.py`: writes `data/processed/{train,valid,test}.jsonl` (chat format for
  mlx-lm) and `data/processed/gold/{train,valid,test,test_synthetic}.jsonl` (`Example`s with offsets),
  plus a committed `docs/data-manifest.json` (dataset id and revision, seed, split summary,
  sha256 of each gold file).

Sizes (v1): train = 2,000 ai4privacy per language + 2,000 synthetic = 10,000;
valid = 125 per language = 500; test = 250 per language = 1,000; test_synthetic = 400.
Val/test come from the ai4privacy *validation* split, assigned by hash of `uid`, so they never
overlap with training data.

### 4.2 `train` — fine-tuning
- `mlx_lm.lora` driven by YAML configs in `configs/`, with `mask_prompt: true`
  (loss only on the assistant JSON).
- Base model chosen between `BSC-LT/salamandra-2b-instruct` and
  `utter-project/EuroLLM-1.7B-Instruct` by zero-shot F1 on the validation set.
- QLoRA: base quantized to 4-bit, LoRA adapters trained in bf16.
- Small sweep (≤ 6 runs): LoRA rank {8, 16}, learning rate {1e-4, 2e-4}, layers {8, 16}.
  Each run logs train/val loss, val F1, peak memory, tokens/sec.

### 4.3 `infer` — prediction
- `predict(text) -> list[Span]`: generate with the adapter, parse JSON, align to character
  offsets.
- `align.py`: `parse_prediction(raw) -> list[(EntityType, str)] | None` tolerates surrounding text
  and drops invalid types; returns `None` when no JSON object with an `entities` list is found
  (parse failure, distinct from an empty answer); `align(text, items) -> (spans, unaligned)`
  finds each value in order of appearance, never reusing the same occurrence twice; unfindable
  values are returned as unaligned and counted as false positives (hallucinations) by eval.
- Constrained JSON decoding is a stretch goal; the parser-plus-alignment path is the baseline.
- `redact(text, spans) -> str` replaces spans with `[TYPE]`.

### 4.4 `eval` — benchmark harness
- `metrics.py`: greedy one-to-one span matching, `exact` (same type, start, end) and `partial`
  (same type, overlapping) modes; precision/recall/F1 overall, per type, per language.
- Systems compared on `test` and `test_synthetic`:
  1. Presidio (`spacy` multilingual models) with its built-in recognisers, mapped to our schema.
  2. Base model zero-shot (same system prompt).
  3. Fine-tuned model at bf16, 8-bit, 4-bit.
  4. Reference: `Mistral-7B-Instruct` 4-bit zero-shot (fits in 16 GB for inference).
- Efficiency: tokens/sec, time-to-first-token, peak memory, per system.
- Output: `results/*.json` + generated charts (`matplotlib`) checked into the repo.

### 4.5 `demo`
- CLI: `uv run eu-pii-guard redact < file.txt`.
- Gradio app: paste text → highlighted entities + redacted output, runs fully offline.

## 5. Error handling

- Data: malformed ai4privacy rows (offset/value mismatch) are dropped and counted in build stats;
  unknown labels raise.
- Inference: invalid model JSON → empty prediction (scored as misses, never crashes eval);
  parse failure rate is reported as its own metric.
- Training: configs pin `max_seq_length` and `batch_size` so runs fail fast on OOM rather than
  swapping; peak memory is logged per run.

## 6. Testing

- `pytest` unit tests for every pure function (schema, merging, label mapping, synthetic
  span tracking, chat formatting, splits, parsing, alignment, metrics). TDD throughout.
- Data-build smoke test on a tiny fixture; real build checked by printed statistics
  (per-language counts, entity distribution, dropped rows).
- Training/inference checked by a "tiny overfit" run (≈50 examples must reach near-zero loss)
  before the real sweep.

## 7. Roadmap (3 weeks → 4 implementation plans)

| Plan | Week | Deliverable |
|---|---|---|
| 1. Data & metrics | 1 (Dec 22–28) | Package scaffold, dataset builder, processed JSONL, alignment + metrics, all tested |
| 2. Baselines & inference | 1–2 | `predict`, Presidio + zero-shot baselines scored, base model chosen |
| 3. Fine-tuning | 2 (Dec 29–Jan 4) | Tiny-overfit check, LoRA sweep, best adapter, val/test results |
| 4. Quantization, demo, write-up | 3 (Jan 5–11) | bf16/8/4-bit comparison, charts, Gradio demo, README, LinkedIn post + video |

Each plan is written when the previous one is done, so later plans can use real numbers.

## 8. Licensing and publication

- Code: MIT (or Apache-2.0), public GitHub repo.
- ai4privacy `pii-masking-400k` has a custom licence: academic use encouraged, commercial use
  requires contacting ai4privacy. This is a personal, non-commercial project, so training and
  benchmarking are fine, but **publishing fine-tuned weights trained on it is not assumed**.
  Default: publish code, configs and results; publish weights only if (a) ai4privacy confirms,
  or (b) we train a synthetic-only variant, which also gives an interesting ablation.
- Base model licences (Salamandra: Apache-2.0, EuroLLM: Apache-2.0) permit adapters.
- Because BCG X is the employer: no client data, no employer resources, personal hardware and
  time only; check the employer's social-media/IP policy before posting.

## 9. Out of scope (v1)

- Encoder token-classification models (possible week-3 baseline only if time allows).
- Languages beyond DE/FR/IT/ES; document formats other than plain text (no PDF/OCR).
- Serving/gateway/router work.
