# Issue #2: MLX predict() — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One code path that runs any MLX model (base, adapter, quantized) on a text and returns a `Prediction` with aligned spans, hallucinations, parse/truncation flags and efficiency numbers.

**Architecture:** `predict(text, generate)` is pure and takes an injected `generate` function, so it is tested with fakes. `mlx_generator(...)` builds the real `generate` with `mlx_lm.load` + `stream_generate`, importing MLX lazily. Heavy artifacts (`models/`, `adapters/`) are shared across worktrees via symlinks to the main checkout.

**Tech Stack:** Python 3.12, uv, mlx-lm 0.32, pytest, ruff.

## Global Constraints

- Issue: https://github.com/lukasthekid/eu-pii-guard/issues/2 (acceptance criteria are binding).
- Training and inference use `eu_pii_guard.data.chat_format.prompt_messages` — never a second prompt.
- `align` returns `(spans, unaligned)`; unaligned items are hallucinations. `parse_prediction` returns `None` on parse failure, `[]` for a valid empty answer.
- Unit tests stay offline and model-free; `mlx`/`mlx_lm` imported only inside `mlx_generator`.
- Greedy decoding (mlx-lm default sampler) for reproducible benchmarks.
- `models/`, `adapters/`, `data/` are git-ignored and never committed.
- Work in `/Users/lukasburtscher/Developer/eu-pii-guard/.worktrees/issue-2-feat-infer-mlx-predict-returning-a-predi`.

## File Structure

| File | Responsibility |
|---|---|
| `.cursor/skills/working-on-issues/scripts/start-issue.sh` | also symlink shared `models/` and `adapters/` |
| `src/eu_pii_guard/infer/predict.py` | `Generation`, `Prediction`, `GenerateFn`, `predict`, `mlx_generator` |
| `tests/test_predict.py` | fake-generator tests for `predict` |
| `scripts/predict_text.py` | smoke CLI: print spans for one text |
| `pyproject.toml`, `uv.lock` | add `mlx-lm` |

---

### Task 1: Share model artifacts across worktrees

**Files:**
- Modify: `.gitignore`
- Modify: `.cursor/skills/working-on-issues/scripts/start-issue.sh` (the block that symlinks `data`)
- Modify: `.cursor/skills/working-on-issues/SKILL.md` (step 2 sentence)

**Interfaces:**
- Produces: in every new worktree, `models -> <root>/models` and `adapters -> <root>/adapters` symlinks (root dirs created if missing), alongside the existing `data` symlink; all three ignored by git.

- [ ] **Step 0: Make the root ignore rules match symlinks too**

A pattern ending in `/` only matches directories, and git does not treat a symlink as a directory, so the worktree's `data` symlink currently shows as untracked. In `.gitignore` replace the three lines `/data/`, `/adapters/`, `/models/` with `/data`, `/adapters`, `/models` (still anchored to the repo root, so `src/eu_pii_guard/data/` stays tracked).

Run: `git check-ignore -q data && ! git check-ignore -q src/eu_pii_guard/data/spans.py && echo ok`
Expected: `ok`.

- [ ] **Step 1: Replace the data-symlink block in `start-issue.sh`**

Replace:

```bash
# Processed data is git-ignored and lives only in the main checkout; share it read-mostly.
if [ -d "$root/data" ]; then
  ln -s "$root/data" "$path/data"
fi
```

with:

```bash
# Git-ignored heavy artifacts live only in the main checkout; every worktree shares them.
mkdir -p "$root/models" "$root/adapters"
for shared in data models adapters; do
  if [ -d "$root/$shared" ]; then
    ln -s "$root/$shared" "$path/$shared"
  fi
done
```

- [ ] **Step 2: Update SKILL.md step 2**

Replace `It branches from \`origin/main\`, symlinks the git-ignored \`data/\` from the main checkout,` with `It branches from \`origin/main\`, symlinks the git-ignored \`data/\`, \`models/\` and \`adapters/\` from the main checkout,`.

- [ ] **Step 3: Verify**

Run: `bash -n .cursor/skills/working-on-issues/scripts/start-issue.sh && git check-ignore -q models && git check-ignore -q adapters && echo ok`
Expected: `ok`.

Then create the links for this already-existing worktree:

Run: `root=/Users/lukasburtscher/Developer/eu-pii-guard; mkdir -p $root/models $root/adapters; ln -sfn $root/models models; ln -sfn $root/adapters adapters; ls -l models adapters data; git status --short`
Expected: three symlinks; `git status` shows only `.gitignore`, the two modified skill files and the untracked plan file (no `data`, `models` or `adapters`).

- [ ] **Step 4: Commit**

```bash
git add .gitignore .cursor/skills/working-on-issues docs/superpowers/plans/2026-12-22-issue-2-mlx-predict.md
git commit -m "chore: share models/ and adapters/ across issue worktrees"
```

---

### Task 2: Pure `predict()` with result records

**Files:**
- Create: `src/eu_pii_guard/infer/predict.py`
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: `prompt_messages(text) -> list[dict[str, str]]` (`data/chat_format.py`), `parse_prediction(raw) -> list[tuple[EntityType, str]] | None`, `align(text, items) -> tuple[list[Span], list[tuple[EntityType, str]]]` (`infer/align.py`).
- Produces:
  - `Generation(raw: str, prompt_tokens: int, generation_tokens: int, generation_tps: float, peak_memory_gb: float, finish_reason: str | None)` frozen dataclass
  - `Prediction(spans: tuple[Span, ...], hallucinated: tuple[EntityType, ...], parse_failed: bool, truncated: bool, generation: Generation)` frozen dataclass
  - `GenerateFn = Callable[[list[dict[str, str]]], Generation]`
  - `predict(text: str, generate: GenerateFn) -> Prediction` — `truncated` iff `finish_reason == "length"`

- [ ] **Step 1: Write the failing test `tests/test_predict.py`**

```python
from eu_pii_guard.data.chat_format import prompt_messages
from eu_pii_guard.infer.predict import Generation, predict
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span

TEXT = "Anna Müller, anna@example.com"


def fake(raw, finish_reason="stop"):
    calls = []

    def generate(messages):
        calls.append(messages)
        return Generation(
            raw=raw,
            prompt_tokens=10,
            generation_tokens=5,
            generation_tps=42.0,
            peak_memory_gb=1.5,
            finish_reason=finish_reason,
        )

    return generate, calls


def test_valid_answer_is_aligned_and_uses_shared_prompt():
    raw = (
        '{"entities": [{"type": "PERSON", "text": "Anna Müller"},'
        ' {"type": "EMAIL", "text": "anna@example.com"}]}'
    )
    generate, calls = fake(raw)
    prediction = predict(TEXT, generate)
    assert calls == [prompt_messages(TEXT)]
    assert prediction.spans == (Span(0, 11, T.PERSON), Span(13, 29, T.EMAIL))
    assert prediction.hallucinated == ()
    assert not prediction.parse_failed
    assert not prediction.truncated
    assert prediction.generation.generation_tps == 42.0


def test_parse_failure_has_no_spans():
    generate, _ = fake("Sorry, I cannot help with that.")
    prediction = predict(TEXT, generate)
    assert prediction.parse_failed
    assert prediction.spans == ()
    assert prediction.hallucinated == ()


def test_valid_empty_answer_is_not_a_parse_failure():
    generate, _ = fake('{"entities": []}')
    prediction = predict(TEXT, generate)
    assert not prediction.parse_failed
    assert prediction.spans == ()


def test_hallucinated_values_are_reported_by_type():
    raw = (
        '{"entities": [{"type": "PERSON", "text": "Anna Müller"},'
        ' {"type": "PHONE", "text": "+43 660 1234567"}]}'
    )
    generate, _ = fake(raw)
    prediction = predict(TEXT, generate)
    assert prediction.spans == (Span(0, 11, T.PERSON),)
    assert prediction.hallucinated == (T.PHONE,)


def test_length_finish_marks_truncation():
    generate, _ = fake('{"entities": [{"type": "PERSON", "text": "Anna', finish_reason="length")
    prediction = predict(TEXT, generate)
    assert prediction.truncated
    assert prediction.parse_failed
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_predict.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard.infer.predict'`.

- [ ] **Step 3: Implement `src/eu_pii_guard/infer/predict.py` (pure part only)**

```python
from collections.abc import Callable
from dataclasses import dataclass

from eu_pii_guard.data.chat_format import prompt_messages
from eu_pii_guard.infer.align import align, parse_prediction
from eu_pii_guard.schema import EntityType, Span


@dataclass(frozen=True)
class Generation:
    raw: str
    prompt_tokens: int
    generation_tokens: int
    generation_tps: float
    peak_memory_gb: float
    finish_reason: str | None


@dataclass(frozen=True)
class Prediction:
    spans: tuple[Span, ...]
    hallucinated: tuple[EntityType, ...]
    parse_failed: bool
    truncated: bool
    generation: Generation


GenerateFn = Callable[[list[dict[str, str]]], Generation]


def predict(text: str, generate: GenerateFn) -> Prediction:
    generation = generate(prompt_messages(text))
    items = parse_prediction(generation.raw)
    spans, unaligned = align(text, items or [])
    return Prediction(
        spans=tuple(spans),
        hallucinated=tuple(entity_type for entity_type, _ in unaligned),
        parse_failed=items is None,
        truncated=generation.finish_reason == "length",
        generation=generation,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_predict.py -v && uv run ruff check . && uv run ruff format --check src tests scripts`
Expected: 5 passed; ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/eu_pii_guard/infer/predict.py tests/test_predict.py
git commit -m "feat: predict() turning a model answer into a Prediction record"
```

---

### Task 3: MLX generator, dependency and smoke run

**Files:**
- Modify: `src/eu_pii_guard/infer/predict.py` (append `mlx_generator`)
- Modify: `pyproject.toml`, `uv.lock` (via `uv add`)
- Create: `scripts/predict_text.py`

**Interfaces:**
- Consumes: `Generation`, `GenerateFn`, `predict` (Task 2).
- Produces: `mlx_generator(model_path: str, adapter_path: str | None = None, max_tokens: int = 512) -> GenerateFn`; CLI `scripts/predict_text.py --model PATH [--adapter PATH] [--max-tokens N] TEXT`.

- [ ] **Step 1: Add the dependency**

Run: `uv add "mlx-lm>=0.32"`
Expected: `pyproject.toml` lists `mlx-lm>=0.32`; `uv run python -c "import mlx_lm; print(mlx_lm.__version__)"` prints `0.32.x` or newer.

- [ ] **Step 2: Append `mlx_generator` to `src/eu_pii_guard/infer/predict.py`**

```python
def mlx_generator(
    model_path: str, adapter_path: str | None = None, max_tokens: int = 512
) -> GenerateFn:
    import mlx.core as mx
    from mlx_lm import load, stream_generate

    model, tokenizer = load(model_path, adapter_path=adapter_path)

    def generate(messages: list[dict[str, str]]) -> Generation:
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        mx.reset_peak_memory()
        pieces: list[str] = []
        last = None
        for response in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens):
            pieces.append(response.text)
            last = response
        if last is None:
            return Generation("", len(prompt), 0, 0.0, mx.get_peak_memory() / 1e9, None)
        return Generation(
            raw="".join(pieces),
            prompt_tokens=last.prompt_tokens,
            generation_tokens=last.generation_tokens,
            generation_tps=last.generation_tps,
            peak_memory_gb=last.peak_memory,
            finish_reason=last.finish_reason,
        )

    return generate
```

- [ ] **Step 3: Create `scripts/predict_text.py`**

```python
"""Run one text through an MLX model and print the aligned entities."""

import argparse
import json

from eu_pii_guard.infer.predict import mlx_generator, predict
from eu_pii_guard.infer.redact import redact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    prediction = predict(args.text, mlx_generator(args.model, args.adapter, args.max_tokens))
    g = prediction.generation
    print(json.dumps(
        {
            "entities": [
                {"type": s.type.value, "text": args.text[s.start : s.end], "start": s.start, "end": s.end}
                for s in prediction.spans
            ],
            "hallucinated": [t.value for t in prediction.hallucinated],
            "parse_failed": prediction.parse_failed,
            "truncated": prediction.truncated,
            "redacted": redact(args.text, prediction.spans),
            "raw": g.raw,
            "prompt_tokens": g.prompt_tokens,
            "generation_tokens": g.generation_tokens,
            "generation_tps": round(g.generation_tps, 1),
            "peak_memory_gb": round(g.peak_memory_gb, 2),
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
```

Run `uv run ruff format scripts/predict_text.py src/eu_pii_guard/infer/predict.py` afterwards.

- [ ] **Step 4: Convert the base model to 4-bit into the shared `models/`**

Run: `uv run mlx_lm.convert --hf-path BSC-LT/salamandra-2b-instruct --mlx-path models/salamandra-2b-4bit -q --q-bits 4`
Expected: `models/salamandra-2b-4bit/` with `config.json` and `model.safetensors` (~1.3–1.6 GB). First run downloads ~4.5 GB; run in the background and poll.

- [ ] **Step 5: Smoke run**

Run:

```bash
uv run python scripts/predict_text.py --model models/salamandra-2b-4bit \
  "Sehr geehrte Frau Anna Gruber, wir haben Ihre IBAN AT611904300234573201 und Ihre E-Mail anna.gruber@example.at erhalten. Rückfragen unter +43 660 1234567."
```

Expected: JSON output with `parse_failed`, `truncated`, `generation_tps`, `peak_memory_gb` present; peak memory well under 11 GB. Zero-shot quality may be poor (parse failures or misses are acceptable and are exactly what #5 measures). Paste the full output into the report.

- [ ] **Step 6: Full verification and commit**

Run: `uv run pytest -q && uv run ruff check . && uv run ruff format --check src tests scripts && git status --short`
Expected: all tests pass (75), ruff clean, no `models/` or `data/` in status.

```bash
git add pyproject.toml uv.lock src/eu_pii_guard/infer/predict.py scripts/predict_text.py
git commit -m "feat: MLX generator and predict_text smoke CLI"
```
