# Issue #3 Benchmark Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command scores any registered system on any gold split and writes a committed results JSON plus git-ignored per-example predictions.

**Architecture:** `evaluation/runner.py` turns examples + a `PredictFn` into per-example records, and scores records (pure, so saved predictions can be re-scored without the model). `evaluation/systems.py` is a registry of named systems (`oracle`, zero-shot MLX models) that builds a `PredictFn`. `scripts/run_benchmark.py` wires gold files, metadata and output paths.

**Tech Stack:** Python 3.12, pytest, ruff, mlx-lm (only imported for `kind="mlx"` systems).

## Global Constraints

- Every system is scored through `predict()` -> `parse_prediction` -> `align` -> `evaluate` (see `.cursor/rules/eval-integrity.mdc`). Hallucinated items count as false positives; `invalid_items` are reported separately and are NOT part of P/R/F1.
- Undefined metrics are `null` in JSON (rendered `n/a`), never `0.0`: recall is `null` when support (tp + fn) is 0; precision is `null` when tp + fp is 0; F1 is `null` when recall is `null`, `0.0` when precision is `null` but support > 0.
- Every metric row for `ALL`, each `type:<EntityType>` and each `lang:<de|fr|it|es>` is always present, even with zero counts.
- Results JSON records: schema_version, system, kind, model_id, model_path, adapter_path, quantization, max_tokens, split, n, limit, gold_sha256, git_sha, git_dirty, mlx_lm version, timestamp (UTC ISO 8601).
- `results/<system>/<split>.json` is committed; `results/**/*.predictions.jsonl` and `results/scratch/` are git-ignored. Runs with `--limit` write under `results/scratch/`.
- `test` and `test_synthetic` refuse to run on a dirty tree (tracked changes) unless `--allow-dirty`.
- Floats in the results JSON are rounded to 4 decimals.
- Lazy heavy imports: nothing in `evaluation/` imports mlx at module import time.

---

### Task 1: Runner — records, scoring and the results schema

**Files:**
- Create: `src/eu_pii_guard/evaluation/runner.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `Prediction`, `Generation` from `eu_pii_guard.infer.predict`; `evaluate`, `Counts`, `MatchMode` from `eu_pii_guard.evaluation.metrics`; `Example`, `Span`, `EntityType`, `LANGUAGES` from `eu_pii_guard.schema`.
- Produces:
  - `PredictFn = Callable[[Example], Prediction]`
  - `METRIC_KEYS: tuple[str, ...]`
  - `metric_row(counts: Counts | None) -> dict` with keys `precision, recall, f1, tp, fp, fn, support`
  - `example_record(example: Example, prediction: Prediction, latency_s: float) -> dict`
  - `run_predictions(examples: Sequence[Example], predict_fn: PredictFn, progress: Callable[[int, int], None] | None = None) -> list[dict]`
  - `score_records(records: Sequence[dict]) -> dict` with top-level keys `metrics`, `errors`, `errors_by_language`, `perf`
  - `score_split(examples, predict_fn, progress=None) -> tuple[dict, list[dict]]`

- [ ] **Step 1: Write the failing tests**

`tests/test_runner.py`:

```python
import pytest

from eu_pii_guard.evaluation.metrics import Counts
from eu_pii_guard.evaluation.runner import (
    METRIC_KEYS,
    example_record,
    metric_row,
    run_predictions,
    score_records,
    score_split,
)
from eu_pii_guard.infer.predict import Generation, Prediction
from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span

T = EntityType


def make_generation(tokens: int = 10, tps: float = 50.0, peak: float = 1.5) -> Generation:
    return Generation("{}", 100, tokens, tps, peak, "stop")


def make_prediction(spans=(), hallucinated=(), parse_failed=False, truncated=False,
                    invalid_items=0, generation=None) -> Prediction:
    return Prediction(
        spans=tuple(spans),
        hallucinated=tuple(hallucinated),
        parse_failed=parse_failed,
        truncated=truncated,
        invalid_items=invalid_items,
        generation=generation or make_generation(),
    )


def make_example(uid="u1", language="de", spans=(Span(0, 3, T.PERSON),)) -> Example:
    return Example(uid=uid, language=language, text="Max wohnt hier.", spans=tuple(spans),
                   source="test")


def test_metric_keys_cover_all_types_and_languages():
    assert METRIC_KEYS[0] == "ALL"
    assert {f"type:{t.value}" for t in EntityType} <= set(METRIC_KEYS)
    assert {f"lang:{lang}" for lang in LANGUAGES} <= set(METRIC_KEYS)


def test_metric_row_regular():
    row = metric_row(Counts(tp=3, fp=1, fn=1))
    assert row == {"precision": 0.75, "recall": 0.75, "f1": 0.75, "tp": 3, "fp": 1, "fn": 1,
                   "support": 4}


def test_metric_row_zero_support_is_null_not_zero():
    assert metric_row(None) == {"precision": None, "recall": None, "f1": None, "tp": 0, "fp": 0,
                                "fn": 0, "support": 0}


def test_metric_row_false_positives_without_support():
    row = metric_row(Counts(tp=0, fp=2, fn=0))
    assert row["precision"] == 0.0
    assert row["recall"] is None
    assert row["f1"] is None


def test_metric_row_no_predictions_with_support_scores_zero_f1():
    row = metric_row(Counts(tp=0, fp=0, fn=2))
    assert row["precision"] is None
    assert row["recall"] == 0.0
    assert row["f1"] == 0.0


def test_metric_row_rounds_to_four_decimals():
    row = metric_row(Counts(tp=1, fp=2, fn=0))
    assert row["precision"] == 0.3333


def test_example_record_fields():
    example = make_example()
    prediction = make_prediction(spans=[Span(0, 3, T.PERSON)], hallucinated=[T.EMAIL],
                                 invalid_items=1)
    record = example_record(example, prediction, latency_s=0.123456)
    assert record == {
        "uid": "u1",
        "language": "de",
        "gold": [{"start": 0, "end": 3, "type": "PERSON"}],
        "pred": [{"start": 0, "end": 3, "type": "PERSON"}],
        "hallucinated": ["EMAIL"],
        "parse_failed": False,
        "truncated": False,
        "invalid_items": 1,
        "raw": "{}",
        "prompt_tokens": 100,
        "generation_tokens": 10,
        "generation_tps": 50.0,
        "peak_memory_gb": 1.5,
        "latency_s": 0.1235,
    }


def test_run_predictions_calls_predict_and_progress():
    examples = [make_example(uid="a"), make_example(uid="b")]
    seen: list[tuple[int, int]] = []
    records = run_predictions(
        examples,
        lambda ex: make_prediction(spans=ex.spans),
        progress=lambda done, total: seen.append((done, total)),
    )
    assert [r["uid"] for r in records] == ["a", "b"]
    assert seen == [(1, 2), (2, 2)]
    assert all(r["latency_s"] >= 0 for r in records)


def test_score_records_metrics_and_hallucinations_are_false_positives():
    examples = [make_example(uid="a", language="de"), make_example(uid="b", language="fr")]
    predictions = {
        "a": make_prediction(spans=[Span(0, 3, T.PERSON)], hallucinated=[T.EMAIL]),
        "b": make_prediction(spans=[]),
    }
    scores, _ = score_split(examples, lambda ex: predictions[ex.uid])
    exact = scores["metrics"]["exact"]
    assert exact["ALL"]["tp"] == 1
    assert exact["ALL"]["fn"] == 1
    assert exact["ALL"]["fp"] == 1
    assert exact["type:EMAIL"] == {"precision": 0.0, "recall": None, "f1": None, "tp": 0,
                                   "fp": 1, "fn": 0, "support": 0}
    assert exact["lang:it"]["support"] == 0
    assert exact["lang:it"]["f1"] is None
    assert set(exact) == set(METRIC_KEYS)
    assert set(scores["metrics"]) == {"exact", "partial"}


def test_score_records_partial_mode_counts_overlap():
    example = make_example(spans=(Span(0, 9, T.ADDRESS),))
    scores, _ = score_split([example], lambda ex: make_prediction(spans=[Span(0, 5, T.ADDRESS)]))
    assert scores["metrics"]["exact"]["ALL"]["tp"] == 0
    assert scores["metrics"]["partial"]["ALL"]["tp"] == 1


def test_score_records_error_rates_and_by_language():
    examples = [
        make_example(uid="a", language="de"),
        make_example(uid="b", language="de"),
        make_example(uid="c", language="es"),
        make_example(uid="d", language="es"),
    ]
    predictions = {
        "a": make_prediction(parse_failed=True),
        "b": make_prediction(truncated=True, invalid_items=2),
        "c": make_prediction(hallucinated=[T.PHONE, T.PHONE]),
        "d": make_prediction(),
    }
    scores, _ = score_split(examples, lambda ex: predictions[ex.uid])
    assert scores["errors"] == {
        "n": 4,
        "parse_failures": 1,
        "parse_failure_rate": 0.25,
        "truncations": 1,
        "truncation_rate": 0.25,
        "invalid_items": 2,
        "hallucinated_items": 2,
    }
    assert scores["errors_by_language"]["de"]["parse_failures"] == 1
    assert scores["errors_by_language"]["es"]["hallucinated_items"] == 2
    assert scores["errors_by_language"]["fr"] == {
        "n": 0,
        "parse_failures": 0,
        "parse_failure_rate": None,
        "truncations": 0,
        "truncation_rate": None,
        "invalid_items": 0,
        "hallucinated_items": 0,
    }


def test_score_records_perf_ignores_non_generating_systems():
    example = make_example()
    scores, _ = score_split(
        [example], lambda ex: make_prediction(generation=Generation("", 0, 0, 0.0, 0.0, None))
    )
    perf = scores["perf"]
    assert perf["examples_generated"] == 0
    assert perf["median_generation_tps"] is None
    assert perf["max_peak_memory_gb"] is None
    assert perf["median_latency_s"] is not None


def test_score_records_perf_aggregates():
    examples = [make_example(uid=str(i)) for i in range(3)]
    generations = {
        "0": make_generation(tokens=10, tps=40.0, peak=1.0),
        "1": make_generation(tokens=20, tps=60.0, peak=2.0),
        "2": make_generation(tokens=30, tps=50.0, peak=1.5),
    }
    scores, _ = score_split(examples, lambda ex: make_prediction(generation=generations[ex.uid]))
    perf = scores["perf"]
    assert perf["examples_generated"] == 3
    assert perf["median_generation_tps"] == 50.0
    assert perf["mean_generation_tps"] == 50.0
    assert perf["max_peak_memory_gb"] == 2.0
    assert perf["mean_generation_tokens"] == 20.0
    assert perf["mean_prompt_tokens"] == 100.0
    assert set(perf) >= {"median_latency_s", "p95_latency_s", "total_latency_s"}


def test_score_records_is_rescorable_from_saved_records():
    examples = [make_example()]
    scores, records = score_split(examples, lambda ex: make_prediction(spans=ex.spans))
    assert score_records(records)["metrics"] == scores["metrics"]


def test_score_records_empty():
    scores = score_records([])
    assert scores["errors"]["parse_failure_rate"] is None
    assert scores["metrics"]["exact"]["ALL"]["f1"] is None
    assert scores["perf"]["median_latency_s"] is None


@pytest.mark.parametrize("latencies,expected", [([1.0], 1.0), ([float(i) for i in range(1, 21)], 19.0)])
def test_p95_nearest_rank(latencies, expected):
    from eu_pii_guard.evaluation.runner import _p95

    assert _p95(latencies) == expected
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_runner.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard.evaluation.runner'`

- [ ] **Step 3: Implement `src/eu_pii_guard/evaluation/runner.py`**

```python
import math
import statistics
import time
from collections.abc import Callable, Sequence

from eu_pii_guard.evaluation.metrics import Counts, MatchMode, evaluate
from eu_pii_guard.infer.predict import Prediction
from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span

PredictFn = Callable[[Example], Prediction]
ProgressFn = Callable[[int, int], None]

MODES: tuple[MatchMode, ...] = ("exact", "partial")
METRIC_KEYS: tuple[str, ...] = (
    "ALL",
    *(f"type:{t.value}" for t in EntityType),
    *(f"lang:{language}" for language in LANGUAGES),
)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def metric_row(counts: Counts | None) -> dict:
    c = counts or Counts()
    precision = _ratio(c.tp, c.tp + c.fp)
    recall = _ratio(c.tp, c.tp + c.fn)
    if recall is None:
        f1 = None
    elif precision is None or precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "precision": _round(precision),
        "recall": _round(recall),
        "f1": _round(f1),
        "tp": c.tp,
        "fp": c.fp,
        "fn": c.fn,
        "support": c.tp + c.fn,
    }


def _span_dicts(spans: Sequence[Span]) -> list[dict]:
    return [{"start": s.start, "end": s.end, "type": s.type.value} for s in sorted(spans)]


def _spans(dicts: Sequence[dict]) -> list[Span]:
    return [Span(d["start"], d["end"], EntityType(d["type"])) for d in dicts]


def example_record(example: Example, prediction: Prediction, latency_s: float) -> dict:
    g = prediction.generation
    return {
        "uid": example.uid,
        "language": example.language,
        "gold": _span_dicts(example.spans),
        "pred": _span_dicts(prediction.spans),
        "hallucinated": [t.value for t in prediction.hallucinated],
        "parse_failed": prediction.parse_failed,
        "truncated": prediction.truncated,
        "invalid_items": prediction.invalid_items,
        "raw": g.raw,
        "prompt_tokens": g.prompt_tokens,
        "generation_tokens": g.generation_tokens,
        "generation_tps": g.generation_tps,
        "peak_memory_gb": g.peak_memory_gb,
        "latency_s": round(latency_s, 4),
    }


def run_predictions(
    examples: Sequence[Example], predict_fn: PredictFn, progress: ProgressFn | None = None
) -> list[dict]:
    records = []
    for index, example in enumerate(examples, start=1):
        started = time.perf_counter()
        prediction = predict_fn(example)
        records.append(example_record(example, prediction, time.perf_counter() - started))
        if progress is not None:
            progress(index, len(examples))
    return records


def _errors(records: Sequence[dict]) -> dict:
    n = len(records)
    parse_failures = sum(r["parse_failed"] for r in records)
    truncations = sum(r["truncated"] for r in records)
    return {
        "n": n,
        "parse_failures": parse_failures,
        "parse_failure_rate": _round(_ratio(parse_failures, n)),
        "truncations": truncations,
        "truncation_rate": _round(_ratio(truncations, n)),
        "invalid_items": sum(r["invalid_items"] for r in records),
        "hallucinated_items": sum(len(r["hallucinated"]) for r in records),
    }


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _mean(values: Sequence[float]) -> float | None:
    return _round(statistics.fmean(values)) if values else None


def _perf(records: Sequence[dict]) -> dict:
    generated = [r for r in records if r["generation_tokens"] > 0]
    tps = [r["generation_tps"] for r in generated]
    latencies = [r["latency_s"] for r in records]
    return {
        "examples_generated": len(generated),
        "median_generation_tps": _round(statistics.median(tps)) if tps else None,
        "mean_generation_tps": _mean(tps),
        "max_peak_memory_gb": _round(max(r["peak_memory_gb"] for r in generated))
        if generated
        else None,
        "mean_prompt_tokens": _mean([r["prompt_tokens"] for r in generated]),
        "mean_generation_tokens": _mean([r["generation_tokens"] for r in generated]),
        "median_latency_s": _round(statistics.median(latencies)) if latencies else None,
        "p95_latency_s": _round(_p95(latencies)) if latencies else None,
        "total_latency_s": _round(sum(latencies)),
    }


def score_records(records: Sequence[dict]) -> dict:
    evaluate_input = [
        (
            r["language"],
            _spans(r["gold"]),
            _spans(r["pred"]),
            [EntityType(t) for t in r["hallucinated"]],
        )
        for r in records
    ]
    metrics = {}
    for mode in MODES:
        report = evaluate(evaluate_input, mode)
        metrics[mode] = {key: metric_row(report.get(key)) for key in METRIC_KEYS}
    return {
        "metrics": metrics,
        "errors": _errors(records),
        "errors_by_language": {
            language: _errors([r for r in records if r["language"] == language])
            for language in LANGUAGES
        },
        "perf": _perf(records),
    }


def score_split(
    examples: Sequence[Example], predict_fn: PredictFn, progress: ProgressFn | None = None
) -> tuple[dict, list[dict]]:
    records = run_predictions(examples, predict_fn, progress)
    return score_records(records), records
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_runner.py -q`
Expected: all PASS. Then `uv run pytest -q` (full suite), `uv run ruff check . && uv run ruff format --check .` clean (run `uv run ruff format .` first if needed).

- [ ] **Step 5: Commit**

```bash
git add src/eu_pii_guard/evaluation/runner.py tests/test_runner.py
git commit -m "feat(eval): runner scoring per-example records into the results schema"
```

---

### Task 2: System registry, `run_benchmark.py`, oracle results and docs

**Files:**
- Create: `src/eu_pii_guard/evaluation/systems.py`
- Create: `scripts/run_benchmark.py`
- Create: `tests/test_systems.py`, `tests/test_run_benchmark.py`
- Create (generated, committed): `results/oracle/test.json`
- Modify: `.gitignore`, `AGENTS.md` (Commands section), `.cursor/rules/eval-integrity.mdc`

**Interfaces:**
- Consumes: `PredictFn`, `score_split` from Task 1; `predict`, `mlx_generator`, `Generation` from `eu_pii_guard.infer.predict`; `target_json` from `eu_pii_guard.data.chat_format`; `read_jsonl`, `write_jsonl` from `eu_pii_guard.io`; `file_sha256` from `eu_pii_guard.data.build`.
- Produces:
  - `System` frozen dataclass: `name: str, kind: Literal["oracle", "mlx"], model_id: str | None = None, model_path: str | None = None, adapter_path: str | None = None, quantization: str | None = None`
  - `SYSTEMS: dict[str, System]` with `oracle` and `salamandra-2b-4bit-zeroshot`
  - `oracle_predict(example: Example) -> Prediction`
  - `build_predict_fn(system: System, max_tokens: int = 512) -> PredictFn`
  - CLI: `uv run python scripts/run_benchmark.py --system NAME --split {valid,test,test_synthetic} [--limit N] [--max-tokens 512] [--gold-dir data/processed/gold] [--results-dir results] [--allow-dirty]`

- [ ] **Step 1: Write the failing tests**

`tests/test_systems.py`:

```python
import pytest

from eu_pii_guard.evaluation.systems import SYSTEMS, System, build_predict_fn, oracle_predict
from eu_pii_guard.schema import EntityType, Example, Span

T = EntityType


def test_oracle_predict_returns_gold_through_parse_and_align():
    text = "Max Muster, max@example.com"
    example = Example("u", "de", text, (Span(0, 10, T.PERSON), Span(12, 27, T.EMAIL)), "test")
    prediction = oracle_predict(example)
    assert prediction.spans == example.spans
    assert prediction.hallucinated == ()
    assert prediction.parse_failed is False
    assert prediction.invalid_items == 0
    assert prediction.generation.generation_tokens == 0


def test_registry_contains_oracle_and_zero_shot_salamandra():
    assert SYSTEMS["oracle"].kind == "oracle"
    salamandra = SYSTEMS["salamandra-2b-4bit-zeroshot"]
    assert salamandra.kind == "mlx"
    assert salamandra.model_id == "BSC-LT/salamandra-2b-instruct"
    assert salamandra.model_path == "models/salamandra-2b-4bit"
    assert salamandra.quantization == "4bit"
    assert all(name == system.name for name, system in SYSTEMS.items())


def test_build_predict_fn_oracle():
    assert build_predict_fn(SYSTEMS["oracle"]) is oracle_predict


def test_build_predict_fn_mlx_requires_model_path():
    with pytest.raises(ValueError, match="model_path"):
        build_predict_fn(System(name="broken", kind="mlx"))
```

`tests/test_run_benchmark.py`:

```python
import json
import subprocess
import sys
from pathlib import Path

from eu_pii_guard.io import write_jsonl
from eu_pii_guard.schema import EntityType, Example, Span

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_benchmark.py"), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def write_gold(gold_dir: Path, split: str) -> None:
    examples = [
        Example("a", "de", "Max Muster wohnt hier.", (Span(0, 10, EntityType.PERSON),), "test"),
        Example("b", "fr", "Rien ici.", (), "test"),
    ]
    write_jsonl(gold_dir / f"{split}.jsonl", [e.to_dict() for e in examples])


def test_oracle_run_writes_results_and_predictions(tmp_path):
    write_gold(tmp_path / "gold", "valid")
    result = run("--system", "oracle", "--split", "valid",
                 "--gold-dir", str(tmp_path / "gold"), "--results-dir", str(tmp_path / "results"))
    assert result.returncode == 0, result.stderr
    results = json.loads((tmp_path / "results" / "oracle" / "valid.json").read_text())
    meta = results["meta"]
    assert meta["schema_version"] == 1
    assert meta["system"] == "oracle"
    assert meta["split"] == "valid"
    assert meta["n"] == 2
    assert meta["limit"] is None
    assert len(meta["gold_sha256"]) == 64
    assert len(meta["git_sha"]) == 40
    assert isinstance(meta["git_dirty"], bool)
    assert set(meta) >= {"kind", "model_id", "model_path", "adapter_path", "quantization",
                         "max_tokens", "mlx_lm", "timestamp"}
    assert results["metrics"]["exact"]["ALL"]["f1"] == 1.0
    assert results["errors"]["hallucinated_items"] == 0
    predictions = (tmp_path / "results" / "oracle" / "valid.predictions.jsonl").read_text()
    assert len(predictions.strip().splitlines()) == 2


def test_limit_runs_go_to_scratch(tmp_path):
    write_gold(tmp_path / "gold", "valid")
    result = run("--system", "oracle", "--split", "valid", "--limit", "1",
                 "--gold-dir", str(tmp_path / "gold"), "--results-dir", str(tmp_path / "results"))
    assert result.returncode == 0, result.stderr
    results = json.loads(
        (tmp_path / "results" / "scratch" / "oracle" / "valid.limit1.json").read_text()
    )
    assert results["meta"]["n"] == 1
    assert results["meta"]["limit"] == 1
    assert not (tmp_path / "results" / "oracle").exists()


def test_unknown_system_fails(tmp_path):
    result = run("--system", "nope", "--split", "valid", "--gold-dir", str(tmp_path))
    assert result.returncode != 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_systems.py tests/test_run_benchmark.py -q`
Expected: FAIL (`ModuleNotFoundError: eu_pii_guard.evaluation.systems`; the script does not exist).

- [ ] **Step 3: Implement `src/eu_pii_guard/evaluation/systems.py`**

```python
from dataclasses import dataclass
from typing import Literal

from eu_pii_guard.data.chat_format import target_json
from eu_pii_guard.evaluation.runner import PredictFn
from eu_pii_guard.infer.predict import Generation, Prediction, mlx_generator, predict
from eu_pii_guard.schema import Example


@dataclass(frozen=True)
class System:
    name: str
    kind: Literal["oracle", "mlx"]
    model_id: str | None = None
    model_path: str | None = None
    adapter_path: str | None = None
    quantization: str | None = None


SYSTEMS: dict[str, System] = {
    system.name: system
    for system in (
        System(name="oracle", kind="oracle"),
        System(
            name="salamandra-2b-4bit-zeroshot",
            kind="mlx",
            model_id="BSC-LT/salamandra-2b-instruct",
            model_path="models/salamandra-2b-4bit",
            quantization="4bit",
        ),
    )
}


def oracle_predict(example: Example) -> Prediction:
    generation = Generation(target_json(example), 0, 0, 0.0, 0.0, "stop")
    return predict(example.text, lambda _messages: generation)


def build_predict_fn(system: System, max_tokens: int = 512) -> PredictFn:
    if system.kind == "oracle":
        return oracle_predict
    if system.model_path is None:
        raise ValueError(f"system {system.name!r} needs a model_path")
    generate = mlx_generator(system.model_path, system.adapter_path, max_tokens)
    return lambda example: predict(example.text, generate)
```

(`mlx_generator` imports mlx lazily inside the function, so importing `systems` stays light.)

- [ ] **Step 4: Implement `scripts/run_benchmark.py`**

```python
"""Score a registered system on a gold split and write results/<system>/<split>.json."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from eu_pii_guard.data.build import file_sha256
from eu_pii_guard.evaluation.runner import score_split
from eu_pii_guard.evaluation.systems import SYSTEMS, build_predict_fn
from eu_pii_guard.io import read_jsonl, write_jsonl
from eu_pii_guard.schema import Example

SCHEMA_VERSION = 1
SPLITS = ("valid", "test", "test_synthetic")
HELD_OUT_SPLITS = ("test", "test_synthetic")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def progress(done: int, total: int) -> None:
    if done % 25 == 0 or done == total:
        print(f"{done}/{total}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--gold-dir", type=Path, default=Path("data/processed/gold"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    git_sha = git("rev-parse", "HEAD").strip()
    git_dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    if args.split in HELD_OUT_SPLITS and git_dirty and not args.allow_dirty:
        parser.error(f"refusing to score {args.split} with uncommitted changes (--allow-dirty)")

    gold_path = args.gold_dir / f"{args.split}.jsonl"
    examples = [Example.from_dict(d) for d in read_jsonl(gold_path)][: args.limit]
    system = SYSTEMS[args.system]
    scores, records = score_split(examples, build_predict_fn(system, args.max_tokens), progress)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "system": system.name,
        **{key: value for key, value in asdict(system).items() if key != "name"},
        "max_tokens": args.max_tokens,
        "split": args.split,
        "n": len(examples),
        "limit": args.limit,
        "gold_sha256": file_sha256(gold_path),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "mlx_lm": package_version("mlx-lm"),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if args.limit is None:
        out_dir, stem = args.results_dir / system.name, args.split
    else:
        out_dir, stem = args.results_dir / "scratch" / system.name, f"{args.split}.limit{args.limit}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{stem}.json"
    results_path.write_text(
        json.dumps({"meta": meta, **scores}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_jsonl(out_dir / f"{stem}.predictions.jsonl", records)

    overall = scores["metrics"]["exact"]["ALL"]
    print(f"{results_path}: exact F1 {overall['f1']} (P {overall['precision']}, "
          f"R {overall['recall']}), hallucinated {scores['errors']['hallucinated_items']}, "
          f"parse failures {scores['errors']['parse_failures']}")


if __name__ == "__main__":
    main()
```

Check `file_sha256` exists in `src/eu_pii_guard/data/build.py` with signature `file_sha256(path: Path) -> str`; if its signature differs, adapt the call (do not duplicate the function).

- [ ] **Step 5: Ignore per-example predictions and scratch runs**

Append to `.gitignore`:

```gitignore

# Benchmark outputs: per-example predictions contain ai4privacy text
results/**/*.predictions.jsonl
results/scratch/
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest -q && uv run ruff check . && uv run ruff format --check .`
Expected: all PASS, ruff clean.

- [ ] **Step 7: Document the command and the scoring decision**

In `AGENTS.md`, add to the Commands section (match the existing formatting there):

```bash
uv run python scripts/run_benchmark.py --system oracle --split test   # results/<system>/<split>.json
uv run python scripts/run_benchmark.py --system salamandra-2b-4bit-zeroshot --split valid --limit 20   # -> results/scratch/
```

In `.cursor/rules/eval-integrity.mdc`, append these bullets to the list:

```markdown
- `invalid_items` (model items with a bad shape, e.g. unknown type or non-string text) are
  reported per system and language but are not part of P/R/F1: they carry no reliable type or
  span. Hallucinated items (valid shape, not found in the text) are false positives.
- Results live in `results/<system>/<split>.json` (committed, produced by
  `scripts/run_benchmark.py`); per-example predictions next to them are git-ignored because they
  contain ai4privacy text. `--limit` runs go to `results/scratch/` and are never reported.
- New systems are added to `SYSTEMS` in `src/eu_pii_guard/evaluation/systems.py`, never as
  ad-hoc flags, so every results file maps to one reproducible configuration.
```

- [ ] **Step 8: Commit code and docs**

```bash
git add src/eu_pii_guard/evaluation/systems.py scripts/run_benchmark.py tests/test_systems.py tests/test_run_benchmark.py .gitignore AGENTS.md .cursor/rules/eval-integrity.mdc
git commit -m "feat(eval): system registry and run_benchmark CLI"
```

- [ ] **Step 9: Oracle integration run on `test` (acceptance)**

The tree must be clean (Step 8 committed everything tracked).

Run: `uv run python scripts/run_benchmark.py --system oracle --split test`
Expected: `results/oracle/test.json: exact F1 >= 0.998 ... hallucinated 0, parse failures 0`; `meta.git_dirty` is `false`.

Verify: `git status --short` shows `results/oracle/test.json` as untracked and NOT the `.predictions.jsonl` file.

- [ ] **Step 10: MLX smoke on `valid` (not committed)**

Run: `uv run python scripts/run_benchmark.py --system salamandra-2b-4bit-zeroshot --split valid --limit 10`
Expected: completes; writes `results/scratch/salamandra-2b-4bit-zeroshot/valid.limit10.json`; `perf.max_peak_memory_gb` < 11; `git status --short` does not list anything under `results/scratch/`. Record the summary line, `errors` and `perf` blocks in the report. Do not tune anything based on it.

- [ ] **Step 11: Commit the oracle results**

```bash
git add results/oracle/test.json
git commit -m "test(eval): oracle integration results on test"
```
