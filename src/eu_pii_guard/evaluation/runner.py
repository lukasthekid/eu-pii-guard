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
        "duplicate_items": prediction.duplicate_items,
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
        "duplicate_items": sum(r.get("duplicate_items", 0) for r in records),
    }


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _mean(values: Sequence[float]) -> float | None:
    return _round(statistics.fmean(values)) if values else None


def _perf(records: Sequence[dict]) -> dict:
    generated = [r for r in records if r["generation_tokens"] > 0]
    tps = [r["generation_tps"] for r in generated]
    peaks = [r["peak_memory_gb"] for r in records if r["peak_memory_gb"] > 0]
    latencies = [r["latency_s"] for r in records]
    total_latency = sum(latencies)
    return {
        "examples_generated": len(generated),
        "median_generation_tps": _round(statistics.median(tps)) if tps else None,
        "mean_generation_tps": _mean(tps),
        "max_peak_memory_gb": _round(max(peaks)) if peaks else None,
        "mean_prompt_tokens": _mean([r["prompt_tokens"] for r in generated]),
        "mean_generation_tokens": _mean([r["generation_tokens"] for r in generated]),
        "median_latency_s": _round(statistics.median(latencies)) if latencies else None,
        "p95_latency_s": _round(_p95(latencies)) if latencies else None,
        "total_latency_s": _round(total_latency),
        "examples_per_sec": _round(_ratio(len(records), total_latency)) if latencies else None,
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
