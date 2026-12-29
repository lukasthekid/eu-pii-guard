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
MAX_PERSON = (Span(0, 3, T.PERSON),)


def make_generation(tokens: int = 10, tps: float = 50.0, peak: float = 1.5) -> Generation:
    return Generation("{}", 100, tokens, tps, peak, "stop")


def make_prediction(
    spans=(),
    hallucinated=(),
    parse_failed=False,
    truncated=False,
    invalid_items=0,
    duplicate_items=0,
    generation=None,
) -> Prediction:
    return Prediction(
        spans=tuple(spans),
        hallucinated=tuple(hallucinated),
        parse_failed=parse_failed,
        truncated=truncated,
        invalid_items=invalid_items,
        duplicate_items=duplicate_items,
        generation=generation or make_generation(),
    )


def make_example(uid="u1", language="de", spans=MAX_PERSON) -> Example:
    return Example(
        uid=uid, language=language, text="Max wohnt hier.", spans=tuple(spans), source="test"
    )


def test_metric_keys_cover_all_types_and_languages():
    assert METRIC_KEYS[0] == "ALL"
    assert {f"type:{t.value}" for t in EntityType} <= set(METRIC_KEYS)
    assert {f"lang:{lang}" for lang in LANGUAGES} <= set(METRIC_KEYS)


def test_metric_row_regular():
    row = metric_row(Counts(tp=3, fp=1, fn=1))
    assert row == {
        "precision": 0.75,
        "recall": 0.75,
        "f1": 0.75,
        "tp": 3,
        "fp": 1,
        "fn": 1,
        "support": 4,
    }


def test_metric_row_zero_support_is_null_not_zero():
    assert metric_row(None) == {
        "precision": None,
        "recall": None,
        "f1": None,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "support": 0,
    }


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
    prediction = make_prediction(
        spans=[Span(0, 3, T.PERSON)], hallucinated=[T.EMAIL], invalid_items=1, duplicate_items=1
    )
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
        "duplicate_items": 1,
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
    assert exact["type:EMAIL"] == {
        "precision": 0.0,
        "recall": None,
        "f1": None,
        "tp": 0,
        "fp": 1,
        "fn": 0,
        "support": 0,
    }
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
        "c": make_prediction(hallucinated=[T.PHONE, T.PHONE], duplicate_items=1),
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
        "duplicate_items": 1,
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
        "duplicate_items": 0,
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


def test_score_records_perf_tracks_non_generative_memory_and_throughput():
    records = [
        {
            **example_record(
                make_example(uid=f"u{i}"),
                make_prediction(generation=Generation("", 0, 0, 0.0, 1.8 + 0.1 * i, None)),
                latency_s=0.05,
            )
        }
        for i in range(4)
    ]
    perf = score_records(records)["perf"]
    assert perf["examples_generated"] == 0
    assert perf["median_generation_tps"] is None
    assert perf["max_peak_memory_gb"] == 2.1
    assert perf["examples_per_sec"] == 20.0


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


@pytest.mark.parametrize(
    "latencies,expected", [([1.0], 1.0), ([float(i) for i in range(1, 21)], 19.0)]
)
def test_p95_nearest_rank(latencies, expected):
    from eu_pii_guard.evaluation.runner import _p95

    assert _p95(latencies) == expected
