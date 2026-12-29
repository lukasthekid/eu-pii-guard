import pytest

from eu_pii_guard.evaluation.errors import (
    NONE,
    analyze_records,
    classify,
    length_bucket,
)
from eu_pii_guard.evaluation.runner import score_records
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_exact_match_is_not_an_error():
    errors, pairs = classify([Span(0, 4, T.PERSON)], [Span(0, 4, T.PERSON)], [])
    assert errors == []
    assert pairs == [(T.PERSON, T.PERSON)]


def test_missed_spurious_and_hallucinated():
    errors, pairs = classify([Span(0, 4, T.PERSON)], [Span(10, 14, T.EMAIL)], [T.PHONE])
    assert sorted(errors) == [
        ("hallucinated", T.PHONE),
        ("missed", T.PERSON),
        ("spurious", T.EMAIL),
    ]
    assert sorted(pairs, key=str) == [(NONE, T.EMAIL), (NONE, T.PHONE), (T.PERSON, NONE)]


def test_boundary_wrong_type_and_both():
    gold = [Span(0, 10, T.ADDRESS), Span(20, 25, T.PERSON), Span(30, 40, T.NATIONAL_ID)]
    pred = [Span(0, 6, T.ADDRESS), Span(20, 25, T.CREDENTIAL), Span(32, 40, T.TAX_ID)]
    errors, pairs = classify(gold, pred, [])
    assert sorted(errors) == [
        ("boundary", T.ADDRESS),
        ("wrong_type", T.PERSON),
        ("wrong_type_and_boundary", T.NATIONAL_ID),
    ]
    assert (T.PERSON, T.CREDENTIAL) in pairs
    assert (T.NATIONAL_ID, T.TAX_ID) in pairs


def test_same_type_overlap_is_preferred_over_other_type():
    gold = [Span(0, 10, T.ADDRESS)]
    pred = [Span(0, 3, T.PERSON), Span(4, 10, T.ADDRESS)]
    errors, _ = classify(gold, pred, [])
    assert sorted(errors) == [("boundary", T.ADDRESS), ("spurious", T.PERSON)]


@pytest.mark.parametrize(
    ("chars", "bucket"),
    [(0, "<100"), (99, "<100"), (100, "100-199"), (399, "200-399"), (400, "400+")],
)
def test_length_bucket(chars, bucket):
    assert length_bucket(chars) == bucket


def record(uid, language, gold, pred, hallucinated=()):
    def dicts(spans):
        return [{"start": s.start, "end": s.end, "type": s.type.value} for s in spans]

    return {
        "uid": uid,
        "language": language,
        "gold": dicts(gold),
        "pred": dicts(pred),
        "hallucinated": [t.value for t in hallucinated],
        "parse_failed": False,
        "truncated": False,
        "invalid_items": 0,
        "duplicate_items": 0,
        "raw": "",
        "prompt_tokens": 0,
        "generation_tokens": 0,
        "generation_tps": 0.0,
        "peak_memory_gb": 0.0,
        "latency_s": 0.0,
    }


RECORDS = [
    record("a", "de", [Span(0, 4, T.PERSON), Span(5, 9, T.EMAIL)], [Span(0, 4, T.PERSON)]),
    record("b", "fr", [Span(0, 10, T.ADDRESS)], [Span(0, 6, T.ADDRESS)], [T.PHONE]),
    record("c", "fr", [Span(0, 5, T.PERSON)], [Span(0, 5, T.CREDENTIAL), Span(8, 9, T.EMAIL)]),
]
LENGTHS = {"a": 50, "b": 150, "c": 450}


def test_analyze_records_breakdowns():
    report = analyze_records(RECORDS, LENGTHS)
    assert report["totals"] == {
        "missed": 1,
        "boundary": 1,
        "wrong_type": 1,
        "wrong_type_and_boundary": 0,
        "spurious": 1,
        "hallucinated": 1,
    }
    assert report["by_type"]["EMAIL"]["missed"] == 1
    assert report["by_type"]["EMAIL"]["spurious"] == 1
    assert report["by_language"]["fr"]["boundary"] == 1
    assert report["by_length"]["<100"]["missed"] == 1
    assert report["by_length"]["400+"]["wrong_type"] == 1
    assert report["by_length"]["400+"]["examples"] == 1
    assert report["confusion"]["PERSON"]["CREDENTIAL"] == 1
    assert report["confusion"]["PERSON"]["PERSON"] == 1
    assert report["confusion"][NONE]["PHONE"] == 1
    assert report["confusion"]["EMAIL"][NONE] == 1


def test_categories_reconcile_with_exact_metrics():
    report = analyze_records(RECORDS, LENGTHS)
    exact = score_records(RECORDS)["metrics"]["exact"]["ALL"]
    t = report["totals"]
    paired = t["boundary"] + t["wrong_type"] + t["wrong_type_and_boundary"]
    assert t["missed"] + paired == exact["fn"]
    assert t["spurious"] + t["hallucinated"] + paired == exact["fp"]
