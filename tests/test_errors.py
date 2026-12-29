import json

import pytest

from eu_pii_guard.evaluation.errors import (
    NONE,
    PAIRED,
    analyze_records,
    check_same_run,
    classify,
    hallucinated_values,
    length_bucket,
)
from eu_pii_guard.evaluation.runner import score_records
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span

TEXT = "Anna Weber, anna.weber@example.de, Hauptstr. 5"


def test_exact_match_is_not_an_error():
    errors, pairs = classify(TEXT, [Span(0, 10, T.PERSON)], [Span(0, 10, T.PERSON)], [])
    assert errors == []
    assert pairs == [(T.PERSON, T.PERSON)]


def test_missed_spurious_and_hallucinated():
    errors, pairs = classify(
        TEXT, [Span(0, 10, T.PERSON)], [Span(35, 44, T.ADDRESS)], [(T.PHONE, "+43 660 123")]
    )
    assert sorted(errors) == [
        ("hallucinated", T.PHONE),
        ("missed", T.PERSON),
        ("spurious", T.ADDRESS),
    ]
    assert sorted(pairs, key=str) == [(NONE, T.ADDRESS), (NONE, T.PHONE), (T.PERSON, NONE)]


def test_near_copy_of_a_missed_gold_span_is_miscopied():
    gold = [Span(12, 33, T.EMAIL)]
    errors, pairs = classify(TEXT, gold, [], [(T.EMAIL, "anna.webr@example.de")])
    assert errors == [("miscopied", T.EMAIL)]
    assert pairs == [(T.EMAIL, T.EMAIL)]


def test_near_copy_with_another_type_is_not_miscopied():
    gold = [Span(12, 33, T.EMAIL)]
    errors, _ = classify(TEXT, gold, [], [(T.CREDENTIAL, "anna.webr@example.de")])
    assert sorted(errors) == [("hallucinated", T.CREDENTIAL), ("missed", T.EMAIL)]


def test_dissimilar_hallucination_is_not_miscopied():
    gold = [Span(12, 33, T.EMAIL)]
    errors, _ = classify(TEXT, gold, [], [(T.EMAIL, "bob@test.org")])
    assert sorted(errors) == [("hallucinated", T.EMAIL), ("missed", T.EMAIL)]


def test_boundary_wrong_type_and_both():
    gold = [Span(0, 10, T.PERSON), Span(12, 33, T.EMAIL), Span(35, 46, T.ADDRESS)]
    pred = [Span(0, 4, T.PERSON), Span(12, 33, T.CREDENTIAL), Span(35, 44, T.PERSON)]
    errors, pairs = classify(TEXT, gold, pred, [])
    assert sorted(errors) == [
        ("boundary", T.PERSON),
        ("wrong_type", T.EMAIL),
        ("wrong_type_and_boundary", T.ADDRESS),
    ]
    assert (T.EMAIL, T.CREDENTIAL) in pairs
    assert (T.ADDRESS, T.PERSON) in pairs


def test_same_type_overlap_is_preferred_over_other_type():
    gold = [Span(35, 46, T.ADDRESS)]
    pred = [Span(35, 39, T.PERSON), Span(40, 46, T.ADDRESS)]
    errors, _ = classify(TEXT, gold, pred, [])
    assert sorted(errors) == [("boundary", T.ADDRESS), ("spurious", T.PERSON)]


@pytest.mark.parametrize(
    ("chars", "bucket"),
    [(0, "<100"), (99, "<100"), (100, "100-199"), (399, "200-399"), (400, "400+")],
)
def test_length_bucket(chars, bucket):
    assert length_bucket(chars) == bucket


def record(uid, language, gold, pred, items=()):
    def dicts(spans):
        return [{"start": s.start, "end": s.end, "type": s.type.value} for s in spans]

    raw_items = [*({"type": s.type.value, "text": TEXT[s.start : s.end]} for s in pred), *items]
    return {
        "uid": uid,
        "language": language,
        "gold": dicts(gold),
        "pred": dicts(pred),
        "hallucinated": [i["type"] for i in items],
        "parse_failed": False,
        "truncated": False,
        "invalid_items": 0,
        "raw": json.dumps({"entities": raw_items}),
        "prompt_tokens": 0,
        "generation_tokens": 0,
        "generation_tps": 0.0,
        "peak_memory_gb": 0.0,
        "latency_s": 0.0,
    }


def test_hallucinated_values_are_rederived_from_raw():
    r = record("a", "de", [], [Span(0, 10, T.PERSON)], [{"type": "PHONE", "text": "+43 1"}])
    assert hallucinated_values(r, TEXT) == [(T.PHONE, "+43 1")]
    with pytest.raises(ValueError, match="does not reproduce"):
        hallucinated_values({**r, "hallucinated": []}, TEXT)


RECORDS = [
    record("a", "de", [Span(0, 10, T.PERSON), Span(12, 33, T.EMAIL)], [Span(0, 10, T.PERSON)]),
    record(
        "b",
        "fr",
        [Span(35, 46, T.ADDRESS), Span(12, 33, T.EMAIL)],
        [Span(35, 44, T.ADDRESS)],
        [{"type": "PHONE", "text": "+33 1"}, {"type": "EMAIL", "text": "ana.weber@example.de"}],
    ),
    record("c", "fr", [Span(0, 10, T.PERSON)], [Span(0, 10, T.CREDENTIAL)]),
]
TEXTS = {"a": TEXT, "b": TEXT + " " * 120, "c": TEXT + " " * 400}


def test_analyze_records_breakdowns():
    report = analyze_records(RECORDS, TEXTS)
    assert report["totals"] == {
        "missed": 1,
        "miscopied": 1,
        "boundary": 1,
        "wrong_type": 1,
        "wrong_type_and_boundary": 0,
        "spurious": 0,
        "hallucinated": 1,
    }
    assert report["by_type"]["EMAIL"]["missed"] == 1
    assert report["by_type"]["EMAIL"]["miscopied"] == 1
    assert report["by_language"]["fr"]["boundary"] == 1
    assert report["by_length"]["<100"]["missed"] == 1
    assert report["by_length"]["400+"]["wrong_type"] == 1
    assert report["by_length"]["400+"]["examples"] == 1
    assert report["by_length"]["<100"]["gold"] == 2
    assert report["by_length"]["100-199"]["gold"] == 2
    assert list(report["by_length"]) == ["<100", "100-199", "400+"]
    assert report["confusion"]["PERSON"]["CREDENTIAL"] == 1
    assert report["confusion"]["PERSON"]["PERSON"] == 1
    assert report["confusion"][NONE]["PHONE"] == 1
    assert report["confusion"]["EMAIL"][NONE] == 1
    assert report["confusion"]["EMAIL"]["EMAIL"] == 1


def test_categories_reconcile_with_exact_metrics():
    report = analyze_records(RECORDS, TEXTS)
    exact = score_records(RECORDS)["metrics"]["exact"]["ALL"]
    t = report["totals"]
    paired = sum(t[c] for c in PAIRED)
    assert t["missed"] + paired == exact["fn"]
    assert t["spurious"] + t["hallucinated"] + paired == exact["fp"]


def test_check_same_run_accepts_matching_run():
    results = {"meta": {"n": 3, "gold_sha256": "abc"}, **score_records(RECORDS)}
    check_same_run(results, RECORDS, "abc")


@pytest.mark.parametrize(
    ("records", "gold_sha256", "message"),
    [
        (RECORDS, "other", "gold file"),
        (RECORDS[:2], "abc", "predictions"),
        ([RECORDS[0], RECORDS[1], RECORDS[0] | {"uid": "c"}], "abc", "metrics"),
    ],
)
def test_check_same_run_rejects_other_runs(records, gold_sha256, message):
    results = {"meta": {"n": 3, "gold_sha256": "abc"}, **score_records(RECORDS)}
    with pytest.raises(ValueError, match=message):
        check_same_run(results, records, gold_sha256)
