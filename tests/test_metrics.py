import pytest

from eu_pii_guard.evaluation.metrics import Counts, evaluate, match_counts
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_counts_scores():
    c = Counts(tp=3, fp=1, fn=2)
    assert c.precision == pytest.approx(0.75)
    assert c.recall == pytest.approx(0.6)
    assert c.f1 == pytest.approx(2 * 0.75 * 0.6 / 1.35)


def test_counts_zero_division():
    assert Counts().precision == Counts().recall == Counts().f1 == 0.0


def test_exact_vs_partial():
    gold = [Span(0, 11, T.PERSON)]
    pred = [Span(0, 4, T.PERSON)]
    exact = match_counts(gold, pred, "exact")[T.PERSON]
    partial = match_counts(gold, pred, "partial")[T.PERSON]
    assert (exact.tp, exact.fp, exact.fn) == (0, 1, 1)
    assert (partial.tp, partial.fp, partial.fn) == (1, 0, 0)


def test_type_mismatch_is_fp_and_fn():
    counts = match_counts([Span(0, 4, T.PERSON)], [Span(0, 4, T.CREDENTIAL)], "exact")
    assert (counts[T.PERSON].fn, counts[T.CREDENTIAL].fp) == (1, 1)


def test_one_gold_span_matches_only_once():
    counts = match_counts(
        [Span(0, 10, T.ADDRESS)], [Span(0, 4, T.ADDRESS), Span(5, 10, T.ADDRESS)], "partial"
    )[T.ADDRESS]
    assert (counts.tp, counts.fp, counts.fn) == (1, 1, 0)


def test_evaluate_aggregates_by_type_and_language():
    records = [
        ("de", [Span(0, 4, T.PERSON)], [Span(0, 4, T.PERSON)], []),
        ("fr", [Span(0, 5, T.EMAIL)], [], []),
    ]
    report = evaluate(records)
    assert (report["ALL"].tp, report["ALL"].fn) == (1, 1)
    assert report["lang:de"].f1 == 1.0
    assert report["lang:fr"].recall == 0.0
    assert report["type:EMAIL"].fn == 1


def test_hallucinations_count_as_false_positives():
    records = [("de", [Span(0, 4, T.PERSON)], [Span(0, 4, T.PERSON)], [T.EMAIL, T.PERSON])]
    report = evaluate(records)
    assert (report["ALL"].tp, report["ALL"].fp, report["ALL"].fn) == (1, 2, 0)
    assert report["ALL"].precision == pytest.approx(1 / 3)
    assert report["lang:de"].fp == 2
    assert (report["type:PERSON"].tp, report["type:PERSON"].fp) == (1, 1)
    assert report["type:EMAIL"].fp == 1
