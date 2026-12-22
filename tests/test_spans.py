from eu_pii_guard.data.spans import merge_adjacent
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_merges_given_name_and_surname():
    text = "Ich bin Anna Müller."
    spans = [Span(13, 19, T.PERSON), Span(8, 12, T.PERSON)]
    assert merge_adjacent(spans, text) == [Span(8, 19, T.PERSON)]


def test_merges_address_parts_across_comma():
    text = "Wohnort: Hauptstraße 7, 1010 Wien"
    spans = [
        Span(9, 20, T.ADDRESS),   # Hauptstraße
        Span(21, 22, T.ADDRESS),  # 7
        Span(24, 28, T.ADDRESS),  # 1010
        Span(29, 33, T.ADDRESS),  # Wien
    ]
    assert merge_adjacent(spans, text) == [Span(9, 33, T.ADDRESS)]


def test_merge_keeps_end_of_enclosing_span():
    text = "Ich bin Anna Müller."
    spans = [Span(8, 19, T.PERSON), Span(13, 16, T.PERSON)]
    assert merge_adjacent(spans, text) == [Span(8, 19, T.PERSON)]


def test_does_not_merge_different_types():
    text = "Anna anna@example.com"
    spans = [Span(0, 4, T.PERSON), Span(5, 21, T.EMAIL)]
    assert merge_adjacent(spans, text) == spans


def test_does_not_merge_non_mergeable_type():
    text = "a@x.de b@y.de"
    spans = [Span(0, 6, T.EMAIL), Span(7, 13, T.EMAIL)]
    assert merge_adjacent(spans, text) == spans


def test_does_not_merge_across_words():
    text = "Anna und Ben"
    spans = [Span(0, 4, T.PERSON), Span(9, 12, T.PERSON)]
    assert merge_adjacent(spans, text) == spans
