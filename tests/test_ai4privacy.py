import pytest

from eu_pii_guard.data.ai4privacy import (
    AI4PRIVACY_LABELS,
    MAX_CHARS,
    keep_row,
    map_label,
    row_to_example,
)
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def make_row(text, masks, language="de", uid=7):
    return {"source_text": text, "language": language, "uid": uid, "privacy_mask": masks}


def mask(text, value, label):
    start = text.index(value)
    return {"start": start, "end": start + len(value), "value": value, "label": label}


def test_all_17_public_labels_are_mapped():
    assert len(AI4PRIVACY_LABELS) == 17
    assert map_label("GIVENNAME") is T.PERSON
    assert map_label("TAXNUM") is T.TAX_ID
    assert map_label("CREDITCARDNUMBER") is T.FINANCIAL_ACCOUNT


def test_unknown_label_raises():
    with pytest.raises(ValueError, match="unknown ai4privacy label"):
        map_label("FAVOURITE_COLOUR")


def test_keep_row_filters_language_and_length():
    assert keep_row(make_row("kurz", [], language="de"))
    assert not keep_row(make_row("short", [], language="en"))
    assert not keep_row(make_row("x" * (MAX_CHARS + 1), [], language="fr"))


def test_row_to_example_maps_and_merges():
    text = "Ich heiße Anna Müller, Mail: anna@example.com"
    row = make_row(
        text,
        [
            mask(text, "Anna", "GIVENNAME"),
            mask(text, "Müller", "SURNAME"),
            mask(text, "anna@example.com", "EMAIL"),
        ],
    )
    example = row_to_example(row)
    assert example.uid == "ai4p-7"
    assert example.source == "ai4privacy"
    assert example.spans == (Span(10, 21, T.PERSON), Span(29, 45, T.EMAIL))


def test_row_to_example_trims_whitespace_at_span_edges():
    text = "Tel.: 039-2059872 oder Anna"
    row = make_row(
        text,
        [
            mask(text, "039-2059872 ", "TELEPHONENUM"),
            mask(text, " oder", "CITY"),
            mask(text, " ", "STREET"),
            mask(text, " Anna", "GIVENNAME"),
        ],
    )
    assert row_to_example(row).spans == (
        Span(6, 17, T.PHONE),
        Span(18, 22, T.ADDRESS),
        Span(23, 27, T.PERSON),
    )


def test_row_with_offset_mismatch_is_dropped():
    text = "Ich heiße Anna."
    row = make_row(text, [{"start": 0, "end": 4, "value": "Anna", "label": "GIVENNAME"}])
    assert row_to_example(row) is None
