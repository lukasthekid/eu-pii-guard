from eu_pii_guard.infer.highlight import spans_to_highlighted
from eu_pii_guard.schema import EntityType, Span


def test_spans_to_highlighted_splits_text_and_labels():
    text = "Hallo Anna Weber (anna@example.de)!"
    spans = [
        Span(start=6, end=16, type=EntityType.PERSON),
        Span(start=18, end=33, type=EntityType.EMAIL),
    ]
    assert spans_to_highlighted(text, spans) == [
        ("Hallo ", None),
        ("Anna Weber", "PERSON"),
        (" (", None),
        ("anna@example.de", "EMAIL"),
        (")!", None),
    ]


def test_spans_to_highlighted_handles_empty_spans():
    assert spans_to_highlighted("Keine PII.", []) == [("Keine PII.", None)]
    assert spans_to_highlighted("", []) == []
