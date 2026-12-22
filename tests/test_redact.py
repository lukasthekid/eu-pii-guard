from eu_pii_guard.infer.redact import redact
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_redact_replaces_spans_with_type_tags():
    text = "Anna, anna@x.de"
    spans = [Span(6, 15, T.EMAIL), Span(0, 4, T.PERSON)]
    assert redact(text, spans) == "[PERSON], [EMAIL]"


def test_redact_skips_overlapping_spans():
    text = "anna.m ist online"
    spans = [Span(0, 6, T.CREDENTIAL), Span(0, 4, T.PERSON)]
    assert redact(text, spans) == "[PERSON].m ist online"
