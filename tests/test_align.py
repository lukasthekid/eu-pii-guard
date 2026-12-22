from eu_pii_guard.infer.align import align, count_entities, parse_prediction
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_parse_plain_json():
    raw = '{"entities": [{"type": "PERSON", "text": "Anna"}]}'
    assert parse_prediction(raw) == [(T.PERSON, "Anna")]


def test_parse_json_wrapped_in_markdown():
    raw = 'Here you go:\n```json\n{"entities": [{"type": "EMAIL", "text": "a@b.de"}]}\n```'
    assert parse_prediction(raw) == [(T.EMAIL, "a@b.de")]


def test_parse_drops_unknown_types_and_empty_text():
    raw = (
        '{"entities": [{"type": "COLOUR", "text": "red"}, {"type": "PERSON", "text": ""},'
        ' {"type": ["PERSON"], "text": "x"}, {"type": "PHONE", "text": "0664 123"}]}'
    )
    assert parse_prediction(raw) == [(T.PHONE, "0664 123")]


def test_parse_invalid_json_returns_none():
    assert parse_prediction('{"entities": [') is None
    assert parse_prediction("no json here") is None
    assert parse_prediction('{"people": []}') is None


def test_parse_empty_entities_is_not_a_failure():
    assert parse_prediction('{"entities": []}') == []


def test_parse_skips_braces_before_the_json():
    raw = 'Note {x}: {"entities": [{"type": "PERSON", "text": "Anna"}]}'
    assert parse_prediction(raw) == [(T.PERSON, "Anna")]


def test_parse_ignores_trailing_text_with_braces():
    raw = '{"entities": [{"type": "PERSON", "text": "Anna"}]} and {more} text }'
    assert parse_prediction(raw) == [(T.PERSON, "Anna")]


def test_parse_top_level_array_returns_none():
    assert parse_prediction('[{"type": "PERSON", "text": "Anna"}]') is None


def test_parse_non_list_entities_returns_none():
    assert parse_prediction('{"entities": "x"}') is None


def test_count_entities_counts_every_emitted_item():
    raw = (
        'Sure: {"entities": [{"type": "COLOUR", "text": "red"}, "junk",'
        ' {"type": "PHONE", "text": "0664 123"}]}'
    )
    assert count_entities(raw) == 3
    assert count_entities('{"entities": []}') == 0


def test_count_entities_without_entities_list_is_none():
    assert count_entities("no json here") is None
    assert count_entities('{"entities": "x"}') is None


def test_align_repeated_values_use_distinct_occurrences():
    text = "Anna rief Anna an"
    assert align(text, [(T.PERSON, "Anna"), (T.PERSON, "Anna")]) == (
        [Span(0, 4, T.PERSON), Span(10, 14, T.PERSON)],
        [],
    )


def test_align_handles_out_of_order_items():
    text = "Anna, anna@x.de"
    items = [(T.EMAIL, "anna@x.de"), (T.PERSON, "Anna")]
    assert align(text, items) == ([Span(0, 4, T.PERSON), Span(6, 15, T.EMAIL)], [])


def test_align_returns_hallucinated_values_as_unaligned():
    assert align("Hallo Welt", [(T.PERSON, "Bernd"), (T.EMAIL, "b@x.de")]) == (
        [],
        [(T.PERSON, "Bernd"), (T.EMAIL, "b@x.de")],
    )


def test_align_reports_exhausted_occurrences_as_unaligned():
    items = [(T.PERSON, "Anna"), (T.PERSON, "Anna")]
    assert align("Anna ist da", items) == ([Span(0, 4, T.PERSON)], [(T.PERSON, "Anna")])
