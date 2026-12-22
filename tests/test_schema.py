import json

import pytest

from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span


def test_entity_types_match_spec():
    assert [t.value for t in EntityType] == [
        "PERSON",
        "EMAIL",
        "PHONE",
        "ADDRESS",
        "DATE_OF_BIRTH",
        "NATIONAL_ID",
        "TAX_ID",
        "FINANCIAL_ACCOUNT",
        "CREDENTIAL",
        "IP_ADDRESS",
    ]


def test_languages():
    assert LANGUAGES == ("de", "fr", "it", "es")


@pytest.mark.parametrize("start,end", [(3, 3), (5, 2), (-1, 2)])
def test_span_rejects_invalid_offsets(start, end):
    with pytest.raises(ValueError):
        Span(start, end, EntityType.EMAIL)


def test_spans_sort_by_position():
    a = Span(10, 12, EntityType.EMAIL)
    b = Span(0, 4, EntityType.PERSON)
    assert sorted([a, b]) == [b, a]


def test_example_json_roundtrip():
    example = Example(
        uid="x-1",
        language="de",
        text="Anna wohnt hier.",
        spans=(Span(0, 4, EntityType.PERSON),),
        source="synthetic",
    )
    restored = Example.from_dict(json.loads(json.dumps(example.to_dict())))
    assert restored == example
