import pytest

from eu_pii_guard.evaluation.gliner_baseline import (
    GLINER_LABEL_MAP,
    GLINER_MODEL_ID,
    GLINER_REVISION,
    entities_to_spans,
    gliner_predict_fn,
    map_gliner_label,
)
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Example, Span


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("person", T.PERSON),
        ("email", T.EMAIL),
        ("phone number", T.PHONE),
        ("mobile phone number", T.PHONE),
        ("address", T.ADDRESS),
        ("postal code", T.ADDRESS),
        ("date of birth", T.DATE_OF_BIRTH),
        ("social security number", T.NATIONAL_ID),
        ("driver's license number", T.NATIONAL_ID),
        ("tax identification number", T.TAX_ID),
        ("iban", T.FINANCIAL_ACCOUNT),
        ("credit card number", T.FINANCIAL_ACCOUNT),
        ("username", T.CREDENTIAL),
        ("ip address", T.IP_ADDRESS),
        ("organization", None),
        ("unknown", None),
    ],
)
def test_map_gliner_label(label, expected):
    assert map_gliner_label(label) is expected


def test_label_map_covers_all_ten_entity_types():
    assert set(GLINER_LABEL_MAP.values()) == set(T)


def test_entities_to_spans_converts_drops_unmapped_and_deduplicates():
    spans = entities_to_spans(
        [
            {"start": 12, "end": 27, "label": "email", "score": 0.99},
            {"start": 0, "end": 10, "label": "person", "score": 0.96},
            {"start": 0, "end": 10, "label": "person", "score": 0.80},
            {"start": 30, "end": 40, "label": "organization", "score": 0.95},
            {"start": 5, "end": 5, "label": "person", "score": 0.99},
        ]
    )
    assert spans == (Span(0, 10, T.PERSON), Span(12, 27, T.EMAIL))


def test_gliner_predict_fn_uses_injected_model_without_download():
    calls = []

    class FakeModel:
        def predict_entities(self, text, labels, threshold=0.5, flat_ner=True):
            calls.append((text, tuple(labels), threshold, flat_ner))
            return [
                {"start": 0, "end": 10, "label": "person", "score": 0.98},
                {"start": 12, "end": 27, "label": "email", "score": 0.99},
            ]

    predict_fn = gliner_predict_fn(threshold=0.95, model=FakeModel())
    example = Example("u1", "de", "Anna Weber, anna@example.de", (), "valid")
    pred = predict_fn(example)

    assert len(calls) == 1
    assert calls[0][0] == example.text
    assert calls[0][1] == tuple(GLINER_LABEL_MAP)
    assert calls[0][2] == 0.95
    assert calls[0][3] is True
    assert pred.spans == (Span(0, 10, T.PERSON), Span(12, 27, T.EMAIL))
    assert pred.hallucinated == ()
    assert pred.parse_failed is False
    assert pred.truncated is False
    assert pred.invalid_items == 0
    assert pred.duplicate_items == 0
    assert pred.generation.generation_tokens == 0
    assert pred.generation.peak_memory_gb > 0
    assert GLINER_MODEL_ID == "urchade/gliner_multi_pii-v1"
    assert len(GLINER_REVISION) == 40
