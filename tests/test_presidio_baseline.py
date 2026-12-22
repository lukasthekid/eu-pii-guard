import pytest

from eu_pii_guard.evaluation.presidio_baseline import (
    PRESIDIO_LABEL_MAP,
    map_presidio_label,
    results_to_spans,
)
from eu_pii_guard.schema import EntityType, Span


@pytest.mark.parametrize(
    "presidio_label,expected",
    [
        ("PERSON", EntityType.PERSON),
        ("EMAIL_ADDRESS", EntityType.EMAIL),
        ("PHONE_NUMBER", EntityType.PHONE),
        ("LOCATION", EntityType.ADDRESS),
        ("IBAN_CODE", EntityType.FINANCIAL_ACCOUNT),
        ("CREDIT_CARD", EntityType.FINANCIAL_ACCOUNT),
        ("IP_ADDRESS", EntityType.IP_ADDRESS),
        ("ES_NIF", EntityType.NATIONAL_ID),
        ("IT_FISCAL_CODE", EntityType.TAX_ID),
        ("DATE_TIME", None),
        ("URL", None),
        ("UNKNOWN", None),
    ],
)
def test_map_presidio_label(presidio_label, expected):
    assert map_presidio_label(presidio_label) is expected


def test_all_mapped_values_are_entity_types():
    assert all(isinstance(v, EntityType) for v in PRESIDIO_LABEL_MAP.values())


def test_results_to_spans_drops_unmapped_and_deduplicates():
    spans = results_to_spans(
        [
            ("URL", 0, 10),
            ("EMAIL_ADDRESS", 12, 25),
            ("EMAIL_ADDRESS", 12, 25),
            ("PERSON", 0, 5),
        ]
    )
    assert spans == (Span(0, 5, EntityType.PERSON), Span(12, 25, EntityType.EMAIL))
