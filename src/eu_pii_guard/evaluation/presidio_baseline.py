"""Presidio baseline mapped to eu-pii-guard's 10-type EntityType schema.

Mapping decisions (built-in Presidio recognisers only, no custom recognisers):
- PERSON -> PERSON
- EMAIL_ADDRESS -> EMAIL
- PHONE_NUMBER -> PHONE
- LOCATION -> ADDRESS (closest built-in spaCy NER type)
- IBAN_CODE, CREDIT_CARD -> FINANCIAL_ACCOUNT
- IP_ADDRESS -> IP_ADDRESS
- ES_NIF, ES_NIE, IT_IDENTITY_CARD, IT_PASSPORT, IT_DRIVER_LICENSE -> NATIONAL_ID
- IT_FISCAL_CODE, IT_VAT_CODE -> TAX_ID
- Unmapped types (DATE_TIME, URL, NRP, CRYPTO, MEDICAL_LICENSE, etc.) are dropped:
  DATE_TIME fires on every calendar date/time, not only dates of birth, and Presidio
  has no built-in CREDENTIAL recogniser.
"""

from collections.abc import Iterable

from eu_pii_guard.evaluation.runner import PredictFn
from eu_pii_guard.infer.predict import Generation, Prediction
from eu_pii_guard.schema import EntityType, Example, Span

SPACY_MODELS: dict[str, str] = {
    "de": "de_core_news_sm",
    "fr": "fr_core_news_sm",
    "it": "it_core_news_sm",
    "es": "es_core_news_sm",
}

PRESIDIO_LABEL_MAP: dict[str, EntityType] = {
    "PERSON": EntityType.PERSON,
    "EMAIL_ADDRESS": EntityType.EMAIL,
    "PHONE_NUMBER": EntityType.PHONE,
    "LOCATION": EntityType.ADDRESS,
    "IBAN_CODE": EntityType.FINANCIAL_ACCOUNT,
    "CREDIT_CARD": EntityType.FINANCIAL_ACCOUNT,
    "IP_ADDRESS": EntityType.IP_ADDRESS,
    "ES_NIF": EntityType.NATIONAL_ID,
    "ES_NIE": EntityType.NATIONAL_ID,
    "IT_IDENTITY_CARD": EntityType.NATIONAL_ID,
    "IT_PASSPORT": EntityType.NATIONAL_ID,
    "IT_DRIVER_LICENSE": EntityType.NATIONAL_ID,
    "IT_FISCAL_CODE": EntityType.TAX_ID,
    "IT_VAT_CODE": EntityType.TAX_ID,
}


def map_presidio_label(label: str) -> EntityType | None:
    return PRESIDIO_LABEL_MAP.get(label)


def results_to_spans(results: Iterable[tuple[str, int, int]]) -> tuple[Span, ...]:
    seen: set[tuple[int, int, EntityType]] = set()
    spans: list[Span] = []
    for label, start, end in results:
        entity_type = map_presidio_label(label)
        if entity_type is None or end <= start:
            continue
        key = (start, end, entity_type)
        if key in seen:
            continue
        seen.add(key)
        spans.append(Span(start, end, entity_type))
    return tuple(sorted(spans))


def presidio_predict_fn() -> PredictFn:
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    configuration = {
        "nlp_engine_name": "spacy",
        "models": [
            {"lang_code": lang, "model_name": model} for lang, model in SPACY_MODELS.items()
        ],
    }
    nlp_engine = NlpEngineProvider(nlp_configuration=configuration).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=list(SPACY_MODELS.keys()))

    def predict_example(example: Example) -> Prediction:
        raw_results = analyzer.analyze(text=example.text, language=example.language)
        spans = results_to_spans((r.entity_type, r.start, r.end) for r in raw_results)
        return Prediction(
            spans=spans,
            hallucinated=(),
            parse_failed=False,
            truncated=False,
            invalid_items=0,
            duplicate_items=0,
            generation=Generation("", 0, 0, 0.0, 0.0, None),
        )

    return predict_example
