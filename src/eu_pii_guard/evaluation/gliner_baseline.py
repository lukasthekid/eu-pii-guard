"""GLiNER multilingual PII baseline mapped to eu-pii-guard's 10-type EntityType schema.

Uses `urchade/gliner_multi_pii-v1` (Apache-2.0), fine-tuned from `urchade/gliner_multi-v2.1`
on `urchade/synthetic-pii-ner-mistral-v1` (EN/FR/DE/ES/IT). Label prompts follow the model
card's trained PII labels; the detection threshold is selected on `valid` only and frozen.
"""

from __future__ import annotations

import resource
import sys
from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from eu_pii_guard.evaluation.runner import PredictFn
from eu_pii_guard.infer.predict import Generation, Prediction
from eu_pii_guard.schema import EntityType, Example, Span

GLINER_MODEL_ID = "urchade/gliner_multi_pii-v1"
GLINER_REVISION = "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"
GLINER_DEFAULT_THRESHOLD = 0.95

GLINER_LABEL_MAP: dict[str, EntityType] = {
    "person": EntityType.PERSON,
    "email": EntityType.EMAIL,
    "phone number": EntityType.PHONE,
    "mobile phone number": EntityType.PHONE,
    "landline phone number": EntityType.PHONE,
    "address": EntityType.ADDRESS,
    "postal code": EntityType.ADDRESS,
    "date of birth": EntityType.DATE_OF_BIRTH,
    "social security number": EntityType.NATIONAL_ID,
    "driver's license number": EntityType.NATIONAL_ID,
    "identity card number": EntityType.NATIONAL_ID,
    "national id number": EntityType.NATIONAL_ID,
    "tax identification number": EntityType.TAX_ID,
    "bank account number": EntityType.FINANCIAL_ACCOUNT,
    "credit card number": EntityType.FINANCIAL_ACCOUNT,
    "iban": EntityType.FINANCIAL_ACCOUNT,
    "username": EntityType.CREDENTIAL,
    "password": EntityType.CREDENTIAL,
    "ip address": EntityType.IP_ADDRESS,
}


class GlinerModel(Protocol):
    def predict_entities(
        self, text: str, labels: list[str], threshold: float = 0.5, flat_ner: bool = True
    ) -> list[dict[str, Any]]: ...


def map_gliner_label(label: str) -> EntityType | None:
    return GLINER_LABEL_MAP.get(label)


def entities_to_spans(entities: Iterable[Mapping[str, Any]]) -> tuple[Span, ...]:
    seen: set[tuple[int, int, EntityType]] = set()
    spans: list[Span] = []
    for entity in entities:
        entity_type = map_gliner_label(str(entity["label"]))
        start, end = int(entity["start"]), int(entity["end"])
        if entity_type is None or start < 0 or end <= start:
            continue
        key = (start, end, entity_type)
        if key in seen:
            continue
        seen.add(key)
        spans.append(Span(start, end, entity_type))
    return tuple(sorted(spans))


def _peak_memory_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1e9 if sys.platform == "darwin" else 1e6
    return rss / divisor


def _load_model(model_id: str, revision: str | None) -> GlinerModel:
    import torch
    from gliner import GLiNER

    model = GLiNER.from_pretrained(model_id, revision=revision)
    if torch.backends.mps.is_available():
        model = model.to("mps")
    elif torch.cuda.is_available():
        model = model.to("cuda")
    return model


def gliner_predict_fn(
    model_id: str = GLINER_MODEL_ID,
    revision: str | None = GLINER_REVISION,
    threshold: float = GLINER_DEFAULT_THRESHOLD,
    model: GlinerModel | None = None,
) -> PredictFn:
    loaded = model if model is not None else _load_model(model_id, revision)
    labels = list(GLINER_LABEL_MAP)

    def predict_example(example: Example) -> Prediction:
        raw_entities = loaded.predict_entities(
            example.text, labels, threshold=threshold, flat_ner=True
        )
        spans = entities_to_spans(raw_entities)
        return Prediction(
            spans=spans,
            hallucinated=(),
            parse_failed=False,
            truncated=False,
            invalid_items=0,
            duplicate_items=0,
            generation=Generation("", 0, 0, 0.0, _peak_memory_gb(), None),
        )

    return predict_example
