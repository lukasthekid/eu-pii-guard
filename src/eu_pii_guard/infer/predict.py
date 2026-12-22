from collections.abc import Callable
from dataclasses import dataclass

from eu_pii_guard.data.chat_format import prompt_messages
from eu_pii_guard.infer.align import align, parse_prediction
from eu_pii_guard.schema import EntityType, Span


@dataclass(frozen=True)
class Generation:
    raw: str
    prompt_tokens: int
    generation_tokens: int
    generation_tps: float
    peak_memory_gb: float
    finish_reason: str | None


@dataclass(frozen=True)
class Prediction:
    spans: tuple[Span, ...]
    hallucinated: tuple[EntityType, ...]
    parse_failed: bool
    truncated: bool
    generation: Generation


GenerateFn = Callable[[list[dict[str, str]]], Generation]


def predict(text: str, generate: GenerateFn) -> Prediction:
    generation = generate(prompt_messages(text))
    items = parse_prediction(generation.raw)
    spans, unaligned = align(text, items or [])
    return Prediction(
        spans=tuple(spans),
        hallucinated=tuple(entity_type for entity_type, _ in unaligned),
        parse_failed=items is None,
        truncated=generation.finish_reason == "length",
        generation=generation,
    )
