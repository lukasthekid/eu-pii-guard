import json
from collections.abc import Iterable

from eu_pii_guard.schema import EntityType, Span

_DECODER = json.JSONDecoder()
_VALID_TYPES = frozenset(t.value for t in EntityType)


def _find_entities(raw: str) -> list | None:
    position = raw.find("{")
    while position != -1:
        try:
            data, _ = _DECODER.raw_decode(raw, position)
        except (json.JSONDecodeError, RecursionError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("entities"), list):
            return data["entities"]
        position = raw.find("{", position + 1)
    return None


def count_entities(raw: str) -> int | None:
    entities = _find_entities(raw)
    return None if entities is None else len(entities)


def parse_prediction(raw: str) -> list[tuple[EntityType, str]] | None:
    entities = _find_entities(raw)
    if entities is None:
        return None
    items = []
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        entity_type, value = entity.get("type"), entity.get("text")
        valid_type = isinstance(entity_type, str) and entity_type in _VALID_TYPES
        if valid_type and isinstance(value, str) and value:
            items.append((EntityType(entity_type), value))
    return items


def align(
    text: str, items: Iterable[tuple[EntityType, str]]
) -> tuple[list[Span], list[tuple[EntityType, str]]]:
    spans: list[Span] = []
    unaligned: list[tuple[EntityType, str]] = []
    used: set[tuple[int, int]] = set()
    cursor = 0
    for entity_type, value in items:
        index = text.find(value, cursor)
        if index == -1:
            index = text.find(value)
        while index != -1 and (index, index + len(value)) in used:
            index = text.find(value, index + 1)
        if index == -1:
            unaligned.append((entity_type, value))
            continue
        end = index + len(value)
        used.add((index, end))
        spans.append(Span(index, end, entity_type))
        cursor = end
    return sorted(spans), unaligned
