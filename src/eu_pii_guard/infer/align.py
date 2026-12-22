import json
import re
from collections.abc import Iterable

from eu_pii_guard.schema import EntityType, Span

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_VALID_TYPES = frozenset(t.value for t in EntityType)


def parse_prediction(raw: str) -> list[tuple[EntityType, str]]:
    match = _JSON_OBJECT.search(raw)
    if match is None:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    entities = data.get("entities") if isinstance(data, dict) else None
    if not isinstance(entities, list):
        return []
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
