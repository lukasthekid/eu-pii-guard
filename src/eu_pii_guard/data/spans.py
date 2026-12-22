from collections.abc import Iterable

from eu_pii_guard.schema import EntityType, Span

MERGEABLE_TYPES = frozenset({EntityType.PERSON, EntityType.ADDRESS})
MERGE_GAP_CHARS = frozenset(" ,")
MAX_MERGE_GAP = 2


def merge_adjacent(spans: Iterable[Span], text: str) -> list[Span]:
    merged: list[Span] = []
    for span in sorted(spans):
        if merged:
            prev = merged[-1]
            gap = text[prev.end : span.start]
            if (
                span.type == prev.type
                and span.type in MERGEABLE_TYPES
                and len(gap) <= MAX_MERGE_GAP
                and set(gap) <= MERGE_GAP_CHARS
            ):
                merged[-1] = Span(prev.start, max(prev.end, span.end), span.type)
                continue
        merged.append(span)
    return merged
