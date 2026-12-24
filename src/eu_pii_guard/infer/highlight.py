"""Convert aligned PII spans into Gradio HighlightedText segments."""

from __future__ import annotations

from collections.abc import Sequence

from eu_pii_guard.schema import Span


def spans_to_highlighted(text: str, spans: Sequence[Span]) -> list[tuple[str, str | None]]:
    """Split text into (segment, entity_type_or_None) tuples for Gradio HighlightedText."""
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    segments: list[tuple[str, str | None]] = []
    cursor = 0
    for span in ordered:
        if span.start < cursor:
            continue
        if span.start > cursor:
            segments.append((text[cursor : span.start], None))
        segments.append((text[span.start : span.end], span.type.value))
        cursor = span.end
    if cursor < len(text):
        segments.append((text[cursor:], None))
    return segments
