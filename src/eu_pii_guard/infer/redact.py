from collections.abc import Iterable

from eu_pii_guard.schema import Span


def redact(text: str, spans: Iterable[Span]) -> str:
    parts: list[str] = []
    cursor = 0
    for span in sorted(spans):
        if span.start < cursor:
            continue
        parts.append(text[cursor : span.start])
        parts.append(f"[{span.type.value}]")
        cursor = span.end
    parts.append(text[cursor:])
    return "".join(parts)
