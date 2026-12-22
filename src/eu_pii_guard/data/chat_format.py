import json

from eu_pii_guard.schema import EntityType, Example

SYSTEM_PROMPT = (
    "You are a GDPR redaction engine. List every piece of personal data in the user's text. "
    'Answer with JSON only: {"entities": [{"type": "<TYPE>", "text": "<exact substring>"}]}, '
    "in order of appearance. Allowed types: " + ", ".join(t.value for t in EntityType) + "."
)


def prompt_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]


def target_json(example: Example) -> str:
    entities = [
        {"type": s.type.value, "text": example.text[s.start : s.end]} for s in sorted(example.spans)
    ]
    return json.dumps({"entities": entities}, ensure_ascii=False)


def to_chat_record(example: Example) -> dict:
    return {
        "messages": [
            *prompt_messages(example.text),
            {"role": "assistant", "content": target_json(example)},
        ]
    }
