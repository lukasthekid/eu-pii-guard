import json

from eu_pii_guard.data.chat_format import SYSTEM_PROMPT, target_json, to_chat_record
from eu_pii_guard.schema import EntityType, Example, Span

EXAMPLE = Example(
    uid="x",
    language="de",
    text="Mail an jörg@example.de, Anruf von Jörg Weiß.",
    spans=(Span(35, 44, EntityType.PERSON), Span(8, 23, EntityType.EMAIL)),
    source="synthetic",
)


def test_system_prompt_lists_every_type():
    assert all(t.value in SYSTEM_PROMPT for t in EntityType)


def test_system_prompt_has_no_copyable_placeholders():
    assert "<" not in SYSTEM_PROMPT
    assert ">" not in SYSTEM_PROMPT
    assert all(t.value in SYSTEM_PROMPT for t in EntityType)


def test_target_json_is_ordered_and_keeps_umlauts():
    target = target_json(EXAMPLE)
    assert "jörg@example.de" in target
    assert json.loads(target) == {
        "entities": [
            {"type": "EMAIL", "text": "jörg@example.de"},
            {"type": "PERSON", "text": "Jörg Weiß"},
        ]
    }


def test_chat_record_shape():
    record = to_chat_record(EXAMPLE)
    roles = [m["role"] for m in record["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert record["messages"][1]["content"] == EXAMPLE.text
    assert record["messages"][2]["content"] == target_json(EXAMPLE)
