from eu_pii_guard.data.chat_format import prompt_messages
from eu_pii_guard.infer.align import align, parse_prediction
from eu_pii_guard.infer.prompts import (
    DEFAULT_PROMPT,
    DEMONSTRATIONS,
    FEWSHOT_SYSTEM_PROMPT,
    JSON_PREFILL,
    PROMPTS,
)

TEXT = "Anna Müller, anna@example.com"


def test_variant_names_and_prefill():
    assert list(PROMPTS) == ["example", "fewshot", "fewshot-prefill"]
    assert PROMPTS["fewshot-prefill"].prefill == JSON_PREFILL == '{"entities": ['
    assert PROMPTS["example"].prefill == PROMPTS["fewshot"].prefill == ""
    assert DEFAULT_PROMPT is PROMPTS["example"]


def test_example_variant_is_the_training_prompt():
    assert PROMPTS["example"].messages(TEXT) == prompt_messages(TEXT)


def test_fewshot_messages_alternate_and_end_with_the_text():
    messages = PROMPTS["fewshot"].messages(TEXT)
    assert messages[0] == {"role": "system", "content": FEWSHOT_SYSTEM_PROMPT}
    roles = [m["role"] for m in messages[1:]]
    assert roles == ["user", "assistant"] * len(DEMONSTRATIONS) + ["user"]
    assert messages[-1]["content"] == TEXT


def test_fewshot_system_prompt_has_no_copyable_values():
    assert "<" not in FEWSHOT_SYSTEM_PROMPT and ">" not in FEWSHOT_SYSTEM_PROMPT
    assert "@" not in FEWSHOT_SYSTEM_PROMPT


def test_demonstrations_are_exact_substrings_in_order():
    assert len(DEMONSTRATIONS) == 4
    assert any(parse_prediction(answer) == [] for _, answer in DEMONSTRATIONS)
    for text, answer in DEMONSTRATIONS:
        items = parse_prediction(answer)
        assert items is not None
        spans, unaligned = align(text, items)
        assert unaligned == []
        assert [text[s.start : s.end] for s in spans] == [value for _, value in items]


def test_prefill_plus_continuation_parses():
    raw = JSON_PREFILL + '{"type": "EMAIL", "text": "anna@example.com"}]}'
    assert parse_prediction(raw) is not None
