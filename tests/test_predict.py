from redaktpii.data.chat_format import prompt_messages
from redaktpii.infer.predict import Generation, predict, predict_hybrid
from redaktpii.schema import EntityType as T
from redaktpii.schema import Span

TEXT = "Anna Müller, anna@example.com"


def fake(raw, finish_reason="stop"):
    calls = []

    def generate(messages, prefill=""):
        calls.append((messages, prefill))
        return Generation(
            raw=raw,
            prompt_tokens=10,
            generation_tokens=5,
            generation_tps=42.0,
            peak_memory_gb=1.5,
            finish_reason=finish_reason,
        )

    return generate, calls


def test_valid_answer_is_aligned_and_uses_shared_prompt():
    raw = (
        '{"entities": [{"type": "PERSON", "text": "Anna Müller"},'
        ' {"type": "EMAIL", "text": "anna@example.com"}]}'
    )
    generate, calls = fake(raw)
    prediction = predict(TEXT, generate)
    assert calls == [(prompt_messages(TEXT), "")]
    assert prediction.spans == (Span(0, 11, T.PERSON), Span(13, 29, T.EMAIL))
    assert prediction.hallucinated == ()
    assert not prediction.parse_failed
    assert not prediction.truncated
    assert prediction.invalid_items == 0
    assert prediction.generation.generation_tps == 42.0


def test_prefill_is_sent_and_prepended_to_the_raw_answer():
    from redaktpii.infer.prompts import PROMPTS

    prompt = PROMPTS["fewshot-prefill"]
    generate, calls = fake('{"type": "PERSON", "text": "Anna Müller"}]}')
    prediction = predict(TEXT, generate, prompt)
    assert calls == [(prompt.messages(TEXT), '{"entities": [')]
    assert prediction.generation.raw.startswith('{"entities": [{"type": "PERSON"')
    assert prediction.spans == (Span(0, 11, T.PERSON),)
    assert not prediction.parse_failed


def test_parse_failure_has_no_spans():
    generate, _ = fake("Sorry, I cannot help with that.")
    prediction = predict(TEXT, generate)
    assert prediction.parse_failed
    assert prediction.spans == ()
    assert prediction.hallucinated == ()
    assert prediction.invalid_items == 0


def test_valid_empty_answer_is_not_a_parse_failure():
    generate, _ = fake('{"entities": []}')
    prediction = predict(TEXT, generate)
    assert not prediction.parse_failed
    assert prediction.spans == ()
    assert prediction.invalid_items == 0


def test_copied_prompt_placeholders_are_counted_as_invalid_items():
    raw = (
        '{"entities": [{"type": "<TYPE>", "text": "<exact substring>"},'
        ' {"type": "<TYPE>", "text": "<exact substring>"}]}'
    )
    generate, _ = fake(raw)
    prediction = predict(TEXT, generate)
    assert not prediction.parse_failed
    assert prediction.invalid_items == 2
    assert prediction.spans == ()
    assert prediction.hallucinated == ()


def test_hallucinated_values_are_reported_by_type():
    raw = (
        '{"entities": [{"type": "PERSON", "text": "Anna Müller"},'
        ' {"type": "PHONE", "text": "+43 660 1234567"}]}'
    )
    generate, _ = fake(raw)
    prediction = predict(TEXT, generate)
    assert prediction.spans == (Span(0, 11, T.PERSON),)
    assert prediction.hallucinated == (T.PHONE,)
    assert prediction.duplicate_items == 0
    assert prediction.invalid_items == 0


def test_repeated_real_values_are_hallucinated_and_counted_as_duplicates():
    raw = (
        '{"entities": [{"type": "PERSON", "text": "Anna Müller"},'
        ' {"type": "PERSON", "text": "Anna Müller"},'
        ' {"type": "PHONE", "text": "+43 660 1234567"}]}'
    )
    generate, _ = fake(raw)
    prediction = predict(TEXT, generate)
    assert prediction.spans == (Span(0, 11, T.PERSON),)
    assert prediction.hallucinated == (T.PERSON, T.PHONE)
    assert prediction.duplicate_items == 1


def test_length_finish_marks_truncation():
    generate, _ = fake('{"entities": [{"type": "PERSON", "text": "Anna', finish_reason="length")
    prediction = predict(TEXT, generate)
    assert prediction.truncated
    assert prediction.parse_failed


def test_predict_hybrid_unions_rules_and_prefers_rules_on_overlap():
    text = "Anna Müller, anna@example.com, +49 30 1234567"
    raw = (
        '{"entities": ['
        '{"type": "PERSON", "text": "Anna Müller"},'
        '{"type": "CREDENTIAL", "text": "anna@example.com"},'
        '{"type": "PHONE", "text": "+43 660 9999999"}'
        "]}"
    )
    generate, _ = fake(raw)
    prediction = predict_hybrid(text, generate)
    assert prediction.spans == (
        Span(0, 11, T.PERSON),
        Span(13, 29, T.EMAIL),
        Span(31, 45, T.PHONE),
    )
    assert prediction.hallucinated == (T.PHONE,)
    assert not prediction.parse_failed


def test_predict_hybrid_still_returns_rule_spans_on_parse_failure():
    generate, _ = fake("Sorry, I cannot help with that.")
    prediction = predict_hybrid(TEXT, generate)
    assert prediction.parse_failed
    assert prediction.spans == (Span(13, 29, T.EMAIL),)
