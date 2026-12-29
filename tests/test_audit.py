from eu_pii_guard.evaluation.audit import render_audit, render_example, sample_examples
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Example, Span


def make(uid: str, language: str = "de") -> Example:
    return Example(uid=uid, language=language, text=f"text {uid}", spans=(), source="test")


def test_sample_is_seeded_sorted_and_without_replacement():
    examples = [make(f"u{i:02d}") for i in range(20)]
    first = sample_examples(examples, 5, seed=7)
    assert first == sample_examples(examples, 5, seed=7)
    assert len({e.uid for e in first}) == 5
    assert [e.uid for e in first] == sorted(e.uid for e in first)
    assert first != sample_examples(examples, 5, seed=8)


def test_sample_caps_at_population_size():
    examples = [make("a"), make("b")]
    assert [e.uid for e in sample_examples(examples, 10, seed=0)] == ["a", "b"]


def test_render_example_marks_gold_spans_and_lists_them():
    example = Example(
        uid="ai4p-1",
        language="fr",
        text="Anna vit au 5 rue X.",
        spans=(Span(0, 4, T.PERSON), Span(12, 19, T.ADDRESS)),
        source="ai4privacy",
    )
    rendered = render_example(3, example)
    assert rendered.splitlines()[0] == "## 3. ai4p-1 (fr)"
    assert "⟦Anna|PERSON⟧ vit au ⟦5 rue X|ADDRESS⟧." in rendered
    assert "- [ ] missing PII:" in rendered
    assert "- [ ] wrong type:" in rendered
    assert "- [ ] wrong boundaries:" in rendered


def test_render_audit_numbers_examples_and_records_seed():
    rendered = render_audit([make("a"), make("b")], seed=42, split="test")
    assert "split `test`, seed 42, n = 2" in rendered
    assert "## 1. a (de)" in rendered
    assert "## 2. b (de)" in rendered
