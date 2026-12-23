import re

from eu_pii_guard.data.hard_negatives import generate_hard_negatives
from eu_pii_guard.schema import LANGUAGES

URL_RE = re.compile(r"https://\S+")


def test_hard_negatives_balanced_and_deterministic():
    first = generate_hard_negatives(200, seed=101)
    second = generate_hard_negatives(200, seed=101)
    assert first == second
    assert len(first) == 200
    for lang in LANGUAGES:
        assert sum(1 for e in first if e.language == lang) == 50


def test_hard_negatives_all_have_digit_urls_and_clean_spans():
    examples = generate_hard_negatives(200, seed=101)
    assert sum(1 for e in examples if not e.spans) == 100
    assert sum(1 for e in examples if e.spans) == 100
    for ex in examples:
        match = URL_RE.search(ex.text)
        assert match is not None
        assert len(re.findall(r"\d", match.group(0))) >= 8
        for span in ex.spans:
            assert span.end <= match.start() or span.start >= match.end()
