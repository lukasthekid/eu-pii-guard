from collections import Counter

from eu_pii_guard.data.splits import bucket, eval_split, sample_per_language
from eu_pii_guard.schema import Example


def make(uid, language):
    return Example(uid=uid, language=language, text="t", spans=(), source="test")


def test_bucket_is_stable():
    assert bucket("ai4p-1") == bucket("ai4p-1")
    assert 0 <= bucket("ai4p-1") < 100


def test_eval_split_is_roughly_one_third_valid():
    share = Counter(eval_split(f"ai4p-{i}") for i in range(3000))["valid"] / 3000
    assert 0.28 < share < 0.40


def test_sample_per_language_caps_and_is_deterministic():
    pool = [make(f"{lang}-{i}", lang) for lang in ("de", "fr", "it", "es") for i in range(50)]
    a = sample_per_language(pool, per_language=10, seed=1)
    b = sample_per_language(pool, per_language=10, seed=1)
    assert a == b
    assert Counter(e.language for e in a) == {"de": 10, "fr": 10, "it": 10, "es": 10}
    assert [e.language for e in a[:10]] == ["de"] * 10


def test_sample_per_language_returns_all_when_pool_is_small():
    pool = [make("de-1", "de"), make("fr-1", "fr"), make("en-1", "en")]
    assert {e.uid for e in sample_per_language(pool, per_language=5, seed=0)} == {"de-1", "fr-1"}
