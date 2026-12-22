import pytest

from eu_pii_guard.evaluation.systems import SYSTEMS, System, build_predict_fn, oracle_predict
from eu_pii_guard.schema import EntityType, Example, Span

T = EntityType


def test_oracle_predict_returns_gold_through_parse_and_align():
    text = "Max Muster, max@example.com"
    example = Example("u", "de", text, (Span(0, 10, T.PERSON), Span(12, 27, T.EMAIL)), "test")
    prediction = oracle_predict(example)
    assert prediction.spans == example.spans
    assert prediction.hallucinated == ()
    assert prediction.parse_failed is False
    assert prediction.invalid_items == 0
    assert prediction.generation.generation_tokens == 0


def test_registry_contains_oracle_and_zero_shot_salamandra():
    assert SYSTEMS["oracle"].kind == "oracle"
    salamandra = SYSTEMS["salamandra-2b-4bit-zeroshot"]
    assert salamandra.kind == "mlx"
    assert salamandra.model_id == "BSC-LT/salamandra-2b-instruct"
    assert salamandra.model_path == "models/salamandra-2b-4bit"
    assert salamandra.quantization == "4bit"
    assert all(name == system.name for name, system in SYSTEMS.items())


def test_build_predict_fn_oracle():
    assert build_predict_fn(SYSTEMS["oracle"]) is oracle_predict


def test_build_predict_fn_mlx_requires_model_path():
    with pytest.raises(ValueError, match="model_path"):
        build_predict_fn(System(name="broken", kind="mlx"))
