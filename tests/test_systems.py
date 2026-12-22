import pytest

from eu_pii_guard.evaluation.systems import (
    SYSTEMS,
    System,
    build_predict_fn,
    oracle_predict,
    weights_sha256,
)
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


def write_weights(directory, names):
    directory.mkdir()
    for name in names:
        (directory / name).write_bytes(name.encode())


def test_weights_sha256_ignores_creation_order_and_unrelated_files(tmp_path):
    names = ["config.json", "b.safetensors", "a.safetensors"]
    write_weights(tmp_path / "one", names)
    write_weights(tmp_path / "two", [*reversed(names), "README.md"])
    digest = weights_sha256(tmp_path / "one")
    assert len(digest) == 64
    assert digest == weights_sha256(tmp_path / "two")


def test_weights_sha256_detects_changed_weights(tmp_path):
    write_weights(tmp_path / "m", ["config.json", "model.safetensors"])
    before = weights_sha256(tmp_path / "m")
    (tmp_path / "m" / "model.safetensors").write_bytes(b"changed")
    assert weights_sha256(tmp_path / "m") != before


def test_weights_sha256_reads_adapter_config(tmp_path):
    write_weights(tmp_path / "a", ["adapter_config.json", "adapters.safetensors"])
    before = weights_sha256(tmp_path / "a")
    (tmp_path / "a" / "adapter_config.json").write_bytes(b"{}")
    assert weights_sha256(tmp_path / "a") != before


def test_weights_sha256_requires_weights(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        weights_sha256(tmp_path / "empty")
