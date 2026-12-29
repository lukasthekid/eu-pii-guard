from pathlib import Path

import pytest

from eu_pii_guard.evaluation import systems
from eu_pii_guard.evaluation.systems import (
    SYSTEMS,
    System,
    build_predict_fn,
    oracle_predict,
    weights_sha256,
)
from eu_pii_guard.infer.predict import Generation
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


def test_registry_has_six_zero_shot_systems():
    from eu_pii_guard.infer.prompts import PROMPTS

    zero_shot = {name: s for name, s in SYSTEMS.items() if name.startswith("zeroshot-")}
    assert len(zero_shot) == 7
    for base, model_id in (
        ("salamandra-2b-4bit", "BSC-LT/salamandra-2b-instruct"),
        ("eurollm-1.7b-4bit", "utter-project/EuroLLM-1.7B-Instruct"),
    ):
        for prompt in PROMPTS:
            system = zero_shot[f"zeroshot-{base}-{prompt}"]
            assert system.kind == "mlx"
            assert system.model_id == model_id
            assert system.model_path == f"models/{base}"
            assert system.quantization == "4bit"
            assert system.prompt == prompt


def test_build_predict_fn_oracle():
    assert build_predict_fn(SYSTEMS["oracle"], Path(".")) is oracle_predict


def test_build_predict_fn_mlx_requires_model_path():
    with pytest.raises(ValueError, match="model_path"):
        build_predict_fn(System(name="broken", kind="mlx"), Path("."))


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


def test_build_predict_fn_loads_dirs_under_root(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        systems, "mlx_generator", lambda *args: calls.append(args) or (lambda _messages: None)
    )
    system = System(name="m", kind="mlx", model_path="models/m", adapter_path="adapters/a")
    build_predict_fn(system, tmp_path, max_tokens=7)
    assert calls == [(str(tmp_path / "models/m"), str(tmp_path / "adapters/a"), 7)]


def test_build_predict_fn_without_adapter(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        systems, "mlx_generator", lambda *args: calls.append(args) or (lambda _messages: None)
    )
    build_predict_fn(System(name="m", kind="mlx", model_path="models/m"), tmp_path)
    assert calls == [(str(tmp_path / "models/m"), None, 512)]


def test_build_predict_fn_passes_the_system_prompt(tmp_path, monkeypatch):
    prefills = []

    def generate(messages, prefill=""):
        prefills.append(prefill)
        return Generation("]}" if prefill else '{"entities": []}', 1, 1, 1.0, 1.0, "stop")

    monkeypatch.setattr(systems, "mlx_generator", lambda *args: generate)
    predict_fn = build_predict_fn(SYSTEMS["zeroshot-eurollm-1.7b-4bit-fewshot-prefill"], tmp_path)
    prediction = predict_fn(Example("u", "de", "Kein Personenbezug.", (), "valid"))
    assert prefills == ['{"entities": [']
    assert prediction.parse_failed is False


def test_weights_sha256_hashes_tokenizer_files(tmp_path):
    write_weights(tmp_path / "m", ["config.json", "model.safetensors", "tokenizer_config.json"])
    before = weights_sha256(tmp_path / "m")
    (tmp_path / "m" / "tokenizer_config.json").write_bytes(b"{}")
    assert weights_sha256(tmp_path / "m") != before


def test_rules_system_detects_structured_pii():
    system = SYSTEMS["rules"]
    assert system.kind == "rules"
    predict_fn = build_predict_fn(system, Path("."))
    example = Example("u", "de", "Mail: anna@example.de, Tel: +49 30 1234567.", (), "valid")
    pred = predict_fn(example)
    assert pred.spans == (Span(6, 21, T.EMAIL), Span(28, 42, T.PHONE))
    assert pred.hallucinated == ()
    assert pred.parse_failed is False
    assert pred.invalid_items == 0
    assert pred.duplicate_items == 0
    assert pred.generation.generation_tokens == 0


def test_hybrid_system_merges_rules_over_model_spans(tmp_path, monkeypatch):
    system = SYSTEMS["hybrid-qlora-best"]
    assert system.kind == "hybrid"
    assert system.model_path == "models/salamandra-2b-4bit"
    assert system.adapter_path == "adapters/best"

    raw = (
        '{"entities": ['
        '{"type": "PERSON", "text": "Anna Weber"},'
        '{"type": "CREDENTIAL", "text": "anna@example.de"},'
        '{"type": "PHONE", "text": "+49 999 0000000"}'
        "]}"
    )

    def generate(_messages, _prefill=""):
        return Generation(raw, 20, 15, 90.0, 2.3, "stop")

    monkeypatch.setattr(systems, "mlx_generator", lambda *args: generate)
    predict_fn = build_predict_fn(system, tmp_path)
    text = "Anna Weber, anna@example.de, +49 30 1234567"
    pred = predict_fn(Example("u", "de", text, (), "valid"))
    assert pred.spans == (
        Span(0, 10, T.PERSON),
        Span(12, 27, T.EMAIL),  # rule wins over model's CREDENTIAL
        Span(29, 43, T.PHONE),  # added by rule
    )
    assert pred.hallucinated == (T.PHONE,)
    assert pred.generation.generation_tps == 90.0


def test_gliner_system_registered_and_builds(monkeypatch):
    from eu_pii_guard.evaluation import gliner_baseline

    system = SYSTEMS["gliner"]
    assert system.kind == "gliner"
    assert system.model_id == gliner_baseline.GLINER_MODEL_ID
    assert system.model_revision == gliner_baseline.GLINER_REVISION
    assert system.threshold == gliner_baseline.GLINER_DEFAULT_THRESHOLD

    calls = []

    def fake_factory(**kwargs):
        calls.append(kwargs)
        return lambda ex: None

    monkeypatch.setattr(gliner_baseline, "gliner_predict_fn", fake_factory)
    build_predict_fn(system, Path("."))
    assert calls == [
        {
            "model_id": system.model_id,
            "revision": system.model_revision,
            "threshold": system.threshold,
        }
    ]
