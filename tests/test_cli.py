import io
import json
from pathlib import Path

from redaktpii.cli import run
from redaktpii.infer.predict import Generation


def _make_fake_factory(entities_json: str, calls: list[tuple]):
    def factory(model, adapter, max_tokens, backend):
        calls.append((model, adapter, max_tokens, backend))

        def generate(messages: list[dict[str, str]], prefill: str = "") -> Generation:
            return Generation(
                raw=f'{{"entities": {entities_json}}}',
                prompt_tokens=10,
                generation_tokens=5,
                generation_tps=50.0,
                peak_memory_gb=2.0,
                finish_reason="stop",
            )

        return generate

    return factory


def test_redact_stdin_plain_text():
    calls: list[tuple] = []
    factory = _make_fake_factory(
        '[{"type": "PERSON", "text": "Anna Weber"}, {"type": "EMAIL", "text": "anna@example.de"}]',
        calls,
    )
    out = io.StringIO()
    code = run(
        ["redact"],
        stdin=io.StringIO("Kontakt: Anna Weber (anna@example.de)\n"),
        stdout=out,
        generator_factory=factory,
    )
    assert code == 0
    assert out.getvalue() == "Kontakt: [PERSON] ([EMAIL])\n"
    assert calls == [(None, None, 512, None)]


def test_redact_stdin_json():
    calls: list[tuple] = []
    factory = _make_fake_factory('[{"type": "PERSON", "text": "Lukas"}]', calls)
    out = io.StringIO()
    code = run(
        ["redact", "--json"],
        stdin=io.StringIO("Hallo Lukas"),
        stdout=out,
        generator_factory=factory,
    )
    assert code == 0
    payload = json.loads(out.getvalue())
    assert payload["redacted"] == "Hallo [PERSON]"
    assert payload["spans"] == [{"type": "PERSON", "text": "Lukas", "start": 6, "end": 11}]


def test_redact_from_file_and_custom_model_without_adapter(tmp_path: Path):
    sample = tmp_path / "note.txt"
    sample.write_text("Email: info@example.eu\n", encoding="utf-8")
    calls: list[tuple] = []
    factory = _make_fake_factory('[{"type": "EMAIL", "text": "info@example.eu"}]', calls)
    out = io.StringIO()
    code = run(
        ["redact", "--model", "models/finetuned-8bit", "--max-tokens", "256", str(sample)],
        stdout=out,
        generator_factory=factory,
    )
    assert code == 0
    assert out.getvalue() == "Email: [EMAIL]\n"
    assert calls == [("models/finetuned-8bit", None, 256, None)]


def test_redact_explicit_adapter_override():
    calls: list[tuple] = []
    factory = _make_fake_factory("[]", calls)
    out = io.StringIO()
    code = run(
        ["redact", "--model", "models/custom", "--adapter", "adapters/custom", "--backend", "mlx"],
        stdin=io.StringIO("Keine PII hier."),
        stdout=out,
        generator_factory=factory,
    )
    assert code == 0
    assert out.getvalue() == "Keine PII hier.\n"
    assert calls == [("models/custom", "adapters/custom", 512, "mlx")]


def test_redact_merges_deterministic_rules_by_default():
    calls: list[tuple] = []
    # Model finds only PERSON and misses EMAIL + PHONE; hybrid rules catch them.
    factory = _make_fake_factory('[{"type": "PERSON", "text": "Anna Weber"}]', calls)
    out = io.StringIO()
    code = run(
        ["redact"],
        stdin=io.StringIO("Anna Weber, anna@example.de, +49 30 12345678\n"),
        stdout=out,
        generator_factory=factory,
    )
    assert code == 0
    assert out.getvalue() == "[PERSON], [EMAIL], [PHONE]\n"


def test_redact_no_rules_disables_hybrid_rules():
    calls: list[tuple] = []
    factory = _make_fake_factory('[{"type": "PERSON", "text": "Anna Weber"}]', calls)
    out = io.StringIO()
    code = run(
        ["redact", "--no-rules"],
        stdin=io.StringIO("Anna Weber, anna@example.de, +49 30 12345678\n"),
        stdout=out,
        generator_factory=factory,
    )
    assert code == 0
    assert out.getvalue() == "[PERSON], anna@example.de, +49 30 12345678\n"
