import io
import json
from pathlib import Path

from eu_pii_guard.cli import DEFAULT_ADAPTER, DEFAULT_MODEL, run
from eu_pii_guard.infer.predict import Generation


def _make_fake_factory(entities_json: str, calls: list[tuple[str, str | None, int]]):
    def factory(model: str, adapter: str | None, max_tokens: int):
        calls.append((model, adapter, max_tokens))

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
    calls: list[tuple[str, str | None, int]] = []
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
    assert calls == [(DEFAULT_MODEL, DEFAULT_ADAPTER, 512)]


def test_redact_stdin_json():
    calls: list[tuple[str, str | None, int]] = []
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
    calls: list[tuple[str, str | None, int]] = []
    factory = _make_fake_factory('[{"type": "EMAIL", "text": "info@example.eu"}]', calls)
    out = io.StringIO()
    code = run(
        ["redact", "--model", "models/finetuned-8bit", "--max-tokens", "256", str(sample)],
        stdout=out,
        generator_factory=factory,
    )
    assert code == 0
    assert out.getvalue() == "Email: [EMAIL]\n"
    assert calls == [("models/finetuned-8bit", None, 256)]


def test_redact_explicit_adapter_override():
    calls: list[tuple[str, str | None, int]] = []
    factory = _make_fake_factory("[]", calls)
    out = io.StringIO()
    code = run(
        ["redact", "--model", "models/custom", "--adapter", "adapters/custom"],
        stdin=io.StringIO("Keine PII hier."),
        stdout=out,
        generator_factory=factory,
    )
    assert code == 0
    assert out.getvalue() == "Keine PII hier.\n"
    assert calls == [("models/custom", "adapters/custom", 512)]
