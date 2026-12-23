"""Offline CLI for redacting GDPR personal data with eu-pii-guard."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from eu_pii_guard.infer.predict import GenerateFn, mlx_generator, predict
from eu_pii_guard.infer.redact import redact

DEFAULT_MODEL = "models/salamandra-2b-4bit"
DEFAULT_ADAPTER = "adapters/best"

GeneratorFactory = Callable[[str, str | None, int], GenerateFn]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eu-pii-guard",
        description="Offline GDPR PII redaction powered by a local EU LLM.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    redact_parser = subparsers.add_parser(
        "redact",
        help="Redact PII from stdin or a text file.",
    )
    redact_parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="Optional input file path (reads from stdin when omitted).",
    )
    redact_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Path to local MLX model directory (default: {DEFAULT_MODEL}).",
    )
    redact_parser.add_argument(
        "--adapter",
        default=None,
        help=(
            f"Path to local LoRA adapter directory "
            f"(defaults to {DEFAULT_ADAPTER} when using the default model; pass '' to disable)."
        ),
    )
    redact_parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate (default: 512).",
    )
    redact_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output detected spans and redacted text as JSON.",
    )
    return parser


def _resolve_adapter(model: str, adapter: str | None) -> str | None:
    if adapter is not None:
        return adapter or None
    return DEFAULT_ADAPTER if model == DEFAULT_MODEL else None


def run(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    generator_factory: GeneratorFactory = mlx_generator,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout

    if args.command == "redact":
        text = args.file.read_text(encoding="utf-8") if args.file else in_stream.read()
        adapter = _resolve_adapter(args.model, args.adapter)
        generate = generator_factory(args.model, adapter, args.max_tokens)
        prediction = predict(text, generate)
        redacted_text = redact(text, prediction.spans)

        if args.as_json:
            payload = {
                "redacted": redacted_text,
                "spans": [
                    {
                        "type": span.type.value,
                        "text": text[span.start : span.end],
                        "start": span.start,
                        "end": span.end,
                    }
                    for span in prediction.spans
                ],
            }
            out_stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        else:
            out_stream.write(redacted_text)
            if redacted_text and not redacted_text.endswith("\n"):
                out_stream.write("\n")
        return 0

    return 1


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
