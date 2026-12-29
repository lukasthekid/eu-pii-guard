"""Offline CLI for redacting GDPR personal data with redaktPII."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from redaktpii.infer.loading import BACKENDS, DEFAULT_REPOS, load_generator
from redaktpii.infer.predict import GenerateFn, predict, predict_hybrid
from redaktpii.infer.redact import redact

GeneratorFactory = Callable[[str | None, str | None, int, str | None], GenerateFn]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="redaktpii",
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
        default=None,
        help=(
            "Local model directory or Hugging Face repo id "
            f"(default: {DEFAULT_REPOS['mlx']} on Apple Silicon, "
            f"{DEFAULT_REPOS['transformers']} elsewhere)."
        ),
    )
    redact_parser.add_argument(
        "--adapter",
        default=None,
        help="Local LoRA adapter directory (MLX only; bundled adapters load automatically, "
        "pass '' to disable).",
    )
    redact_parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default=None,
        help="Inference backend (default: mlx on Apple Silicon, transformers elsewhere).",
    )
    redact_parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate (default: 512).",
    )
    redact_parser.add_argument(
        "--no-rules",
        action="store_true",
        help="Disable deterministic regex/checksum rules and run the LLM alone.",
    )
    redact_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output detected spans and redacted text as JSON.",
    )
    return parser


def run(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    generator_factory: GeneratorFactory = load_generator,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout

    if args.command == "redact":
        text = args.file.read_text(encoding="utf-8") if args.file else in_stream.read()
        generate = generator_factory(args.model, args.adapter, args.max_tokens, args.backend)
        prediction = predict(text, generate) if args.no_rules else predict_hybrid(text, generate)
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
