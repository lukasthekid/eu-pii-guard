"""Run one text through an MLX model and print the aligned entities."""

import argparse
import json

from eu_pii_guard.infer.predict import mlx_generator, predict
from eu_pii_guard.infer.prompts import PROMPTS
from eu_pii_guard.infer.redact import redact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="example")
    args = parser.parse_args()

    prediction = predict(
        args.text, mlx_generator(args.model, args.adapter, args.max_tokens), PROMPTS[args.prompt]
    )
    g = prediction.generation
    print(
        json.dumps(
            {
                "entities": [
                    {
                        "type": s.type.value,
                        "text": args.text[s.start : s.end],
                        "start": s.start,
                        "end": s.end,
                    }
                    for s in prediction.spans
                ],
                "hallucinated": [t.value for t in prediction.hallucinated],
                "parse_failed": prediction.parse_failed,
                "truncated": prediction.truncated,
                "invalid_items": prediction.invalid_items,
                "duplicate_items": prediction.duplicate_items,
                "redacted": redact(args.text, prediction.spans),
                "raw": g.raw,
                "prompt_tokens": g.prompt_tokens,
                "generation_tokens": g.generation_tokens,
                "generation_tps": round(g.generation_tps, 1),
                "peak_memory_gb": round(g.peak_memory_gb, 2),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
