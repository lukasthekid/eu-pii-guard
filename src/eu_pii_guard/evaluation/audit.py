import random
from collections.abc import Sequence

from eu_pii_guard.infer.highlight import spans_to_highlighted
from eu_pii_guard.schema import Example

CHECKLIST = ("missing PII", "wrong type", "wrong boundaries")


def sample_examples(examples: Sequence[Example], n: int, seed: int) -> list[Example]:
    chosen = random.Random(seed).sample(list(examples), min(n, len(examples)))
    return sorted(chosen, key=lambda e: e.uid)


def render_example(number: int, example: Example) -> str:
    marked = "".join(
        segment if label is None else f"⟦{segment}|{label}⟧"
        for segment, label in spans_to_highlighted(example.text, example.spans)
    )
    checks = "\n".join(f"- [ ] {item}:" for item in CHECKLIST)
    return f"## {number}. {example.uid} ({example.language})\n\n{marked}\n\n{checks}\n"


def render_audit(examples: Sequence[Example], seed: int, split: str) -> str:
    header = (
        f"# Label audit sheet: split `{split}`, seed {seed}, n = {len(examples)}\n\n"
        "Gold spans are marked ⟦text|TYPE⟧. Contains ai4privacy text: never commit.\n"
    )
    body = "\n".join(render_example(i, e) for i, e in enumerate(examples, start=1))
    return f"{header}\n{body}"
