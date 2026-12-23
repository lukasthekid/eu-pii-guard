"""Write data/processed/gold/test_hard_negatives.jsonl without touching frozen splits."""

from pathlib import Path

from eu_pii_guard.data.hard_negatives import generate_hard_negatives
from eu_pii_guard.io import write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    examples = generate_hard_negatives(n=200, seed=101)
    out_path = ROOT / "data" / "processed" / "gold" / "test_hard_negatives.jsonl"
    count = write_jsonl(out_path, (e.to_dict() for e in examples))
    print(f"wrote {count} examples to {out_path}")


if __name__ == "__main__":
    main()
