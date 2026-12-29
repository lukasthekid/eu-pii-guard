"""Render a seeded sample of a gold split with gold spans marked, for manual label auditing."""

import argparse
from pathlib import Path

from eu_pii_guard.evaluation.audit import render_audit, sample_examples
from eu_pii_guard.io import read_jsonl
from eu_pii_guard.schema import Example


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=16)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/gold"))
    parser.add_argument("--out", type=Path, default=Path("results/scratch/label-audit.md"))
    args = parser.parse_args()

    examples = [Example.from_dict(d) for d in read_jsonl(args.data_dir / f"{args.split}.jsonl")]
    sample = sample_examples(examples, args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_audit(sample, args.seed, args.split), encoding="utf-8")
    print(f"wrote {len(sample)} examples to {args.out}")


if __name__ == "__main__":
    main()
