"""Report p50/p95/p99.5/max chat-formatted token lengths per split."""

import argparse
import json
import math
from pathlib import Path

from eu_pii_guard.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "valid", "test")


def percentile(ordered: list[int], q: float) -> int:
    return ordered[math.ceil(q * len(ordered)) - 1]


def summarize_lengths(lengths: list[int], max_seq_length: int | None = None) -> dict:
    ordered = sorted(lengths)
    summary = {
        "n": len(ordered),
        "p50": percentile(ordered, 0.50),
        "p95": percentile(ordered, 0.95),
        "p995": percentile(ordered, 0.995),
        "max": ordered[-1],
    }
    if max_seq_length is not None:
        over = sum(1 for length in ordered if length > max_seq_length)
        summary["over_limit"] = over
        summary["covered_pct"] = round(100.0 * (len(ordered) - over) / len(ordered), 2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(ROOT / "models" / "salamandra-2b-4bit"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--max-seq-length", type=int)
    args = parser.parse_args()

    from mlx_lm import load

    _, tokenizer = load(args.model)
    report = {}
    for split in SPLITS:
        records = read_jsonl(args.data_dir / f"{split}.jsonl")
        lengths = [
            len(tokenizer.apply_chat_template(r["messages"], add_generation_prompt=False))
            for r in records
        ]
        report[split] = summarize_lengths(lengths, args.max_seq_length)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
