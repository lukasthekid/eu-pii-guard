"""Prepare the 50-example overfit subset and verify exact reproduction after training."""

import argparse
import json
from pathlib import Path

from eu_pii_guard.data.chat_format import target_json
from eu_pii_guard.infer.predict import mlx_generator, predict
from eu_pii_guard.io import read_jsonl, write_jsonl
from eu_pii_guard.schema import Example

ROOT = Path(__file__).resolve().parents[1]


def prepare(n: int) -> None:
    src = ROOT / "data" / "processed" / "train.jsonl"
    records = read_jsonl(src)[:n]
    out_dir = ROOT / "data" / "overfit"
    write_jsonl(out_dir / "train.jsonl", records)
    write_jsonl(out_dir / "valid.jsonl", records)
    print(f"wrote {len(records)} records to {out_dir}")


def evaluate(n: int, model: str, adapter: str) -> None:
    gold_path = ROOT / "data" / "processed" / "gold" / "train.jsonl"
    examples = [Example.from_dict(d) for d in read_jsonl(gold_path)][:n]
    generate = mlx_generator(model, adapter, max_tokens=512)
    exact_json = 0
    exact_spans = 0
    mismatches = []
    for example in examples:
        pred = predict(example.text, generate)
        expected = target_json(example)
        if pred.generation.raw.strip() == expected:
            exact_json += 1
        else:
            mismatches.append((example.uid, expected[:100], pred.generation.raw[:100]))
        if pred.spans == example.spans and not pred.hallucinated and not pred.parse_failed:
            exact_spans += 1
    summary = {
        "n": n,
        "exact_json": exact_json,
        "exact_json_pct": round(100.0 * exact_json / n, 2),
        "exact_spans": exact_spans,
        "exact_spans_pct": round(100.0 * exact_spans / n, 2),
    }
    print(json.dumps(summary, indent=2))
    for uid, exp, got in mismatches[:5]:
        print(f"  mismatch {uid}: expected={exp!r} got={got!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--n", type=int, default=50)
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--n", type=int, default=50)
    p_eval.add_argument("--model", default=str(ROOT / "models" / "salamandra-2b-4bit"))
    p_eval.add_argument("--adapter", default=str(ROOT / "adapters" / "overfit"))
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.n)
    else:
        evaluate(args.n, args.model, args.adapter)


if __name__ == "__main__":
    main()
