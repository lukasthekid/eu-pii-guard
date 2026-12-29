"""Classify exact-match errors of a benchmark run into results/<system>/<split>.errors.json.

Reads the git-ignored per-example predictions next to the results file and writes aggregates
only (no ai4privacy text), carrying over the results meta so the file maps to the same run.
"""

import argparse
import json
from pathlib import Path

from eu_pii_guard.data.build import file_sha256
from eu_pii_guard.evaluation.compare import load_reportable
from eu_pii_guard.evaluation.errors import analyze_records, check_same_run
from eu_pii_guard.evaluation.report import ERRORS_SUFFIX
from eu_pii_guard.io import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True)
    parser.add_argument("--split", default="valid")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--gold-dir", type=Path, default=Path("data/processed/gold"))
    args = parser.parse_args()

    system_dir = args.results_dir / args.system
    gold_path = args.gold_dir / f"{args.split}.jsonl"
    results = load_reportable(system_dir / f"{args.split}.json")
    records = read_jsonl(system_dir / f"{args.split}.predictions.jsonl")
    check_same_run(results, records, file_sha256(gold_path))
    texts = {d["uid"]: d["text"] for d in read_jsonl(gold_path)}

    out = system_dir / f"{args.split}{ERRORS_SUFFIX}"
    report = {"meta": results["meta"], "errors": analyze_records(records, texts)}
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}: {report['errors']['totals']}")


if __name__ == "__main__":
    main()
