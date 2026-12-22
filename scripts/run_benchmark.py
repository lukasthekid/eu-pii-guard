"""Score a registered system on a gold split and write results/<system>/<split>.json."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from eu_pii_guard.data.build import file_sha256
from eu_pii_guard.evaluation.runner import score_split
from eu_pii_guard.evaluation.systems import SYSTEMS, build_predict_fn
from eu_pii_guard.io import read_jsonl, write_jsonl
from eu_pii_guard.schema import Example

SCHEMA_VERSION = 1
SPLITS = ("valid", "test", "test_synthetic")
HELD_OUT_SPLITS = ("test", "test_synthetic")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def progress(done: int, total: int) -> None:
    if done % 25 == 0 or done == total:
        print(f"{done}/{total}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--gold-dir", type=Path, default=Path("data/processed/gold"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    git_sha = git("rev-parse", "HEAD").strip()
    git_dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    if args.split in HELD_OUT_SPLITS and git_dirty and not args.allow_dirty:
        parser.error(f"refusing to score {args.split} with uncommitted changes (--allow-dirty)")

    gold_path = args.gold_dir / f"{args.split}.jsonl"
    examples = [Example.from_dict(d) for d in read_jsonl(gold_path)][: args.limit]
    system = SYSTEMS[args.system]
    scores, records = score_split(examples, build_predict_fn(system, args.max_tokens), progress)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "system": system.name,
        **{key: value for key, value in asdict(system).items() if key != "name"},
        "max_tokens": args.max_tokens,
        "split": args.split,
        "n": len(examples),
        "limit": args.limit,
        "gold_sha256": file_sha256(gold_path),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "mlx_lm": package_version("mlx-lm"),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if args.limit is None:
        out_dir, stem = args.results_dir / system.name, args.split
    else:
        out_dir, stem = (
            args.results_dir / "scratch" / system.name,
            f"{args.split}.limit{args.limit}",
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{stem}.json"
    results_path.write_text(
        json.dumps({"meta": meta, **scores}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_jsonl(out_dir / f"{stem}.predictions.jsonl", records)

    overall = scores["metrics"]["exact"]["ALL"]
    print(
        f"{results_path}: exact F1 {overall['f1']} (P {overall['precision']}, "
        f"R {overall['recall']}), hallucinated {scores['errors']['hallucinated_items']}, "
        f"parse failures {scores['errors']['parse_failures']}"
    )


if __name__ == "__main__":
    main()
