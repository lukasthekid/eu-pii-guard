"""Score a registered system on a gold split and write results/<system>/<split>.json.

Only clean, unlimited runs land on the canonical path; limited or dirty runs go to
results/scratch/<system>/ and are never reported.
"""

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
from eu_pii_guard.evaluation.systems import SYSTEMS, System, build_predict_fn, weights_sha256
from eu_pii_guard.io import read_jsonl, write_jsonl
from eu_pii_guard.schema import Example

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
SPLITS = ("valid", "test", "test_synthetic", "test_hard_negatives")
HELD_OUT_SPLITS = ("test", "test_synthetic", "test_hard_negatives")


def git_state(root: Path) -> tuple[str, bool]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=root
        ).stdout

    sha = git("rev-parse", "HEAD").strip()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    return sha, dirty


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return number


def dirty_refusal(split: str, dirty: bool, allow_dirty: bool) -> str | None:
    if split in HELD_OUT_SPLITS and dirty and not allow_dirty:
        return f"refusing to score {split} with uncommitted changes (--allow-dirty)"
    return None


def output_location(
    results_dir: Path, system: str, split: str, limit: int | None, dirty: bool
) -> tuple[Path, str]:
    if limit is None and not dirty:
        return results_dir / system, split
    stem = split + (f".limit{limit}" if limit is not None else "") + (".dirty" if dirty else "")
    return results_dir / "scratch" / system, stem


def weights_meta(system: System, root: Path) -> dict:
    if system.kind not in ("mlx", "hybrid"):
        return {"model_sha256": None, "adapter_sha256": None, "decoding": None}
    adapter = system.adapter_path
    return {
        "model_sha256": weights_sha256(root / system.model_path),
        "adapter_sha256": weights_sha256(root / adapter) if adapter else None,
        "decoding": "greedy",
    }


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
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--gold-dir", type=Path, default=ROOT / "data" / "processed" / "gold")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    git_sha, git_dirty = git_state(ROOT)
    if refusal := dirty_refusal(args.split, git_dirty, args.allow_dirty):
        parser.error(refusal)

    gold_path = args.gold_dir / f"{args.split}.jsonl"
    examples = [Example.from_dict(d) for d in read_jsonl(gold_path)][: args.limit]
    system = SYSTEMS[args.system]
    weights = weights_meta(system, ROOT)
    scores, records = score_split(
        examples, build_predict_fn(system, ROOT, args.max_tokens), progress
    )

    meta = {
        "schema_version": SCHEMA_VERSION,
        "system": system.name,
        **{key: value for key, value in asdict(system).items() if key != "name"},
        **weights,
        "max_tokens": args.max_tokens,
        "split": args.split,
        "n": len(examples),
        "limit": args.limit,
        "gold_sha256": file_sha256(gold_path),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "mlx": package_version("mlx"),
        "mlx_lm": package_version("mlx-lm"),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out_dir, stem = output_location(
        args.results_dir, system.name, args.split, args.limit, git_dirty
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
