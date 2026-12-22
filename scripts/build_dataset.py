"""Build the processed train/valid/test datasets from ai4privacy and synthetic data."""

import argparse
import json
from collections import Counter
from pathlib import Path

from eu_pii_guard.data import ai4privacy
from eu_pii_guard.data.build import BuildConfig, build_splits, summarize, write_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=BuildConfig.seed)
    args = parser.parse_args()

    stats: Counter[str] = Counter()
    splits = build_splits(
        ai4privacy.iter_examples("train", stats),
        ai4privacy.iter_examples("validation", stats),
        BuildConfig(seed=args.seed),
    )
    write_splits(splits, args.out)
    print(json.dumps({"ai4privacy": dict(stats), "splits": summarize(splits)}, indent=2))


if __name__ == "__main__":
    main()
