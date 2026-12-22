"""Build the processed train/valid/test datasets from ai4privacy and synthetic data."""

import argparse
import json
from collections import Counter
from pathlib import Path

from eu_pii_guard.data import ai4privacy
from eu_pii_guard.data.build import BuildConfig, build_manifest, build_splits, write_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=BuildConfig.seed)
    parser.add_argument("--manifest", type=Path, default=Path("docs/data-manifest.json"))
    args = parser.parse_args()

    stats: Counter[str] = Counter()
    splits = build_splits(
        ai4privacy.iter_examples("train", stats),
        ai4privacy.iter_examples("validation", stats),
        BuildConfig(seed=args.seed),
    )
    write_splits(splits, args.out)
    manifest = build_manifest(splits, stats, args.seed, args.out / "gold")
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
