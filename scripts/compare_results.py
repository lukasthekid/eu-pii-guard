"""Print markdown comparison tables for reportable results files."""

import argparse
from pathlib import Path

from eu_pii_guard.evaluation.compare import breakdown_table, load_reportable, summary_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    results = [load_reportable(path) for path in args.paths]
    print(summary_table(results))
    for prefix in ("lang:", "type:"):
        print()
        print(breakdown_table(results, prefix))


if __name__ == "__main__":
    main()
