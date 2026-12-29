"""Regenerate docs/results.md and docs/figures/*.png deterministically from results/."""

from __future__ import annotations

import argparse
from pathlib import Path

from eu_pii_guard.evaluation.report import (
    build_report,
    generate_figures,
    load_error_reports,
    load_results_by_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("docs/results.md"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    by_split = load_results_by_split(args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rel_fig_dir = (
        args.figures_dir.name
        if args.figures_dir.parent == args.output.parent
        else str(args.figures_dir)
    )
    error_reports = load_error_reports(args.results_dir, "valid")
    markdown = build_report(by_split, figure_rel_dir=rel_fig_dir, error_reports=error_reports)
    args.output.write_text(markdown, encoding="utf-8")

    written = generate_figures(by_split, args.figures_dir)
    print(f"Wrote {args.output} and {len(written)} figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
