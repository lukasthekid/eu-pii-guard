"""Generate publishable markdown tables from results/."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from eu_pii_guard.evaluation.compare import _fmt, _header, _row, load_reportable, summary_table

SYSTEM_ORDER: tuple[str, ...] = (
    "oracle",
    "presidio",
    "zeroshot-eurollm-1.7b-4bit-example",
    "zeroshot-eurollm-1.7b-4bit-fewshot",
    "zeroshot-eurollm-1.7b-4bit-fewshot-prefill",
    "zeroshot-salamandra-2b-4bit-example",
    "zeroshot-salamandra-2b-4bit-fewshot",
    "zeroshot-salamandra-2b-4bit-fewshot-prefill",
    "qlora-r8-lr5e5-l16",
    "qlora-r16-lr5e5-l8",
    "qlora-r16-lr5e5-l16",
    "qlora-r16-lr1e4-l16",
    "qlora-best",
    "finetuned-bf16",
    "finetuned-8bit",
    "finetuned-4bit",
)


QUANT_SYSTEMS: tuple[str, ...] = (
    "finetuned-bf16",
    "finetuned-8bit",
    "finetuned-4bit",
    "qlora-best",
)


def _system_sort_key(result: dict) -> tuple[int, str]:
    name = result["meta"]["system"]
    try:
        return (SYSTEM_ORDER.index(name), name)
    except ValueError:
        return (len(SYSTEM_ORDER), name)


def load_results_by_split(results_dir: Path) -> dict[str, list[dict]]:
    """Load all reportable results JSON files grouped by split in deterministic order."""
    by_split: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(results_dir.glob("*/*.json")):
        result = load_reportable(path)
        by_split[result["meta"]["split"]].append(result)
    return {split: sorted(items, key=_system_sort_key) for split, items in sorted(by_split.items())}


def breakdown_with_support_table(results: Sequence[dict], prefix: str, mode: str = "exact") -> str:
    """Markdown table of per-language or per-type F1 with gold support counts."""
    if not results:
        return ""
    keys = [key for key in results[0]["metrics"][mode] if key.startswith(prefix)]
    label_header = "Language" if prefix == "lang:" else "Entity Type"
    columns = [label_header, "Support", *(r["meta"]["system"] for r in results)]
    lines = _header(columns)
    for key in keys:
        short_key = key.removeprefix(prefix)
        support = results[0]["metrics"][mode][key]["support"]
        cells = [
            short_key,
            str(support),
            *(_fmt(r["metrics"][mode][key]["f1"]) for r in results),
        ]
        lines.append(_row(cells))
    return "\n".join(lines)


def hard_negatives_table(results: Sequence[dict]) -> str:
    """Summary table for the hard-negative URL benchmark emphasizing false positives."""
    columns = (
        "System",
        "Exact F1",
        "Partial F1",
        "Exact P",
        "Exact R",
        "TP",
        "FP",
        "FN",
        "Median tok/s",
    )
    lines = _header(columns)
    for r in results:
        exact = r["metrics"]["exact"]["ALL"]
        partial = r["metrics"]["partial"]["ALL"]
        perf = r["perf"]
        lines.append(
            _row(
                [
                    r["meta"]["system"],
                    _fmt(exact["f1"]),
                    _fmt(partial["f1"]),
                    _fmt(exact["precision"]),
                    _fmt(exact["recall"]),
                    str(exact["tp"]),
                    str(exact["fp"]),
                    str(exact["fn"]),
                    _fmt(perf["median_generation_tps"], 1),
                ]
            )
        )
    return "\n".join(lines)


def quantization_table(by_split: dict[str, list[dict]]) -> str:
    """Side-by-side quantization comparison across test and test_synthetic."""
    test_map = {r["meta"]["system"]: r for r in by_split.get("test", [])}
    synth_map = {r["meta"]["system"]: r for r in by_split.get("test_synthetic", [])}
    columns = (
        "System",
        "Quantization",
        "Test Exact F1",
        "Test Partial F1",
        "Synth Exact F1",
        "Median tok/s",
        "Peak GB",
    )
    lines = _header(columns)
    for sys_name in QUANT_SYSTEMS:
        t = test_map.get(sys_name)
        s = synth_map.get(sys_name)
        if t is None:
            continue
        lines.append(
            _row(
                [
                    sys_name,
                    t["meta"].get("quantization") or "n/a",
                    _fmt(t["metrics"]["exact"]["ALL"]["f1"]),
                    _fmt(t["metrics"]["partial"]["ALL"]["f1"]),
                    _fmt(s["metrics"]["exact"]["ALL"]["f1"]) if s else "n/a",
                    _fmt(t["perf"]["median_generation_tps"], 1),
                    _fmt(t["perf"]["max_peak_memory_gb"], 2),
                ]
            )
        )
    return "\n".join(lines)


def build_report(by_split: dict[str, list[dict]], figure_rel_dir: str = "figures") -> str:
    """Build the full deterministic markdown report from grouped results."""
    sections: list[str] = [
        "# Benchmark Results",
        "",
        "Generated deterministically from committed `results/*/*.json` files via `scripts/make_report.py`.",
        "`n/a` denotes zero gold support or metrics not applicable to a non-generative baseline.",
        "",
        "## Figures",
        "",
        f"![Accuracy versus Presidio]({figure_rel_dir}/accuracy.png)",
        "",
        f"![False alarms on digit-heavy texts]({figure_rel_dir}/false_alarms.png)",
        "",
        f"![Accuracy by language]({figure_rel_dir}/languages.png)",
        "",
        f"![Deployment trade-off]({figure_rel_dir}/deployment.png)",
    ]

    if "test" in by_split:
        test_res = by_split["test"]
        n = test_res[0]["meta"]["n"]
        sections.extend(
            [
                "",
                f"## Main Test Split (`test`, n={n})",
                "",
                "### Overall",
                "",
                summary_table(test_res),
                "",
                "### Per-Language Exact F1",
                "",
                breakdown_with_support_table(test_res, "lang:"),
                "",
                "### Per-Entity-Type Exact F1",
                "",
                breakdown_with_support_table(test_res, "type:"),
            ]
        )

    if "test" in by_split and any(r["meta"]["system"] in QUANT_SYSTEMS for r in by_split["test"]):
        sections.extend(
            [
                "",
                "## Quantization Study",
                "",
                quantization_table(by_split),
            ]
        )

    if "test_synthetic" in by_split:
        synth_res = by_split["test_synthetic"]
        n = synth_res[0]["meta"]["n"]
        sections.extend(
            [
                "",
                f"## Synthetic Test Split (`test_synthetic`, n={n})",
                "",
                "### Overall",
                "",
                summary_table(synth_res),
                "",
                "### Per-Language Exact F1",
                "",
                breakdown_with_support_table(synth_res, "lang:"),
                "",
                "### Per-Entity-Type Exact F1",
                "",
                breakdown_with_support_table(synth_res, "type:"),
            ]
        )

    if "test_hard_negatives" in by_split:
        hn_res = by_split["test_hard_negatives"]
        n = hn_res[0]["meta"]["n"]
        sections.extend(
            [
                "",
                f"## Hard-Negative URL Benchmark (`test_hard_negatives`, n={n})",
                "",
                (
                    "Synthetic EU texts containing digit-heavy URLs and non-PII numeric IDs "
                    "(100 pure negatives, 100 mixed PII)."
                ),
                "",
                hard_negatives_table(hn_res),
            ]
        )

    if "valid" in by_split:
        valid_res = by_split["valid"]
        n = valid_res[0]["meta"]["n"]
        sections.extend(
            [
                "",
                f"## Validation Split (`valid`, n={n})",
                "",
                "Base-model selection and QLoRA hyperparameter sweep.",
                "",
                summary_table(valid_res),
            ]
        )

    return "\n".join(sections) + "\n"
