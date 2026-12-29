"""Generate publishable markdown tables and LinkedIn-ready figures from results/."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from redaktpii.evaluation.compare import _fmt, _header, _row, load_reportable, summary_table
from redaktpii.evaluation.errors import NONE, PAIRED

ERRORS_SUFFIX = ".errors.json"
ERROR_LABELS: dict[str, str] = {
    "missed": "Missed",
    "miscopied": "Miscopied",
    "boundary": "Boundary",
    "wrong_type": "Wrong type",
    "wrong_type_and_boundary": "Wrong type + boundary",
    "spurious": "Spurious",
    "hallucinated": "Hallucinated",
}

SYSTEM_ORDER: tuple[str, ...] = (
    "oracle",
    "presidio",
    "rules",
    "gliner",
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
    "hybrid-qlora-best",
    "finetuned-bf16",
    "finetuned-8bit",
    "finetuned-4bit",
)

SYSTEM_LABELS: dict[str, str] = {
    "oracle": "Oracle",
    "presidio": "Microsoft Presidio",
    "rules": "Rules\n(regex)",
    "gliner": "GLiNER\n(multi-PII)",
    "zeroshot-salamandra-2b-4bit-fewshot": "Salamandra-2B\n(zero-shot)",
    "zeroshot-mistral-7b-4bit": "Mistral-7B\n(zero-shot)",
    "qlora-best": "Salamandra-2B QLoRA\n(4-bit + LoRA)",
    "hybrid-qlora-best": "redaktPII\n(rules + QLoRA)",
    "finetuned-bf16": "Finetuned\n(bf16)",
    "finetuned-8bit": "Finetuned\n(8-bit)",
    "finetuned-4bit": "Finetuned\n(4-bit fused)",
}

HYBRID_SYSTEMS: tuple[str, ...] = (
    "rules",
    "qlora-best",
    "hybrid-qlora-best",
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
        if path.name.endswith(ERRORS_SUFFIX):
            continue
        result = load_reportable(path)
        by_split[result["meta"]["split"]].append(result)
    return {split: sorted(items, key=_system_sort_key) for split, items in sorted(by_split.items())}


def load_error_reports(results_dir: Path, split: str) -> list[dict]:
    """Load reportable `<system>/<split>.errors.json` files in system order."""
    reports = [load_reportable(p) for p in sorted(results_dir.glob(f"*/{split}{ERRORS_SUFFIX}"))]
    return sorted(reports, key=_system_sort_key)


def error_totals_table(reports: Sequence[dict]) -> str:
    """Per-system exact-match errors split by cause; FN and FP reconcile with the metrics."""
    lines = _header(["System", "FN", "FP", *ERROR_LABELS.values()])
    for report in reports:
        t = report["errors"]["totals"]
        paired = sum(t[c] for c in PAIRED)
        lines.append(
            _row(
                [
                    report["meta"]["system"],
                    str(t["missed"] + paired),
                    str(t["spurious"] + t["hallucinated"] + paired),
                    *(str(t[c]) for c in ERROR_LABELS),
                ]
            )
        )
    return "\n".join(lines)


def error_breakdown_table(report: dict, key: str, label: str) -> str:
    """One system's errors by type, language or length bucket."""
    rows = report["errors"][key]
    with_counts = key == "by_length"
    counts_header = ["Examples", "Gold spans"] if with_counts else []
    lines = _header([label, *counts_header, *ERROR_LABELS.values()])
    for name, row in rows.items():
        examples = [str(row["examples"]), str(row["gold"])] if with_counts else []
        lines.append(_row([name, *examples, *(str(row[c]) for c in ERROR_LABELS)]))
    return "\n".join(lines)


def confusion_table(report: dict) -> str:
    """Gold type (rows) vs predicted type (columns); NONE marks a missed or spurious side."""
    confusion = report["errors"]["confusion"]
    labels = sorted({*confusion, *(p for row in confusion.values() for p in row)} - {NONE})
    labels.append(NONE)
    lines = _header(["Gold \\ Predicted", *labels])
    for gold in labels:
        row = confusion.get(gold, {})
        lines.append(_row([gold, *(str(row.get(pred, 0)) for pred in labels)]))
    return "\n".join(lines)


def error_analysis_sections(reports: Sequence[dict]) -> list[str]:
    split = reports[0]["meta"]["split"]
    sections = [
        "",
        f"## Error Analysis (`{split}`)",
        "",
        (
            "Exact-match errors by cause (`scripts/analyze_errors.py`). Miscopied, boundary and "
            "wrong-type errors pair one gold span with one prediction, so each counts once as FN "
            "and once as FP. Miscopied = the model emitted a near-copy (similarity >= 0.8) of a "
            "same-type gold span that failed to align; missed = FN left without a prediction to "
            "pair with; spurious = aligned FP left without an unmatched overlapping gold span; "
            "hallucinated = text not found in the input. The by-type tables key missed and "
            "paired errors by gold type and spurious and hallucinated errors by predicted type, "
            "so their rows reconcile with per-type FN but not per-type FP."
        ),
        "",
        error_totals_table(reports),
    ]
    for report in reports:
        system = report["meta"]["system"]
        sections.extend(
            [
                "",
                f"### By Entity Type: {system}",
                "",
                error_breakdown_table(report, "by_type", "Gold / predicted type"),
                "",
                f"### By Language: {system}",
                "",
                error_breakdown_table(report, "by_language", "Language"),
                "",
                f"### By Text Length: {system}",
                "",
                error_breakdown_table(report, "by_length", "Text chars"),
                "",
                f"### Confusion Matrix: {system}",
                "",
                confusion_table(report),
            ]
        )
    return sections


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


def _fmt_prf(row: dict) -> str:
    p, r, f1 = row["precision"], row["recall"], row["f1"]
    if p is None and r is None and f1 is None:
        return "n/a"
    return f"{_fmt(p)} / {_fmt(r)} / {_fmt(f1)}"


def hybrid_per_type_table(results: Sequence[dict], mode: str = "exact") -> str:
    """Per-entity-type Exact P/R/F1 comparing rules, qlora-best, and hybrid-qlora-best."""
    by_name = {r["meta"]["system"]: r for r in results}
    present = [name for name in HYBRID_SYSTEMS if name in by_name]
    if not present:
        return ""
    ref = by_name[present[0]]
    keys = [k for k in ref["metrics"][mode] if k.startswith("type:")]
    lines = _header(["Entity Type", "Support", *(f"{name} P/R/F1" for name in present)])
    for key in keys:
        short = key.removeprefix("type:")
        support = ref["metrics"][mode][key]["support"]
        cells = [
            short,
            str(support),
            *(_fmt_prf(by_name[n]["metrics"][mode][key]) for n in present),
        ]
        lines.append(_row(cells))
    return "\n".join(lines)


def build_report(
    by_split: dict[str, list[dict]],
    figure_rel_dir: str = "figures",
    error_reports: Sequence[dict] = (),
) -> str:
    """Build the full deterministic markdown report from grouped results."""
    sections: list[str] = [
        "# Benchmark Results",
        "",
        "Generated deterministically from committed `results/*/*.json` files via `scripts/make_report.py`.",
        "`n/a` denotes zero gold support or metrics not applicable to a non-generative baseline.",
        "",
        "## Figures",
        "",
        f"![F1 by System on Test Set]({figure_rel_dir}/f1_by_system.png)",
        "",
        f"![Per-Language Exact F1 Heatmap]({figure_rel_dir}/lang_heatmap.png)",
        "",
        f"![Quantization Trade-off]({figure_rel_dir}/quantization_tradeoff.png)",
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
        gliner_res = next((r for r in test_res if r["meta"]["system"] == "gliner"), None)
        if gliner_res is not None:
            eps = gliner_res["perf"].get("examples_per_sec")
            eps_str = f"{eps:.1f} examples/sec" if eps is not None else "n/a"
            sections.extend(
                [
                    "",
                    (
                        "> **GLiNER note (`urchade/gliner_multi_pii-v1`, Apache-2.0):** "
                        "Fine-tuned from `urchade/gliner_multi-v2.1` on "
                        "`urchade/synthetic-pii-ner-mistral-v1` (synthetic Mistral data, not "
                        "`ai4privacy/pii-masking-400k`), so there is no direct ai4privacy test "
                        "contamination; `qlora-best` is in-domain on `test` whereas GLiNER is "
                        f"out-of-domain. Detection threshold (`{gliner_res['meta'].get('threshold')}`) "
                        f"was selected on `valid` only. Throughput on `test`: {eps_str}."
                    ),
                ]
            )

    if "test" in by_split and any(
        r["meta"]["system"] == "hybrid-qlora-best" for r in by_split["test"]
    ):
        sections.extend(
            [
                "",
                "## Hybrid Rules + Model Study",
                "",
                (
                    "Deterministic regex + checksum detectors (`EMAIL`, `IP_ADDRESS`, "
                    "`FINANCIAL_ACCOUNT`, URL-safe `PHONE`) unioned with `qlora-best`; "
                    "rule spans win on overlap."
                ),
                "",
                hybrid_per_type_table(by_split["test"]),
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

    if error_reports:
        sections.extend(error_analysis_sections(error_reports))

    return "\n".join(sections) + "\n"


def generate_figures(by_split: dict[str, list[dict]], figures_dir: Path) -> list[Path]:
    """Render 1200px-wide Mat-styled PNG figures into figures_dir."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    mat_cream = "#EDE6D0"
    mat_paper = "#F5EFE0"
    mat_dark = "#232E26"
    mat_dark_alt = "#2E3D30"
    mat_ink = "#1E2820"
    mat_ink_muted = "#556157"
    mat_accent = "#C07030"
    mat_accent_soft = "#D89A68"
    mat_sage_soft = "#97A89A"
    mat_border = "#C5BDA8"

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DM Sans", "DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 13.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelcolor": mat_ink,
            "axes.edgecolor": mat_border,
            "axes.linewidth": 0.9,
            "xtick.color": mat_ink_muted,
            "ytick.color": mat_ink,
            "text.color": mat_ink,
            "figure.facecolor": mat_cream,
            "axes.facecolor": mat_cream,
        }
    )

    written: list[Path] = []
    test_res = by_split.get("test", [])
    if not test_res:
        return written

    # 1. F1 by system (Exact & Partial) on test split — horizontal bars avoid label overlap
    oracle = next((r for r in test_res if r["meta"]["system"] == "oracle"), None)
    non_oracle = [r for r in test_res if r["meta"]["system"] != "oracle"]
    if non_oracle:
        ranked = sorted(
            non_oracle,
            key=lambda r: (
                r["metrics"]["exact"]["ALL"]["f1"] or 0.0,
                r["metrics"]["partial"]["ALL"]["f1"] or 0.0,
            ),
        )
        fig_height = max(5.6, 0.62 * len(ranked) + 1.55)
        fig, ax = plt.subplots(figsize=(10, fig_height), dpi=120)
        labels = [
            SYSTEM_LABELS.get(r["meta"]["system"], r["meta"]["system"]).replace("\n", " ")
            for r in ranked
        ]
        exact_f1 = [r["metrics"]["exact"]["ALL"]["f1"] or 0.0 for r in ranked]
        partial_f1 = [r["metrics"]["partial"]["ALL"]["f1"] or 0.0 for r in ranked]
        y = np.arange(len(labels))
        height = 0.36

        is_hero = [r["meta"]["system"] == "hybrid-qlora-best" for r in ranked]
        exact_colors = [mat_accent if h else mat_dark_alt for h in is_hero]
        partial_colors = [mat_accent_soft if h else mat_sage_soft for h in is_hero]

        b1 = ax.barh(y + height / 2, exact_f1, height, color=exact_colors, edgecolor="none")
        b2 = ax.barh(y - height / 2, partial_f1, height, color=partial_colors, edgecolor="none")

        for bars, is_exact in ((b1, True), (b2, False)):
            for bar, hero in zip(bars, is_hero):
                w = bar.get_width()
                txt_color = mat_accent if (hero and is_exact) else mat_ink
                ax.annotate(
                    f"{w:.3f}",
                    xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(6, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=9.2 if is_exact else 8.6,
                    fontweight="bold" if (is_exact or hero) else "normal",
                    color=txt_color if is_exact else mat_ink_muted,
                )

        legend_handles: list = [
            mpatches.Patch(color=mat_accent, label="redaktPII (Exact F1)"),
            mpatches.Patch(color=mat_dark_alt, label="Other systems (Exact F1)"),
            mpatches.Patch(color=mat_sage_soft, label="Partial F1"),
        ]
        if oracle is not None and oracle["metrics"]["exact"]["ALL"]["f1"] is not None:
            o_f1 = oracle["metrics"]["exact"]["ALL"]["f1"]
            line = ax.axvline(
                o_f1,
                color=mat_ink_muted,
                linestyle="--",
                linewidth=1.1,
                label=f"Oracle ceiling ({o_f1:.3f})",
            )
            legend_handles.append(line)

        ax.set_xlabel("Span-Level F1 Score", labelpad=8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        for tick, hero in zip(ax.get_yticklabels(), is_hero):
            if hero:
                tick.set_fontweight("bold")
                tick.set_color(mat_accent)
        ax.set_xlim(0, 1.09)
        ax.grid(axis="x", linestyle=":", color=mat_border, alpha=0.85)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            handles=legend_handles,
            frameon=False,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=2,
            fontsize=9.5,
        )
        fig.suptitle(
            "redaktPII leads local GDPR redaction across 1,000 European documents",
            fontsize=14,
            fontweight="bold",
            color=mat_ink,
            x=0.04,
            y=0.975,
            ha="left",
        )
        fig.text(
            0.04,
            0.935,
            "Held-out test split (DE / FR / IT / ES) | Exact & Partial span-level F1",
            fontsize=9.8,
            color=mat_ink_muted,
            ha="left",
        )
        fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.91))

        p1 = figures_dir / "f1_by_system.png"
        fig.savefig(p1, dpi=120, facecolor=mat_cream)
        plt.close(fig)
        written.append(p1)

    # 2. Per-language Exact F1 heatmap (sorted by mean Exact F1 descending)
    if non_oracle:
        lang_keys = [k for k in non_oracle[0]["metrics"]["exact"] if k.startswith("lang:")]
        ranked_hm = sorted(
            non_oracle,
            key=lambda r: float(
                np.mean([r["metrics"]["exact"][k]["f1"] or 0.0 for k in lang_keys])
            ),
            reverse=True,
        )
        matrix = np.array(
            [[r["metrics"]["exact"][k]["f1"] or 0.0 for k in lang_keys] for r in ranked_hm]
        )
        mat_cmap = LinearSegmentedColormap.from_list(
            "mat_forest",
            ["#E8E0C8", "#C8CEBC", "#7D9482", "#344738", "#1E2820"],
        )
        fig_height = max(5.6, 0.50 * len(ranked_hm) + 1.6)
        fig, ax = plt.subplots(figsize=(10, fig_height), dpi=120)
        im = ax.imshow(matrix, cmap=mat_cmap, vmin=0.0, vmax=0.78, aspect="auto")

        x_labels = [
            f"{k.removeprefix('lang:').upper()}\n(n={ranked_hm[0]['metrics']['exact'][k]['support']})"
            for k in lang_keys
        ]
        y_labels = [
            SYSTEM_LABELS.get(r["meta"]["system"], r["meta"]["system"]).replace("\n", " ")
            for r in ranked_hm
        ]
        ax.set_xticks(np.arange(len(lang_keys)))
        ax.set_xticklabels(x_labels, fontweight="bold", color=mat_ink)
        ax.set_yticks(np.arange(len(ranked_hm)))
        ax.set_yticklabels(y_labels)
        for idx, (tick, r) in enumerate(zip(ax.get_yticklabels(), ranked_hm)):
            if r["meta"]["system"] == "hybrid-qlora-best":
                tick.set_fontweight("bold")
                tick.set_color(mat_accent)
                ax.add_patch(
                    mpatches.Rectangle(
                        (-0.49, idx - 0.48),
                        len(lang_keys) - 0.02,
                        0.96,
                        fill=False,
                        edgecolor=mat_accent,
                        linewidth=2.2,
                        zorder=5,
                    )
                )

        ax.set_xticks(np.arange(-0.5, len(lang_keys), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ranked_hm), 1), minor=True)
        ax.grid(which="minor", color=mat_cream, linestyle="-", linewidth=2.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                text_color = "#F0E8D2" if val >= 0.45 else mat_ink
                ax.text(
                    j,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10.5,
                    fontweight="bold",
                )

        cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
        cbar.set_label("Exact F1", color=mat_ink)
        cbar.outline.set_edgecolor(mat_border)
        cbar.ax.tick_params(colors=mat_ink_muted)

        fig.suptitle(
            "Consistent accuracy across German, French, Italian, and Spanish",
            fontsize=14,
            fontweight="bold",
            color=mat_ink,
            x=0.04,
            y=0.97,
            ha="left",
        )
        fig.text(
            0.04,
            0.925,
            "Per-language Exact F1 on test split (sorted by mean F1; redaktPII highlighted)",
            fontsize=9.8,
            color=mat_ink_muted,
            ha="left",
        )
        fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.90))

        p2 = figures_dir / "lang_heatmap.png"
        fig.savefig(p2, dpi=120, facecolor=mat_cream)
        plt.close(fig)
        written.append(p2)

    # 3. Quantization trade-off (Exact F1 vs Median tok/s, bubble = Peak GB)
    quant_res = [r for r in test_res if r["meta"]["system"] in QUANT_SYSTEMS]
    if quant_res:
        fig, ax = plt.subplots(figsize=(10, 5.8), dpi=120)
        colors = {
            "finetuned-bf16": "#6A766D",
            "finetuned-8bit": mat_dark_alt,
            "finetuned-4bit": "#8B6E4E",
            "qlora-best": mat_accent,
        }
        offsets = {
            "finetuned-bf16": (-45, -62),
            "finetuned-8bit": (16, -74),
            "qlora-best": (22, 22),
            "finetuned-4bit": (-182, 28),
        }
        for r in quant_res:
            name = r["meta"]["system"]
            tps = r["perf"]["median_generation_tps"] or 0.0
            f1 = r["metrics"]["exact"]["ALL"]["f1"] or 0.0
            mem = r["perf"]["max_peak_memory_gb"] or 1.0
            is_best = name == "qlora-best"
            ax.scatter(
                tps,
                f1,
                s=mem * 220,
                color=colors.get(name, mat_dark),
                alpha=0.90,
                edgecolors=mat_ink,
                linewidth=1.6 if is_best else 1.1,
                zorder=4 if is_best else 3,
            )
            label = SYSTEM_LABELS.get(name, name).replace("\n", " ")
            dx, dy = offsets.get(name, (10, 10))
            ax.annotate(
                f"{label}\nF1 = {f1:.3f}  |  {tps:.1f} tok/s  |  {mem:.2f} GB",
                xy=(tps, f1),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9.2,
                fontweight="bold" if is_best else "normal",
                color=mat_accent if is_best else mat_ink,
                arrowprops={
                    "arrowstyle": "-",
                    "color": mat_accent if is_best else mat_ink_muted,
                    "lw": 1.2 if is_best else 1.0,
                },
                bbox={
                    "boxstyle": "square,pad=0.45",
                    "fc": mat_paper,
                    "ec": mat_accent if is_best else mat_border,
                    "lw": 1.2 if is_best else 0.9,
                    "alpha": 0.98,
                },
                zorder=5 if is_best else 4,
            )

        ax.set_xlabel("Median Generation Throughput (tokens / sec)", labelpad=8)
        ax.set_ylabel("Exact F1 (Test Split)", labelpad=8)
        ax.grid(True, linestyle=":", color=mat_border, alpha=0.85)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(x=0.22, y=0.26)
        fig.suptitle(
            "Don't fuse and re-quantize: 4-bit base + bf16 LoRA hits the Pareto frontier",
            fontsize=13.5,
            fontweight="bold",
            color=mat_ink,
            x=0.04,
            y=0.97,
            ha="left",
        )
        fig.text(
            0.04,
            0.922,
            "Apple Silicon (16 GB M1 Pro, MLX) | Bubble area proportional to peak RAM (GB)",
            fontsize=9.8,
            color=mat_ink_muted,
            ha="left",
        )
        fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.90))

        p3 = figures_dir / "quantization_tradeoff.png"
        fig.savefig(p3, dpi=120, facecolor=mat_cream)
        plt.close(fig)
        written.append(p3)

    return written
