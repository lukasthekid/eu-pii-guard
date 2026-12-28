"""Consulting-style report figures: action titles, one highlight colour, direct labels."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

OURS = "qlora-best"
PRESIDIO = "presidio"
ZERO_SHOT = "zeroshot-salamandra-2b-4bit-fewshot"
DEPLOYMENTS = (
    ("finetuned-bf16", "Full precision (bf16)"),
    ("finetuned-8bit", "8-bit, merged"),
    ("finetuned-4bit", "4-bit, merged"),
    (OURS, "4-bit base + adapter"),
)
LANGUAGES = (("de", "German"), ("fr", "French"), ("it", "Italian"), ("es", "Spanish"))

HIGHLIGHT = "#0B3B75"
WARNING = "#B4413C"
GRAY = "#C9CED6"
TEXT = "#111827"
MUTED = "#6B7280"
RULE = "#D1D5DB"

WIDTH_IN, HEIGHT_IN, DPI = 8.0, 10.0, 150
LEFT = 0.07
REPO = "github.com/lukasthekid/eu-pii-guard"

SOURCE_TEST = (
    "Source: eu-pii-guard benchmark; 1,000 held-out texts from ai4privacy/pii-masking-400k. "
    "Exact match: entity type and character span both correct. Fine-tuned model: "
    "Salamandra-2B-Instruct with QLoRA, served as 4-bit base + LoRA adapter."
)
SOURCE_HARD = (
    "Source: eu-pii-guard benchmark; 200 synthetic texts (50 per language) with digit-heavy "
    "URLs and non-personal IDs. False alarm: a predicted entity that matches no labelled one."
)
SOURCE_DEPLOY = (
    "Source: eu-pii-guard benchmark on an Apple M1 Pro (16 GB) with Apple MLX, greedy decoding, "
    "1,000 test texts. Speed: median generated tokens per second. Memory: peak during inference."
)


@dataclass(frozen=True)
class Headlines:
    accuracy_ratio: float
    false_alarm_reduction: float
    language_ratio_min: float
    language_ratio_max: float
    speedup_vs_bf16: float
    f1_gap_vs_bf16: float
    merged_4bit_f1_drop: float


def _index(results: list[dict]) -> dict[str, dict]:
    return {r["meta"]["system"]: r for r in results}


def _f1(result: dict, key: str = "ALL") -> float:
    return result["metrics"]["exact"][key]["f1"]


def headlines(by_split: dict[str, list[dict]]) -> Headlines:
    test = _index(by_split["test"])
    hard = _index(by_split["test_hard_negatives"])
    ours, presidio, bf16 = test[OURS], test[PRESIDIO], test["finetuned-bf16"]
    ratios = [_f1(ours, f"lang:{code}") / _f1(presidio, f"lang:{code}") for code, _ in LANGUAGES]
    return Headlines(
        accuracy_ratio=_f1(ours) / _f1(presidio),
        false_alarm_reduction=1
        - hard[OURS]["metrics"]["exact"]["ALL"]["fp"]
        / hard[PRESIDIO]["metrics"]["exact"]["ALL"]["fp"],
        language_ratio_min=min(ratios),
        language_ratio_max=max(ratios),
        speedup_vs_bf16=ours["perf"]["median_generation_tps"]
        / bf16["perf"]["median_generation_tps"],
        f1_gap_vs_bf16=_f1(bf16) - _f1(ours),
        merged_4bit_f1_drop=_f1(ours) - _f1(test["finetuned-4bit"]),
    )


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "text.color": TEXT,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _frame(kicker: str, title: str, subtitle: str, source: str) -> tuple[Figure, float]:
    """Draw kicker, action title, subtitle and footer; return the figure and the content top."""
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=DPI)
    fig.text(LEFT, 0.955, kicker.upper(), fontsize=10, weight="bold", color=HIGHLIGHT)
    title = textwrap.fill(title, 34)
    fig.text(LEFT, 0.935, title, fontsize=23, weight="bold", va="top", linespacing=1.18)
    y = 0.935 - (title.count("\n") + 1) * 0.0385 - 0.022
    subtitle = textwrap.fill(subtitle, 64)
    fig.text(LEFT, y, subtitle, fontsize=12.5, color=MUTED, va="top", linespacing=1.3)
    y -= (subtitle.count("\n") + 1) * 0.024
    fig.add_artist(Line2D([LEFT, 1 - LEFT], [0.098, 0.098], color=RULE, lw=0.8))
    fig.text(
        LEFT, 0.085, textwrap.fill(source, 118), fontsize=8, color=MUTED, va="top", linespacing=1.35
    )
    fig.text(1 - LEFT, 0.024, REPO, fontsize=8, color=MUTED, ha="right")
    return fig, y - 0.04


def _labelled_bars(
    ax, rows: list[tuple[str, float, bool]], fmt, xmax: float, colors: list[str] | None = None
) -> None:
    """Horizontal bars, top to bottom, with the category label above each bar."""
    n = len(rows)
    for i, (label, value, highlight) in enumerate(rows):
        y = n - 1 - i
        color = colors[i] if colors else (HIGHLIGHT if highlight else GRAY)
        ax.barh(y, value, height=0.42, color=color)
        ax.text(
            0,
            y + 0.33,
            label,
            fontsize=13.5,
            weight="bold" if highlight else "normal",
            va="bottom",
        )
        ax.text(
            value + xmax * 0.015,
            y,
            fmt(value),
            fontsize=16,
            weight="bold",
            va="center",
            color=HIGHLIGHT if highlight else TEXT,
        )
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.5, n - 0.1)
    ax.set_axis_off()


def _callout(ax, big: str, caption: str) -> None:
    ax.text(
        1.0,
        1.0,
        big,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=44,
        weight="bold",
        color=HIGHLIGHT,
    )
    ax.text(
        1.0,
        0.86,
        textwrap.fill(caption, 26),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=12,
        color=MUTED,
        linespacing=1.3,
    )


def _save(fig: Figure, path: Path) -> Path:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _accuracy(by_split: dict[str, list[dict]], h: Headlines, path: Path) -> Path:
    test = _index(by_split["test"])
    fig, top = _frame(
        "eu-pii-guard · 1 of 4 · Accuracy",
        f"A fine-tuned 2B European model finds personal data {h.accuracy_ratio:.1f}x more "
        "accurately than Microsoft Presidio",
        "Exact-match F1 on 1,000 held-out texts in German, French, Italian and Spanish "
        "(higher is better)",
        SOURCE_TEST,
    )
    ax = fig.add_axes((LEFT, 0.17, 1 - 2 * LEFT, top - 0.17))
    rows = [
        ("Salamandra-2B, fine-tuned (ours)", _f1(test[OURS]), True),
        ("Microsoft Presidio (rules + NER)", _f1(test[PRESIDIO]), False),
        ("Salamandra-2B, zero-shot", _f1(test[ZERO_SHOT]), False),
    ]
    _labelled_bars(ax, rows, lambda v: f"{v:.2f}", max(v for _, v, _ in rows) * 1.75)
    _callout(ax, f"{h.accuracy_ratio:.1f}x", "Presidio's F1 score")
    return _save(fig, path)


def _false_alarms(by_split: dict[str, list[dict]], h: Headlines, path: Path) -> Path:
    hard = _index(by_split["test_hard_negatives"])
    fig, top = _frame(
        "eu-pii-guard · 2 of 4 · False alarms",
        f"The fine-tuned model raises {h.false_alarm_reduction:.0%} fewer false alarms on "
        "texts full of IDs and URLs",
        "False positives on 200 synthetic texts packed with order IDs, ticket numbers and "
        "tracking URLs; half contain no personal data (lower is better)",
        SOURCE_HARD,
    )
    ax = fig.add_axes((LEFT, 0.17, 1 - 2 * LEFT, top - 0.17))
    rows = [
        ("Salamandra-2B, zero-shot", hard[ZERO_SHOT], False),
        ("Microsoft Presidio (rules + NER)", hard[PRESIDIO], False),
        ("Salamandra-2B, fine-tuned (ours)", hard[OURS], True),
    ]
    rows = [(label, r["metrics"]["exact"]["ALL"]["fp"], hi) for label, r, hi in rows]
    _labelled_bars(ax, rows, lambda v: f"{v:.0f}", max(v for _, v, _ in rows) * 1.6)
    _callout(ax, f"–{h.false_alarm_reduction:.0%}", "false alarms vs. Presidio")
    return _save(fig, path)


def _languages(by_split: dict[str, list[dict]], h: Headlines, path: Path) -> Path:
    test = _index(by_split["test"])
    fig, top = _frame(
        "eu-pii-guard · 3 of 4 · Languages",
        f"The advantage holds in all four languages, at {h.language_ratio_min:.1f}x to "
        f"{h.language_ratio_max:.1f}x Presidio's accuracy",
        "Exact-match F1 per language on the 1,000-text test set",
        SOURCE_TEST,
    )
    width = 1 - 2 * LEFT - 0.17
    ax = fig.add_axes((LEFT + 0.17, 0.17, width, top - 0.21))
    label_offset = 0.17 / width
    n = len(LANGUAGES)
    for i, (code, name) in enumerate(LANGUAGES):
        y = n - 1 - i
        p, o = _f1(test[PRESIDIO], f"lang:{code}"), _f1(test[OURS], f"lang:{code}")
        ax.plot([p, o], [y, y], color=GRAY, lw=4, solid_capstyle="round", zorder=1)
        ax.scatter([p], [y], s=260, color="#8A93A0", zorder=2)
        ax.scatter([o], [y], s=260, color=HIGHLIGHT, zorder=2)
        ax.text(p - 0.025, y, f"{p:.2f}", ha="right", va="center", fontsize=13, color=MUTED)
        ax.text(
            o + 0.025,
            y,
            f"{o:.2f}",
            ha="left",
            va="center",
            fontsize=14,
            weight="bold",
            color=HIGHLIGHT,
        )
        ax.text(
            1.0,
            y,
            f"{o / p:.1f}x",
            ha="right",
            va="center",
            fontsize=16,
            weight="bold",
            color=HIGHLIGHT,
            transform=ax.get_yaxis_transform(),
        )
        ax.text(
            -label_offset,
            y,
            name,
            fontsize=14,
            weight="bold",
            va="center",
            transform=ax.get_yaxis_transform(),
        )
    first_p = _f1(test[PRESIDIO], f"lang:{LANGUAGES[0][0]}")
    first_o = _f1(test[OURS], f"lang:{LANGUAGES[0][0]}")
    ax.text(first_p, n - 1 + 0.42, "Presidio", ha="center", fontsize=11.5, color=MUTED)
    ax.text(
        first_o,
        n - 1 + 0.42,
        "Fine-tuned",
        ha="center",
        fontsize=11.5,
        color=HIGHLIGHT,
        weight="bold",
    )
    ax.text(
        1.0,
        n - 1 + 0.42,
        "Ours vs.\nPresidio",
        ha="right",
        fontsize=11.5,
        color=MUTED,
        transform=ax.get_yaxis_transform(),
        linespacing=1.2,
    )
    ax.set_xlim(0, 0.95)
    ax.set_ylim(-0.6, n - 0.2)
    ax.set_axis_off()
    return _save(fig, path)


def _deployment(by_split: dict[str, list[dict]], h: Headlines, path: Path) -> Path:
    test = _index(by_split["test"])
    fig, top = _frame(
        "eu-pii-guard · 4 of 4 · Deployment",
        f"Keeping the adapter separate runs {h.speedup_vs_bf16:.1f}x faster than full precision "
        "at near-identical accuracy",
        "Four ways to serve the same fine-tuned model on a 16 GB MacBook Pro; merging into 4-bit "
        f"is fastest but costs {h.merged_4bit_f1_drop:.2f} F1",
        SOURCE_DEPLOY,
    )
    rows = [(test[system], label, system == OURS) for system, label in DEPLOYMENTS]
    columns = (
        ("Exact F1", lambda r: _f1(r), lambda v: f"{v:.2f}"),
        ("Tokens / s", lambda r: r["perf"]["median_generation_tps"], lambda v: f"{v:.0f}"),
        ("Memory (GB)", lambda r: r["perf"]["max_peak_memory_gb"], lambda v: f"{v:.1f}"),
    )
    bottom, height = 0.2, top - 0.25
    label_width, gap = 0.27, 0.025
    col_width = (1 - 2 * LEFT - label_width - 2 * gap) / 3
    n = len(rows)
    for j, (header, value, fmt) in enumerate(columns):
        x0 = LEFT + label_width + j * (col_width + gap)
        ax = fig.add_axes((x0, bottom, col_width, height))
        values = [value(r) for r, _, _ in rows]
        xmax = max(values) * 1.45
        for i, ((_, label, ours), v) in enumerate(zip(rows, values, strict=True)):
            y = n - 1 - i
            color = HIGHLIGHT if ours else GRAY
            if j == 0 and label.startswith("4-bit, merged"):
                color = WARNING
            ax.barh(y, v, height=0.5, color=color)
            ax.text(
                v + xmax * 0.04,
                y,
                fmt(v),
                va="center",
                fontsize=13.5,
                weight="bold",
                color=HIGHLIGHT if ours else TEXT,
            )
        ax.text(0, n - 0.35, header, fontsize=12, weight="bold", color=MUTED)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, n - 0.1)
        ax.set_axis_off()
        if j == 0:
            for i, (_, label, ours) in enumerate(rows):
                y_fig = ax.transData.transform((0, n - 1 - i))[1] / (HEIGHT_IN * DPI)
                fig.text(
                    LEFT,
                    y_fig,
                    textwrap.fill(label, 15),
                    fontsize=13,
                    weight="bold" if ours else "normal",
                    va="center",
                    linespacing=1.15,
                    color=HIGHLIGHT if ours else TEXT,
                )
    return _save(fig, path)


def render_figures(by_split: dict[str, list[dict]], figures_dir: Path) -> list[Path]:
    _style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    h = headlines(by_split)
    return [
        _accuracy(by_split, h, figures_dir / "accuracy.png"),
        _false_alarms(by_split, h, figures_dir / "false_alarms.png"),
        _languages(by_split, h, figures_dir / "languages.png"),
        _deployment(by_split, h, figures_dir / "deployment.png"),
    ]
