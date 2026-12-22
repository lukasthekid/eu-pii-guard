import json
from collections.abc import Sequence
from pathlib import Path

SUMMARY_COLUMNS = (
    "System",
    "Prompt",
    "Exact F1",
    "Partial F1",
    "Exact P",
    "Exact R",
    "Parse-fail rate",
    "Hallucinated",
    "Invalid",
    "Median tok/s",
    "Peak GB",
)


def load_reportable(path: Path) -> dict:
    results = json.loads(path.read_text(encoding="utf-8"))
    meta = results["meta"]
    if meta["git_dirty"] or meta["limit"] is not None:
        raise ValueError(f"{path} is not reportable (dirty or limited run)")
    return results


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _header(columns: Sequence[str]) -> list[str]:
    return [_row(columns), "|" + "|".join(["---"] * len(columns)) + "|"]


def summary_table(results: Sequence[dict]) -> str:
    lines = _header(SUMMARY_COLUMNS)
    for r in results:
        exact, partial = r["metrics"]["exact"]["ALL"], r["metrics"]["partial"]["ALL"]
        errors, perf = r["errors"], r["perf"]
        lines.append(
            _row(
                [
                    r["meta"]["system"],
                    r["meta"].get("prompt", "n/a"),
                    _fmt(exact["f1"]),
                    _fmt(partial["f1"]),
                    _fmt(exact["precision"]),
                    _fmt(exact["recall"]),
                    _fmt(errors["parse_failure_rate"]),
                    str(errors["hallucinated_items"]),
                    str(errors["invalid_items"]),
                    _fmt(perf["median_generation_tps"], 1),
                    _fmt(perf["max_peak_memory_gb"], 2),
                ]
            )
        )
    return "\n".join(lines)


def breakdown_table(results: Sequence[dict], prefix: str, mode: str = "exact") -> str:
    keys = [key for key in results[0]["metrics"][mode] if key.startswith(prefix)]
    lines = _header(["Key", *(r["meta"]["system"] for r in results)])
    for key in keys:
        lines.append(_row([key, *(_fmt(r["metrics"][mode][key]["f1"]) for r in results)]))
    return "\n".join(lines)
