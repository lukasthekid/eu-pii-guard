import json
from pathlib import Path

from PIL import Image

from eu_pii_guard.evaluation.report import (
    SYSTEM_LABELS,
    breakdown_with_support_table,
    build_report,
    confusion_table,
    error_breakdown_table,
    error_totals_table,
    generate_figures,
    hybrid_per_type_table,
    load_error_reports,
    load_results_by_split,
)


def _fake_result(
    system: str, split: str = "test", f1: float = 0.55, tps: float = 40.0, mem: float = 2.0
) -> dict:
    return {
        "meta": {
            "system": system,
            "split": split,
            "n": 100,
            "prompt": "example",
            "quantization": "4bit",
            "git_dirty": False,
            "limit": None,
        },
        "metrics": {
            "exact": {
                "ALL": {
                    "precision": f1,
                    "recall": f1,
                    "f1": f1,
                    "tp": 10,
                    "fp": 2,
                    "fn": 2,
                    "support": 12,
                },
                "lang:de": {
                    "precision": f1,
                    "recall": f1,
                    "f1": f1,
                    "tp": 5,
                    "fp": 1,
                    "fn": 1,
                    "support": 6,
                },
                "lang:fr": {
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "support": 0,
                },
                "type:PERSON": {
                    "precision": f1,
                    "recall": f1,
                    "f1": f1,
                    "tp": 10,
                    "fp": 2,
                    "fn": 2,
                    "support": 12,
                },
                "type:IBAN": {
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "support": 0,
                },
            },
            "partial": {
                "ALL": {
                    "precision": f1 + 0.1,
                    "recall": f1 + 0.1,
                    "f1": f1 + 0.1,
                    "tp": 11,
                    "fp": 1,
                    "fn": 1,
                    "support": 12,
                },
            },
        },
        "errors": {"parse_failure_rate": 0.0, "hallucinated_items": 0, "invalid_items": 0},
        "perf": {"median_generation_tps": tps, "max_peak_memory_gb": mem},
    }


def test_breakdown_with_support_formats_na_and_support():
    results = [_fake_result("presidio", f1=0.4), _fake_result("qlora-best", f1=0.6)]
    table = breakdown_with_support_table(results, "type:")
    assert "| Entity Type | Support | presidio | qlora-best |" in table
    assert "| PERSON | 12 | 0.400 | 0.600 |" in table
    assert "| IBAN | 0 | n/a | n/a |" in table


def test_build_report_is_deterministic():
    by_split = {
        "test": [
            _fake_result("oracle", f1=0.999),
            _fake_result("presidio", f1=0.33),
            _fake_result("qlora-best", f1=0.56),
            _fake_result("finetuned-bf16", f1=0.55, tps=22.0, mem=4.8),
        ],
        "test_hard_negatives": [
            _fake_result("presidio", split="test_hard_negatives", f1=0.30),
            _fake_result("qlora-best", split="test_hard_negatives", f1=0.80),
        ],
    }
    first = build_report(by_split)
    second = build_report(by_split)
    assert first == second
    assert "## Main Test Split (`test`, n=100)" in first
    assert "## Quantization Study" in first
    assert "## Hard-Negative URL Benchmark (`test_hard_negatives`, n=100)" in first
    assert "| fr | 0 |" in first


def test_generate_figures_creates_1200px_pngs(tmp_path: Path):
    by_split = {
        "test": [
            _fake_result("oracle", f1=0.999),
            _fake_result("presidio", f1=0.33),
            _fake_result("qlora-best", f1=0.56, tps=50.0, mem=1.8),
            _fake_result("finetuned-bf16", f1=0.55, tps=22.0, mem=4.8),
        ]
    }
    paths = generate_figures(by_split, tmp_path)
    assert len(paths) == 3
    for path in paths:
        assert path.exists()
        with Image.open(path) as img:
            assert img.width == 1200


def _fake_errors(system: str) -> dict:
    row = {
        "missed": 3,
        "miscopied": 2,
        "boundary": 2,
        "wrong_type": 1,
        "wrong_type_and_boundary": 0,
        "spurious": 4,
        "hallucinated": 5,
    }
    return {
        "meta": _fake_result(system, split="valid")["meta"],
        "errors": {
            "totals": row,
            "by_type": {"PERSON": row},
            "by_language": {"de": row},
            "by_length": {"<100": {**row, "examples": 7, "gold": 11}},
            "confusion": {
                "PERSON": {"CREDENTIAL": 1, "NONE": 3, "PERSON": 9},
                "NONE": {"EMAIL": 4},
            },
        },
    }


def test_load_results_skips_error_files_and_loads_them_separately(tmp_path: Path):
    system_dir = tmp_path / "qlora-best"
    system_dir.mkdir()
    (system_dir / "valid.json").write_text(json.dumps(_fake_result("qlora-best", split="valid")))
    (system_dir / "valid.errors.json").write_text(json.dumps(_fake_errors("qlora-best")))
    assert [r["meta"]["system"] for r in load_results_by_split(tmp_path)["valid"]] == ["qlora-best"]
    reports = load_error_reports(tmp_path, "valid")
    assert [r["meta"]["system"] for r in reports] == ["qlora-best"]


def test_error_tables():
    reports = [_fake_errors("presidio"), _fake_errors("qlora-best")]
    totals = error_totals_table(reports)
    assert totals.splitlines()[0].startswith("| System | FN | FP | Missed | Miscopied |")
    assert "| qlora-best | 8 | 14 | 3 | 2 | 2 | 1 | 0 | 4 | 5 |" in totals
    by_type = error_breakdown_table(reports[1], "by_type", "Gold / predicted type")
    assert "| PERSON | 3 | 2 | 2 | 1 | 0 | 4 | 5 |" in by_type
    by_length = error_breakdown_table(reports[1], "by_length", "Text chars")
    assert by_length.splitlines()[0].startswith("| Text chars | Examples | Gold spans | Missed |")
    assert "| <100 | 7 | 11 | 3 |" in by_length
    confusion = confusion_table(reports[1])
    assert confusion.splitlines()[0] == "| Gold \\ Predicted | CREDENTIAL | EMAIL | PERSON | NONE |"
    assert "| PERSON | 1 | 0 | 9 | 3 |" in confusion
    assert "| NONE | 0 | 4 | 0 | 0 |" in confusion


def test_build_report_adds_error_analysis_section():
    by_split = {"valid": [_fake_result("qlora-best", split="valid")]}
    report = build_report(by_split, error_reports=[_fake_errors("qlora-best")])
    assert "## Error Analysis (`valid`)" in report
    assert "### Confusion Matrix: qlora-best" in report
    assert "## Error Analysis" not in build_report(by_split)


def test_hybrid_per_type_table_and_report_section():
    test_res = [
        _fake_result("rules", f1=0.25),
        _fake_result("qlora-best", f1=0.55),
        _fake_result("hybrid-qlora-best", f1=0.62),
    ]
    table = hybrid_per_type_table(test_res)
    assert (
        "| Entity Type | Support | rules P/R/F1 | qlora-best P/R/F1 | hybrid-qlora-best P/R/F1 |"
        in table
    )
    assert (
        "| PERSON | 12 | 0.250 / 0.250 / 0.250 | 0.550 / 0.550 / 0.550 | 0.620 / 0.620 / 0.620 |"
        in table
    )
    assert "| IBAN | 0 | n/a | n/a | n/a |" in table
    report = build_report({"test": test_res})
    assert "## Hybrid Rules + Model Study" in report


def test_build_report_adds_gliner_training_note_when_present():
    by_split = {"test": [_fake_result("gliner", f1=0.60, tps=None, mem=1.8)]}
    report = build_report(by_split)
    assert "urchade/synthetic-pii-ner-mistral-v1" in report
    assert "ai4privacy" in report


def test_committed_results_build_deterministically():
    by_split = load_results_by_split(Path("results"))
    assert "test" in by_split
    assert build_report(by_split) == build_report(by_split)


def test_committed_report_matches_generator():
    by_split = load_results_by_split(Path("results"))
    error_reports = load_error_reports(Path("results"), "valid")
    committed = Path("docs/results.md").read_text(encoding="utf-8")
    assert build_report(by_split, error_reports=error_reports) == committed


def test_every_committed_test_system_has_display_label():
    by_split = load_results_by_split(Path("results"))
    missing = [
        r["meta"]["system"] for r in by_split["test"] if r["meta"]["system"] not in SYSTEM_LABELS
    ]
    assert missing == []
