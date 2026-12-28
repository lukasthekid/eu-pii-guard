from pathlib import Path

from PIL import Image

from eu_pii_guard.evaluation.report import (
    breakdown_with_support_table,
    build_report,
    generate_figures,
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


def test_committed_results_build_deterministically():
    by_split = load_results_by_split(Path("results"))
    assert "test" in by_split
    assert build_report(by_split) == build_report(by_split)
