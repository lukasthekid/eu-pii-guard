from pathlib import Path

import pytest
from PIL import Image

from eu_pii_guard.evaluation.figures import Headlines, headlines, render_figures


def _result(system: str, split: str, f1: float, fp: int = 0, tps=None, mem=None, langs=None):
    exact = {"ALL": {"f1": f1, "fp": fp}}
    for lang, value in (langs or {}).items():
        exact[f"lang:{lang}"] = {"f1": value}
    return {
        "meta": {"system": system, "split": split},
        "metrics": {"exact": exact},
        "perf": {"median_generation_tps": tps, "max_peak_memory_gb": mem},
    }


LANGS_PRESIDIO = {"de": 0.2, "fr": 0.1, "it": 0.15, "es": 0.2}
LANGS_OURS = {"de": 0.5, "fr": 0.4, "it": 0.6, "es": 0.6}


def _by_split() -> dict[str, list[dict]]:
    return {
        "test": [
            _result("presidio", "test", 0.2, langs=LANGS_PRESIDIO),
            _result("zeroshot-salamandra-2b-4bit-fewshot", "test", 0.1, tps=90.0, mem=2.2),
            _result("qlora-best", "test", 0.6, tps=100.0, mem=2.3, langs=LANGS_OURS),
            _result("finetuned-bf16", "test", 0.61, tps=40.0, mem=5.0),
            _result("finetuned-8bit", "test", 0.6, tps=70.0, mem=3.0),
            _result("finetuned-4bit", "test", 0.5, tps=140.0, mem=2.0),
        ],
        "test_hard_negatives": [
            _result("presidio", "test_hard_negatives", 0.6, fp=200),
            _result("zeroshot-salamandra-2b-4bit-fewshot", "test_hard_negatives", 0.2, fp=180),
            _result("qlora-best", "test_hard_negatives", 0.8, fp=20),
        ],
    }


def test_headlines_are_computed_from_results():
    h = headlines(_by_split())
    assert h == Headlines(
        accuracy_ratio=pytest.approx(3.0),
        false_alarm_reduction=pytest.approx(0.9),
        language_ratio_min=pytest.approx(2.5),
        language_ratio_max=pytest.approx(4.0),
        speedup_vs_bf16=pytest.approx(2.5),
        f1_gap_vs_bf16=pytest.approx(0.01),
        merged_4bit_f1_drop=pytest.approx(0.1),
    )


def test_render_figures_writes_four_linkedin_portrait_pngs(tmp_path: Path):
    paths = render_figures(_by_split(), tmp_path)
    assert [p.name for p in paths] == [
        "accuracy.png",
        "false_alarms.png",
        "languages.png",
        "deployment.png",
    ]
    for path in paths:
        with Image.open(path) as image:
            assert image.size == (1200, 1500)
