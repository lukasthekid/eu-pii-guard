import json

import pytest

from eu_pii_guard.evaluation.compare import breakdown_table, load_reportable, summary_table
from eu_pii_guard.evaluation.runner import score_records


def record(language, gold, pred, hallucinated=(), parse_failed=False, tps=50.0):
    return {
        "uid": "u",
        "language": language,
        "gold": gold,
        "pred": pred,
        "hallucinated": list(hallucinated),
        "parse_failed": parse_failed,
        "truncated": False,
        "invalid_items": 0,
        "duplicate_items": 0,
        "raw": "",
        "prompt_tokens": 100,
        "generation_tokens": 10,
        "generation_tps": tps,
        "peak_memory_gb": 1.5,
        "latency_s": 0.2,
    }


PERSON = {"start": 0, "end": 3, "type": "PERSON"}


def results(system, prompt, records, dirty=False, limit=None):
    return {
        "meta": {"system": system, "prompt": prompt, "git_dirty": dirty, "limit": limit},
        **score_records(records),
    }


GOOD = results("zeroshot-a-fewshot", "fewshot", [record("de", [PERSON], [PERSON])])
BAD = results(
    "zeroshot-b-example",
    "example",
    [record("fr", [PERSON], [], hallucinated=["EMAIL"], parse_failed=True, tps=80.0)],
)


def test_load_reportable_accepts_clean_full_runs(tmp_path):
    path = tmp_path / "valid.json"
    path.write_text(json.dumps(GOOD))
    assert load_reportable(path)["meta"]["system"] == "zeroshot-a-fewshot"


@pytest.mark.parametrize("dirty,limit", [(True, None), (False, 10)])
def test_load_reportable_refuses_dirty_or_limited_runs(tmp_path, dirty, limit):
    path = tmp_path / "valid.json"
    path.write_text(json.dumps(results("s", "example", [], dirty=dirty, limit=limit)))
    with pytest.raises(ValueError, match="valid.json"):
        load_reportable(path)


def test_summary_table_rows_and_values():
    table = summary_table([GOOD, BAD]).splitlines()
    assert table[0].startswith("| System | Prompt | Exact F1 | Partial F1 |")
    assert table[1].startswith("|---")
    assert table[2].startswith("| zeroshot-a-fewshot | fewshot | 1.000 | 1.000 |")
    assert table[3].startswith("| zeroshot-b-example | example | 0.000 | 0.000 |")
    assert "| 1.000 | 1 |" in table[3]  # parse-failure rate, hallucinated items


def test_breakdown_table_uses_na_for_zero_support():
    table = breakdown_table([GOOD, BAD], "lang:")
    lines = table.splitlines()
    assert lines[0] == "| Key | zeroshot-a-fewshot | zeroshot-b-example |"
    assert "| lang:de | 1.000 | n/a |" in lines
    assert "| lang:fr | n/a | 0.000 |" in lines
    assert "| lang:it | n/a | n/a |" in lines
