import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("token_audit", ROOT / "scripts" / "token_audit.py")
assert SPEC and SPEC.loader
token_audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(token_audit)


def test_summarize_lengths_without_limit():
    summary = token_audit.summarize_lengths(list(range(1, 101)))
    assert summary == {"n": 100, "p50": 50, "p95": 95, "p995": 100, "max": 100}


def test_summarize_lengths_with_limit():
    summary = token_audit.summarize_lengths([10, 20, 30, 40], max_seq_length=25)
    assert summary["over_limit"] == 2
    assert summary["covered_pct"] == 50.0
