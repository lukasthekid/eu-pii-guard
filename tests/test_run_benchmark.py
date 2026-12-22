import json
import subprocess
import sys
from pathlib import Path

from eu_pii_guard.io import write_jsonl
from eu_pii_guard.schema import EntityType, Example, Span

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_benchmark.py"), *args],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def write_gold(gold_dir: Path, split: str) -> None:
    examples = [
        Example("a", "de", "Max Muster wohnt hier.", (Span(0, 10, EntityType.PERSON),), "test"),
        Example("b", "fr", "Rien ici.", (), "test"),
    ]
    write_jsonl(gold_dir / f"{split}.jsonl", [e.to_dict() for e in examples])


def test_oracle_run_writes_results_and_predictions(tmp_path):
    write_gold(tmp_path / "gold", "valid")
    result = run(
        "--system",
        "oracle",
        "--split",
        "valid",
        "--gold-dir",
        str(tmp_path / "gold"),
        "--results-dir",
        str(tmp_path / "results"),
    )
    assert result.returncode == 0, result.stderr
    results = json.loads((tmp_path / "results" / "oracle" / "valid.json").read_text())
    meta = results["meta"]
    assert meta["schema_version"] == 1
    assert meta["system"] == "oracle"
    assert meta["split"] == "valid"
    assert meta["n"] == 2
    assert meta["limit"] is None
    assert len(meta["gold_sha256"]) == 64
    assert len(meta["git_sha"]) == 40
    assert isinstance(meta["git_dirty"], bool)
    assert set(meta) >= {
        "kind",
        "model_id",
        "model_path",
        "adapter_path",
        "quantization",
        "max_tokens",
        "mlx_lm",
        "timestamp",
    }
    assert results["metrics"]["exact"]["ALL"]["f1"] == 1.0
    assert results["errors"]["hallucinated_items"] == 0
    predictions = (tmp_path / "results" / "oracle" / "valid.predictions.jsonl").read_text()
    assert len(predictions.strip().splitlines()) == 2


def test_limit_runs_go_to_scratch(tmp_path):
    write_gold(tmp_path / "gold", "valid")
    result = run(
        "--system",
        "oracle",
        "--split",
        "valid",
        "--limit",
        "1",
        "--gold-dir",
        str(tmp_path / "gold"),
        "--results-dir",
        str(tmp_path / "results"),
    )
    assert result.returncode == 0, result.stderr
    results = json.loads(
        (tmp_path / "results" / "scratch" / "oracle" / "valid.limit1.json").read_text()
    )
    assert results["meta"]["n"] == 1
    assert results["meta"]["limit"] == 1
    assert not (tmp_path / "results" / "oracle").exists()


def test_unknown_system_fails(tmp_path):
    result = run("--system", "nope", "--split", "valid", "--gold-dir", str(tmp_path))
    assert result.returncode != 0
