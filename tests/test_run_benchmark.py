import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from eu_pii_guard.io import write_jsonl
from eu_pii_guard.schema import EntityType, Example, Span

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "run_benchmark", ROOT / "scripts" / "run_benchmark.py"
)
run_benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_benchmark)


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
    _, dirty = run_benchmark.git_state(ROOT)
    out_dir, stem = run_benchmark.output_location(
        tmp_path / "results", "oracle", "valid", None, dirty
    )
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
    results = json.loads((out_dir / f"{stem}.json").read_text())
    meta = results["meta"]
    assert meta["schema_version"] == 1
    assert meta["system"] == "oracle"
    assert meta["split"] == "valid"
    assert meta["n"] == 2
    assert meta["limit"] is None
    assert len(meta["gold_sha256"]) == 64
    assert len(meta["git_sha"]) == 40
    assert meta["git_dirty"] is dirty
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
    predictions = (out_dir / f"{stem}.predictions.jsonl").read_text()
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
    _, dirty = run_benchmark.git_state(ROOT)
    out_dir, stem = run_benchmark.output_location(tmp_path / "results", "oracle", "valid", 1, dirty)
    assert out_dir == tmp_path / "results" / "scratch" / "oracle"
    results = json.loads((out_dir / f"{stem}.json").read_text())
    assert results["meta"]["n"] == 1
    assert results["meta"]["limit"] == 1
    assert not (tmp_path / "results" / "oracle").exists()


def test_unknown_system_fails(tmp_path):
    result = run("--system", "nope", "--split", "valid", "--gold-dir", str(tmp_path))
    assert result.returncode != 0
    assert "invalid choice" in result.stderr


def test_limit_must_be_positive(tmp_path):
    result = run("--system", "oracle", "--split", "valid", "--limit", "0")
    assert result.returncode != 0
    assert "--limit" in result.stderr


@pytest.mark.parametrize("value", ["0", "-3", "x"])
def test_positive_int_rejects_non_positive(value):
    with pytest.raises(argparse.ArgumentTypeError):
        run_benchmark.positive_int(value)


def test_positive_int_accepts_positive():
    assert run_benchmark.positive_int("5") == 5


def test_held_out_split_refused_when_dirty():
    assert "refusing" in run_benchmark.dirty_refusal("test", dirty=True, allow_dirty=False)
    assert "refusing" in run_benchmark.dirty_refusal("test_synthetic", True, False)
    assert run_benchmark.dirty_refusal("test", dirty=True, allow_dirty=True) is None
    assert run_benchmark.dirty_refusal("test", dirty=False, allow_dirty=False) is None
    assert run_benchmark.dirty_refusal("valid", dirty=True, allow_dirty=False) is None


@pytest.mark.parametrize(
    ("split", "limit", "dirty", "expected"),
    [
        ("test", None, False, ("oracle", "test")),
        ("test", None, True, ("scratch/oracle", "test.dirty")),
        ("valid", None, True, ("scratch/oracle", "valid.dirty")),
        ("valid", 5, False, ("scratch/oracle", "valid.limit5")),
        ("test", 5, True, ("scratch/oracle", "test.limit5.dirty")),
    ],
)
def test_output_location(split, limit, dirty, expected):
    out_dir, stem = run_benchmark.output_location(Path("results"), "oracle", split, limit, dirty)
    assert (out_dir, stem) == (Path("results") / expected[0], expected[1])


def test_meta_records_decoding_and_mlx_version(tmp_path):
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
    (path,) = (tmp_path / "results" / "scratch" / "oracle").glob("*.json")
    meta = json.loads(path.read_text())["meta"]
    assert meta["model_sha256"] is None
    assert meta["adapter_sha256"] is None
    assert meta["decoding"] is None
    assert "mlx" in meta


def test_weights_meta_hashes_hybrid_and_skips_rules(tmp_path):
    from eu_pii_guard.evaluation.systems import System

    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text("{}")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "adapter_config.json").write_text("{}")

    hybrid = System(name="h", kind="hybrid", model_path="m", adapter_path="a")
    meta = run_benchmark.weights_meta(hybrid, tmp_path)
    assert len(meta["model_sha256"]) == 64
    assert len(meta["adapter_sha256"]) == 64
    assert meta["decoding"] == "greedy"

    rules_meta = run_benchmark.weights_meta(System(name="r", kind="rules"), tmp_path)
    assert rules_meta == {"model_sha256": None, "adapter_sha256": None, "decoding": None}
