"""Train each sweep config, score on valid, write results/sweep.json, and select adapters/best."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = (
    "qlora-r8-lr5e5-l16",
    "qlora-r16-lr5e5-l16",
    "qlora-r16-lr1e4-l16",
    "qlora-r16-lr5e5-l8",
)


def train_one(name: str) -> dict:
    config = ROOT / "configs" / "sweep" / f"{name}.yaml"
    adapter_dir = ROOT / "adapters" / name
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    started = time.perf_counter()
    code = (
        "import sys, mlx.core as mx; from mlx_lm import lora; "
        f"sys.argv = ['mlx_lm.lora', '--config', {str(config)!r}]; "
        "mx.reset_peak_memory(); lora.main(); "
        "print(f'PEAK_MEMORY_GB={mx.get_peak_memory() / 1e9:.3f}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    wall_s = round(time.perf_counter() - started, 1)
    peak_gb = None
    for line in proc.stdout.splitlines():
        if line.startswith("PEAK_MEMORY_GB="):
            peak_gb = float(line.split("=", 1)[1])
    log_path = adapter_dir / "train.log"
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    return {"train_wall_s": wall_s, "train_peak_memory_gb": peak_gb}


def score_one(name: str) -> dict:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_benchmark.py"),
            "--system",
            name,
            "--split",
            "valid",
        ],
        cwd=ROOT,
        check=True,
    )
    results_path = ROOT / "results" / name / "valid.json"
    return json.loads(results_path.read_text(encoding="utf-8"))


def main() -> None:
    rows = []
    for name in RUNS:
        print(f"=== Training {name} ===", flush=True)
        train_stats = train_one(name)
        print(f"=== Scoring {name} on valid ===", flush=True)
        valid = score_one(name)
        exact = valid["metrics"]["exact"]["ALL"]
        partial = valid["metrics"]["partial"]["ALL"]
        row = {
            "run": name,
            "config": f"configs/sweep/{name}.yaml",
            **train_stats,
            "valid_exact_f1": exact["f1"],
            "valid_partial_f1": partial["f1"],
            "valid_exact_precision": exact["precision"],
            "valid_exact_recall": exact["recall"],
            "parse_failure_rate": valid["errors"]["parse_failure_rate"],
            "hallucinated_items": valid["errors"]["hallucinated_items"],
            "median_generation_tps": valid["perf"]["median_generation_tps"],
            "eval_peak_memory_gb": valid["perf"]["max_peak_memory_gb"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    best = max(rows, key=lambda r: (r["valid_exact_f1"] or 0.0, -(r["parse_failure_rate"] or 1.0)))
    best_name = best["run"]
    best_adapter = ROOT / "adapters" / "best"
    if best_adapter.exists():
        shutil.rmtree(best_adapter)
    shutil.copytree(ROOT / "adapters" / best_name, best_adapter)
    shutil.copyfile(
        ROOT / "configs" / "sweep" / f"{best_name}.yaml", ROOT / "configs" / "best.yaml"
    )

    sweep_path = ROOT / "results" / "sweep.json"
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_path.write_text(
        json.dumps({"best": best_name, "runs": rows}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best run: {best_name} (exact F1 {best['valid_exact_f1']})", flush=True)


if __name__ == "__main__":
    main()
