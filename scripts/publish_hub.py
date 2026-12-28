"""Upload the fine-tuned weights and model cards to the Hugging Face Hub."""

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from eu_pii_guard.infer.loading import ADAPTER_SUBDIR, DEFAULT_REPOS
from eu_pii_guard.release import greedy_generation_config, model_files, public_adapter_config

CARDS = Path("docs/model-cards")
SOURCES = {
    "transformers": (Path("models/finetuned-bf16"), None),
    "mlx": (Path("models/salamandra-2b-4bit"), Path("adapters/best")),
}


def _json(data: dict) -> bytes:
    return json.dumps(data, indent=2).encode() + b"\n"


def operations(model_dir: Path, card: Path, adapter_dir: Path | None) -> list[CommitOperationAdd]:
    ops = [CommitOperationAdd(path.name, str(path)) for path in model_files(model_dir)]
    generation = json.loads((model_dir / "generation_config.json").read_text())
    ops.append(
        CommitOperationAdd("generation_config.json", _json(greedy_generation_config(generation)))
    )
    ops.append(CommitOperationAdd("README.md", str(card)))
    if adapter_dir is not None:
        adapter = json.loads((adapter_dir / "adapter_config.json").read_text())
        ops.append(
            CommitOperationAdd(
                f"{ADAPTER_SUBDIR}/adapter_config.json", _json(public_adapter_config(adapter))
            )
        )
        ops.append(
            CommitOperationAdd(
                f"{ADAPTER_SUBDIR}/adapters.safetensors", str(adapter_dir / "adapters.safetensors")
            )
        )
    return ops


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=sorted(SOURCES), action="append")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    for backend in args.backend or sorted(SOURCES):
        repo = DEFAULT_REPOS[backend]
        model_dir, adapter_dir = SOURCES[backend]
        ops = operations(model_dir, CARDS / f"{repo.split('/')[1]}.md", adapter_dir)
        print(f"{repo}: {', '.join(op.path_in_repo for op in ops)}")
        if args.dry_run:
            continue
        api.create_repo(repo, private=args.private, exist_ok=True)
        commit = api.create_commit(repo, ops, commit_message="Upload eu-pii-guard weights")
        print(f"  -> {commit.commit_url}")


if __name__ == "__main__":
    main()
