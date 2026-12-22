import hashlib
import random
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from eu_pii_guard.data import ai4privacy, synthetic
from eu_pii_guard.data.chat_format import to_chat_record
from eu_pii_guard.data.splits import eval_split, sample_per_language
from eu_pii_guard.io import write_jsonl
from eu_pii_guard.schema import Example

CHAT_SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class BuildConfig:
    train_per_language: int = 2000
    synthetic_train: int = 2000
    valid_per_language: int = 125
    test_per_language: int = 250
    synthetic_test: int = 400
    seed: int = 42


def build_splits(
    train_pool: Iterable[Example], eval_pool: Iterable[Example], config: BuildConfig
) -> dict[str, list[Example]]:
    train = sample_per_language(train_pool, config.train_per_language, config.seed)
    train += synthetic.generate(config.synthetic_train, seed=config.seed)
    random.Random(config.seed).shuffle(train)

    eval_examples = list(eval_pool)
    valid_pool = [e for e in eval_examples if eval_split(e.uid) == "valid"]
    test_pool = [e for e in eval_examples if eval_split(e.uid) == "test"]
    return {
        "train": train,
        "valid": sample_per_language(valid_pool, config.valid_per_language, config.seed),
        "test": sample_per_language(test_pool, config.test_per_language, config.seed),
        "test_synthetic": synthetic.generate(
            config.synthetic_test, seed=config.seed + 1, held_out=True
        ),
    }


def write_splits(splits: dict[str, list[Example]], out_dir: Path) -> None:
    for name in CHAT_SPLITS:
        write_jsonl(out_dir / f"{name}.jsonl", (to_chat_record(e) for e in splits[name]))
    for name, examples in splits.items():
        write_jsonl(out_dir / "gold" / f"{name}.jsonl", (e.to_dict() for e in examples))


def summarize(splits: dict[str, list[Example]]) -> dict[str, dict]:
    return {
        name: {
            "examples": len(examples),
            "languages": dict(Counter(e.language for e in examples)),
            "entities": dict(Counter(s.type.value for e in examples for s in e.spans)),
        }
        for name, examples in splits.items()
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(
    splits: dict[str, list[Example]], stats: Mapping[str, int], seed: int, gold_dir: Path
) -> dict:
    return {
        "dataset_id": ai4privacy.DATASET_ID,
        "dataset_revision": ai4privacy.DATASET_REVISION,
        "seed": seed,
        "splits": summarize(splits),
        "ai4privacy": dict(stats),
        "gold_sha256": {p.name: file_sha256(p) for p in sorted(gold_dir.glob("*.jsonl"))},
    }
