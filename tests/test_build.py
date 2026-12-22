import hashlib

from eu_pii_guard.data import ai4privacy
from eu_pii_guard.data.build import (
    BuildConfig,
    build_manifest,
    build_splits,
    file_sha256,
    summarize,
    write_splits,
)
from eu_pii_guard.io import read_jsonl
from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span

TINY = BuildConfig(
    train_per_language=3,
    synthetic_train=4,
    valid_per_language=2,
    test_per_language=2,
    synthetic_test=4,
    seed=0,
)


def pool(prefix, n=40):
    return [
        Example(
            uid=f"{prefix}-{lang}-{i}",
            language=lang,
            text="Anna",
            spans=(Span(0, 4, EntityType.PERSON),),
            source="ai4privacy",
        )
        for lang in LANGUAGES
        for i in range(n)
    ]


def test_build_splits_sizes_and_disjointness():
    splits = build_splits(pool("tr"), pool("ev"), TINY)
    assert len(splits["train"]) == 3 * 4 + 4
    assert len(splits["valid"]) == 2 * 4
    assert len(splits["test"]) == 2 * 4
    assert len(splits["test_synthetic"]) == 4
    assert not {e.uid for e in splits["valid"]} & {e.uid for e in splits["test"]}
    assert all(e.source == "synthetic" for e in splits["test_synthetic"])


def test_write_splits_creates_chat_and_gold_files(tmp_path):
    splits = build_splits(pool("tr"), pool("ev"), TINY)
    write_splits(splits, tmp_path)
    train = read_jsonl(tmp_path / "train.jsonl")
    assert len(train) == len(splits["train"])
    assert [m["role"] for m in train[0]["messages"]] == ["system", "user", "assistant"]
    gold = read_jsonl(tmp_path / "gold" / "test_synthetic.jsonl")
    assert Example.from_dict(gold[0]) == splits["test_synthetic"][0]
    assert not (tmp_path / "test_synthetic.jsonl").exists()


def test_summarize_counts_languages_and_entities():
    summary = summarize(build_splits(pool("tr"), pool("ev"), TINY))
    assert summary["valid"]["examples"] == 8
    assert summary["valid"]["languages"] == {"de": 2, "fr": 2, "it": 2, "es": 2}
    assert summary["valid"]["entities"] == {"PERSON": 8}


def test_file_sha256(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a": 1}\n')
    assert file_sha256(path) == hashlib.sha256(b'{"a": 1}\n').hexdigest()


def test_build_manifest_records_provenance_and_gold_hashes(tmp_path):
    splits = build_splits(pool("tr"), pool("ev"), TINY)
    write_splits(splits, tmp_path)
    manifest = build_manifest(splits, {"ai4p_kept": 5}, TINY.seed, tmp_path / "gold")
    assert manifest["dataset_id"] == ai4privacy.DATASET_ID
    assert manifest["dataset_revision"] == ai4privacy.DATASET_REVISION
    assert manifest["seed"] == 0
    assert manifest["splits"] == summarize(splits)
    assert manifest["ai4privacy"] == {"ai4p_kept": 5}
    gold = tmp_path / "gold"
    assert manifest["gold_sha256"] == {
        f"{name}.jsonl": file_sha256(gold / f"{name}.jsonl")
        for name in ("test", "test_synthetic", "train", "valid")
    }
