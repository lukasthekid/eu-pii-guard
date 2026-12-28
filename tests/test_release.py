import json
from pathlib import Path

import pytest

from eu_pii_guard.release import (
    MODEL_FILES,
    greedy_generation_config,
    model_files,
    public_adapter_config,
)

TRAINED_ADAPTER_CONFIG = {
    "adapter_path": "adapters/qlora-r8-lr5e5-l16",
    "config": "/Users/someone/eu-pii-guard/configs/sweep/qlora-r8-lr5e5-l16.yaml",
    "data": "data/processed",
    "model": "models/salamandra-2b-4bit",
    "fine_tune_type": "lora",
    "num_layers": 16,
    "lora_parameters": {"rank": 8, "scale": 16.0, "dropout": 0.0},
    "learning_rate": 5e-05,
    "iters": 1000,
    "mask_prompt": True,
}


def test_public_adapter_config_keeps_what_mlx_needs_and_drops_local_paths():
    public = public_adapter_config(TRAINED_ADAPTER_CONFIG)
    assert public["fine_tune_type"] == "lora"
    assert public["num_layers"] == 16
    assert public["lora_parameters"] == {"rank": 8, "scale": 16.0, "dropout": 0.0}
    assert public["learning_rate"] == 5e-05
    assert not {"adapter_path", "config", "data", "model"} & public.keys()
    assert "/Users/" not in json.dumps(public)


def test_greedy_generation_config_removes_sampling_and_repetition_penalty():
    config = {
        "_from_model_config": True,
        "bos_token_id": 1,
        "eos_token_id": [2, 5],
        "do_sample": True,
        "temperature": 0.6,
        "repetition_penalty": 1.2,
        "transformers_version": "4.40.2",
    }
    assert greedy_generation_config(config) == {
        "bos_token_id": 1,
        "eos_token_id": [2, 5],
        "transformers_version": "4.40.2",
        "do_sample": False,
    }


def test_model_files_lists_weights_and_tokenizer_but_not_the_local_readme(tmp_path: Path):
    for name in (*MODEL_FILES, "README.md", "generation_config.json"):
        (tmp_path / name).write_text("x")
    assert [p.name for p in model_files(tmp_path)] == list(MODEL_FILES)


def test_model_files_fails_loudly_when_something_is_missing(tmp_path: Path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors"):
        model_files(tmp_path)
