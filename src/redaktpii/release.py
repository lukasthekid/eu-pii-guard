from pathlib import Path

MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
DROPPED_GENERATION_KEYS = (
    "_from_model_config",
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
)
ADAPTER_KEYS = (
    "fine_tune_type",
    "num_layers",
    "lora_parameters",
    "learning_rate",
    "iters",
    "batch_size",
    "grad_accumulation_steps",
    "max_seq_length",
    "mask_prompt",
    "optimizer",
    "seed",
)


def model_files(model_dir: Path) -> list[Path]:
    missing = [name for name in MODEL_FILES if not (model_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{model_dir} is missing {', '.join(missing)}")
    return [model_dir / name for name in MODEL_FILES]


def greedy_generation_config(config: dict) -> dict:
    """The base model samples with a repetition penalty; the redactor was scored greedily."""
    public = {k: v for k, v in config.items() if k not in DROPPED_GENERATION_KEYS}
    public["do_sample"] = False
    return public


def public_adapter_config(config: dict) -> dict:
    return {key: config[key] for key in ADAPTER_KEYS if key in config}
