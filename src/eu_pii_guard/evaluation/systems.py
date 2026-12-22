import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from eu_pii_guard.data.build import file_sha256
from eu_pii_guard.data.chat_format import target_json
from eu_pii_guard.evaluation.runner import PredictFn
from eu_pii_guard.infer.predict import Generation, Prediction, mlx_generator, predict
from eu_pii_guard.schema import Example


@dataclass(frozen=True)
class System:
    name: str
    kind: Literal["oracle", "mlx"]
    model_id: str | None = None
    model_path: str | None = None
    adapter_path: str | None = None
    quantization: str | None = None


SYSTEMS: dict[str, System] = {
    system.name: system
    for system in (
        System(name="oracle", kind="oracle"),
        System(
            name="salamandra-2b-4bit-zeroshot",
            kind="mlx",
            model_id="BSC-LT/salamandra-2b-instruct",
            model_path="models/salamandra-2b-4bit",
            quantization="4bit",
        ),
    )
}


WEIGHT_CONFIGS = (
    "config.json",
    "adapter_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "chat_template.jinja",
    "chat_template.json",
)


def weights_sha256(directory: Path) -> str:
    files = sorted(
        path
        for path in directory.iterdir()
        if path.name in WEIGHT_CONFIGS or path.suffix == ".safetensors"
    )
    if not files:
        raise FileNotFoundError(f"no config or safetensors files in {directory}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.name}\t{file_sha256(path)}\n".encode())
    return digest.hexdigest()


def oracle_predict(example: Example) -> Prediction:
    generation = Generation(target_json(example), 0, 0, 0.0, 0.0, "stop")
    return predict(example.text, lambda _messages: generation)


def build_predict_fn(system: System, root: Path, max_tokens: int = 512) -> PredictFn:
    if system.kind == "oracle":
        return oracle_predict
    if system.model_path is None:
        raise ValueError(f"system {system.name!r} needs a model_path")
    adapter = str(root / system.adapter_path) if system.adapter_path else None
    generate = mlx_generator(str(root / system.model_path), adapter, max_tokens)
    return lambda example: predict(example.text, generate)
