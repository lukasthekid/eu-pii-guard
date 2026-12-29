import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from eu_pii_guard.data.build import file_sha256
from eu_pii_guard.data.chat_format import target_json
from eu_pii_guard.evaluation.gliner_baseline import (
    GLINER_DEFAULT_THRESHOLD,
    GLINER_MODEL_ID,
    GLINER_REVISION,
)
from eu_pii_guard.evaluation.runner import PredictFn
from eu_pii_guard.infer.predict import Generation, Prediction, mlx_generator, predict
from eu_pii_guard.infer.prompts import PROMPTS
from eu_pii_guard.infer.rules import detect_rules, merge_spans
from eu_pii_guard.schema import Example


@dataclass(frozen=True)
class System:
    name: str
    kind: Literal["oracle", "mlx", "presidio", "rules", "hybrid", "gliner"]
    model_id: str | None = None
    model_revision: str | None = None
    model_path: str | None = None
    adapter_path: str | None = None
    quantization: str | None = None
    prompt: str = "example"
    threshold: float | None = None


ZERO_SHOT_BASES = (
    ("salamandra-2b-4bit", "BSC-LT/salamandra-2b-instruct"),
    ("eurollm-1.7b-4bit", "utter-project/EuroLLM-1.7B-Instruct"),
)

QLORA_RUNS = (
    "qlora-r8-lr5e5-l16",
    "qlora-r16-lr5e5-l16",
    "qlora-r16-lr1e4-l16",
    "qlora-r16-lr5e5-l8",
    "qlora-best",
)

FINETUNED_QUANTS = ("bf16", "8bit", "4bit")

SYSTEMS: dict[str, System] = {
    system.name: system
    for system in (
        System(name="oracle", kind="oracle"),
        System(name="presidio", kind="presidio"),
        System(name="rules", kind="rules"),
        System(
            name="hybrid-qlora-best",
            kind="hybrid",
            model_id="BSC-LT/salamandra-2b-instruct",
            model_path="models/salamandra-2b-4bit",
            adapter_path="adapters/best",
            quantization="4bit",
            prompt="example",
        ),
        System(
            name="gliner",
            kind="gliner",
            model_id=GLINER_MODEL_ID,
            model_revision=GLINER_REVISION,
            threshold=GLINER_DEFAULT_THRESHOLD,
        ),
        System(
            name="zeroshot-mistral-7b-4bit",
            kind="mlx",
            model_id="mlx-community/Mistral-7B-Instruct-v0.3-4bit",
            model_path="models/mistral-7b-4bit",
            quantization="4bit",
            prompt="fewshot",
        ),
        *(
            System(
                name=f"zeroshot-{base}-{prompt}",
                kind="mlx",
                model_id=model_id,
                model_path=f"models/{base}",
                quantization="4bit",
                prompt=prompt,
            )
            for base, model_id in ZERO_SHOT_BASES
            for prompt in PROMPTS
        ),
        *(
            System(
                name=run,
                kind="mlx",
                model_id="BSC-LT/salamandra-2b-instruct",
                model_path="models/salamandra-2b-4bit",
                adapter_path=f"adapters/{'best' if run == 'qlora-best' else run}",
                quantization="4bit",
                prompt="example",
            )
            for run in QLORA_RUNS
        ),
        *(
            System(
                name=f"finetuned-{quant}",
                kind="mlx",
                model_id="BSC-LT/salamandra-2b-instruct",
                model_path=f"models/finetuned-{quant}",
                quantization=quant,
                prompt="example",
            )
            for quant in FINETUNED_QUANTS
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
    return predict(example.text, lambda _messages, _prefill="": generation)


def rules_predict(example: Example) -> Prediction:
    return Prediction(
        spans=tuple(detect_rules(example.text)),
        hallucinated=(),
        parse_failed=False,
        truncated=False,
        invalid_items=0,
        duplicate_items=0,
        generation=Generation("", 0, 0, 0.0, 0.0, None),
    )


def build_predict_fn(system: System, root: Path, max_tokens: int = 512) -> PredictFn:
    if system.kind == "oracle":
        return oracle_predict
    if system.kind == "rules":
        return rules_predict
    if system.kind == "presidio":
        from eu_pii_guard.evaluation.presidio_baseline import presidio_predict_fn

        return presidio_predict_fn()
    if system.kind == "gliner":
        from eu_pii_guard.evaluation.gliner_baseline import gliner_predict_fn

        return gliner_predict_fn(
            model_id=system.model_id or GLINER_MODEL_ID,
            revision=system.model_revision,
            threshold=GLINER_DEFAULT_THRESHOLD if system.threshold is None else system.threshold,
        )
    if system.model_path is None:
        raise ValueError(f"system {system.name!r} needs a model_path")
    adapter = str(root / system.adapter_path) if system.adapter_path else None
    generate = mlx_generator(str(root / system.model_path), adapter, max_tokens)
    prompt = PROMPTS[system.prompt]
    if system.kind == "hybrid":

        def hybrid_predict(example: Example) -> Prediction:
            model_pred = predict(example.text, generate, prompt)
            merged = merge_spans(detect_rules(example.text), model_pred.spans)
            return replace(model_pred, spans=tuple(merged))

        return hybrid_predict
    return lambda example: predict(example.text, generate, prompt)
