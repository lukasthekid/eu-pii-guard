from dataclasses import dataclass, replace
from typing import Protocol

from eu_pii_guard.infer.align import align, count_entities, parse_prediction
from eu_pii_guard.infer.prompts import DEFAULT_PROMPT, PromptVariant
from eu_pii_guard.schema import EntityType, Span


@dataclass(frozen=True)
class Generation:
    raw: str
    prompt_tokens: int
    generation_tokens: int
    generation_tps: float
    peak_memory_gb: float
    finish_reason: str | None


@dataclass(frozen=True)
class Prediction:
    spans: tuple[Span, ...]
    hallucinated: tuple[EntityType, ...]
    parse_failed: bool
    truncated: bool
    invalid_items: int
    generation: Generation


class GenerateFn(Protocol):
    def __call__(self, messages: list[dict[str, str]], prefill: str = "") -> Generation: ...


def predict(text: str, generate: GenerateFn, prompt: PromptVariant = DEFAULT_PROMPT) -> Prediction:
    generation = generate(prompt.messages(text), prompt.prefill)
    if prompt.prefill:
        generation = replace(generation, raw=prompt.prefill + generation.raw)
    items = parse_prediction(generation.raw)
    spans, unaligned = align(text, items or [])
    return Prediction(
        spans=tuple(spans),
        hallucinated=tuple(entity_type for entity_type, _ in unaligned),
        parse_failed=items is None,
        truncated=generation.finish_reason == "length",
        invalid_items=0 if items is None else count_entities(generation.raw) - len(items),
        generation=generation,
    )


def mlx_generator(
    model_path: str, adapter_path: str | None = None, max_tokens: int = 512
) -> GenerateFn:
    import mlx.core as mx
    from mlx_lm import load, stream_generate

    model, tokenizer = load(model_path, adapter_path=adapter_path)

    def generate(messages: list[dict[str, str]], prefill: str = "") -> Generation:
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        if prefill:
            prompt = [*prompt, *tokenizer.encode(prefill, add_special_tokens=False)]
        mx.reset_peak_memory()
        pieces: list[str] = []
        last = None
        for response in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens):
            pieces.append(response.text)
            last = response
        if last is None:
            return Generation("", len(prompt), 0, 0.0, mx.get_peak_memory() / 1e9, None)
        return Generation(
            raw="".join(pieces),
            prompt_tokens=last.prompt_tokens,
            generation_tokens=last.generation_tokens,
            generation_tps=last.generation_tps,
            peak_memory_gb=last.peak_memory,
            finish_reason=last.finish_reason,
        )

    return generate
