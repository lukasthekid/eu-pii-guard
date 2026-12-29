from dataclasses import dataclass, replace
from typing import Protocol

from redaktpii.infer.align import align, count_entities, parse_prediction
from redaktpii.infer.prompts import DEFAULT_PROMPT, PromptVariant
from redaktpii.infer.rules import detect_rules, merge_spans
from redaktpii.schema import EntityType, Span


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
    duplicate_items: int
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
        duplicate_items=sum(value in text for _, value in unaligned),
        generation=generation,
    )


def predict_hybrid(
    text: str, generate: GenerateFn, prompt: PromptVariant = DEFAULT_PROMPT
) -> Prediction:
    """Run the LLM and union its spans with deterministic regex/checksum rules."""
    model_pred = predict(text, generate, prompt)
    merged = merge_spans(detect_rules(text), model_pred.spans)
    return replace(model_pred, spans=tuple(merged))


def _fold_system_message(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    if len(messages) >= 2 and messages[0]["role"] == "system" and messages[1]["role"] == "user":
        first = {"role": "user", "content": f"{messages[0]['content']}\n\n{messages[1]['content']}"}
        return [first, *messages[2:]]
    return messages


def _apply_chat_template(tokenizer, messages: list[dict[str, str]], **kwargs):
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    except Exception as exc:
        if "Conversation roles must alternate" not in str(exc):
            raise
        return tokenizer.apply_chat_template(
            _fold_system_message(messages), add_generation_prompt=True, **kwargs
        )


def mlx_generator(
    model_path: str, adapter_path: str | None = None, max_tokens: int = 512
) -> GenerateFn:
    import mlx.core as mx
    from mlx_lm import load, stream_generate

    model, tokenizer = load(model_path, adapter_path=adapter_path)

    def generate(messages: list[dict[str, str]], prefill: str = "") -> Generation:
        prompt = _apply_chat_template(tokenizer, messages)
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


def _peak_rss_gb() -> float:
    import resource
    import sys

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss * 1024 / 1e9


def transformers_generator(model_path: str, max_tokens: int = 512) -> GenerateFn:
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16 matmuls are slow on most CPUs; the 2B model fits comfortably in fp32 RAM.
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device).eval()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])

    def generate(messages: list[dict[str, str]], prefill: str = "") -> Generation:
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prompt = tokenizer.encode(text + prefill, add_special_tokens=False)
        input_ids = torch.tensor([prompt], device=device)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id or next(iter(eos_ids)),
            )
        elapsed = time.perf_counter() - start
        new_tokens = output[0, len(prompt) :].tolist()
        stopped = bool(new_tokens) and new_tokens[-1] in eos_ids
        peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else _peak_rss_gb()
        return Generation(
            raw=tokenizer.decode(new_tokens, skip_special_tokens=True),
            prompt_tokens=len(prompt),
            generation_tokens=len(new_tokens),
            generation_tps=len(new_tokens) / elapsed if elapsed > 0 else 0.0,
            peak_memory_gb=peak,
            finish_reason="stop" if stopped or len(new_tokens) < max_tokens else "length",
        )

    return generate
