---
name: mlx-finetuning
description: Playbook for running, fine-tuning (LoRA/QLoRA), fusing, quantizing and benchmarking models with Apple MLX (mlx-lm 0.32) on the project's 16 GB M1 Pro. Use when working on inference, training configs, sweeps, quantization, memory errors, tokens/sec or peak-memory measurements.
---

# MLX fine-tuning on a 16 GB M1 Pro

Hardware facts: Apple M1 Pro, 16 GB unified memory, GPU `max_recommended_working_set_size`
≈ 11.4 GB. Target peak ≤ 11 GB; above that the system swaps and runs become unusable.
Close other heavy apps before training. Only one MLX job at a time.

Install into the project with `uv add mlx-lm` (Apple Silicon only). Import `mlx`/`mlx_lm`
inside functions so tests stay model-free.

## Models

| Role | Hugging Face id |
|---|---|
| Chosen base (see `docs/decisions/0001-base-model.md`) | `BSC-LT/salamandra-2b-instruct` |
| Candidate base (not chosen) | `utter-project/EuroLLM-1.7B-Instruct` |
| Reference (inference only, pre-quantized) | `mlx-community/Mistral-7B-Instruct-v0.3-4bit` |

Local conversions go to git-ignored `models/`, adapters to git-ignored `adapters/`.

## Convert / quantize

```bash
uv run mlx_lm.convert --hf-path BSC-LT/salamandra-2b-instruct --mlx-path models/salamandra-2b-4bit -q --q-bits 4
uv run mlx_lm.convert --hf-path BSC-LT/salamandra-2b-instruct --mlx-path models/salamandra-2b-8bit -q --q-bits 8
uv run mlx_lm.convert --hf-path BSC-LT/salamandra-2b-instruct --mlx-path models/salamandra-2b-bf16 --dtype bfloat16
uv run mlx_lm.convert --hf-path utter-project/EuroLLM-1.7B-Instruct --mlx-path models/eurollm-1.7b-4bit -q --q-bits 4
```

EuroLLM is gated (auto-approved): request access on its Hugging Face page and run
`uv run hf auth login` once before converting.

## Train (QLoRA = LoRA on a quantized base)

Configs live in `configs/*.yaml` (committed); keys mirror the CLI flags:

```yaml
model: models/salamandra-2b-4bit
train: true
data: data/processed            # train.jsonl / valid.jsonl / test.jsonl in chat format
fine_tune_type: lora
mask_prompt: true               # loss only on the assistant JSON
num_layers: 16
batch_size: 1
grad_accumulation_steps: 4
grad_checkpoint: true           # trades speed for memory
max_seq_length: 1536            # confirm with the token-length audit first
learning_rate: 1.0e-4
iters: 1000
steps_per_eval: 100
val_batches: 50
save_every: 100
seed: 42
adapter_path: adapters/<run-name>
lora_parameters: {rank: 8, scale: 20.0, dropout: 0.0}
```

```bash
uv run mlx_lm.lora --config configs/<run>.yaml 2>&1 | tee adapters/<run-name>/train.log
```

Memory levers, in order: `batch_size 1` + `grad_accumulation_steps`, `grad_checkpoint: true`,
lower `max_seq_length`, fewer `num_layers`, lower `rank`. Log the reported peak memory for
every run. Sweeps select on `valid` only.

## Fuse

```bash
uv run mlx_lm.fuse --model models/salamandra-2b-4bit --adapter-path adapters/<run> --save-path models/<run>-fused
uv run mlx_lm.fuse --model models/salamandra-2b-4bit --adapter-path adapters/<run> --save-path models/<run>-bf16 --dequantize
```

## Inference and measurements (Python API)

```python
import mlx.core as mx
from mlx_lm import load, stream_generate
from eu_pii_guard.data.chat_format import prompt_messages

model, tokenizer = load("models/salamandra-2b-4bit", adapter_path="adapters/<run>")
prompt = tokenizer.apply_chat_template(prompt_messages(text), add_generation_prompt=True)
mx.reset_peak_memory()
pieces = []
for response in stream_generate(model, tokenizer, prompt, max_tokens=512):
    pieces.append(response.text)
raw = "".join(pieces)
# `response` (the last one) has: prompt_tps, generation_tps, generation_tokens,
# peak_memory (GB), finish_reason
```

Default sampling is greedy (deterministic); keep it for benchmarks. Treat
`finish_reason == "length"` as a likely truncated JSON and count it.

## Sanity checks before any sweep

1. Token-length audit: longest `train.jsonl` record (system + user + assistant) under
   `max_seq_length`; report p50/p95/max.
2. Tiny overfit: ~50 examples, ~200 iters → train loss near zero and those examples
   reproduced exactly. If not, the chat template or `mask_prompt` setup is wrong.
