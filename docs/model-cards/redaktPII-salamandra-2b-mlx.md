---
license: cc-by-nc-4.0
base_model: BSC-LT/salamandra-2b-instruct
datasets:
  - ai4privacy/pii-masking-400k
language:
  - de
  - fr
  - it
  - es
library_name: mlx
pipeline_tag: text-generation
tags:
  - mlx
  - pii
  - gdpr
  - redaction
  - anonymization
  - privacy
  - lora
---

<p align="center">
  <a href="https://github.com/lukasthekid/redaktPII">
    <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/assets/banner.png" alt="redaktPII — Offline GDPR PII Redaction for Apple Silicon" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/hugging-apps/redaktpii-pii-redaction"><img src="https://img.shields.io/badge/Live%20Demo-HF%20Space-C07030?style=flat-square&logo=huggingface&logoColor=F0E8D2&labelColor=232E26" alt="Live Demo on Hugging Face Spaces" /></a>
  <a href="https://pypi.org/project/redaktpii/"><img src="https://img.shields.io/pypi/v/redaktpii?style=flat-square&logo=pypi&logoColor=F0E8D2&label=PyPI&labelColor=232E26&color=C07030" alt="PyPI version" /></a>
  <a href="https://github.com/lukasthekid/redaktPII"><img src="https://img.shields.io/badge/GitHub-redaktPII-2E3D30?style=flat-square&logo=github&logoColor=F0E8D2&labelColor=232E26" alt="GitHub Repository" /></a>
  <a href="https://github.com/lukasthekid/redaktPII/releases"><img src="https://img.shields.io/github/v/release/lukasthekid/redaktPII?style=flat-square&logo=github&logoColor=F0E8D2&label=Release&labelColor=232E26&color=2E3D30" alt="GitHub Release" /></a>
  <a href="https://huggingface.co/lukastuwien/redaktPII-salamandra-2b"><img src="https://img.shields.io/badge/Transformers-Linux%20%2F%20GPU%20Build-2E3D30?style=flat-square&logo=huggingface&logoColor=F0E8D2&labelColor=232E26" alt="Transformers Build" /></a>
  <a href="https://github.com/lukasthekid/redaktPII/blob/main/docs/results.md"><img src="https://img.shields.io/badge/Benchmarks-Full%20Report-7A4E24?style=flat-square&labelColor=232E26" alt="Full Benchmark Report" /></a>
</p>

# redaktPII / Salamandra-2B (Apple MLX)

A 2B-parameter European LLM fine-tuned to detect and redact **GDPR personal data** in **German, French, Italian, and Spanish** text. It runs fully offline on Apple Silicon.

This repo is the **Apple MLX build**: the 4-bit Salamandra-2B base plus the bf16 LoRA adapter in `adapter/`. In our benchmark this unfused combination matches 8-bit quality at **~97 tokens/s** and **2.31 GB** peak memory. For Linux, Windows, or GPUs, use [`lukastuwien/redaktPII-salamandra-2b`](https://huggingface.co/lukastuwien/redaktPII-salamandra-2b).

Code, full benchmark, and training recipe: **[github.com/lukasthekid/redaktPII](https://github.com/lukasthekid/redaktPII)** | PyPI package: **[`redaktpii`](https://pypi.org/project/redaktpii/)**

## Demo

Try it in your browser on **[Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/redaktpii-pii-redaction)** (use fake data only):

<p align="center">
  <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/assets/demo.gif" alt="redaktPII CLI demo" width="720" />
</p>

## Quickstart

```bash
pip install redaktpii
echo "Bitte kontaktieren Sie Anna Weber unter anna.weber@example.de." | redaktpii redact
# Bitte kontaktieren Sie [PERSON] unter [EMAIL].
```

On Apple Silicon, the CLI uses this repo automatically and unions its predictions with deterministic regex/checksum rules (`EMAIL`, `PHONE`, `FINANCIAL_ACCOUNT`, `IP_ADDRESS`) by default (**0.616** Exact F1 on `test`); pass `--no-rules` for pure-LLM mode. `--json` returns aligned character offsets for every entity. Weights download once; after that it works 100% offline.

### Plain `mlx-lm`

```python
from huggingface_hub import snapshot_download
from mlx_lm import generate, load

path = snapshot_download("lukastuwien/redaktPII-salamandra-2b-mlx")
model, tokenizer = load(path, adapter_path=f"{path}/adapter")

SYSTEM = (
    "You are a GDPR redaction engine. List every piece of personal data in the user's text, "
    "in order of appearance, copying each value exactly as it appears in the text. "
    "Allowed types: PERSON, EMAIL, PHONE, ADDRESS, DATE_OF_BIRTH, NATIONAL_ID, TAX_ID, "
    "FINANCIAL_ACCOUNT, CREDENTIAL, IP_ADDRESS. Answer with JSON only, for example: "
    '{"entities": [{"type": "EMAIL", "text": "max.muster@example.com"}]}. '
    'If the text contains no personal data, answer {"entities": []}.'
)
messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "Je m'appelle Jean Dupont, jean.dupont@example.fr."},
]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
print(generate(model, tokenizer, prompt, max_tokens=512))
```

Use this exact system prompt; it is the one the model was trained with. Generation is greedy, which is how the model was evaluated.

## Entity types

`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DATE_OF_BIRTH`, `NATIONAL_ID`, `TAX_ID`, `FINANCIAL_ACCOUNT`, `CREDENTIAL`, `IP_ADDRESS`

## Results

Span-level scores on 1,000 held-out multilingual examples (`test` split), measured on a 16 GB M1 Pro.

<p align="center">
  <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/figures/f1_by_system.png" alt="F1 by system on test split" width="100%" />
</p>

| System | Exact F1 | Partial F1 | Tokens/s | Peak memory |
|---|---:|---:|---:|---:|
| Microsoft Presidio | 0.178 | 0.281 | n/a | n/a |
| Mistral-7B, zero-shot (4-bit) | 0.413 | 0.450 | 36.4 | 4.85 GB |
| Merged bf16 | 0.563 | 0.584 | 44.2 | 4.96 GB |
| Merged 8-bit | 0.557 | 0.577 | 74.7 | 3.01 GB |
| Merged and re-quantized 4-bit | 0.476 | 0.494 | 139.8 | 1.97 GB |
| **This repo alone: 4-bit base + bf16 adapter** | **0.557** | **0.576** | **97.3** | **2.31 GB** |
| **redaktPII CLI default (this repo + deterministic rules)** | **0.616** | **0.641** | **63.9\*** | **2.31 GB** |

*\*Same MLX generation call plus sub-millisecond regex rules; `63.9` vs `97.3` tok/s on `test` reflects laptop thermal variance across separate runs (`91.8` tok/s on `test_synthetic`, `104.0` tok/s on `test_hard_negatives`).*

<p align="center">
  <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/figures/quantization_tradeoff.png" alt="Quantization trade-off on Apple Silicon" width="100%" />
</p>

| Language | DE | FR | IT | ES |
|---|---:|---:|---:|---:|
| Exact F1 (model alone) | 0.550 | 0.536 | 0.528 | 0.613 |
| Exact F1 (CLI default: MLX + rules) | 0.618 | 0.600 | 0.584 | 0.662 |

On 200 synthetic texts full of digit-heavy URLs, this model produced **0 false positives inside URLs**, versus `156` for Presidio (`121` of them flagged as `PHONE`). Full tables are in the [benchmark report](https://github.com/lukasthekid/redaktPII/blob/main/docs/results.md).

## Training

- Base: [`BSC-LT/salamandra-2b-instruct`](https://huggingface.co/BSC-LT/salamandra-2b-instruct) (Apache-2.0), converted to 4-bit MLX.
- QLoRA with Apple MLX on a 16 GB MacBook Pro: rank 8, scale 16, 16 layers, learning rate 5e-5, 1,000 iterations, loss on the assistant's JSON only. Hyperparameters are in `adapter/adapter_config.json`.
- Data: the DE/FR/IT/ES portion of [`ai4privacy/pii-masking-400k`](https://huggingface.co/datasets/ai4privacy/pii-masking-400k), plus synthetic examples.

## Limitations

- Recall is about `0.51` alone (`0.58` with deterministic rules): the model misses roughly 40–50% of personal data in noisy real-world text. **Do not rely on it as the only safeguard** for compliance-critical redaction; use it to assist human review or alongside other checks.
- Labels in the training data are noisy, especially address and ID boundaries. That caps exact-match scores and teaches some boundary errors.
- `IP_ADDRESS` appears only in synthetic data, so it is untested on real text.
- Only tested on DE, FR, IT, and ES. Long documents should be split into paragraphs, because training examples are short.

## Licence and acknowledgements

The weights are released under **CC-BY-NC-4.0**, for **non-commercial use only**, because the training data is licensed for non-commercial use. For commercial use of models trained on its data, contact AI4Privacy at `licensing@ai4privacy.com`. The base model, Salamandra-2B by the Barcelona Supercomputing Center, is Apache-2.0.

Training data provided by **[AI4Privacy](https://huggingface.co/ai4privacy)** (`ai4privacy/pii-masking-400k`). Thank you for making a multilingual PII dataset available to the community.
