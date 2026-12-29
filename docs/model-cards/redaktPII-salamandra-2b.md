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
library_name: transformers
pipeline_tag: text-generation
tags:
  - pii
  - gdpr
  - redaction
  - anonymization
  - privacy
  - lora
---

# redaktPII · Salamandra-2B

A 2B-parameter European LLM fine-tuned to find and redact **GDPR personal data** in **German, French, Italian and Spanish** text. It runs locally, so the text never leaves your machine.

This repo holds the merged bf16 weights for 🤗 `transformers` (Linux, Windows, macOS, CPU or GPU). On Apple Silicon, use the faster MLX build: [`lukastuwien/redaktPII-salamandra-2b-mlx`](https://huggingface.co/lukastuwien/redaktPII-salamandra-2b-mlx).

Code, benchmark and training recipe: [github.com/lukasthekid/redaktPII](https://github.com/lukasthekid/redaktPII)

## Quickstart

```bash
pip install redaktpii
echo "Bitte kontaktieren Sie Anna Weber unter anna.weber@example.de." | redaktpii redact
# Bitte kontaktieren Sie [PERSON] unter [EMAIL].
```

`redaktpii redact --json` returns character offsets for every entity. By default the CLI combines these weights with deterministic regex/checksum rules (`EMAIL`, `PHONE`, `FINANCIAL_ACCOUNT`, `IP_ADDRESS`) for higher recall (**0.616** Exact F1 on `test` with the MLX build); pass `--no-rules` to run the LLM alone. Weights download once; after that it works offline.

### Plain `transformers`

The model answers with JSON. Use this exact system prompt, which is the one it was trained with:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "lukastuwien/redaktPII-salamandra-2b"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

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
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
output = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
# {"entities": [{"type": "PERSON", "text": "Jean Dupont"}, {"type": "EMAIL", "text": "jean.dupont@example.fr"}]}
```

`generation_config.json` is set to greedy decoding, which is how the model was evaluated. The base model's defaults (sampling, repetition penalty 1.2) make the JSON less reliable. To get character offsets, find each returned `text` in the input; the `redaktpii` package does this for you.

## Entity types

`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DATE_OF_BIRTH`, `NATIONAL_ID`, `TAX_ID`, `FINANCIAL_ACCOUNT`, `CREDENTIAL`, `IP_ADDRESS`

## Results

Span-level scores on 1,000 held-out multilingual examples (`test` split). Exact means type and boundaries must both match.

| System | Exact F1 | Partial F1 | Exact P | Exact R |
|---|---:|---:|---:|---:|
| Microsoft Presidio | 0.178 | 0.281 | 0.151 | 0.216 |
| Salamandra-2B, zero-shot (few-shot prompt) | 0.112 | 0.128 | 0.097 | 0.132 |
| **This model alone (bf16)** | **0.563** | **0.584** | **0.631** | **0.508** |
| **redaktPII CLI default (MLX weights + deterministic rules)** | **0.616** | **0.641** | **0.658** | **0.579** |

| Language | DE | FR | IT | ES |
|---|---:|---:|---:|---:|
| Exact F1 (this bf16 model alone) | 0.546 | 0.545 | 0.541 | 0.622 |
| Exact F1 (CLI default: MLX + rules) | 0.618 | 0.600 | 0.584 | 0.662 |

The model reaches 0.628 Exact F1 on a 400-example synthetic test set. On 200 synthetic texts full of digit-heavy URLs, the MLX build of this model produced **0 false positives inside URLs**, versus 156 for Presidio (121 of them flagged as `PHONE`). Full per-type tables are in the [benchmark report](https://github.com/lukasthekid/redaktPII/blob/main/docs/results.md).

## Training

- Base: [`BSC-LT/salamandra-2b-instruct`](https://huggingface.co/BSC-LT/salamandra-2b-instruct) (Apache-2.0).
- QLoRA with Apple MLX on a 16 GB MacBook Pro: rank 8, scale 16, 16 layers, learning rate 5e-5, 1,000 iterations, loss on the assistant's JSON only.
- Adapter merged into the bf16 base for this repo.
- Data: the DE/FR/IT/ES portion of [`ai4privacy/pii-masking-400k`](https://huggingface.co/datasets/ai4privacy/pii-masking-400k), plus synthetic examples.

## Limitations

- Recall is about 0.5: the model misses roughly half the personal data in the test set. **Do not rely on it as the only safeguard** for compliance-critical redaction; use it to assist human review or alongside other checks.
- Labels in the training data are noisy, especially address and ID boundaries. That caps exact-match scores and teaches some boundary errors.
- `IP_ADDRESS` appears only in synthetic data, so it is untested on real text.
- Only tested on DE, FR, IT and ES. Long documents should be split into paragraphs, because training examples are short.

## Licence and acknowledgements

The weights are released under **CC-BY-NC-4.0**, for **non-commercial use only**, because the training data is licensed for non-commercial use. For commercial use of models trained on its data, contact AI4Privacy at licensing@ai4privacy.com. The base model, Salamandra-2B by the Barcelona Supercomputing Center, is Apache-2.0.

Training data provided by **[AI4Privacy](https://huggingface.co/ai4privacy)** (`ai4privacy/pii-masking-400k`). Thank you for making a multilingual PII dataset available to the community.
