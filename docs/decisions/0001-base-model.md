# 0001: Base model for fine-tuning

- Status: accepted
- Date: 2026-12-22
- Issue: #5

## Context

We need one European small language model to QLoRA fine-tune for multilingual GDPR PII extraction (`de`, `fr`, `it`, `es`) on a 16 GB Apple Silicon MacBook Pro. The two candidates are `BSC-LT/salamandra-2b-instruct` (2B, BSC-LT) and `utter-project/EuroLLM-1.7B-Instruct` (1.7B, UTTER). Both are EU-trained, Apache-2.0 licensed, and small enough for 4-bit QLoRA well inside the 11 GB training memory budget. Zero-shot `valid` performance is a proxy for instruction-following, JSON formatting, and multilingual entity recognition before fine-tuning, not the final metric.

## Method

Three prompt variants (`example`, `fewshot`, `fewshot-prefill`) were evaluated identically on both 4-bit MLX conversions using greedy decoding, `max_tokens=512`, and the full `valid` split (`n=500`). Each results file under `results/zeroshot-*/valid.json` records the commit SHA, `gold_sha256`, `model_sha256`, and `mlx`/`mlx_lm` versions.

## Results

| System | Prompt | Exact F1 | Partial F1 | Exact P | Exact R | Parse-fail rate | Hallucinated | Invalid | Median tok/s | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| zeroshot-eurollm-1.7b-4bit-example | example | 0.007 | 0.007 | 0.069 | 0.004 | 0.960 | 24 | 16 | 69.8 | 1.52 |
| zeroshot-eurollm-1.7b-4bit-fewshot-prefill | fewshot-prefill | 0.042 | 0.045 | 0.030 | 0.069 | 0.082 | 1054 | 27 | 72.5 | 1.84 |
| zeroshot-eurollm-1.7b-4bit-fewshot | fewshot | 0.058 | 0.063 | 0.042 | 0.094 | 0.058 | 979 | 22 | 64.6 | 1.84 |
| zeroshot-salamandra-2b-4bit-example | example | 0.021 | 0.030 | 0.015 | 0.031 | 0.312 | 938 | 59 | 121.4 | 1.92 |
| zeroshot-salamandra-2b-4bit-fewshot-prefill | fewshot-prefill | 0.116 | 0.143 | 0.088 | 0.171 | 0.024 | 697 | 87 | 100.4 | 2.20 |
| zeroshot-salamandra-2b-4bit-fewshot | fewshot | 0.128 | 0.144 | 0.111 | 0.152 | 0.016 | 474 | 95 | 100.7 | 2.20 |

| Key | zeroshot-eurollm-1.7b-4bit-example | zeroshot-eurollm-1.7b-4bit-fewshot-prefill | zeroshot-eurollm-1.7b-4bit-fewshot | zeroshot-salamandra-2b-4bit-example | zeroshot-salamandra-2b-4bit-fewshot-prefill | zeroshot-salamandra-2b-4bit-fewshot |
|---|---|---|---|---|---|---|
| lang:de | 0.014 | 0.061 | 0.061 | 0.010 | 0.114 | 0.109 |
| lang:fr | 0.000 | 0.050 | 0.074 | 0.042 | 0.116 | 0.139 |
| lang:it | 0.000 | 0.029 | 0.045 | 0.010 | 0.125 | 0.150 |
| lang:es | 0.013 | 0.027 | 0.054 | 0.024 | 0.111 | 0.117 |

| Key | zeroshot-eurollm-1.7b-4bit-example | zeroshot-eurollm-1.7b-4bit-fewshot-prefill | zeroshot-eurollm-1.7b-4bit-fewshot | zeroshot-salamandra-2b-4bit-example | zeroshot-salamandra-2b-4bit-fewshot-prefill | zeroshot-salamandra-2b-4bit-fewshot |
|---|---|---|---|---|---|---|
| type:PERSON | 0.000 | 0.126 | 0.231 | 0.000 | 0.254 | 0.291 |
| type:EMAIL | 0.031 | 0.130 | 0.134 | 0.000 | 0.276 | 0.241 |
| type:PHONE | 0.050 | 0.081 | 0.122 | 0.132 | 0.113 | 0.149 |
| type:ADDRESS | 0.000 | 0.034 | 0.037 | 0.010 | 0.063 | 0.051 |
| type:DATE_OF_BIRTH | 0.000 | 0.021 | 0.027 | 0.035 | 0.158 | 0.198 |
| type:NATIONAL_ID | 0.000 | 0.004 | 0.000 | 0.038 | 0.035 | 0.067 |
| type:TAX_ID | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| type:FINANCIAL_ACCOUNT | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| type:CREDENTIAL | 0.000 | 0.024 | 0.025 | 0.000 | 0.122 | 0.100 |
| type:IP_ADDRESS | n/a | n/a | n/a | n/a | n/a | n/a |

## Failure modes

- **Salamandra-2B (`fewshot`, best variant):**
  - Parse failures (8/500, 1.6%) come mainly from unescaped double quotes inside extracted strings (for example passwords), occasional conversational replies, or truncation on long lists.
  - Hallucinations (474) frequently copy values from the few-shot demonstrations (`+49 30 1234567`, `Marco Rinaldi`, `lgarcia84`, `12345678Z`), and the model invents out-of-schema types (`LICENSE_NUMBER`, 95 invalid items).
  - Pre-starting the answer with `{"entities": [` (`fewshot-prefill`) raises recall slightly (0.171 vs 0.152) but increases hallucinations (697 vs 474), lowering F1.
- **EuroLLM-1.7B (`fewshot`, best variant):**
  - Under `example` (no few-shot), EuroLLM fails to produce JSON on 480/500 examples (96.0%), replying conversationally instead.
  - Under `fewshot`, parse failures (29/500, 5.8%) are dominated by repetition loops of the final demonstration (`{"type": "CREDENTIAL", "text": "lgarcia84"}`) until hitting `max_tokens=512`.
  - Hallucinations (979, >2× Salamandra) heavily repeat demonstration values (`lgarcia84`, `12345678Z`) or fabricate plausible emails (`sunyoung@example.com`).

## Decision

Chosen base: **`BSC-LT/salamandra-2b-instruct`**.

1. **Exact F1 on `valid`:** Salamandra-2B (`fewshot`) reaches **0.128** vs EuroLLM-1.7B (`fewshot`) **0.058** — more than 2× higher overall and ahead in every language (`de`, `fr`, `it`, `es`).
2. **Parse-failure rate:** **0.016** (8/500) vs **0.058** (29/500).
3. **Speed and memory:** **100.7 tok/s** at **2.20 GB** peak vs **64.6 tok/s** at **1.84 GB** peak — ~1.6× faster and still well within the 11 GB budget.
4. **Licence and chat template:** both are Apache 2.0 and render ChatML (`<|im_start|>`/`<|im_end|>`) cleanly with system-role support; Salamandra is also ungated on Hugging Face.

## Consequences

- Fine-tuning uses `models/salamandra-2b-4bit` (`BSC-LT/salamandra-2b-instruct`), and the training prompt stays `SYSTEM_PROMPT` (`example`).
- The zero-shot baseline reported next to the fine-tuned model is `zeroshot-salamandra-2b-4bit-fewshot` (exact F1 0.128 on `valid`).
