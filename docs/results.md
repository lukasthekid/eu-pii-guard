# Benchmark Results

Generated deterministically from committed `results/*/*.json` files via `scripts/make_report.py`.
`n/a` denotes zero gold support or metrics not applicable to a non-generative baseline.

## Figures

![F1 by System on Test Set](figures/f1_by_system.png)

![Per-Language Exact F1 Heatmap](figures/lang_heatmap.png)

![Quantization Trade-off](figures/quantization_tradeoff.png)

## Main Test Split (`test`, n=1000)

### Overall

| System | Prompt | Exact F1 | Partial F1 | Exact P | Exact R | Parse-fail rate | Hallucinated | Invalid | Median tok/s | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| oracle | n/a | 0.999 | 0.999 | 0.999 | 0.999 | 0.000 | 0 | 0 | n/a | n/a |
| presidio | example | 0.178 | 0.281 | 0.151 | 0.216 | 0.000 | 0 | 0 | n/a | n/a |
| zeroshot-salamandra-2b-4bit-fewshot | fewshot | 0.112 | 0.128 | 0.097 | 0.132 | 0.018 | 942 | 197 | 92.5 | 2.20 |
| qlora-best | example | 0.557 | 0.576 | 0.620 | 0.505 | 0.000 | 77 | 0 | 97.3 | 2.31 |
| finetuned-bf16 | example | 0.563 | 0.584 | 0.631 | 0.508 | 0.000 | 74 | 1 | 44.2 | 4.96 |
| finetuned-8bit | example | 0.557 | 0.577 | 0.621 | 0.504 | 0.000 | 75 | 0 | 74.7 | 3.01 |
| finetuned-4bit | example | 0.476 | 0.494 | 0.660 | 0.372 | 0.000 | 41 | 4 | 139.8 | 1.97 |
| zeroshot-mistral-7b-4bit | fewshot | 0.413 | 0.450 | 0.335 | 0.538 | 0.010 | 43 | 525 | 36.4 | 4.85 |

### Per-Language Exact F1

| Language | Support | oracle | presidio | zeroshot-salamandra-2b-4bit-fewshot | qlora-best | finetuned-bf16 | finetuned-8bit | finetuned-4bit | zeroshot-mistral-7b-4bit |
|---|---|---|---|---|---|---|---|---|---|
| de | 304 | 1.000 | 0.215 | 0.081 | 0.550 | 0.546 | 0.544 | 0.460 | 0.412 |
| fr | 249 | 1.000 | 0.139 | 0.143 | 0.536 | 0.545 | 0.535 | 0.468 | 0.428 |
| it | 246 | 1.000 | 0.153 | 0.091 | 0.528 | 0.541 | 0.529 | 0.475 | 0.362 |
| es | 252 | 0.996 | 0.205 | 0.135 | 0.613 | 0.622 | 0.620 | 0.504 | 0.445 |

### Per-Entity-Type Exact F1

| Entity Type | Support | oracle | presidio | zeroshot-salamandra-2b-4bit-fewshot | qlora-best | finetuned-bf16 | finetuned-8bit | finetuned-4bit | zeroshot-mistral-7b-4bit |
|---|---|---|---|---|---|---|---|---|---|
| PERSON | 265 | 1.000 | 0.087 | 0.160 | 0.666 | 0.677 | 0.678 | 0.676 | 0.433 |
| EMAIL | 88 | 1.000 | 0.989 | 0.271 | 0.706 | 0.701 | 0.701 | 0.632 | 0.881 |
| PHONE | 81 | 1.000 | 0.315 | 0.099 | 0.500 | 0.509 | 0.539 | 0.449 | 0.834 |
| ADDRESS | 189 | 1.000 | 0.152 | 0.069 | 0.531 | 0.526 | 0.521 | 0.321 | 0.332 |
| DATE_OF_BIRTH | 51 | 1.000 | 0.000 | 0.214 | 0.389 | 0.394 | 0.389 | 0.378 | 0.607 |
| NATIONAL_ID | 121 | 1.000 | 0.015 | 0.077 | 0.390 | 0.410 | 0.376 | 0.276 | 0.490 |
| TAX_ID | 31 | 1.000 | 0.000 | 0.000 | 0.342 | 0.333 | 0.372 | 0.326 | 0.376 |
| FINANCIAL_ACCOUNT | 87 | 1.000 | 0.060 | 0.000 | 0.590 | 0.586 | 0.567 | 0.238 | 0.274 |
| CREDENTIAL | 138 | 0.993 | 0.000 | 0.093 | 0.448 | 0.456 | 0.440 | 0.408 | 0.168 |
| IP_ADDRESS | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Quantization Study

| System | Quantization | Test Exact F1 | Test Partial F1 | Synth Exact F1 | Median tok/s | Peak GB |
|---|---|---|---|---|---|---|
| finetuned-bf16 | bf16 | 0.563 | 0.584 | 0.628 | 44.2 | 4.96 |
| finetuned-8bit | 8bit | 0.557 | 0.577 | 0.624 | 74.7 | 3.01 |
| finetuned-4bit | 4bit | 0.476 | 0.494 | 0.568 | 139.8 | 1.97 |
| qlora-best | 4bit | 0.557 | 0.576 | 0.628 | 97.3 | 2.31 |

## Synthetic Test Split (`test_synthetic`, n=400)

### Overall

| System | Prompt | Exact F1 | Partial F1 | Exact P | Exact R | Parse-fail rate | Hallucinated | Invalid | Median tok/s | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| presidio | example | 0.601 | 0.686 | 0.631 | 0.574 | 0.000 | 0 | 0 | n/a | n/a |
| zeroshot-salamandra-2b-4bit-fewshot | fewshot | 0.331 | 0.331 | 0.480 | 0.252 | 0.013 | 327 | 7 | 92.3 | 2.17 |
| qlora-best | example | 0.628 | 0.637 | 0.907 | 0.481 | 0.000 | 41 | 0 | 84.5 | 2.07 |
| finetuned-bf16 | example | 0.628 | 0.636 | 0.903 | 0.481 | 0.000 | 39 | 0 | 41.9 | 4.96 |
| finetuned-8bit | example | 0.624 | 0.632 | 0.896 | 0.479 | 0.000 | 41 | 0 | 74.5 | 2.89 |
| finetuned-4bit | example | 0.568 | 0.572 | 0.890 | 0.417 | 0.000 | 24 | 0 | 113.5 | 1.77 |
| zeroshot-mistral-7b-4bit | fewshot | 0.909 | 0.910 | 0.943 | 0.877 | 0.000 | 19 | 36 | 38.2 | 4.85 |

### Per-Language Exact F1

| Language | Support | presidio | zeroshot-salamandra-2b-4bit-fewshot | qlora-best | finetuned-bf16 | finetuned-8bit | finetuned-4bit | zeroshot-mistral-7b-4bit |
|---|---|---|---|---|---|---|---|---|
| de | 548 | 0.493 | 0.139 | 0.665 | 0.677 | 0.672 | 0.732 | 0.925 |
| fr | 562 | 0.549 | 0.384 | 0.559 | 0.555 | 0.531 | 0.455 | 0.929 |
| it | 538 | 0.747 | 0.290 | 0.690 | 0.681 | 0.689 | 0.625 | 0.823 |
| es | 516 | 0.619 | 0.493 | 0.592 | 0.593 | 0.597 | 0.422 | 0.955 |

### Per-Entity-Type Exact F1

| Entity Type | Support | presidio | zeroshot-salamandra-2b-4bit-fewshot | qlora-best | finetuned-bf16 | finetuned-8bit | finetuned-4bit | zeroshot-mistral-7b-4bit |
|---|---|---|---|---|---|---|---|---|
| PERSON | 400 | 0.685 | 0.538 | 0.833 | 0.832 | 0.833 | 0.827 | 0.912 |
| EMAIL | 206 | 1.000 | 0.000 | 0.019 | 0.019 | 0.019 | 0.000 | 0.983 |
| PHONE | 206 | 0.751 | 0.009 | 0.457 | 0.433 | 0.439 | 0.224 | 1.000 |
| ADDRESS | 206 | 0.000 | 0.742 | 0.652 | 0.685 | 0.671 | 0.485 | 0.990 |
| DATE_OF_BIRTH | 206 | 0.000 | 0.844 | 0.779 | 0.775 | 0.789 | 0.802 | 1.000 |
| NATIONAL_ID | 206 | 0.636 | 0.092 | 0.536 | 0.533 | 0.495 | 0.226 | 0.793 |
| TAX_ID | 152 | 0.577 | 0.000 | 0.897 | 0.862 | 0.863 | 0.795 | 0.896 |
| FINANCIAL_ACCOUNT | 194 | 0.785 | 0.000 | 0.371 | 0.392 | 0.374 | 0.224 | 0.992 |
| CREDENTIAL | 194 | 0.000 | 0.337 | 0.699 | 0.705 | 0.707 | 0.709 | 0.261 |
| IP_ADDRESS | 194 | 1.000 | 0.000 | 0.416 | 0.423 | 0.423 | 0.624 | 0.984 |

## Hard-Negative URL Benchmark (`test_hard_negatives`, n=200)

Synthetic EU texts containing digit-heavy URLs and non-PII numeric IDs (100 pure negatives, 100 mixed PII).

| System | Exact F1 | Partial F1 | Exact P | Exact R | TP | FP | FN | Median tok/s |
|---|---|---|---|---|---|---|---|---|
| presidio | 0.650 | 0.657 | 0.508 | 0.900 | 180 | 174 | 20 | n/a |
| zeroshot-salamandra-2b-4bit-fewshot | 0.201 | 0.201 | 0.188 | 0.215 | 43 | 186 | 157 | 102.3 |
| qlora-best | 0.776 | 0.793 | 0.880 | 0.695 | 139 | 19 | 61 | 103.3 |
| zeroshot-mistral-7b-4bit | 0.860 | 0.860 | 0.764 | 0.985 | 197 | 61 | 3 | 39.5 |

## Validation Split (`valid`, n=500)

Base-model selection and QLoRA hyperparameter sweep.

| System | Prompt | Exact F1 | Partial F1 | Exact P | Exact R | Parse-fail rate | Hallucinated | Invalid | Median tok/s | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| presidio | example | 0.188 | 0.280 | 0.157 | 0.235 | 0.000 | 0 | 0 | n/a | n/a |
| zeroshot-eurollm-1.7b-4bit-example | example | 0.007 | 0.007 | 0.069 | 0.004 | 0.960 | 24 | 16 | 69.8 | 1.52 |
| zeroshot-eurollm-1.7b-4bit-fewshot | fewshot | 0.058 | 0.063 | 0.042 | 0.094 | 0.058 | 979 | 22 | 64.6 | 1.84 |
| zeroshot-eurollm-1.7b-4bit-fewshot-prefill | fewshot-prefill | 0.042 | 0.045 | 0.030 | 0.069 | 0.082 | 1054 | 27 | 72.5 | 1.84 |
| zeroshot-salamandra-2b-4bit-example | example | 0.021 | 0.030 | 0.015 | 0.031 | 0.312 | 938 | 59 | 121.4 | 1.92 |
| zeroshot-salamandra-2b-4bit-fewshot | fewshot | 0.128 | 0.144 | 0.111 | 0.152 | 0.016 | 474 | 95 | 100.7 | 2.20 |
| zeroshot-salamandra-2b-4bit-fewshot-prefill | fewshot-prefill | 0.116 | 0.143 | 0.088 | 0.171 | 0.024 | 697 | 87 | 100.4 | 2.20 |
| qlora-r8-lr5e5-l16 | example | 0.540 | 0.566 | 0.616 | 0.481 | 0.000 | 30 | 0 | 52.1 | 2.23 |
| qlora-r16-lr5e5-l8 | example | 0.436 | 0.455 | 0.493 | 0.390 | 0.002 | 53 | 1 | 111.8 | 2.20 |
| qlora-r16-lr5e5-l16 | example | 0.532 | 0.560 | 0.515 | 0.550 | 0.004 | 42 | 4 | 94.9 | 2.26 |
| qlora-r16-lr1e4-l16 | example | 0.000 | 0.000 | n/a | 0.000 | 1.000 | 0 | 0 | 105.2 | 2.26 |
