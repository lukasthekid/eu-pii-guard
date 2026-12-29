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
| rules | example | 0.262 | 0.272 | 0.941 | 0.152 | 0.000 | 0 | 0 | n/a | n/a |
| gliner | example | 0.572 | 0.639 | 0.613 | 0.537 | 0.000 | 0 | 0 | n/a | 2.90 |
| zeroshot-salamandra-2b-4bit-fewshot | fewshot | 0.112 | 0.128 | 0.097 | 0.132 | 0.018 | 942 | 197 | 92.5 | 2.20 |
| qlora-best | example | 0.557 | 0.576 | 0.620 | 0.505 | 0.000 | 77 | 0 | 97.3 | 2.31 |
| hybrid-qlora-best | example | 0.616 | 0.641 | 0.658 | 0.579 | 0.000 | 77 | 0 | 63.9 | 2.31 |
| finetuned-bf16 | example | 0.563 | 0.584 | 0.631 | 0.508 | 0.000 | 74 | 1 | 44.2 | 4.96 |
| finetuned-8bit | example | 0.557 | 0.577 | 0.621 | 0.504 | 0.000 | 75 | 0 | 74.7 | 3.01 |
| finetuned-4bit | example | 0.476 | 0.494 | 0.660 | 0.372 | 0.000 | 41 | 4 | 139.8 | 1.97 |
| zeroshot-mistral-7b-4bit | fewshot | 0.413 | 0.450 | 0.335 | 0.538 | 0.010 | 43 | 525 | 36.4 | 4.85 |

### Per-Language Exact F1

| Language | Support | oracle | presidio | rules | gliner | zeroshot-salamandra-2b-4bit-fewshot | qlora-best | hybrid-qlora-best | finetuned-bf16 | finetuned-8bit | finetuned-4bit | zeroshot-mistral-7b-4bit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 304 | 1.000 | 0.215 | 0.279 | 0.579 | 0.081 | 0.550 | 0.618 | 0.546 | 0.544 | 0.460 | 0.412 |
| fr | 249 | 1.000 | 0.139 | 0.256 | 0.590 | 0.143 | 0.536 | 0.600 | 0.545 | 0.535 | 0.468 | 0.428 |
| it | 246 | 1.000 | 0.153 | 0.235 | 0.496 | 0.091 | 0.528 | 0.584 | 0.541 | 0.529 | 0.475 | 0.362 |
| es | 252 | 0.996 | 0.205 | 0.273 | 0.621 | 0.135 | 0.613 | 0.662 | 0.622 | 0.620 | 0.504 | 0.445 |

### Per-Entity-Type Exact F1

| Entity Type | Support | oracle | presidio | rules | gliner | zeroshot-salamandra-2b-4bit-fewshot | qlora-best | hybrid-qlora-best | finetuned-bf16 | finetuned-8bit | finetuned-4bit | zeroshot-mistral-7b-4bit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PERSON | 265 | 1.000 | 0.087 | 0.000 | 0.587 | 0.160 | 0.666 | 0.674 | 0.677 | 0.678 | 0.676 | 0.433 |
| EMAIL | 88 | 1.000 | 0.989 | 0.932 | 0.944 | 0.271 | 0.706 | 0.877 | 0.701 | 0.701 | 0.632 | 0.881 |
| PHONE | 81 | 1.000 | 0.315 | 0.943 | 0.865 | 0.099 | 0.500 | 0.932 | 0.509 | 0.539 | 0.449 | 0.834 |
| ADDRESS | 189 | 1.000 | 0.152 | 0.000 | 0.291 | 0.069 | 0.531 | 0.532 | 0.526 | 0.521 | 0.321 | 0.332 |
| DATE_OF_BIRTH | 51 | 1.000 | 0.000 | 0.000 | 0.667 | 0.214 | 0.389 | 0.389 | 0.394 | 0.389 | 0.378 | 0.607 |
| NATIONAL_ID | 121 | 1.000 | 0.015 | 0.000 | 0.439 | 0.077 | 0.390 | 0.392 | 0.410 | 0.376 | 0.276 | 0.490 |
| TAX_ID | 31 | 1.000 | 0.000 | 0.000 | 0.778 | 0.000 | 0.342 | 0.342 | 0.333 | 0.372 | 0.326 | 0.376 |
| FINANCIAL_ACCOUNT | 87 | 1.000 | 0.060 | 0.066 | 0.713 | 0.000 | 0.590 | 0.606 | 0.586 | 0.567 | 0.238 | 0.274 |
| CREDENTIAL | 138 | 0.993 | 0.000 | 0.000 | 0.322 | 0.093 | 0.448 | 0.464 | 0.456 | 0.440 | 0.408 | 0.168 |
| IP_ADDRESS | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

> **GLiNER note (`urchade/gliner_multi_pii-v1`, Apache-2.0):** Fine-tuned from `urchade/gliner_multi-v2.1` on `urchade/synthetic-pii-ner-mistral-v1` (synthetic Mistral data, not `ai4privacy/pii-masking-400k`), so there is no direct ai4privacy test contamination; `qlora-best` is in-domain on `test` whereas GLiNER is out-of-domain. Detection threshold (`0.95`) was selected on `valid` only. Throughput on `test`: 23.7 examples/sec.

## Hybrid Rules + Model Study

Deterministic regex + checksum detectors (`EMAIL`, `IP_ADDRESS`, `FINANCIAL_ACCOUNT`, URL-safe `PHONE`) unioned with `qlora-best`; rule spans win on overlap.

| Entity Type | Support | rules P/R/F1 | qlora-best P/R/F1 | hybrid-qlora-best P/R/F1 |
|---|---|---|---|---|
| PERSON | 265 | n/a / 0.000 / 0.000 | 0.588 / 0.766 / 0.666 | 0.602 / 0.766 / 0.674 |
| EMAIL | 88 | 0.932 / 0.932 / 0.932 | 0.831 / 0.614 / 0.706 | 0.828 / 0.932 / 0.877 |
| PHONE | 81 | 0.962 / 0.926 / 0.943 | 0.903 / 0.346 / 0.500 | 0.927 / 0.938 / 0.932 |
| ADDRESS | 189 | n/a / 0.000 / 0.000 | 0.683 / 0.434 / 0.531 | 0.689 / 0.434 / 0.532 |
| DATE_OF_BIRTH | 51 | n/a / 0.000 / 0.000 | 0.667 / 0.275 / 0.389 | 0.667 / 0.275 / 0.389 |
| NATIONAL_ID | 121 | n/a / 0.000 / 0.000 | 0.476 / 0.331 / 0.390 | 0.482 / 0.331 / 0.392 |
| TAX_ID | 31 | n/a / 0.000 / 0.000 | 0.700 / 0.226 / 0.342 | 0.700 / 0.226 / 0.342 |
| FINANCIAL_ACCOUNT | 87 | 0.750 / 0.035 / 0.066 | 0.593 / 0.586 / 0.590 | 0.602 / 0.609 / 0.606 |
| CREDENTIAL | 138 | n/a / 0.000 / 0.000 | 0.553 / 0.377 / 0.448 | 0.605 / 0.377 / 0.464 |
| IP_ADDRESS | 0 | n/a | n/a | n/a |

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
| rules | example | 0.448 | 0.448 | 1.000 | 0.288 | 0.000 | 0 | 0 | n/a | n/a |
| gliner | example | 0.896 | 0.896 | 0.999 | 0.812 | 0.000 | 0 | 0 | n/a | 2.91 |
| zeroshot-salamandra-2b-4bit-fewshot | fewshot | 0.331 | 0.331 | 0.480 | 0.252 | 0.013 | 327 | 7 | 92.3 | 2.17 |
| qlora-best | example | 0.628 | 0.637 | 0.907 | 0.481 | 0.000 | 41 | 0 | 84.5 | 2.07 |
| hybrid-qlora-best | example | 0.814 | 0.821 | 0.936 | 0.720 | 0.000 | 41 | 0 | 91.8 | 2.15 |
| finetuned-bf16 | example | 0.628 | 0.636 | 0.903 | 0.481 | 0.000 | 39 | 0 | 41.9 | 4.96 |
| finetuned-8bit | example | 0.624 | 0.632 | 0.896 | 0.479 | 0.000 | 41 | 0 | 74.5 | 2.89 |
| finetuned-4bit | example | 0.568 | 0.572 | 0.890 | 0.417 | 0.000 | 24 | 0 | 113.5 | 1.77 |
| zeroshot-mistral-7b-4bit | fewshot | 0.909 | 0.910 | 0.943 | 0.877 | 0.000 | 19 | 36 | 38.2 | 4.85 |

### Per-Language Exact F1

| Language | Support | presidio | rules | gliner | zeroshot-salamandra-2b-4bit-fewshot | qlora-best | hybrid-qlora-best | finetuned-bf16 | finetuned-8bit | finetuned-4bit | zeroshot-mistral-7b-4bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| de | 548 | 0.493 | 0.531 | 0.879 | 0.139 | 0.665 | 0.896 | 0.677 | 0.672 | 0.732 | 0.925 |
| fr | 562 | 0.549 | 0.417 | 0.859 | 0.384 | 0.559 | 0.772 | 0.555 | 0.531 | 0.455 | 0.929 |
| it | 538 | 0.747 | 0.365 | 0.958 | 0.290 | 0.690 | 0.822 | 0.681 | 0.689 | 0.625 | 0.823 |
| es | 516 | 0.619 | 0.469 | 0.884 | 0.493 | 0.592 | 0.752 | 0.593 | 0.597 | 0.422 | 0.955 |

### Per-Entity-Type Exact F1

| Entity Type | Support | presidio | rules | gliner | zeroshot-salamandra-2b-4bit-fewshot | qlora-best | hybrid-qlora-best | finetuned-bf16 | finetuned-8bit | finetuned-4bit | zeroshot-mistral-7b-4bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PERSON | 400 | 0.685 | 0.000 | 0.999 | 0.538 | 0.833 | 0.833 | 0.832 | 0.833 | 0.827 | 0.912 |
| EMAIL | 206 | 1.000 | 1.000 | 1.000 | 0.000 | 0.019 | 1.000 | 0.019 | 0.019 | 0.000 | 0.983 |
| PHONE | 206 | 0.751 | 0.910 | 0.978 | 0.009 | 0.457 | 0.957 | 0.433 | 0.439 | 0.224 | 1.000 |
| ADDRESS | 206 | 0.000 | 0.000 | 0.980 | 0.742 | 0.652 | 0.652 | 0.685 | 0.671 | 0.485 | 0.990 |
| DATE_OF_BIRTH | 206 | 0.000 | 0.000 | 0.980 | 0.844 | 0.779 | 0.779 | 0.775 | 0.789 | 0.802 | 1.000 |
| NATIONAL_ID | 206 | 0.636 | 0.000 | 0.000 | 0.092 | 0.536 | 0.536 | 0.533 | 0.495 | 0.226 | 0.793 |
| TAX_ID | 152 | 0.577 | 0.000 | 1.000 | 0.000 | 0.897 | 0.897 | 0.862 | 0.863 | 0.795 | 0.896 |
| FINANCIAL_ACCOUNT | 194 | 0.785 | 1.000 | 0.842 | 0.000 | 0.371 | 0.970 | 0.392 | 0.374 | 0.224 | 0.992 |
| CREDENTIAL | 194 | 0.000 | 0.000 | 0.875 | 0.337 | 0.699 | 0.699 | 0.705 | 0.707 | 0.709 | 0.261 |
| IP_ADDRESS | 194 | 1.000 | 0.423 | 0.740 | 0.000 | 0.416 | 0.629 | 0.423 | 0.423 | 0.624 | 0.984 |

## Hard-Negative URL Benchmark (`test_hard_negatives`, n=200)

Synthetic EU texts containing digit-heavy URLs and non-PII numeric IDs (100 pure negatives, 100 mixed PII).

| System | Exact F1 | Partial F1 | Exact P | Exact R | TP | FP | FN | Median tok/s |
|---|---|---|---|---|---|---|---|---|
| presidio | 0.650 | 0.657 | 0.508 | 0.900 | 180 | 174 | 20 | n/a |
| rules | 0.616 | 0.616 | 1.000 | 0.445 | 89 | 0 | 111 | n/a |
| gliner | 0.998 | 0.998 | 1.000 | 0.995 | 199 | 0 | 1 | n/a |
| zeroshot-salamandra-2b-4bit-fewshot | 0.201 | 0.201 | 0.188 | 0.215 | 43 | 186 | 157 | 102.3 |
| qlora-best | 0.776 | 0.793 | 0.880 | 0.695 | 139 | 19 | 61 | 103.3 |
| hybrid-qlora-best | 0.924 | 0.924 | 0.938 | 0.910 | 182 | 12 | 18 | 104.0 |
| zeroshot-mistral-7b-4bit | 0.860 | 0.860 | 0.764 | 0.985 | 197 | 61 | 3 | 39.5 |

## Validation Split (`valid`, n=500)

Base-model selection and QLoRA hyperparameter sweep.

| System | Prompt | Exact F1 | Partial F1 | Exact P | Exact R | Parse-fail rate | Hallucinated | Invalid | Median tok/s | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| presidio | example | 0.188 | 0.280 | 0.157 | 0.235 | 0.000 | 0 | 0 | n/a | n/a |
| rules | example | 0.274 | 0.274 | 0.977 | 0.160 | 0.000 | 0 | 0 | n/a | n/a |
| gliner | example | 0.590 | 0.638 | 0.642 | 0.546 | 0.000 | 0 | 0 | n/a | 2.91 |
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
| qlora-best | example | 0.540 | 0.566 | 0.616 | 0.481 | 0.000 | 30 | 0 | 47.4 | 2.23 |
| hybrid-qlora-best | example | 0.616 | 0.640 | 0.667 | 0.571 | 0.000 | 30 | 0 | 48.6 | 2.23 |

## Error Analysis (`valid`)

Exact-match errors by cause (`scripts/analyze_errors.py`). Miscopied, boundary and wrong-type errors pair one gold span with one prediction, so each counts once as FN and once as FP. Miscopied = the model emitted a near-copy (similarity >= 0.8) of a same-type gold span that failed to align; missed = FN left without a prediction to pair with; spurious = aligned FP left without an unmatched overlapping gold span; hallucinated = text not found in the input. The by-type tables key missed and paired errors by gold type and spurious and hallucinated errors by predicted type, so their rows reconcile with per-type FN but not per-type FP.

| System | FN | FP | Missed | Miscopied | Boundary | Wrong type | Wrong type + boundary | Spurious | Hallucinated |
|---|---|---|---|---|---|---|---|---|---|
| presidio | 398 | 653 | 277 | 0 | 59 | 37 | 25 | 532 | 0 |
| qlora-best | 270 | 156 | 205 | 10 | 12 | 39 | 4 | 71 | 20 |

### By Entity Type: presidio

| Gold / predicted type | Missed | Miscopied | Boundary | Wrong type | Wrong type + boundary | Spurious | Hallucinated |
|---|---|---|---|---|---|---|---|
| ADDRESS | 39 | 0 | 19 | 4 | 3 | 270 | 0 |
| CREDENTIAL | 72 | 0 | 0 | 5 | 4 | 0 | 0 |
| DATE_OF_BIRTH | 22 | 0 | 0 | 0 | 0 | 0 | 0 |
| EMAIL | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| FINANCIAL_ACCOUNT | 31 | 0 | 0 | 1 | 1 | 2 | 0 |
| IP_ADDRESS | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| NATIONAL_ID | 55 | 0 | 0 | 9 | 2 | 3 | 0 |
| PERSON | 33 | 0 | 36 | 13 | 13 | 216 | 0 |
| PHONE | 17 | 0 | 3 | 0 | 1 | 39 | 0 |
| TAX_ID | 8 | 0 | 0 | 5 | 1 | 0 | 0 |

### By Language: presidio

| Language | Missed | Miscopied | Boundary | Wrong type | Wrong type + boundary | Spurious | Hallucinated |
|---|---|---|---|---|---|---|---|
| de | 76 | 0 | 18 | 7 | 4 | 96 | 0 |
| es | 70 | 0 | 14 | 8 | 7 | 169 | 0 |
| fr | 66 | 0 | 17 | 13 | 5 | 132 | 0 |
| it | 65 | 0 | 10 | 9 | 9 | 135 | 0 |

### By Text Length: presidio

| Text chars | Examples | Gold spans | Missed | Miscopied | Boundary | Wrong type | Wrong type + boundary | Spurious | Hallucinated |
|---|---|---|---|---|---|---|---|---|---|
| <100 | 83 | 55 | 23 | 0 | 9 | 5 | 6 | 39 | 0 |
| 100-199 | 313 | 311 | 164 | 0 | 38 | 23 | 14 | 314 | 0 |
| 200-399 | 103 | 150 | 88 | 0 | 11 | 9 | 4 | 177 | 0 |
| 400+ | 1 | 4 | 2 | 0 | 1 | 0 | 1 | 2 | 0 |

### Confusion Matrix: presidio

| Gold \ Predicted | ADDRESS | CREDENTIAL | DATE_OF_BIRTH | EMAIL | FINANCIAL_ACCOUNT | IP_ADDRESS | NATIONAL_ID | PERSON | PHONE | TAX_ID | NONE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ADDRESS | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 1 | 0 | 39 |
| CREDENTIAL | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 72 |
| DATE_OF_BIRTH | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| EMAIL | 0 | 0 | 0 | 45 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| FINANCIAL_ACCOUNT | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 31 |
| IP_ADDRESS | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| NATIONAL_ID | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 55 |
| PERSON | 26 | 0 | 0 | 0 | 0 | 0 | 0 | 62 | 0 | 0 | 33 |
| PHONE | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 20 | 0 | 17 |
| TAX_ID | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 8 |
| NONE | 270 | 0 | 0 | 0 | 2 | 2 | 3 | 216 | 39 | 0 | 0 |

### By Entity Type: qlora-best

| Gold / predicted type | Missed | Miscopied | Boundary | Wrong type | Wrong type + boundary | Spurious | Hallucinated |
|---|---|---|---|---|---|---|---|
| ADDRESS | 46 | 0 | 9 | 5 | 1 | 6 | 4 |
| CREDENTIAL | 34 | 1 | 1 | 13 | 0 | 9 | 0 |
| DATE_OF_BIRTH | 14 | 0 | 0 | 0 | 1 | 1 | 0 |
| EMAIL | 14 | 3 | 0 | 4 | 0 | 2 | 1 |
| FINANCIAL_ACCOUNT | 13 | 0 | 0 | 0 | 0 | 10 | 1 |
| NATIONAL_ID | 35 | 0 | 0 | 10 | 1 | 17 | 0 |
| PERSON | 18 | 5 | 2 | 0 | 0 | 26 | 14 |
| PHONE | 20 | 1 | 0 | 4 | 1 | 0 | 0 |
| TAX_ID | 11 | 0 | 0 | 3 | 0 | 0 | 0 |

### By Language: qlora-best

| Language | Missed | Miscopied | Boundary | Wrong type | Wrong type + boundary | Spurious | Hallucinated |
|---|---|---|---|---|---|---|---|
| de | 58 | 2 | 1 | 15 | 0 | 18 | 0 |
| es | 53 | 5 | 5 | 9 | 1 | 19 | 12 |
| fr | 47 | 1 | 5 | 7 | 1 | 20 | 5 |
| it | 47 | 2 | 1 | 8 | 2 | 14 | 3 |

### By Text Length: qlora-best

| Text chars | Examples | Gold spans | Missed | Miscopied | Boundary | Wrong type | Wrong type + boundary | Spurious | Hallucinated |
|---|---|---|---|---|---|---|---|---|---|
| <100 | 83 | 55 | 23 | 1 | 2 | 4 | 0 | 6 | 0 |
| 100-199 | 313 | 311 | 107 | 7 | 7 | 21 | 4 | 41 | 13 |
| 200-399 | 103 | 150 | 73 | 2 | 3 | 14 | 0 | 24 | 7 |
| 400+ | 1 | 4 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |

### Confusion Matrix: qlora-best

| Gold \ Predicted | ADDRESS | CREDENTIAL | DATE_OF_BIRTH | EMAIL | FINANCIAL_ACCOUNT | NATIONAL_ID | PERSON | PHONE | TAX_ID | NONE |
|---|---|---|---|---|---|---|---|---|---|---|
| ADDRESS | 48 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 46 |
| CREDENTIAL | 0 | 34 | 0 | 0 | 0 | 0 | 13 | 0 | 0 | 34 |
| DATE_OF_BIRTH | 0 | 0 | 7 | 0 | 0 | 1 | 0 | 0 | 0 | 14 |
| EMAIL | 1 | 2 | 0 | 27 | 1 | 0 | 0 | 0 | 0 | 14 |
| FINANCIAL_ACCOUNT | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 13 |
| NATIONAL_ID | 0 | 1 | 0 | 0 | 2 | 20 | 5 | 0 | 3 | 35 |
| PERSON | 0 | 0 | 0 | 0 | 0 | 0 | 103 | 0 | 0 | 18 |
| PHONE | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 13 | 0 | 20 |
| TAX_ID | 1 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 11 |
| NONE | 10 | 9 | 1 | 3 | 11 | 17 | 40 | 0 | 0 | 0 |
