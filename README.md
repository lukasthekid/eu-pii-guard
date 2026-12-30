<p align="center">
  <a href="https://github.com/lukasthekid/redaktPII">
    <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/assets/banner.png" alt="redaktPII — Offline GDPR PII Redaction for DE, FR, IT, and ES" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/hugging-apps/redaktpii-pii-redaction"><img src="https://img.shields.io/badge/Live%20Demo-HF%20Space-C07030?style=flat-square&logo=huggingface&logoColor=F0E8D2&labelColor=232E26" alt="Live Demo on Hugging Face Spaces" /></a>
  <a href="https://pypi.org/project/redaktpii/"><img src="https://img.shields.io/pypi/v/redaktpii?style=flat-square&logo=pypi&logoColor=F0E8D2&label=PyPI&labelColor=232E26&color=C07030" alt="PyPI version" /></a>
  <a href="https://github.com/lukasthekid/redaktPII/releases"><img src="https://img.shields.io/github/v/release/lukasthekid/redaktPII?style=flat-square&logo=github&logoColor=F0E8D2&label=Release&labelColor=232E26&color=2E3D30" alt="GitHub Release" /></a>
  <a href="https://huggingface.co/lukastuwien/redaktPII-salamandra-2b-mlx"><img src="https://img.shields.io/badge/Hugging%20Face-MLX%20Weights-C07030?style=flat-square&logo=huggingface&logoColor=F0E8D2&labelColor=232E26" alt="Hugging Face MLX Weights" /></a>
  <a href="https://huggingface.co/lukastuwien/redaktPII-salamandra-2b"><img src="https://img.shields.io/badge/Hugging%20Face-Transformers-2E3D30?style=flat-square&logo=huggingface&logoColor=F0E8D2&labelColor=232E26" alt="Hugging Face Transformers Weights" /></a>
  <a href="https://pypi.org/project/redaktpii/"><img src="https://img.shields.io/pypi/pyversions/redaktpii?style=flat-square&logo=python&logoColor=F0E8D2&label=Python&labelColor=232E26&color=2E3D30" alt="Python 3.12+" /></a>
  <a href="https://github.com/lukasthekid/redaktPII/blob/main/LICENSE"><img src="https://img.shields.io/badge/Code-MIT-2E3D30?style=flat-square&labelColor=232E26" alt="Code License: MIT" /></a>
  <a href="https://huggingface.co/lukastuwien/redaktPII-salamandra-2b-mlx"><img src="https://img.shields.io/badge/Weights-CC--BY--NC--4.0-7A4E24?style=flat-square&labelColor=232E26" alt="Weights License: CC-BY-NC-4.0" /></a>
</p>

<p align="center">
  <a href="#quickstart-100-offline">Quickstart</a> &nbsp;/&nbsp;
  <a href="#demo">Demo</a> &nbsp;/&nbsp;
  <a href="#how-it-works">How It Works</a> &nbsp;/&nbsp;
  <a href="#benchmark-results">Benchmarks</a> &nbsp;/&nbsp;
  <a href="#models--links">Models &amp; Links</a> &nbsp;/&nbsp;
  <a href="#limitations">Limitations</a>
</p>

---

**redaktPII** detects and redacts GDPR personal data in **German, French, Italian, and Spanish** completely offline. It pairs a sovereign European 2B LLM ([`BSC-LT/salamandra-2b-instruct`](https://huggingface.co/BSC-LT/salamandra-2b-instruct)), QLoRA fine-tuned on a 16 GB MacBook Pro with **Apple MLX** (no cloud GPUs), with deterministic regex and checksum rules so zero sensitive text ever leaves your machine.

## Demo

Try it in your browser right now on **[Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/redaktpii-pii-redaction)** (use fake/synthetic data only), or watch `pip install redaktpii` vs. zero-shot Mistral-7B on Spanish PII below:

<p align="center">
  <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/assets/demo.gif" alt="redaktPII terminal demo comparing Mistral-7B vs redaktPII on Spanish PII" width="760" />
</p>

## Why this project

Sending customer support tickets, legal notes, or HR documents to a US-hosted API just to strip PII defeats the point of GDPR data minimization. `redaktPII` shows that a 2B-parameter European open-weight model fine-tuned locally on Apple Silicon and paired with boring deterministic rules:

- **More than triples Microsoft Presidio's Exact F1** on multilingual European PII (`0.616` hybrid / `0.557` pure QLoRA vs. `0.178` on the 1,000-example `test` split).
- **Outperforms zero-shot Mistral-7B by +20.3 F1 points** (`0.616` vs. `0.413`) while running in less than half the memory (`2.31 GB` vs. `4.85 GB`).
- **Eliminates URL-digit false positives** (`0` URL false positives for `redaktPII` vs. Presidio's `156`, including `121` URL IDs misclassified as `PHONE` on our 200-example hard-negative URL benchmark).
- **Runs at ~97 tokens/sec in 2.31 GB peak RAM** completely offline on a 16 GB MacBook Pro (and runs via `transformers` on Linux, Windows, and GPUs).

## How it works

Don't use an LLM for everything. `redaktPII` splits the 10 GDPR entity types across two layers and merges their aligned character spans (rule spans win on overlap):

| Layer | Responsibility | Entity Types |
|---|---|---|
| **Deterministic rules** | Sub-millisecond regex + checksum validators (URL-safe, mod-97 IBAN, Luhn) | `EMAIL`, `PHONE`, `FINANCIAL_ACCOUNT`, `IP_ADDRESS` |
| **Fine-tuned Salamandra-2B** | Contextual European entities that require language understanding | `PERSON`, `ADDRESS`, `DATE_OF_BIRTH`, `NATIONAL_ID`, `TAX_ID`, `CREDENTIAL` |

Combining the two jumps `PHONE` Exact F1 from `0.50` to `0.93` (+0.43) and `EMAIL` / `FINANCIAL_ACCOUNT` recall dramatically while keeping `0` URL false positives.

## Quickstart (100% Offline)

### 1. Install

```bash
pip install redaktpii
```

Or from source:

```bash
git clone https://github.com/lukasthekid/redaktPII.git
cd redaktPII
uv sync
```

### 2. Offline CLI (`redaktpii redact`)

Weights download once from the Hugging Face Hub on first run (`mlx` automatically on Apple Silicon, `transformers` elsewhere). After that, `redaktpii` runs 100% offline (`HF_HUB_OFFLINE=1`):

```bash
echo "Bitte kontaktieren Sie Anna Weber unter anna.weber@example.de." \
  | redaktpii redact
# Bitte kontaktieren Sie [PERSON] unter [EMAIL].
```

Return aligned character offsets as JSON:

```bash
HF_HUB_OFFLINE=1 redaktpii redact --json < document.txt
```

Useful flags:
- `--model PATH` / `--adapter PATH` to point at any local model directory
- `--backend mlx|transformers` to override automatic backend selection
- `--no-rules` to disable the deterministic regex/checksum layer and run the LLM alone

### 3. Python API

```python
from redaktpii.infer.loading import load_generator
from redaktpii.infer.predict import predict_hybrid
from redaktpii.infer.redact import redact

generate = load_generator()
text = "Je m'appelle Jean Dupont, joignable sur jean.dupont@example.fr."
prediction = predict_hybrid(text, generate)
print(redact(text, prediction.spans))
# Je m'appelle [PERSON], joignable sur [EMAIL].
```

### 4. Offline Gradio Demo

```bash
uv sync --extra demo
uv run python demo/app.py
```

Opens at `http://127.0.0.1:7860` with `HF_HUB_OFFLINE=1`, `GRADIO_ANALYTICS_ENABLED=False`, color-coded entity highlights, live latency / tokens/sec / peak RAM stats, and built-in DE/FR/IT/ES examples.

## Benchmark Results

Full tables (per-language, per-entity-type, synthetic split, hard negatives, error analysis, and validation sweep) are generated deterministically in [`docs/results.md`](https://github.com/lukasthekid/redaktPII/blob/main/docs/results.md).

<p align="center">
  <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/figures/f1_by_system.png" alt="redaktPII leads local GDPR redaction across 1,000 European documents" width="100%" />
</p>

### Main Test Split (`test`, n = 1,000, DE / FR / IT / ES)

| System | Exact F1 | Partial F1 | Exact P | Exact R | Parse-fail | Median tok/s | Peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle` (ceiling) | 0.999 | 0.999 | 0.999 | 0.999 | 0.000 | n/a | n/a |
| `presidio` (Microsoft Presidio) | 0.178 | 0.281 | 0.151 | 0.216 | 0.000 | n/a | n/a |
| `rules` (deterministic regex + checksums) | 0.262 | 0.272 | 0.941 | 0.152 | 0.000 | n/a | n/a |
| `gliner` (`gliner_multi_pii-v1`, thr=0.95) | 0.572 | 0.639 | 0.613 | 0.537 | 0.000 | n/a (23.7 ex/s) | 2.90 |
| `zeroshot-salamandra-2b-4bit-fewshot` | 0.112 | 0.128 | 0.097 | 0.132 | 0.018 | 92.5 | 2.20 |
| `zeroshot-mistral-7b-4bit` | 0.413 | 0.450 | 0.335 | 0.538 | 0.010 | 36.4 | 4.85 |
| `qlora-best` (4-bit base + bf16 LoRA) | 0.557 | 0.576 | 0.620 | 0.505 | 0.000 | 97.3 | 2.31 |
| **`hybrid-qlora-best` (`redaktPII`: rules + QLoRA)** | **0.616** | **0.641** | **0.658** | **0.579** | **0.000** | **63.9\*** | **2.31** |
| `finetuned-bf16` | 0.563 | 0.584 | 0.631 | 0.508 | 0.000 | 44.2 | 4.96 |
| `finetuned-8bit` | 0.557 | 0.577 | 0.621 | 0.504 | 0.000 | 74.7 | 3.01 |
| `finetuned-4bit` (fused) | 0.476 | 0.494 | 0.660 | 0.372 | 0.000 | 139.8 | 1.97 |

*\*`hybrid-qlora-best` runs the exact same MLX LLM generation as `qlora-best` plus sub-millisecond regex rules; the lower `63.9` vs `97.3` tok/s on `test` reflects laptop thermal throttling across separate runs (`hybrid-qlora-best` measured `91.8` tok/s on `test_synthetic` and `104.0` tok/s on `test_hard_negatives`).*

### Per-Language Breakdown

<p align="center">
  <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/figures/lang_heatmap.png" alt="Per-language Exact F1 heatmap across DE, FR, IT, and ES" width="100%" />
</p>

### Quantization Trade-off on Apple Silicon

Fusing and re-quantizing to 4-bit (`finetuned-4bit`) drops Exact F1 by 8.1 points (`0.557` to `0.476`), whereas serving the **unfused 4-bit base + bf16 LoRA (`qlora-best`)** matches 8-bit quality (`0.557`) while running faster (`97.3` vs. `74.7` tok/s) and using less memory (`2.31` vs. `3.01` GB).

<p align="center">
  <img src="https://raw.githubusercontent.com/lukasthekid/redaktPII/main/docs/figures/quantization_tradeoff.png" alt="Quantization trade-off on Apple Silicon showing 4-bit base + bf16 LoRA on the Pareto frontier" width="100%" />
</p>

### Hard-Negative URL Benchmark (`test_hard_negatives`, n = 200)

Inspired by real-world PII guardrails flagging numeric IDs inside URLs (e.g. `https://docs.example.eu/orders/20268492-10293847`) as phone numbers:

- **`presidio`**: `156` false positives inside URLs (`121` flagged as `PHONE`).
- **`qlora-best`**: `0` false positives inside URLs, despite never seeing digit-heavy URLs during training.
- **`hybrid-qlora-best` (`redaktPII` default)**: `0` false positives inside URLs (`0.924` Exact F1, `12` total FPs vs. `19` for `qlora-best` alone).
- **`gliner`**: `0` false positives overall (`0.998` Exact F1).

## Models & Links

| Resource | Link | Details |
|---|---|---|
| **Live Browser Demo** | [Hugging Face Space](https://huggingface.co/spaces/hugging-apps/redaktpii-pii-redaction) | Interactive Gradio app on ZeroGPU (use fake data only) |
| **PyPI Package** | [`redaktpii` on PyPI](https://pypi.org/project/redaktpii/) | `pip install redaktpii` (MIT) |
| **Apple Silicon Weights (MLX)** | [`lukastuwien/redaktPII-salamandra-2b-mlx`](https://huggingface.co/lukastuwien/redaktPII-salamandra-2b-mlx) | 4-bit base + bf16 LoRA, 2.31 GB RAM, ~97 tok/s (CC-BY-NC-4.0) |
| **Cross-Platform Weights (Transformers)** | [`lukastuwien/redaktPII-salamandra-2b`](https://huggingface.co/lukastuwien/redaktPII-salamandra-2b) | Merged bf16 weights for Linux, Windows, CPU/GPU (CC-BY-NC-4.0) |
| **GitHub Releases** | [github.com/lukasthekid/redaktPII/releases](https://github.com/lukasthekid/redaktPII/releases) | Tagged releases & changelogs |
| **Base Model** | [`BSC-LT/salamandra-2b-instruct`](https://huggingface.co/BSC-LT/salamandra-2b-instruct) | Sovereign EU LLM by Barcelona Supercomputing Center (Apache-2.0) |

## Reproduce Reports & Tests

```bash
uv run pytest -q
uv run python scripts/make_report.py
```

## Limitations

- **Dataset label noise**: A manual audit of 50 `test` examples ([`docs/label-audit.md`](https://github.com/lukasthekid/redaktPII/blob/main/docs/label-audit.md)) found in-schema label errors in 10% of examples (95% CI 4–21%), mostly unlabelled PII (~12% of true PII spans), so absolute precision is understated, while the gaps between systems remain far larger than the noise.
- **Recall ceiling**: Exact recall is `0.579` on noisy multilingual text. Do not rely on any single automated model as the sole safeguard for compliance-critical redaction; pair it with human review or layered controls.
- **Oracle ceiling is `0.999`, not `1.0`**: Models emit entity text, not offsets, so `align` places each item at its first unused occurrence. One `test` gold span (`ai4p-328263`, a one-character `CREDENTIAL` `"N"`) occurs earlier in the text, which costs the oracle 1 FP + 1 FN out of 1,051 spans.
- **Entity coverage**: `IP_ADDRESS` has `0` support in the main `test` split and is evaluated only on `test_synthetic` (`n/a` in `test` tables).
- **Non-commercial training data**: `ai4privacy/pii-masking-400k` carries a custom non-commercial licence, so the published weights are for non-commercial use only (CC-BY-NC-4.0).

## Docs & Architecture

- Benchmark report: [`docs/results.md`](https://github.com/lukasthekid/redaktPII/blob/main/docs/results.md)
- Label audit: [`docs/label-audit.md`](https://github.com/lukasthekid/redaktPII/blob/main/docs/label-audit.md)
- Base model decision record: [`docs/decisions/0001-base-model.md`](https://github.com/lukasthekid/redaktPII/blob/main/docs/decisions/0001-base-model.md)
- Design spec: [`docs/superpowers/specs/2026-12-22-eu-pii-guard-design.md`](https://github.com/lukasthekid/redaktPII/blob/main/docs/superpowers/specs/2026-12-22-eu-pii-guard-design.md)
- Brand assets: [`docs/assets/logo.svg`](https://github.com/lukasthekid/redaktPII/blob/main/docs/assets/logo.svg), [`docs/assets/banner.png`](https://github.com/lukasthekid/redaktPII/blob/main/docs/assets/banner.png)
- Agentic coding setup: [`AGENTS.md`](https://github.com/lukasthekid/redaktPII/blob/main/AGENTS.md), `.cursor/rules/`, and `.cursor/skills/`

## Licences

- **Code in this repository**: [MIT](https://github.com/lukasthekid/redaktPII/blob/main/LICENSE).
- **Fine-tuned weights**: **CC-BY-NC-4.0**, non-commercial use only, on Hugging Face as [`lukastuwien/redaktPII-salamandra-2b`](https://huggingface.co/lukastuwien/redaktPII-salamandra-2b) (`transformers`) and [`lukastuwien/redaktPII-salamandra-2b-mlx`](https://huggingface.co/lukastuwien/redaktPII-salamandra-2b-mlx) (Apple MLX).
- **Base model**: `BSC-LT/salamandra-2b-instruct` (Apache-2.0).
- **Training/eval dataset**: `ai4privacy/pii-masking-400k` by [AI4Privacy](https://huggingface.co/ai4privacy) (custom non-commercial licence; processed data is not committed to this repo). For commercial use of models trained on it, contact `licensing@ai4privacy.com`.
