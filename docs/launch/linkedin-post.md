# LinkedIn Launch Post Draft

## Post Copy

I spent my vacation fine-tuning a sovereign European LLM on my 16 GB MacBook Pro — no cloud GPUs, no US APIs, 100% offline — to redact GDPR personal data in German, French, Italian, and Spanish.

Why? Because sending sensitive European documents to an external API just to strip PII defeats the point of GDPR data minimization.

Here is what I built (`eu-pii-guard`) and the three engineering surprises along the way:

1. **A 2B European model + QLoRA triples Presidio on multilingual PII**
   - Base model: `BSC-LT/salamandra-2b-instruct` (Apache-2.0, Barcelona Supercomputing Center)
   - Fine-tuned locally with Apple MLX (LoRA rank 8, loss on the JSON answer only, peak memory < 11 GB)
   - On 1,000 multilingual test examples (DE/FR/IT/ES):
     - Presidio: **0.178** Exact F1
     - Salamandra-2B zero-shot: **0.112** Exact F1
     - Salamandra-2B QLoRA: **0.557** Exact F1 (0.000 parse-fail rate)

2. **The quantization sweet spot isn't fused 4-bit**
   - Fusing and re-quantizing to 4-bit dropped Exact F1 by 8.1 points (`0.557 → 0.476`).
   - Serving the **unfused 4-bit base + bf16 LoRA adapter** matched 8-bit quality (`0.557` F1) while running **faster (97.3 tok/s)** and using **less RAM (2.31 GB)**.

3. **Zero false positives on digit-heavy URLs**
   - In production guardrails, regex/NER baselines love flagging long numeric IDs in URLs (`.../orders/20268492-10293847`) as phone numbers.
   - On a 200-example hard-negative URL benchmark:
     - Presidio: **156 URL false positives** (121 flagged as `PHONE`)
     - Fine-tuned Salamandra-2B: **0 URL false positives** — even though it never saw digit-heavy URLs during training.

Full code, reproducible benchmarks, offline CLI (`eu-pii-guard redact`), and Gradio demo are open source on GitHub:
https://github.com/lukasthekid/eu-pii-guard

*(Note: personal holiday project; check employer social media / IP policy before publishing.)*

---

## 60-Second Offline Demo Video Script

1. **0:00–0:10** — Show macOS menu bar with **Wi-Fi visibly turned OFF**.
2. **0:10–0:25** — Run `echo "..." | HF_HUB_OFFLINE=1 uv run eu-pii-guard redact --json` in terminal; show instant redacted output + aligned spans.
3. **0:25–0:45** — Switch to local Gradio app (`http://127.0.0.1:7860`), click the German example containing an IBAN, email, and digit-heavy URL; click **Redact PII**; point out highlighted entities, untouched URL, and `~97 tok/s | 2.31 GB`.
4. **0:45–0:60** — Click the French or Italian example, redact, and flash `docs/figures/deployment.png`.
