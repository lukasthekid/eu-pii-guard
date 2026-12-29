# LinkedIn Launch Post Draft

## Post Copy

I spent my vacation fine-tuning a sovereign European LLM on my MacBook for GDPR PII redaction.

It beat Microsoft Presidio 3× and beat Mistral-7B out of the box.

Then I tested two "boring" alternatives — and they taught me the real lesson.

If you've worked on GenAI in Europe (banking, insurance, HR, legal, customer support), you've hit the same wall: you want to run AI on emails, claims, contracts, or call transcripts — but GDPR stops you from sending raw names, emails, IBANs, phone numbers, and IDs to an external API.

**PII redaction** is the privacy layer that strips personal data *before* text ever leaves your environment. Sending documents to a US API just to remove PII defeats the point.

So I built `eu-pii-guard` — a 100% offline benchmark and redaction tool across **German, French, Italian, and Spanish**, trained and run locally on a standard 16 GB MacBook Pro (no cloud GPUs).

Here is how five approaches scored on 1,000 multilingual test documents (Exact F1):

- **Microsoft Presidio** (popular open-source baseline): **0.18** — and flagged 156 numeric IDs inside URLs as PII (mostly phone numbers)
- **Mistral-7B** (out of the box): **0.41** — strong on clean synthetic templates (0.91), fragile on messy real-world text
- **Salamandra-2B, fine-tuned locally** (Barcelona Supercomputing Center): **0.56** — runs offline in 2.3 GB RAM, 0 URL false positives
- **Hybrid (fine-tuned 2B LLM + deterministic rules):** **0.62** — highest score overall
- **GLiNER** (lightweight non-LLM specialist): **0.57** (0.90 on clean text, 0.998 on tricky URLs) — **12× faster** (~38 ms), zero hallucinations, commercial Apache-2.0 licence

Four takeaways for anyone scoping or building enterprise AI guardrails:

1. **Small fine-tuned beats big zero-shot.** A 2B European model fine-tuned on a laptop beat a 7B Mistral model on messy multilingual text.
2. **Don't ask an LLM to do regex's job.** Adding simple checksum and pattern rules for emails, phone numbers, and IBANs boosted our fine-tuned LLM from 0.56 to 0.62. Boring hybrid systems still win.
3. **You might not need a generative LLM at all.** GLiNER matched our fine-tuned LLM out of the box, ran 12× faster, never hallucinated, and has a commercial-friendly licence — though our fine-tuned LLM still won clearly on messy European street addresses.
4. **Data quality is the real ceiling.** When I manually audited 50 test documents, ~10% had labelling errors in the underlying benchmark dataset. In enterprise AI, auditing 50 examples often beats a week of model tuning.

Code, full benchmark report, offline CLI, and local demo are open source on GitHub (plus fine-tuned weights on Hugging Face):
https://github.com/lukasthekid/eu-pii-guard

Curious for anyone shipping GenAI in regulated EU industries: are you handling PII redaction with rules, dedicated NER models, LLMs — or still blocked in Legal?

*(Note: personal holiday project; check employer social media / IP policy before publishing.)*

---

## 60-Second Offline Demo Video Script

1. **0:00–0:10** — Show macOS menu bar with **Wi-Fi visibly turned OFF**.
2. **0:10–0:25** — Run `echo "..." | HF_HUB_OFFLINE=1 uv run eu-pii-guard redact --json` in terminal; show instant redacted output + aligned spans.
3. **0:25–0:45** — Switch to local Gradio app (`http://127.0.0.1:7860`), click the German example containing an IBAN, email, and digit-heavy URL; click **Redact PII**; point out highlighted entities, untouched URL, and `~97 tok/s | 2.31 GB`.
4. **0:45–0:60** — Flash `docs/figures/f1_by_system.png` showing the scoreboard (Microsoft Presidio → Mistral-7B → Salamandra-2B → GLiNER → Hybrid).
