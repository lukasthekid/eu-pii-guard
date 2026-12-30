# LinkedIn Launch Post (Final)

## Media Attachment

LinkedIn does not allow attaching both a video and a separate image in a single post.
Upload the combined MP4 that plays the animated CLI demo and transitions directly into the clean per-language heatmap (Slide 4, no header/footer):

- `docs/launch/export/linkedin-combined-demo-and-languages.mp4`

*(Alternative: if you prefer a static image post instead of video, upload `docs/launch/export/slide-04-languages.png` and put the demo GIF link in the first comment.)*

---

## Main Post Copy (paste as plain text)

I spent my Christmas break fine-tuning a 2B European LLM on my MacBook to redact GDPR personal data.

It beat Microsoft Presidio by more than 3x and beat Mistral-7B out of the box.

Then boring regex and a tiny non-LLM model humbled me.

If you have worked on GenAI in Europe (banking, insurance, legal, HR, support), you know the bottleneck. Teams want to run AI on emails, claims, and contracts, but GDPR blocks sending raw names, IBANs, phone numbers, and IDs to external APIs. PII redaction is the layer that strips personal data before text ever leaves your environment, and sending sensitive docs to a US API just to clean them defeats the point.

So I built redaktPII, an open-source offline benchmark and redaction tool across German, French, Italian, and Spanish. Everything was trained and run locally on a 16 GB MacBook Pro with zero cloud GPUs.

Here is how five setups scored on 1,000 real multilingual test documents (Exact F1):

- Microsoft Presidio: 0.18 (and it flagged 156 numeric IDs inside URLs as PII, mostly phone numbers)
- Mistral-7B zero-shot: 0.41 (great on clean templates, fragile on messy real text)
- Salamandra-2B fine-tuned locally: 0.56 (2.3 GB RAM, 0 URL false positives)
- GLiNER (tiny non-LLM NER model): 0.57 (12x faster, ~38 ms, zero hallucinations, Apache-2.0)
- redaktPII (fine-tuned 2B LLM + deterministic rules): 0.62 (best overall)

A few honest lessons from actually measuring instead of guessing:

Don't ask an LLM to do regex's job. Adding deterministic checksum and pattern rules for emails, phone numbers, and IBANs pushed our fine-tuned 2B model from 0.56 to 0.62 (phone F1 alone jumped from 0.50 to 0.93).

You often don't need a generative LLM at all. GLiNER matched our fine-tuned model out of the box, ran 12x faster, and has a commercial-friendly licence. Where the fine-tuned LLM still clearly won was messy European street addresses and unstructured context.

Data quality beat model tuning. I manually audited 50 test examples and found labelling errors in roughly 10% of them. Checking 50 documents by hand taught me more than a week of hyperparameter sweeps.

The whole thing is open source (pip install redaktpii), runs 100% offline, and the Hugging Face team even spun up a live browser demo for it on ZeroGPU so you can test it without installing anything.

Links to the live demo, GitHub repo, full benchmark report, and weights are in the first comment.

How are you handling PII redaction before LLMs in regulated EU projects right now?

---

## First Comment (paste immediately after publishing)

Here are all the links:

- Live browser demo (Hugging Face Space, use fake data only): https://huggingface.co/spaces/hugging-apps/redaktpii-pii-redaction
- GitHub repo & full benchmark report: https://github.com/lukasthekid/redaktPII
- PyPI package (pip install redaktpii): https://pypi.org/project/redaktpii/
- Apple Silicon weights (MLX): https://huggingface.co/lukastuwien/redaktPII-salamandra-2b-mlx
- Linux / GPU weights (Transformers): https://huggingface.co/lukastuwien/redaktPII-salamandra-2b

Huge thanks to Barcelona Supercomputing Center for open-sourcing Salamandra-2B and to @Apolinário Passos / Hugging Face for spinning up the ZeroGPU demo Space!
