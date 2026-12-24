"""Offline Gradio demo app for eu-pii-guard."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from eu_pii_guard.cli import DEFAULT_MODEL, _resolve_adapter
from eu_pii_guard.infer.highlight import spans_to_highlighted
from eu_pii_guard.infer.predict import GenerateFn, Generation, mlx_generator, predict
from eu_pii_guard.infer.redact import redact

EXAMPLES: list[list[str]] = [
    [
        (
            "Sehr geehrte Frau Anna Weber, bitte überweisen Sie den Betrag auf "
            "DE89370400440532013000 oder melden Sie sich unter anna.weber@example.de. "
            "Referenz: https://docs.example.eu/orders/20268492-10293847"
        )
    ],
    [
        (
            "Bonjour, je m'appelle Jean Dupont, né le 14/05/1988, domicilié au 12 Rue de Rivoli, "
            "75001 Paris. Vous pouvez me joindre au +33 6 12 34 56 78 ou à jean.dupont@example.fr."
        )
    ],
    [
        (
            "Gentile Marco Rossi, abbiamo aggiornato la Sua pratica presso Via Roma 45, "
            "20121 Milano. Per assistenza scriva a marco.rossi@example.it o chiami il "
            "+39 02 9876543."
        )
    ],
    [
        (
            "Estimada Lucía Fernández, su cita está confirmada para Calle Mayor 18, 28013 Madrid. "
            "Contacto: lucia.fernandez@example.es, tel. +34 612 345 678."
        )
    ],
]

COLOR_MAP: dict[str, str] = {
    "PERSON": "#DBEAFE",
    "EMAIL": "#DCFCE7",
    "PHONE": "#FEF3C7",
    "ADDRESS": "#FCE7F3",
    "DATE_OF_BIRTH": "#E0E7FF",
    "IBAN": "#FEE2E2",
    "NATIONAL_ID": "#F3E8FF",
    "CREDIT_CARD": "#FFEDD5",
}


def single_thread_generator(
    model_path: str, adapter_path: str | None, max_tokens: int = 512
) -> GenerateFn:
    # MLX streams are thread-local: loading and generation must share one thread.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
    inner = executor.submit(mlx_generator, model_path, adapter_path, max_tokens).result()

    def generate(messages: list[dict[str, str]], prefill: str = "") -> Generation:
        return executor.submit(inner, messages, prefill).result()

    return generate


def build_demo(model_path: str, adapter_path: str | None, max_tokens: int = 512) -> gr.Blocks:
    generate = single_thread_generator(model_path, adapter_path, max_tokens)

    def run_redaction(text: str):
        if not text.strip():
            return [], "", "Enter text above and click **Redact**."
        t0 = time.perf_counter()
        prediction = predict(text, generate)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        highlighted = spans_to_highlighted(text, prediction.spans)
        redacted = redact(text, prediction.spans)
        g = prediction.generation
        stats = (
            f"**Entities detected:** {len(prediction.spans)} &nbsp;|&nbsp; "
            f"**Latency:** {elapsed_ms:.0f} ms &nbsp;|&nbsp; "
            f"**Throughput:** {g.generation_tps:.1f} tok/s &nbsp;|&nbsp; "
            f"**Peak Memory:** {g.peak_memory_gb:.2f} GB &nbsp;|&nbsp; "
            f"**Mode:** 100% Offline (Apple MLX)"
        )
        return highlighted, redacted, stats

    with gr.Blocks(title="eu-pii-guard — Offline GDPR PII Redaction") as demo:
        gr.Markdown(
            "# eu-pii-guard — Offline Sovereign GDPR PII Redaction\n"
            "Fine-tuned **Salamandra-2B** running 100% locally on Apple Silicon via MLX "
            "with zero data egress."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Textbox(
                    label="Input Text (DE / FR / IT / ES)",
                    lines=6,
                    placeholder="Paste European text containing personal data...",
                )
                btn = gr.Button("Redact PII", variant="primary")
            with gr.Column(scale=1):
                highlighted_out = gr.HighlightedText(
                    label="Detected Entities",
                    color_map=COLOR_MAP,
                    combine_adjacent=False,
                    show_legend=True,
                )
                redacted_out = gr.Textbox(label="Redacted Output", lines=4)
        stats_md = gr.Markdown("Ready — running locally with `HF_HUB_OFFLINE=1`.")

        gr.Examples(
            examples=EXAMPLES,
            inputs=[inp],
            label="Multilingual Examples (DE, FR, IT, ES)",
        )

        btn.click(
            fn=run_redaction,
            inputs=[inp],
            outputs=[highlighted_out, redacted_out, stats_md],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the offline eu-pii-guard Gradio demo.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    adapter = _resolve_adapter(args.model, args.adapter)
    demo = build_demo(args.model, adapter, args.max_tokens)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
