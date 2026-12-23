"""Deterministic hard-negative benchmark for digit-heavy URLs and non-PII numeric IDs.

Targets a real production failure mode observed in guardrails (e.g. Databricks / Azure AI Foundry)
and regex-based PII detectors: long numeric IDs, timestamps, or tracking parameters inside URLs
being falsely flagged as PHONE numbers.
"""

import random

from faker import Faker

from eu_pii_guard.data.synthetic import LOCALES, fake_value
from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span

PURE_TEMPLATES: dict[str, tuple[str, ...]] = {
    "de": (
        "Die Dokumentation zur Bestellung finden Sie unter {url} (Build {build}).",
        "Bitte prüfen Sie den Statusbericht im Portal: {url} — Ticket {ticket}.",
    ),
    "fr": (
        "La documentation de la commande est disponible sur {url} (version {build}).",
        "Veuillez consulter le rapport sur le portail : {url} — dossier {ticket}.",
    ),
    "it": (
        "La documentazione dell'ordine è disponibile su {url} (build {build}).",
        "Si prega di verificare il report sul portale: {url} — ticket {ticket}.",
    ),
    "es": (
        "La documentación del pedido está disponible en {url} (compilación {build}).",
        "Por favor revise el informe en el portal: {url} — incidencia {ticket}.",
    ),
}

MIXED_TEMPLATES: dict[str, tuple[str, ...]] = {
    "de": (
        "Rückfragen zu {url} bitte direkt an {PERSON} ({EMAIL}).",
        "Der Vorgang {url} wurde von {PERSON} am Telefon ({PHONE}) bestätigt.",
    ),
    "fr": (
        "Pour toute question sur {url}, contactez {PERSON} ({EMAIL}).",
        "Le dossier {url} a été confirmé par {PERSON} au {PHONE}.",
    ),
    "it": (
        "Per domande su {url}, contattare {PERSON} ({EMAIL}).",
        "La pratica {url} è stata confermata da {PERSON} al {PHONE}.",
    ),
    "es": (
        "Para consultas sobre {url}, contacte con {PERSON} ({EMAIL}).",
        "El expediente {url} fue confirmado por {PERSON} en el {PHONE}.",
    ),
}

DOMAINS = (
    "docs.example.eu",
    "portal.service-eu.org",
    "status.cloud-gateway.eu",
    "archive.internal.example",
)


def _digit_url(rng: random.Random) -> str:
    domain = rng.choice(DOMAINS)
    kind = rng.randrange(4)
    if kind == 0:
        return f"https://{domain}/orders/2026{rng.randint(1000, 9999)}-{rng.randint(10000000, 99999999)}"
    if kind == 1:
        return f"https://{domain}/search?ref={rng.randint(1000000000, 9999999999)}&ts={rng.randint(1700000000, 1799999999)}"
    if kind == 2:
        return f"https://{domain}/v2/items/{rng.randint(100, 999)}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}/view"
    return f"https://{domain}/articles/{rng.randint(100000000000, 999999999999)}#sec-{rng.randint(10000, 99999)}"


def _render_mixed(
    template: str, url: str, fake: Faker, locale: str
) -> tuple[str, tuple[Span, ...]]:
    text = template.replace("{url}", url)
    spans: list[Span] = []
    for entity_type in (EntityType.PERSON, EntityType.EMAIL, EntityType.PHONE):
        token = "{" + entity_type.value + "}"
        index = text.find(token)
        if index == -1:
            continue
        value = fake_value(fake, locale, entity_type)
        text = text[:index] + value + text[index + len(token) :]
        spans.append(Span(index, index + len(value), entity_type))
    return text, tuple(sorted(spans))


def generate_hard_negatives(n: int = 200, seed: int = 101) -> list[Example]:
    rng = random.Random(seed)
    fakers = {locale: Faker(locale) for locales in LOCALES.values() for locale in locales}
    for index, fake in enumerate(fakers.values()):
        fake.seed_instance(seed + index)

    examples: list[Example] = []
    for i in range(n):
        language = LANGUAGES[i % len(LANGUAGES)]
        locale = rng.choice(LOCALES[language])
        url = _digit_url(rng)
        if i % 2 == 0:
            template = rng.choice(PURE_TEMPLATES[language])
            text = template.format(
                url=url,
                build=rng.randint(10000000, 99999999),
                ticket=f"INC-{rng.randint(10000000, 99999999)}",
            )
            spans: tuple[Span, ...] = ()
        else:
            template = rng.choice(MIXED_TEMPLATES[language])
            text, spans = _render_mixed(template, url, fakers[locale], locale)
        examples.append(
            Example(
                uid=f"hn-url-{seed}-{i}",
                language=language,
                text=text,
                spans=spans,
                source="hard_negative_url",
            )
        )
    return examples
