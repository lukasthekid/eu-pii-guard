# Plan 1: Data & Metrics — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the tested foundation of `eu-pii-guard`: entity schema, the ai4privacy + synthetic dataset builder producing mlx-lm chat JSONL, and the span alignment + metrics code every later plan depends on.

**Architecture:** One `src/`-layout package `eu_pii_guard` with three subpackages: `data` (schema-aware dataset building), `infer` (model-output parsing, offset alignment, redaction) and `evaluation` (span metrics). Pure functions everywhere; network access only in `ai4privacy.iter_examples` and the build script.

**Tech Stack:** Python 3.12, `uv`, `datasets`, `faker`, `pytest`, `ruff`.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-12-22-eu-pii-guard-design.md`.
- Languages: exactly `("de", "fr", "it", "es")`.
- Entity types: exactly the 10 in the spec (`PERSON, EMAIL, PHONE, ADDRESS, DATE_OF_BIRTH, NATIONAL_ID, TAX_ID, FINANCIAL_ACCOUNT, CREDENTIAL, IP_ADDRESS`).
- ai4privacy rows longer than 1500 characters are excluded.
- Processed data (`data/`) is never committed (ai4privacy licence).
- All commands run from the repo root: `/Users/lukasburtscher/Developer/eu-pii-guard`.
- Tests live flat in `tests/` with unique file names.

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml` | Package metadata, dependencies, pytest/ruff config |
| `src/eu_pii_guard/schema.py` | `EntityType`, `Span`, `Example`, `LANGUAGES` |
| `src/eu_pii_guard/io.py` | JSONL read/write |
| `src/eu_pii_guard/data/spans.py` | `merge_adjacent` |
| `src/eu_pii_guard/data/ai4privacy.py` | Label mapping, row filtering/conversion, dataset iteration |
| `src/eu_pii_guard/data/synthetic.py` | Templates, per-locale Faker formatters, generator |
| `src/eu_pii_guard/data/chat_format.py` | System prompt, assistant target, mlx-lm chat records |
| `src/eu_pii_guard/data/splits.py` | Hash split assignment, per-language sampling |
| `src/eu_pii_guard/data/build.py` | `BuildConfig`, `build_splits`, `write_splits`, `summarize` |
| `scripts/build_dataset.py` | CLI that runs the real build |
| `src/eu_pii_guard/infer/align.py` | `parse_prediction`, `align` |
| `src/eu_pii_guard/infer/redact.py` | `redact` |
| `src/eu_pii_guard/evaluation/metrics.py` | `Counts`, `match_counts`, `evaluate` |

---

### Task 1: Project scaffold and core schema

**Files:**
- Create: `pyproject.toml`, `.python-version` (via `uv python pin`)
- Create: `src/eu_pii_guard/__init__.py`, `src/eu_pii_guard/schema.py`
- Test: `tests/test_schema.py`

**Interfaces:**
- Produces: `EntityType` (StrEnum, 10 members), `Span(start: int, end: int, type: EntityType)` (frozen, ordered by start, end, type; rejects `start < 0` or `end <= start`), `Example(uid: str, language: str, text: str, spans: tuple[Span, ...], source: str)` with `to_dict() -> dict` and `Example.from_dict(d: dict) -> Example`, `LANGUAGES: tuple[str, ...] = ("de", "fr", "it", "es")`.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "eu-pii-guard"
version = "0.1.0"
description = "A sovereign EU LLM fine-tuned on a MacBook to redact GDPR personal data"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "datasets>=3.0",
    "faker>=30.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0",
    "ruff>=0.6",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/eu_pii_guard"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
```

- [ ] **Step 2: Pin Python and install**

Run: `uv python pin 3.12 && uv sync`
Expected: `.venv/` created, `Installed ... packages` including `datasets`, `faker`, `pytest`.

- [ ] **Step 3: Write the failing test `tests/test_schema.py`**

```python
import json

import pytest

from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span


def test_entity_types_match_spec():
    assert [t.value for t in EntityType] == [
        "PERSON", "EMAIL", "PHONE", "ADDRESS", "DATE_OF_BIRTH",
        "NATIONAL_ID", "TAX_ID", "FINANCIAL_ACCOUNT", "CREDENTIAL", "IP_ADDRESS",
    ]


def test_languages():
    assert LANGUAGES == ("de", "fr", "it", "es")


@pytest.mark.parametrize("start,end", [(3, 3), (5, 2), (-1, 2)])
def test_span_rejects_invalid_offsets(start, end):
    with pytest.raises(ValueError):
        Span(start, end, EntityType.EMAIL)


def test_spans_sort_by_position():
    a = Span(10, 12, EntityType.EMAIL)
    b = Span(0, 4, EntityType.PERSON)
    assert sorted([a, b]) == [b, a]


def test_example_json_roundtrip():
    example = Example(
        uid="x-1",
        language="de",
        text="Anna wohnt hier.",
        spans=(Span(0, 4, EntityType.PERSON),),
        source="synthetic",
    )
    restored = Example.from_dict(json.loads(json.dumps(example.to_dict())))
    assert restored == example
```

- [ ] **Step 4: Run test to verify it fails**

Run: `uv run pytest tests/test_schema.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard'` (or `...schema`).

- [ ] **Step 5: Implement `src/eu_pii_guard/__init__.py` (empty) and `src/eu_pii_guard/schema.py`**

```python
"""Core data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

LANGUAGES: tuple[str, ...] = ("de", "fr", "it", "es")


class EntityType(StrEnum):
    PERSON = "PERSON"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    ADDRESS = "ADDRESS"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    NATIONAL_ID = "NATIONAL_ID"
    TAX_ID = "TAX_ID"
    FINANCIAL_ACCOUNT = "FINANCIAL_ACCOUNT"
    CREDENTIAL = "CREDENTIAL"
    IP_ADDRESS = "IP_ADDRESS"


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    type: EntityType

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span offsets: {self.start}..{self.end}")


@dataclass(frozen=True)
class Example:
    uid: str
    language: str
    text: str
    spans: tuple[Span, ...]
    source: str

    def to_dict(self) -> dict:
        return {
            "uid": self.uid,
            "language": self.language,
            "text": self.text,
            "source": self.source,
            "spans": [{"start": s.start, "end": s.end, "type": s.type.value} for s in self.spans],
        }

    @classmethod
    def from_dict(cls, d: dict) -> Example:
        return cls(
            uid=d["uid"],
            language=d["language"],
            text=d["text"],
            source=d["source"],
            spans=tuple(Span(s["start"], s["end"], EntityType(s["type"])) for s in d["spans"]),
        )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest tests/test_schema.py -v && uv run ruff check .`
Expected: 7 passed; `All checks passed!`

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .python-version uv.lock src tests
git commit -m "feat: project scaffold and core entity schema"
```

---

### Task 2: Merging adjacent spans

**Files:**
- Create: `src/eu_pii_guard/data/__init__.py` (empty), `src/eu_pii_guard/data/spans.py`
- Test: `tests/test_spans.py`

**Interfaces:**
- Consumes: `Span`, `EntityType` from Task 1.
- Produces: `merge_adjacent(spans: Iterable[Span], text: str) -> list[Span]` — returns spans sorted by position; merges consecutive spans of the same type when the type is `PERSON` or `ADDRESS` and the gap between them is at most 2 characters, all of which are spaces or commas.

- [ ] **Step 1: Write the failing test `tests/test_spans.py`**

```python
from eu_pii_guard.data.spans import merge_adjacent
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_merges_given_name_and_surname():
    text = "Ich bin Anna Müller."
    spans = [Span(13, 19, T.PERSON), Span(8, 12, T.PERSON)]
    assert merge_adjacent(spans, text) == [Span(8, 19, T.PERSON)]


def test_merges_address_parts_across_comma():
    text = "Wohnort: Hauptstraße 7, 1010 Wien"
    spans = [
        Span(9, 20, T.ADDRESS),   # Hauptstraße
        Span(21, 22, T.ADDRESS),  # 7
        Span(24, 28, T.ADDRESS),  # 1010
        Span(29, 33, T.ADDRESS),  # Wien
    ]
    assert merge_adjacent(spans, text) == [Span(9, 33, T.ADDRESS)]


def test_does_not_merge_different_types():
    text = "Anna anna@example.com"
    spans = [Span(0, 4, T.PERSON), Span(5, 21, T.EMAIL)]
    assert merge_adjacent(spans, text) == spans


def test_does_not_merge_non_mergeable_type():
    text = "a@x.de b@y.de"
    spans = [Span(0, 6, T.EMAIL), Span(7, 13, T.EMAIL)]
    assert merge_adjacent(spans, text) == spans


def test_does_not_merge_across_words():
    text = "Anna und Ben"
    spans = [Span(0, 4, T.PERSON), Span(9, 12, T.PERSON)]
    assert merge_adjacent(spans, text) == spans
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_spans.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard.data'`.

- [ ] **Step 3: Implement `src/eu_pii_guard/data/spans.py`**

```python
from collections.abc import Iterable

from eu_pii_guard.schema import EntityType, Span

MERGEABLE_TYPES = frozenset({EntityType.PERSON, EntityType.ADDRESS})
MERGE_GAP_CHARS = frozenset(" ,")
MAX_MERGE_GAP = 2


def merge_adjacent(spans: Iterable[Span], text: str) -> list[Span]:
    merged: list[Span] = []
    for span in sorted(spans):
        if merged:
            prev = merged[-1]
            gap = text[prev.end : span.start]
            if (
                span.type == prev.type
                and span.type in MERGEABLE_TYPES
                and len(gap) <= MAX_MERGE_GAP
                and set(gap) <= MERGE_GAP_CHARS
            ):
                merged[-1] = Span(prev.start, span.end, span.type)
                continue
        merged.append(span)
    return merged
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_spans.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/eu_pii_guard/data tests/test_spans.py
git commit -m "feat: merge adjacent person and address spans"
```

---

### Task 3: ai4privacy label mapping and row conversion

**Files:**
- Create: `src/eu_pii_guard/data/ai4privacy.py`
- Test: `tests/test_ai4privacy.py`

**Interfaces:**
- Consumes: `Span`, `Example`, `EntityType`, `LANGUAGES` (Task 1); `merge_adjacent` (Task 2).
- Produces:
  - `DATASET_ID = "ai4privacy/pii-masking-400k"`, `MAX_CHARS = 1500`
  - `map_label(label: str) -> EntityType` (raises `ValueError` on unknown labels)
  - `keep_row(row: dict) -> bool` (language in `LANGUAGES` and `len(source_text) <= MAX_CHARS`)
  - `row_to_example(row: dict) -> Example | None` (`None` if any mask offset doesn't match its value; uid is `f"ai4p-{row['uid']}"`)
  - `iter_examples(split: str, stats: collections.Counter[str]) -> Iterator[Example]` (increments `stats["ai4p_kept"]` / `stats["ai4p_offset_mismatch"]`)

- [ ] **Step 1: Write the failing test `tests/test_ai4privacy.py`**

```python
import pytest

from eu_pii_guard.data.ai4privacy import (
    AI4PRIVACY_LABELS,
    MAX_CHARS,
    keep_row,
    map_label,
    row_to_example,
)
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def make_row(text, masks, language="de", uid=7):
    return {"source_text": text, "language": language, "uid": uid, "privacy_mask": masks}


def mask(text, value, label):
    start = text.index(value)
    return {"start": start, "end": start + len(value), "value": value, "label": label}


def test_all_17_public_labels_are_mapped():
    assert len(AI4PRIVACY_LABELS) == 17
    assert map_label("GIVENNAME") is T.PERSON
    assert map_label("TAXNUM") is T.TAX_ID
    assert map_label("CREDITCARDNUMBER") is T.FINANCIAL_ACCOUNT


def test_unknown_label_raises():
    with pytest.raises(ValueError, match="unknown ai4privacy label"):
        map_label("FAVOURITE_COLOUR")


def test_keep_row_filters_language_and_length():
    assert keep_row(make_row("kurz", [], language="de"))
    assert not keep_row(make_row("short", [], language="en"))
    assert not keep_row(make_row("x" * (MAX_CHARS + 1), [], language="fr"))


def test_row_to_example_maps_and_merges():
    text = "Ich heiße Anna Müller, Mail: anna@example.com"
    row = make_row(
        text,
        [
            mask(text, "Anna", "GIVENNAME"),
            mask(text, "Müller", "SURNAME"),
            mask(text, "anna@example.com", "EMAIL"),
        ],
    )
    example = row_to_example(row)
    assert example.uid == "ai4p-7"
    assert example.source == "ai4privacy"
    assert example.spans == (Span(10, 21, T.PERSON), Span(29, 45, T.EMAIL))


def test_row_with_offset_mismatch_is_dropped():
    text = "Ich heiße Anna."
    row = make_row(text, [{"start": 0, "end": 4, "value": "Anna", "label": "GIVENNAME"}])
    assert row_to_example(row) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ai4privacy.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard.data.ai4privacy'`.

- [ ] **Step 3: Implement `src/eu_pii_guard/data/ai4privacy.py`**

```python
from collections import Counter
from collections.abc import Iterator

from eu_pii_guard.data.spans import merge_adjacent
from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span

DATASET_ID = "ai4privacy/pii-masking-400k"
MAX_CHARS = 1500

AI4PRIVACY_LABELS: dict[str, EntityType] = {
    "GIVENNAME": EntityType.PERSON,
    "SURNAME": EntityType.PERSON,
    "EMAIL": EntityType.EMAIL,
    "TELEPHONENUM": EntityType.PHONE,
    "STREET": EntityType.ADDRESS,
    "BUILDINGNUM": EntityType.ADDRESS,
    "CITY": EntityType.ADDRESS,
    "ZIPCODE": EntityType.ADDRESS,
    "DATEOFBIRTH": EntityType.DATE_OF_BIRTH,
    "IDCARDNUM": EntityType.NATIONAL_ID,
    "SOCIALNUM": EntityType.NATIONAL_ID,
    "DRIVERLICENSENUM": EntityType.NATIONAL_ID,
    "TAXNUM": EntityType.TAX_ID,
    "ACCOUNTNUM": EntityType.FINANCIAL_ACCOUNT,
    "CREDITCARDNUMBER": EntityType.FINANCIAL_ACCOUNT,
    "USERNAME": EntityType.CREDENTIAL,
    "PASSWORD": EntityType.CREDENTIAL,
}


def map_label(label: str) -> EntityType:
    try:
        return AI4PRIVACY_LABELS[label]
    except KeyError:
        raise ValueError(f"unknown ai4privacy label: {label}") from None


def keep_row(row: dict) -> bool:
    return row["language"] in LANGUAGES and len(row["source_text"]) <= MAX_CHARS


def row_to_example(row: dict) -> Example | None:
    text = row["source_text"]
    spans = []
    for m in row["privacy_mask"]:
        if text[m["start"] : m["end"]] != m["value"]:
            return None
        spans.append(Span(m["start"], m["end"], map_label(m["label"])))
    return Example(
        uid=f"ai4p-{row['uid']}",
        language=row["language"],
        text=text,
        spans=tuple(merge_adjacent(spans, text)),
        source="ai4privacy",
    )


def iter_examples(split: str, stats: Counter[str]) -> Iterator[Example]:
    from datasets import load_dataset

    for row in load_dataset(DATASET_ID, split=split).filter(keep_row):
        example = row_to_example(row)
        if example is None:
            stats["ai4p_offset_mismatch"] += 1
        else:
            stats["ai4p_kept"] += 1
            yield example
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_ai4privacy.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/eu_pii_guard/data/ai4privacy.py tests/test_ai4privacy.py
git commit -m "feat: map ai4privacy rows to the GDPR entity schema"
```

---

### Task 4: Synthetic European data generator

**Files:**
- Create: `src/eu_pii_guard/data/synthetic.py`
- Test: `tests/test_synthetic.py`

**Interfaces:**
- Consumes: `Span`, `Example`, `EntityType`, `LANGUAGES` (Task 1).
- Produces:
  - `TEMPLATES: dict[str, list[str]]` — 4 templates per language; the last one is held out.
  - `LOCALES: dict[str, tuple[str, ...]]` — `de: (de_DE, de_AT)`, `fr: (fr_FR,)`, `it: (it_IT,)`, `es: (es_ES,)`.
  - `fill_template(template: str, value_for: Callable[[EntityType], str]) -> tuple[str, tuple[Span, ...]]`
  - `fake_value(fake: Faker, locale: str, entity_type: EntityType) -> str`
  - `generate(n: int, seed: int, held_out: bool = False) -> list[Example]` — languages round-robin in `LANGUAGES` order; uid `f"syn-{'test' if held_out else 'train'}-{seed}-{i}"`; source `"synthetic"`.

Known Faker quirks (verified 2026-12-22, Faker 40.x): `ssn()` returns US-style numbers for `de_DE` and `es_ES`, and the Italian *codice fiscale* for `it_IT`. That is why national ID and tax ID use the per-locale formatters below.

- [ ] **Step 1: Write the failing test `tests/test_synthetic.py`**

```python
import pytest
from faker import Faker

from eu_pii_guard.data.synthetic import (
    LOCALES,
    PLACEHOLDER,
    TEMPLATES,
    fake_value,
    fill_template,
    generate,
)
from eu_pii_guard.schema import LANGUAGES, EntityType, Span


def test_fill_template_tracks_offsets():
    values = {EntityType.PERSON: "Anna Müller", EntityType.EMAIL: "anna@example.com"}
    text, spans = fill_template("Ich bin {PERSON}, Mail {EMAIL}.", values.__getitem__)
    assert text == "Ich bin Anna Müller, Mail anna@example.com."
    assert spans == (Span(8, 19, EntityType.PERSON), Span(26, 42, EntityType.EMAIL))


def test_every_language_has_four_templates():
    assert set(TEMPLATES) == set(LANGUAGES)
    assert all(len(templates) == 4 for templates in TEMPLATES.values())


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_template_can_be_filled_in_every_locale(language):
    for locale in LOCALES[language]:
        fake = Faker(locale)
        fake.seed_instance(0)
        for template in TEMPLATES[language]:
            text, spans = fill_template(template, lambda t: fake_value(fake, locale, t))
            assert "{" not in text
            assert all(text[s.start : s.end].strip() for s in spans)


def test_generate_is_deterministic_and_round_robin():
    a = generate(8, seed=3)
    b = generate(8, seed=3)
    assert a == b
    assert [e.language for e in a] == list(LANGUAGES) * 2
    assert all(e.source == "synthetic" and e.uid.startswith("syn-train-3-") for e in a)


def test_held_out_uses_only_last_template():
    for example in generate(8, seed=5, held_out=True):
        prefix = PLACEHOLDER.split(TEMPLATES[example.language][-1])[0]
        assert example.text.startswith(prefix)
        assert example.uid.startswith("syn-test-5-")


def test_train_never_uses_held_out_template():
    for example in generate(40, seed=5):
        prefix = PLACEHOLDER.split(TEMPLATES[example.language][-1])[0]
        assert not example.text.startswith(prefix)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_synthetic.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard.data.synthetic'`.

- [ ] **Step 3: Implement `src/eu_pii_guard/data/synthetic.py`**

```python
import random
import re
from collections.abc import Callable

from faker import Faker

from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span

PLACEHOLDER = re.compile(r"\{([A-Z_]+)\}")

LOCALES: dict[str, tuple[str, ...]] = {
    "de": ("de_DE", "de_AT"),
    "fr": ("fr_FR",),
    "it": ("it_IT",),
    "es": ("es_ES",),
}

DATE_FORMATS = {"de": "%d.%m.%Y", "fr": "%d/%m/%Y", "it": "%d/%m/%Y", "es": "%d/%m/%Y"}
GERMAN_ID_CHARS = "CFGHJKLMNPRTVWXYZ0123456789"
ITALIAN_ID_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"

# The last template of each language is held out for the synthetic test set.
TEMPLATES: dict[str, list[str]] = {
    "de": [
        "Sehr geehrte Damen und Herren, mein Name ist {PERSON} und ich wohne in {ADDRESS}. "
        "Sie erreichen mich unter {PHONE} oder per E-Mail an {EMAIL}.",
        "Bitte überweisen Sie die Rückerstattung auf mein Konto {FINANCIAL_ACCOUNT}. "
        "Kontoinhaber: {PERSON}, geboren am {DATE_OF_BIRTH}, Steuer-ID {TAX_ID}.",
        "Sicherheitshinweis: Anmeldeversuch für den Benutzer {CREDENTIAL} von der IP-Adresse "
        "{IP_ADDRESS} blockiert. Hinterlegte Ausweisnummer: {NATIONAL_ID}.",
        "Protokoll Kundentermin: {PERSON} (geb. {DATE_OF_BIRTH}) hat die Adresse auf {ADDRESS} "
        "geändert; Rückfragen bitte an {EMAIL} oder {PHONE}. Ausweis {NATIONAL_ID} wurde geprüft.",
    ],
    "fr": [
        "Madame, Monsieur, je m'appelle {PERSON} et j'habite au {ADDRESS}. "
        "Vous pouvez me joindre au {PHONE} ou à l'adresse {EMAIL}.",
        "Merci de verser le remboursement sur le compte {FINANCIAL_ACCOUNT}. "
        "Titulaire : {PERSON}, né le {DATE_OF_BIRTH}, numéro fiscal {TAX_ID}.",
        "Alerte de sécurité : tentative de connexion de l'utilisateur {CREDENTIAL} depuis "
        "l'adresse IP {IP_ADDRESS}. Numéro de sécurité sociale enregistré : {NATIONAL_ID}.",
        "Compte rendu du rendez-vous : {PERSON} (né le {DATE_OF_BIRTH}) a déménagé au {ADDRESS} ; "
        "pour toute question, écrire à {EMAIL} ou appeler le {PHONE}. "
        "Pièce d'identité {NATIONAL_ID} vérifiée.",
    ],
    "it": [
        "Gentili signori, mi chiamo {PERSON} e abito in {ADDRESS}. "
        "Potete contattarmi al numero {PHONE} o all'indirizzo {EMAIL}.",
        "Vi prego di accreditare il rimborso sul conto {FINANCIAL_ACCOUNT}. "
        "Intestatario: {PERSON}, nato il {DATE_OF_BIRTH}, codice fiscale {TAX_ID}.",
        "Avviso di sicurezza: tentativo di accesso dell'utente {CREDENTIAL} dall'indirizzo IP "
        "{IP_ADDRESS}. Numero della carta d'identità registrato: {NATIONAL_ID}.",
        "Verbale dell'appuntamento: {PERSON} (nato il {DATE_OF_BIRTH}) si è trasferito in "
        "{ADDRESS}; per domande scrivere a {EMAIL} o chiamare il {PHONE}. "
        "Documento {NATIONAL_ID} verificato.",
    ],
    "es": [
        "Estimados señores: me llamo {PERSON} y vivo en {ADDRESS}. "
        "Pueden contactarme en el {PHONE} o en {EMAIL}.",
        "Les ruego que ingresen el reembolso en la cuenta {FINANCIAL_ACCOUNT}. "
        "Titular: {PERSON}, nacido el {DATE_OF_BIRTH}, DNI {NATIONAL_ID}.",
        "Aviso de seguridad: intento de acceso del usuario {CREDENTIAL} desde la dirección IP "
        "{IP_ADDRESS}. Titular de la cuenta: {PERSON}.",
        "Acta de la cita: {PERSON} (nacido el {DATE_OF_BIRTH}) se ha mudado a {ADDRESS}; "
        "para consultas, escribir a {EMAIL} o llamar al {PHONE}. "
        "Documento {NATIONAL_ID} verificado.",
    ],
}


def _national_id(fake: Faker, locale: str) -> str:
    match locale:
        case "de_DE":
            return fake.lexify("?????????", letters=GERMAN_ID_CHARS)
        case "it_IT":
            return fake.bothify("CA#####??", letters=ITALIAN_ID_LETTERS)
        case "es_ES":
            return fake.nif()
        case _:
            return fake.ssn()


def _tax_id(fake: Faker, locale: str) -> str:
    match locale:
        case "de_DE":
            return fake.numerify("%##########")
        case "de_AT":
            return fake.numerify("##-###/####")
        case "fr_FR":
            return fake.numerify("%############")
        case "it_IT":
            return fake.ssn()
    raise ValueError(f"no TAX_ID formatter for {locale}")


def fake_value(fake: Faker, locale: str, entity_type: EntityType) -> str:
    match entity_type:
        case EntityType.PERSON:
            return fake.name()
        case EntityType.EMAIL:
            return fake.email()
        case EntityType.PHONE:
            return fake.phone_number()
        case EntityType.ADDRESS:
            return f"{fake.street_address()}, {fake.postcode()} {fake.city()}"
        case EntityType.DATE_OF_BIRTH:
            birthday = fake.date_of_birth(minimum_age=18, maximum_age=90)
            return birthday.strftime(DATE_FORMATS[locale[:2]])
        case EntityType.NATIONAL_ID:
            return _national_id(fake, locale)
        case EntityType.TAX_ID:
            return _tax_id(fake, locale)
        case EntityType.FINANCIAL_ACCOUNT:
            return fake.iban()
        case EntityType.CREDENTIAL:
            return fake.user_name()
        case EntityType.IP_ADDRESS:
            return fake.ipv4_public()


def fill_template(
    template: str, value_for: Callable[[EntityType], str]
) -> tuple[str, tuple[Span, ...]]:
    parts: list[str] = []
    spans: list[Span] = []
    position = 0
    cursor = 0
    for match in PLACEHOLDER.finditer(template):
        literal = template[cursor : match.start()]
        parts.append(literal)
        position += len(literal)
        entity_type = EntityType(match.group(1))
        value = value_for(entity_type)
        spans.append(Span(position, position + len(value), entity_type))
        parts.append(value)
        position += len(value)
        cursor = match.end()
    parts.append(template[cursor:])
    return "".join(parts), tuple(spans)


def generate(n: int, seed: int, held_out: bool = False) -> list[Example]:
    rng = random.Random(seed)
    fakers = {locale: Faker(locale) for locales in LOCALES.values() for locale in locales}
    split = "test" if held_out else "train"
    examples = []
    for i in range(n):
        language = LANGUAGES[i % len(LANGUAGES)]
        locale = rng.choice(LOCALES[language])
        fake = fakers[locale]
        fake.seed_instance(rng.getrandbits(32))
        templates = TEMPLATES[language][-1:] if held_out else TEMPLATES[language][:-1]
        text, spans = fill_template(
            rng.choice(templates), lambda t: fake_value(fake, locale, t)
        )
        examples.append(
            Example(
                uid=f"syn-{split}-{seed}-{i}",
                language=language,
                text=text,
                spans=spans,
                source="synthetic",
            )
        )
    return examples
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_synthetic.py -v`
Expected: 9 passed (the parametrized test counts 4 times).

- [ ] **Step 5: Eyeball a few examples**

Run: `uv run python -c "from eu_pii_guard.data.synthetic import generate; [print(e.language, e.text) for e in generate(8, seed=1)]"`
Expected: 8 natural-looking sentences, 2 per language, realistic local names/IBANs/phones.

- [ ] **Step 6: Commit**

```bash
git add src/eu_pii_guard/data/synthetic.py tests/test_synthetic.py
git commit -m "feat: synthetic multilingual PII generator with held-out templates"
```

---

### Task 5: Chat formatting and deterministic splits

**Files:**
- Create: `src/eu_pii_guard/data/chat_format.py`, `src/eu_pii_guard/data/splits.py`
- Test: `tests/test_chat_format.py`, `tests/test_splits.py`

**Interfaces:**
- Consumes: `Example`, `EntityType`, `Span`, `LANGUAGES` (Task 1).
- Produces:
  - `SYSTEM_PROMPT: str`
  - `prompt_messages(text: str) -> list[dict[str, str]]` (system + user; reused for inference in Plan 2)
  - `target_json(example: Example) -> str` (`{"entities": [{"type", "text"}]}`, spans in position order, `ensure_ascii=False`)
  - `to_chat_record(example: Example) -> dict` (`{"messages": [system, user, assistant]}`)
  - `bucket(uid: str, n_buckets: int = 100) -> int`
  - `eval_split(uid: str) -> Literal["valid", "test"]` (`"valid"` iff `bucket(uid) < 34`)
  - `sample_per_language(examples: Iterable[Example], per_language: int, seed: int) -> list[Example]` (reservoir sampling; output grouped in `LANGUAGES` order)

- [ ] **Step 1: Write the failing tests**

`tests/test_chat_format.py`:

```python
import json

from eu_pii_guard.data.chat_format import SYSTEM_PROMPT, target_json, to_chat_record
from eu_pii_guard.schema import EntityType, Example, Span

EXAMPLE = Example(
    uid="x",
    language="de",
    text="Mail an jörg@example.de, Anruf von Jörg Weiß.",
    spans=(Span(35, 44, EntityType.PERSON), Span(8, 23, EntityType.EMAIL)),
    source="synthetic",
)


def test_system_prompt_lists_every_type():
    assert all(t.value in SYSTEM_PROMPT for t in EntityType)


def test_target_json_is_ordered_and_keeps_umlauts():
    target = target_json(EXAMPLE)
    assert "jörg@example.de" in target
    assert json.loads(target) == {
        "entities": [
            {"type": "EMAIL", "text": "jörg@example.de"},
            {"type": "PERSON", "text": "Jörg Weiß"},
        ]
    }


def test_chat_record_shape():
    record = to_chat_record(EXAMPLE)
    roles = [m["role"] for m in record["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert record["messages"][1]["content"] == EXAMPLE.text
    assert record["messages"][2]["content"] == target_json(EXAMPLE)
```

`tests/test_splits.py`:

```python
from collections import Counter

from eu_pii_guard.data.splits import bucket, eval_split, sample_per_language
from eu_pii_guard.schema import Example


def make(uid, language):
    return Example(uid=uid, language=language, text="t", spans=(), source="test")


def test_bucket_is_stable():
    assert bucket("ai4p-1") == bucket("ai4p-1")
    assert 0 <= bucket("ai4p-1") < 100


def test_eval_split_is_roughly_one_third_valid():
    share = Counter(eval_split(f"ai4p-{i}") for i in range(3000))["valid"] / 3000
    assert 0.28 < share < 0.40


def test_sample_per_language_caps_and_is_deterministic():
    pool = [make(f"{lang}-{i}", lang) for lang in ("de", "fr", "it", "es") for i in range(50)]
    a = sample_per_language(pool, per_language=10, seed=1)
    b = sample_per_language(pool, per_language=10, seed=1)
    assert a == b
    assert Counter(e.language for e in a) == {"de": 10, "fr": 10, "it": 10, "es": 10}
    assert [e.language for e in a[:10]] == ["de"] * 10


def test_sample_per_language_returns_all_when_pool_is_small():
    pool = [make("de-1", "de"), make("fr-1", "fr"), make("en-1", "en")]
    assert {e.uid for e in sample_per_language(pool, per_language=5, seed=0)} == {"de-1", "fr-1"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_chat_format.py tests/test_splits.py -v`
Expected: FAIL with `ModuleNotFoundError` for both modules.

- [ ] **Step 3: Implement `src/eu_pii_guard/data/chat_format.py`**

```python
import json

from eu_pii_guard.schema import EntityType, Example

SYSTEM_PROMPT = (
    "You are a GDPR redaction engine. List every piece of personal data in the user's text. "
    'Answer with JSON only: {"entities": [{"type": "<TYPE>", "text": "<exact substring>"}]}, '
    "in order of appearance. Allowed types: "
    + ", ".join(t.value for t in EntityType)
    + "."
)


def prompt_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]


def target_json(example: Example) -> str:
    entities = [
        {"type": s.type.value, "text": example.text[s.start : s.end]}
        for s in sorted(example.spans)
    ]
    return json.dumps({"entities": entities}, ensure_ascii=False)


def to_chat_record(example: Example) -> dict:
    return {
        "messages": [
            *prompt_messages(example.text),
            {"role": "assistant", "content": target_json(example)},
        ]
    }
```

- [ ] **Step 4: Implement `src/eu_pii_guard/data/splits.py`**

```python
import hashlib
import random
from collections import Counter
from collections.abc import Iterable
from typing import Literal

from eu_pii_guard.schema import LANGUAGES, Example

VALID_BUCKETS = 34


def bucket(uid: str, n_buckets: int = 100) -> int:
    return int(hashlib.sha256(uid.encode()).hexdigest(), 16) % n_buckets


def eval_split(uid: str) -> Literal["valid", "test"]:
    return "valid" if bucket(uid) < VALID_BUCKETS else "test"


def sample_per_language(
    examples: Iterable[Example], per_language: int, seed: int
) -> list[Example]:
    rng = random.Random(seed)
    reservoirs: dict[str, list[Example]] = {language: [] for language in LANGUAGES}
    seen: Counter[str] = Counter()
    for example in examples:
        reservoir = reservoirs.get(example.language)
        if reservoir is None:
            continue
        seen[example.language] += 1
        if len(reservoir) < per_language:
            reservoir.append(example)
        else:
            j = rng.randrange(seen[example.language])
            if j < per_language:
                reservoir[j] = example
    return [example for language in LANGUAGES for example in reservoirs[language]]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_chat_format.py tests/test_splits.py -v`
Expected: 7 passed.

- [ ] **Step 6: Commit**

```bash
git add src/eu_pii_guard/data/chat_format.py src/eu_pii_guard/data/splits.py tests/test_chat_format.py tests/test_splits.py
git commit -m "feat: chat-format records and deterministic dataset splits"
```

---

### Task 6: Dataset build pipeline and real build

**Files:**
- Create: `src/eu_pii_guard/io.py`, `src/eu_pii_guard/data/build.py`, `scripts/build_dataset.py`
- Test: `tests/test_build.py`

**Interfaces:**
- Consumes: `iter_examples` (Task 3), `generate` (Task 4), `to_chat_record`, `eval_split`, `sample_per_language` (Task 5), `Example` (Task 1).
- Produces:
  - `write_jsonl(path: Path, records: Iterable[dict]) -> int` (creates parent dirs, returns count), `read_jsonl(path: Path) -> list[dict]`
  - `BuildConfig` (frozen dataclass: `train_per_language=2000, synthetic_train=2000, valid_per_language=125, test_per_language=250, synthetic_test=400, seed=42`)
  - `build_splits(train_pool: Iterable[Example], eval_pool: Iterable[Example], config: BuildConfig) -> dict[str, list[Example]]` with keys `train, valid, test, test_synthetic`
  - `write_splits(splits: dict[str, list[Example]], out_dir: Path) -> None` → `out_dir/{train,valid,test}.jsonl` (chat records) and `out_dir/gold/{train,valid,test,test_synthetic}.jsonl` (`Example.to_dict()`)
  - `summarize(splits: dict[str, list[Example]]) -> dict[str, dict]` → per split `{"examples": int, "languages": dict[str, int], "entities": dict[str, int]}`

- [ ] **Step 1: Write the failing test `tests/test_build.py`**

```python
from eu_pii_guard.data.build import BuildConfig, build_splits, summarize, write_splits
from eu_pii_guard.io import read_jsonl
from eu_pii_guard.schema import LANGUAGES, EntityType, Example, Span

TINY = BuildConfig(
    train_per_language=3,
    synthetic_train=4,
    valid_per_language=2,
    test_per_language=2,
    synthetic_test=4,
    seed=0,
)


def pool(prefix, n=40):
    return [
        Example(
            uid=f"{prefix}-{lang}-{i}",
            language=lang,
            text="Anna",
            spans=(Span(0, 4, EntityType.PERSON),),
            source="ai4privacy",
        )
        for lang in LANGUAGES
        for i in range(n)
    ]


def test_build_splits_sizes_and_disjointness():
    splits = build_splits(pool("tr"), pool("ev"), TINY)
    assert len(splits["train"]) == 3 * 4 + 4
    assert len(splits["valid"]) == 2 * 4
    assert len(splits["test"]) == 2 * 4
    assert len(splits["test_synthetic"]) == 4
    assert not {e.uid for e in splits["valid"]} & {e.uid for e in splits["test"]}
    assert all(e.source == "synthetic" for e in splits["test_synthetic"])


def test_write_splits_creates_chat_and_gold_files(tmp_path):
    splits = build_splits(pool("tr"), pool("ev"), TINY)
    write_splits(splits, tmp_path)
    train = read_jsonl(tmp_path / "train.jsonl")
    assert len(train) == len(splits["train"])
    assert [m["role"] for m in train[0]["messages"]] == ["system", "user", "assistant"]
    gold = read_jsonl(tmp_path / "gold" / "test_synthetic.jsonl")
    assert Example.from_dict(gold[0]) == splits["test_synthetic"][0]
    assert not (tmp_path / "test_synthetic.jsonl").exists()


def test_summarize_counts_languages_and_entities():
    summary = summarize(build_splits(pool("tr"), pool("ev"), TINY))
    assert summary["valid"]["examples"] == 8
    assert summary["valid"]["languages"] == {"de": 2, "fr": 2, "it": 2, "es": 2}
    assert summary["valid"]["entities"] == {"PERSON": 8}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_build.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard.data.build'`.

- [ ] **Step 3: Implement `src/eu_pii_guard/io.py`**

```python
import json
from collections.abc import Iterable
from pathlib import Path


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
```

- [ ] **Step 4: Implement `src/eu_pii_guard/data/build.py`**

```python
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from eu_pii_guard.data import synthetic
from eu_pii_guard.data.chat_format import to_chat_record
from eu_pii_guard.data.splits import eval_split, sample_per_language
from eu_pii_guard.io import write_jsonl
from eu_pii_guard.schema import Example

CHAT_SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class BuildConfig:
    train_per_language: int = 2000
    synthetic_train: int = 2000
    valid_per_language: int = 125
    test_per_language: int = 250
    synthetic_test: int = 400
    seed: int = 42


def build_splits(
    train_pool: Iterable[Example], eval_pool: Iterable[Example], config: BuildConfig
) -> dict[str, list[Example]]:
    train = sample_per_language(train_pool, config.train_per_language, config.seed)
    train += synthetic.generate(config.synthetic_train, seed=config.seed)
    random.Random(config.seed).shuffle(train)

    eval_examples = list(eval_pool)
    valid_pool = [e for e in eval_examples if eval_split(e.uid) == "valid"]
    test_pool = [e for e in eval_examples if eval_split(e.uid) == "test"]
    return {
        "train": train,
        "valid": sample_per_language(valid_pool, config.valid_per_language, config.seed),
        "test": sample_per_language(test_pool, config.test_per_language, config.seed),
        "test_synthetic": synthetic.generate(
            config.synthetic_test, seed=config.seed + 1, held_out=True
        ),
    }


def write_splits(splits: dict[str, list[Example]], out_dir: Path) -> None:
    for name in CHAT_SPLITS:
        write_jsonl(out_dir / f"{name}.jsonl", (to_chat_record(e) for e in splits[name]))
    for name, examples in splits.items():
        write_jsonl(out_dir / "gold" / f"{name}.jsonl", (e.to_dict() for e in examples))


def summarize(splits: dict[str, list[Example]]) -> dict[str, dict]:
    return {
        name: {
            "examples": len(examples),
            "languages": dict(Counter(e.language for e in examples)),
            "entities": dict(Counter(s.type.value for e in examples for s in e.spans)),
        }
        for name, examples in splits.items()
    }
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_build.py -v`
Expected: 3 passed.

- [ ] **Step 6: Implement `scripts/build_dataset.py`**

```python
"""Build the processed train/valid/test datasets from ai4privacy and synthetic data."""

import argparse
import json
from collections import Counter
from pathlib import Path

from eu_pii_guard.data import ai4privacy
from eu_pii_guard.data.build import BuildConfig, build_splits, summarize, write_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=BuildConfig.seed)
    args = parser.parse_args()

    stats: Counter[str] = Counter()
    splits = build_splits(
        ai4privacy.iter_examples("train", stats),
        ai4privacy.iter_examples("validation", stats),
        BuildConfig(seed=args.seed),
    )
    write_splits(splits, args.out)
    print(json.dumps({"ai4privacy": dict(stats), "splits": summarize(splits)}, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Run the real build (downloads ~1 GB on first run, then cached)**

Run: `uv run python scripts/build_dataset.py`
Expected: JSON summary with `train.examples == 10000`, `valid.examples == 500`, `test.examples == 1000`, `test_synthetic.examples == 400`, each ai4privacy split with 4 languages, `ai4p_offset_mismatch` small relative to `ai4p_kept`. Files exist: `ls data/processed data/processed/gold`.

- [ ] **Step 8: Sanity-check one training record**

Run: `head -c 1500 data/processed/train.jsonl`
Expected: a `{"messages": [...]}` record whose assistant content is valid JSON with entity texts that appear verbatim in the user content.

- [ ] **Step 9: Commit (code only — `data/` is git-ignored)**

```bash
git add src/eu_pii_guard/io.py src/eu_pii_guard/data/build.py scripts/build_dataset.py tests/test_build.py
git commit -m "feat: dataset build pipeline producing mlx-lm chat JSONL and gold sets"
```

---

### Task 7: Parsing model output, offset alignment and redaction

**Files:**
- Create: `src/eu_pii_guard/infer/__init__.py` (empty), `src/eu_pii_guard/infer/align.py`, `src/eu_pii_guard/infer/redact.py`
- Test: `tests/test_align.py`, `tests/test_redact.py`

**Interfaces:**
- Consumes: `EntityType`, `Span` (Task 1).
- Produces:
  - `parse_prediction(raw: str) -> list[tuple[EntityType, str]]` — extracts the outermost `{...}`, returns `[]` for invalid JSON or a missing `entities` list, drops items with unknown types or empty/non-string text.
  - `align(text: str, items: Iterable[tuple[EntityType, str]]) -> list[Span]` — finds each value searching forward from the previous match, falling back to the start of the text; never reuses an occurrence; drops values not present; returns spans sorted.
  - `redact(text: str, spans: Iterable[Span]) -> str` — replaces spans with `[TYPE]`, skipping spans that overlap an earlier one.

- [ ] **Step 1: Write the failing tests**

`tests/test_align.py`:

```python
from eu_pii_guard.infer.align import align, parse_prediction
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_parse_plain_json():
    raw = '{"entities": [{"type": "PERSON", "text": "Anna"}]}'
    assert parse_prediction(raw) == [(T.PERSON, "Anna")]


def test_parse_json_wrapped_in_markdown():
    raw = 'Here you go:\n```json\n{"entities": [{"type": "EMAIL", "text": "a@b.de"}]}\n```'
    assert parse_prediction(raw) == [(T.EMAIL, "a@b.de")]


def test_parse_drops_unknown_types_and_empty_text():
    raw = (
        '{"entities": [{"type": "COLOUR", "text": "red"}, {"type": "PERSON", "text": ""},'
        ' {"type": ["PERSON"], "text": "x"}, {"type": "PHONE", "text": "0664 123"}]}'
    )
    assert parse_prediction(raw) == [(T.PHONE, "0664 123")]


def test_parse_invalid_json_returns_empty():
    assert parse_prediction('{"entities": [') == []
    assert parse_prediction("no json here") == []
    assert parse_prediction('{"people": []}') == []


def test_align_repeated_values_use_distinct_occurrences():
    text = "Anna rief Anna an"
    assert align(text, [(T.PERSON, "Anna"), (T.PERSON, "Anna")]) == [
        Span(0, 4, T.PERSON),
        Span(10, 14, T.PERSON),
    ]


def test_align_handles_out_of_order_items():
    text = "Anna, anna@x.de"
    items = [(T.EMAIL, "anna@x.de"), (T.PERSON, "Anna")]
    assert align(text, items) == [Span(0, 4, T.PERSON), Span(6, 15, T.EMAIL)]


def test_align_drops_hallucinated_values():
    assert align("Hallo Welt", [(T.PERSON, "Bernd")]) == []
```

`tests/test_redact.py`:

```python
from eu_pii_guard.infer.redact import redact
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_redact_replaces_spans_with_type_tags():
    text = "Anna, anna@x.de"
    spans = [Span(6, 15, T.EMAIL), Span(0, 4, T.PERSON)]
    assert redact(text, spans) == "[PERSON], [EMAIL]"


def test_redact_skips_overlapping_spans():
    text = "anna.m ist online"
    spans = [Span(0, 6, T.CREDENTIAL), Span(0, 4, T.PERSON)]
    assert redact(text, spans) == "[PERSON].m ist online"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_align.py tests/test_redact.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard.infer'`.

- [ ] **Step 3: Implement `src/eu_pii_guard/infer/align.py`**

```python
import json
import re
from collections.abc import Iterable

from eu_pii_guard.schema import EntityType, Span

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_VALID_TYPES = frozenset(t.value for t in EntityType)


def parse_prediction(raw: str) -> list[tuple[EntityType, str]]:
    match = _JSON_OBJECT.search(raw)
    if match is None:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    entities = data.get("entities") if isinstance(data, dict) else None
    if not isinstance(entities, list):
        return []
    items = []
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        entity_type, value = entity.get("type"), entity.get("text")
        valid_type = isinstance(entity_type, str) and entity_type in _VALID_TYPES
        if valid_type and isinstance(value, str) and value:
            items.append((EntityType(entity_type), value))
    return items


def align(text: str, items: Iterable[tuple[EntityType, str]]) -> list[Span]:
    spans: list[Span] = []
    used: set[tuple[int, int]] = set()
    cursor = 0
    for entity_type, value in items:
        index = text.find(value, cursor)
        if index == -1:
            index = text.find(value)
        while index != -1 and (index, index + len(value)) in used:
            index = text.find(value, index + 1)
        if index == -1:
            continue
        end = index + len(value)
        used.add((index, end))
        spans.append(Span(index, end, entity_type))
        cursor = end
    return sorted(spans)
```

- [ ] **Step 4: Implement `src/eu_pii_guard/infer/redact.py`**

```python
from collections.abc import Iterable

from eu_pii_guard.schema import Span


def redact(text: str, spans: Iterable[Span]) -> str:
    parts: list[str] = []
    cursor = 0
    for span in sorted(spans):
        if span.start < cursor:
            continue
        parts.append(text[cursor : span.start])
        parts.append(f"[{span.type.value}]")
        cursor = span.end
    parts.append(text[cursor:])
    return "".join(parts)
```

Note on `test_redact_skips_overlapping_spans`: spans sort by `(start, end)`, so `Span(0, 4, PERSON)` comes first and the overlapping `CREDENTIAL` span is skipped.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_align.py tests/test_redact.py -v && uv run ruff check .`
Expected: 9 passed; `All checks passed!`

- [ ] **Step 6: Commit**

```bash
git add src/eu_pii_guard/infer tests/test_align.py tests/test_redact.py
git commit -m "feat: parse model JSON, align entities to offsets, redact text"
```

---

### Task 8: Span-level evaluation metrics

**Files:**
- Create: `src/eu_pii_guard/evaluation/__init__.py` (empty), `src/eu_pii_guard/evaluation/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `EntityType`, `Span` (Task 1).
- Produces:
  - `Counts` (mutable dataclass `tp, fp, fn: int = 0`; properties `precision`, `recall`, `f1` returning `0.0` on zero division; `add(other: Counts) -> None`)
  - `match_counts(gold: Sequence[Span], pred: Sequence[Span], mode: Literal["exact", "partial"]) -> dict[EntityType, Counts]` — greedy one-to-one matching in position order (predictions sorted by start, end, type); `exact` = same type/start/end, `partial` = same type and overlapping.
  - `evaluate(records: Iterable[tuple[str, Sequence[Span], Sequence[Span], Sequence[EntityType]]], mode: Literal["exact", "partial"] = "exact") -> dict[str, Counts]` — records are 4-tuples `(language, gold, pred, hallucinated)` with `hallucinated: Sequence[EntityType]`, each adding one FP to `"ALL"`, `"type:<TYPE>"`, `"lang:<language>"`.

- [ ] **Step 1: Write the failing test `tests/test_metrics.py`**

```python
import pytest

from eu_pii_guard.evaluation.metrics import Counts, evaluate, match_counts
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def test_counts_scores():
    c = Counts(tp=3, fp=1, fn=2)
    assert c.precision == pytest.approx(0.75)
    assert c.recall == pytest.approx(0.6)
    assert c.f1 == pytest.approx(2 * 0.75 * 0.6 / 1.35)


def test_counts_zero_division():
    assert Counts().precision == Counts().recall == Counts().f1 == 0.0


def test_exact_vs_partial():
    gold = [Span(0, 11, T.PERSON)]
    pred = [Span(0, 4, T.PERSON)]
    exact = match_counts(gold, pred, "exact")[T.PERSON]
    partial = match_counts(gold, pred, "partial")[T.PERSON]
    assert (exact.tp, exact.fp, exact.fn) == (0, 1, 1)
    assert (partial.tp, partial.fp, partial.fn) == (1, 0, 0)


def test_type_mismatch_is_fp_and_fn():
    counts = match_counts([Span(0, 4, T.PERSON)], [Span(0, 4, T.CREDENTIAL)], "exact")
    assert (counts[T.PERSON].fn, counts[T.CREDENTIAL].fp) == (1, 1)


def test_one_gold_span_matches_only_once():
    counts = match_counts(
        [Span(0, 10, T.ADDRESS)], [Span(0, 4, T.ADDRESS), Span(5, 10, T.ADDRESS)], "partial"
    )[T.ADDRESS]
    assert (counts.tp, counts.fp, counts.fn) == (1, 1, 0)


def test_evaluate_aggregates_by_type_and_language():
    records = [
        ("de", [Span(0, 4, T.PERSON)], [Span(0, 4, T.PERSON)]),
        ("fr", [Span(0, 5, T.EMAIL)], []),
    ]
    report = evaluate(records)
    assert (report["ALL"].tp, report["ALL"].fn) == (1, 1)
    assert report["lang:de"].f1 == 1.0
    assert report["lang:fr"].recall == 0.0
    assert report["type:EMAIL"].fn == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eu_pii_guard.evaluation'`.

- [ ] **Step 3: Implement `src/eu_pii_guard/evaluation/metrics.py`**

```python
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from eu_pii_guard.schema import EntityType, Span

MatchMode = Literal["exact", "partial"]


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn


def _matches(gold: Span, pred: Span, mode: MatchMode) -> bool:
    if gold.type != pred.type:
        return False
    if mode == "exact":
        return (gold.start, gold.end) == (pred.start, pred.end)
    return pred.start < gold.end and gold.start < pred.end


def match_counts(
    gold: Sequence[Span], pred: Sequence[Span], mode: MatchMode
) -> dict[EntityType, Counts]:
    counts: dict[EntityType, Counts] = defaultdict(Counts)
    unmatched = list(gold)
    for p in sorted(pred):
        hit = next((g for g in unmatched if _matches(g, p, mode)), None)
        if hit is None:
            counts[p.type].fp += 1
        else:
            unmatched.remove(hit)
            counts[p.type].tp += 1
    for g in unmatched:
        counts[g.type].fn += 1
    return dict(counts)


def evaluate(
    records: Iterable[tuple[str, Sequence[Span], Sequence[Span]]], mode: MatchMode = "exact"
) -> dict[str, Counts]:
    report: dict[str, Counts] = defaultdict(Counts)
    for language, gold, pred in records:
        for entity_type, counts in match_counts(gold, pred, mode).items():
            for key in ("ALL", f"type:{entity_type.value}", f"lang:{language}"):
                report[key].add(counts)
    return dict(report)
```

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -v && uv run ruff check .`
Expected: all tests pass (≈50); `All checks passed!`

- [ ] **Step 5: Commit**

```bash
git add src/eu_pii_guard/evaluation tests/test_metrics.py
git commit -m "feat: span-level exact and partial precision/recall/F1"
```

---

## Done criteria for Plan 1

- `uv run pytest` green, `uv run ruff check .` clean.
- `data/processed/{train,valid,test}.jsonl` and `data/processed/gold/*.jsonl` exist with the sizes from Task 6.
- Next: write Plan 2 (baselines & inference) using `prompt_messages`, `parse_prediction`, `align`, `evaluate`.
