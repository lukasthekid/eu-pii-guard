import os
import subprocess
import sys
from functools import partial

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

GERMAN_TITLES = {"Herr", "Frau", "Dr.", "Ing.", "Dipl.-Ing.", "Prof.", "Univ.Prof.", "Mag."}
GERMAN_SUFFIXES = {"B.Sc.", "B.A.", "B.Eng.", "MBA."}
ITALIAN_TITLES = {"Dott.", "Sig.", "Sig.ra"}
TITLES = GERMAN_TITLES | GERMAN_SUFFIXES | ITALIAN_TITLES


def test_fill_template_tracks_offsets():
    values = {EntityType.PERSON: "Anna Müller", EntityType.EMAIL: "anna@example.com"}
    text, spans = fill_template("Ich bin {PERSON}, Mail {EMAIL}.", values.__getitem__)
    assert text == "Ich bin Anna Müller, Mail anna@example.com."
    assert spans == (Span(8, 19, EntityType.PERSON), Span(26, 42, EntityType.EMAIL))


def prefix(template):
    return PLACEHOLDER.split(template)[0]


def held_out_prefixes(language):
    return tuple(prefix(t) for t in TEMPLATES[language][-2:])


def test_every_language_has_five_templates_with_distinct_prefixes():
    assert set(TEMPLATES) == set(LANGUAGES)
    assert all(len(templates) == 5 for templates in TEMPLATES.values())
    for templates in TEMPLATES.values():
        assert len({prefix(t) for t in templates}) == 5


def test_held_out_templates_cover_credentials_network_and_finance():
    for language, templates in TEMPLATES.items():
        placeholders = set(PLACEHOLDER.findall(" ".join(templates[-2:])))
        assert {"CREDENTIAL", "IP_ADDRESS", "FINANCIAL_ACCOUNT"} <= placeholders
        if language != "es":
            assert "TAX_ID" in placeholders


def test_no_spanish_template_uses_tax_id():
    assert not any("{TAX_ID}" in t for t in TEMPLATES["es"])


@pytest.mark.parametrize("locale", [loc for locs in LOCALES.values() for loc in locs])
def test_person_names_have_no_titles(locale):
    fake = Faker(locale)
    fake.seed_instance(0)
    tokens = {
        token for _ in range(300) for token in fake_value(fake, locale, EntityType.PERSON).split()
    }
    assert not tokens & TITLES


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_template_can_be_filled_in_every_locale(language):
    for locale in LOCALES[language]:
        fake = Faker(locale)
        fake.seed_instance(0)
        for template in TEMPLATES[language]:
            text, spans = fill_template(template, partial(fake_value, fake, locale))
            assert "{" not in text
            values = [text[s.start : s.end] for s in spans]
            assert all(v and v == v.strip() for v in values)


def test_generate_is_deterministic_and_round_robin():
    a = generate(8, seed=3)
    b = generate(8, seed=3)
    assert a == b
    assert [e.language for e in a] == list(LANGUAGES) * 2
    assert all(e.source == "synthetic" and e.uid.startswith("syn-train-3-") for e in a)


def test_held_out_uses_only_last_two_templates():
    examples = generate(80, seed=5, held_out=True)
    used = set()
    for example in examples:
        prefixes = held_out_prefixes(example.language)
        assert example.text.startswith(prefixes)
        assert example.uid.startswith("syn-test-5-")
        used.add(next(p for p in prefixes if example.text.startswith(p)))
    assert len(used) == 2 * len(LANGUAGES)


def test_train_never_uses_held_out_templates():
    for example in generate(80, seed=5):
        assert not example.text.startswith(held_out_prefixes(example.language))


def test_generated_spans_have_no_edge_whitespace():
    for example in generate(80, seed=7) + generate(80, seed=7, held_out=True):
        for span in example.spans:
            value = example.text[span.start : span.end]
            assert value and value == value.strip()


GENERATE_DIGEST = """
import hashlib, json
from eu_pii_guard.data.synthetic import generate
examples = generate(40, seed=3) + generate(40, seed=3, held_out=True)
payload = json.dumps([e.to_dict() for e in examples], sort_keys=True)
print(hashlib.sha256(payload.encode()).hexdigest())
"""


def test_generate_is_independent_of_pythonhashseed():
    digests = {
        subprocess.run(
            [sys.executable, "-c", GENERATE_DIGEST],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(digests) == 1
