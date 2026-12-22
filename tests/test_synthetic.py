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
            text, spans = fill_template(template, partial(fake_value, fake, locale))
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
