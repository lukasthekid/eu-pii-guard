import random
import re
from collections.abc import Callable
from functools import partial

from faker import Faker
from faker.providers.address.it_IT import Provider as ItalianAddressProvider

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
# Faker's it_IT city list is built from a set, so its order depends on PYTHONHASHSEED.
ITALIAN_CITIES = tuple(sorted(set(ItalianAddressProvider.cities)))

# The last two templates of each language are held out for the synthetic test set.
TEMPLATES: dict[str, list[str]] = {
    "de": [
        (
            "Sehr geehrte Damen und Herren, mein Name ist {PERSON} und ich wohne in {ADDRESS}. "
            "Sie erreichen mich unter {PHONE} oder per E-Mail an {EMAIL}."
        ),
        (
            "Bitte überweisen Sie die Rückerstattung auf mein Konto {FINANCIAL_ACCOUNT}. "
            "Kontoinhaber: {PERSON}, geboren am {DATE_OF_BIRTH}, Steuer-ID {TAX_ID}."
        ),
        (
            "Sicherheitshinweis: Anmeldeversuch für den Benutzer {CREDENTIAL} von der IP-Adresse "
            "{IP_ADDRESS} blockiert. Hinterlegte Ausweisnummer: {NATIONAL_ID}."
        ),
        (
            "Protokoll Kundentermin: {PERSON} (geb. {DATE_OF_BIRTH}) hat die Adresse auf {ADDRESS} "
            "geändert; Rückfragen bitte an {EMAIL} oder {PHONE}. Ausweis {NATIONAL_ID} wurde geprüft."
        ),
        (
            "Betrugsermittlung: Für das Online-Banking-Konto {FINANCIAL_ACCOUNT} wurde eine "
            "verdächtige Anmeldung mit dem Benutzernamen {CREDENTIAL} von der IP-Adresse "
            "{IP_ADDRESS} festgestellt. Kontoinhaber: {PERSON} (Steuer-ID {TAX_ID}); eine "
            "Benachrichtigung wurde versendet."
        ),
    ],
    "fr": [
        (
            "Madame, Monsieur, je m'appelle {PERSON} et j'habite au {ADDRESS}. "
            "Vous pouvez me joindre au {PHONE} ou à l'adresse {EMAIL}."
        ),
        (
            "Merci de verser le remboursement sur le compte {FINANCIAL_ACCOUNT}. "
            "Titulaire : {PERSON}, date de naissance : {DATE_OF_BIRTH}, numéro fiscal {TAX_ID}."
        ),
        (
            "Alerte de sécurité : tentative de connexion de l'utilisateur {CREDENTIAL} depuis "
            "l'adresse IP {IP_ADDRESS}. Numéro de sécurité sociale enregistré : {NATIONAL_ID}."
        ),
        (
            "Compte rendu du rendez-vous : {PERSON} (date de naissance : {DATE_OF_BIRTH}) "
            "a déménagé au {ADDRESS} ; pour toute question, écrire à {EMAIL} ou appeler le "
            "{PHONE}. Pièce d'identité {NATIONAL_ID} vérifiée."
        ),
        (
            "Enquête pour fraude : une connexion suspecte au portail bancaire avec l'identifiant "
            "{CREDENTIAL} a été détectée depuis {IP_ADDRESS}. Les virements du compte "
            "{FINANCIAL_ACCOUNT} sont suspendus ; titulaire : {PERSON} (identifiant fiscal "
            "{TAX_ID}), notification envoyée."
        ),
    ],
    "it": [
        (
            "Gentili signori, mi chiamo {PERSON} e abito in {ADDRESS}. "
            "Potete contattarmi al numero {PHONE} o all'indirizzo {EMAIL}."
        ),
        (
            "Vi prego di accreditare il rimborso sul conto {FINANCIAL_ACCOUNT}. "
            "Intestatario/a: {PERSON}, data di nascita {DATE_OF_BIRTH}, codice fiscale {TAX_ID}."
        ),
        (
            "Avviso di sicurezza: tentativo di accesso dell'utente {CREDENTIAL} dall'indirizzo IP "
            "{IP_ADDRESS}. Numero della carta d'identità registrato: {NATIONAL_ID}."
        ),
        (
            "Verbale dell'appuntamento: {PERSON} (data di nascita {DATE_OF_BIRTH}) ha aggiornato "
            "l'indirizzo in {ADDRESS}; per domande scrivere a {EMAIL} o chiamare il {PHONE}. "
            "Documento {NATIONAL_ID} verificato."
        ),
        (
            "Indagine antifrode: l'accesso sospetto al portale della banca con il nome utente "
            "{CREDENTIAL} proviene dall'IP {IP_ADDRESS}. Il conto {FINANCIAL_ACCOUNT} è stato "
            "bloccato in via cautelativa; titolare: {PERSON} (codice fiscale {TAX_ID}), "
            "notifica inviata."
        ),
    ],
    "es": [
        (
            "Estimados señores: me llamo {PERSON} y vivo en {ADDRESS}. "
            "Pueden contactarme en el {PHONE} o en {EMAIL}."
        ),
        (
            "Les ruego que ingresen el reembolso en la cuenta {FINANCIAL_ACCOUNT}. "
            "Titular: {PERSON}, fecha de nacimiento: {DATE_OF_BIRTH}, DNI {NATIONAL_ID}."
        ),
        (
            "Aviso de seguridad: intento de acceso del usuario {CREDENTIAL} desde la dirección IP "
            "{IP_ADDRESS}. Titular de la cuenta: {PERSON}."
        ),
        (
            "Acta de la cita: {PERSON} (fecha de nacimiento: {DATE_OF_BIRTH}) se ha mudado a "
            "{ADDRESS}; para consultas, escribir a {EMAIL} o llamar al {PHONE}. "
            "Documento {NATIONAL_ID} verificado."
        ),
        (
            "Investigación de fraude: se han detectado operaciones no autorizadas en la cuenta "
            "{FINANCIAL_ACCOUNT} tras un inicio de sesión con el usuario {CREDENTIAL} desde "
            "{IP_ADDRESS}. Se ha avisado a {PERSON} y se ha bloqueado su acceso a la banca en línea."
        ),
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


def _city(fake: Faker, locale: str) -> str:
    if locale == "it_IT":
        return fake.random_element(ITALIAN_CITIES)
    return fake.city()


def fake_value(fake: Faker, locale: str, entity_type: EntityType) -> str:
    match entity_type:
        case EntityType.PERSON:
            return f"{fake.first_name()} {fake.last_name()}"
        case EntityType.EMAIL:
            return fake.email()
        case EntityType.PHONE:
            return fake.phone_number()
        case EntityType.ADDRESS:
            return f"{fake.street_address()}, {fake.postcode()} {_city(fake, locale)}"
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
        templates = TEMPLATES[language][-2:] if held_out else TEMPLATES[language][:3]
        text, spans = fill_template(rng.choice(templates), partial(fake_value, fake, locale))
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
