import pytest

from eu_pii_guard.infer.rules import detect_rules, merge_spans
from eu_pii_guard.schema import EntityType as T
from eu_pii_guard.schema import Span


def found(text: str) -> list[tuple[T, str]]:
    return [(s.type, text[s.start : s.end]) for s in detect_rules(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mail an anna.weber@example.de.", [(T.EMAIL, "anna.weber@example.de")]),
        ("Kontakt: M@protonmail.com, danke!", [(T.EMAIL, "M@protonmail.com")]),
        ("(SW@yahoo.com)", [(T.EMAIL, "SW@yahoo.com")]),
    ],
)
def test_email_positive(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "bad..dots@example.de",
        "https://user@example.com/path",
        "not-an-email@localhost",
    ],
)
def test_email_negative(text):
    assert found(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Server 192.168.1.10 antwortet.", [(T.IP_ADDRESS, "192.168.1.10")]),
        ("Host [10.0.0.1] ok", [(T.IP_ADDRESS, "10.0.0.1")]),
        ("IPv6 2001:db8::1 aktiv.", [(T.IP_ADDRESS, "2001:db8::1")]),
        (
            "Adresse 2001:0db8:85a3:0000:0000:8a2e:0370:7334",
            [(T.IP_ADDRESS, "2001:0db8:85a3:0000:0000:8a2e:0370:7334")],
        ),
    ],
)
def test_ip_address_positive(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "256.1.1.1",
        "01.2.3.4",
        "1.2.3.4.5",
        "Firefox rv:1.9.0.20 und v1.2.3.4",
        "Treffen um 09:52:53 Uhr",
        "http://192.168.1.1/admin",
    ],
)
def test_ip_address_negative(text):
    assert found(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("IBAN DE89370400440532013000.", [(T.FINANCIAL_ACCOUNT, "DE89370400440532013000")]),
        (
            "IBAN DE89 3704 0044 0532 0130 00 BIC COBADEFF",
            [(T.FINANCIAL_ACCOUNT, "DE89 3704 0044 0532 0130 00")],
        ),
        (
            "FR76 3000 6000 0112 3456 7890 189",
            [(T.FINANCIAL_ACCOUNT, "FR76 3000 6000 0112 3456 7890 189")],
        ),
        (
            "ES91 2100 0418 4502 0005 1332",
            [(T.FINANCIAL_ACCOUNT, "ES91 2100 0418 4502 0005 1332")],
        ),
        ("Karte 4532-0151-1283-0366", [(T.FINANCIAL_ACCOUNT, "4532-0151-1283-0366")]),
        ("Karte 5425 2334 3010 9903", [(T.FINANCIAL_ACCOUNT, "5425 2334 3010 9903")]),
        ("Amex 378282246310005", [(T.FINANCIAL_ACCOUNT, "378282246310005")]),
    ],
)
def test_financial_account_positive(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "IBAN DE89370400440532013001",  # bad mod-97 checksum
        "IBAN DE89 3704 0044 0532 0130",  # wrong length for DE
        "Karte 4532-0151-1283-0367",  # bad Luhn checksum
        "IMEI 411557182332421",  # 15-digit Luhn-valid IMEI, not a card BIN
        "https://bank.example.eu/DE89370400440532013000",  # inside URL
    ],
)
def test_financial_account_negative(text):
    assert found(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Tel: +49 30 1234567.", [(T.PHONE, "+49 30 1234567")]),
        ("(call +49 30 1234567)", [(T.PHONE, "+49 30 1234567")]),
        ("+41 (0)44 123 45 67", [(T.PHONE, "+41 (0)44 123 45 67")]),
        ("0034-306 104 0830", [(T.PHONE, "0034-306 104 0830")]),
        ("004907233 9800", [(T.PHONE, "004907233 9800")]),
        ("(855) 9264167", [(T.PHONE, "(855) 9264167")]),
        ("030/1234567", [(T.PHONE, "030/1234567")]),
        ("052-4905363", [(T.PHONE, "052-4905363")]),
        ("01 89-24-55 49", [(T.PHONE, "01 89-24-55 49")]),
    ],
)
def test_phone_positive(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "https://docs.example.eu/orders/20268492-10293847",
        "https://docs.example.eu/orders/0123-4567890",
        "https://example.eu/tel/+49-30-1234567",
        "www.example.eu/0123-456789",
        "Datum: 08/01/2003 und 08.09.1970",
        "AHV 756.0432.9433.37",
        "NIR 2 17 04 18850 676 69",
        "REF-201610-5809",
    ],
)
def test_phone_negative(text):
    assert found(text) == []


def test_merge_spans_disjoint_union_is_sorted():
    rule = [Span(12, 27, T.EMAIL)]
    model = [Span(0, 10, T.PERSON), Span(30, 40, T.ADDRESS)]
    assert merge_spans(rule, model) == [
        Span(0, 10, T.PERSON),
        Span(12, 27, T.EMAIL),
        Span(30, 40, T.ADDRESS),
    ]


def test_merge_spans_rule_wins_on_exact_and_partial_overlap():
    rule = [Span(12, 27, T.EMAIL), Span(30, 44, T.PHONE)]
    model = [
        Span(0, 10, T.PERSON),
        Span(12, 27, T.CREDENTIAL),  # exact overlap -> rule wins
        Span(30, 35, T.PERSON),  # partial overlap -> rule wins
        Span(36, 44, T.PERSON),  # partial overlap -> rule wins
    ]
    assert merge_spans(rule, model) == [
        Span(0, 10, T.PERSON),
        Span(12, 27, T.EMAIL),
        Span(30, 44, T.PHONE),
    ]


def test_merge_spans_handles_empty_sides():
    span = Span(0, 5, T.PERSON)
    assert merge_spans([], [span]) == [span]
    assert merge_spans([span], []) == [span]
    assert merge_spans([], []) == []
