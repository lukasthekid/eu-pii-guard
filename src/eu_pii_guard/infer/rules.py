"""Deterministic regex + checksum detectors for structured PII and hybrid span merging."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence

from eu_pii_guard.schema import EntityType, Span

_URL_RE = re.compile(r"(?:https?|ftp)://[^\s<>'\"\])},;]+|www\.[^\s<>'\"\])},;]+", re.IGNORECASE)
_URL_TRAILING = ".,;:!?)"

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9](?:[A-Za-z0-9._%+-]{0,62}[A-Za-z0-9])?"
    r"@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*"
    r"\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9@_-]|\.[A-Za-z0-9])"
)

_IPV4_RE = re.compile(
    r"(?<![A-Za-z0-9.+/])(?<!rv:)"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]\d|\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]\d|\d)){3}"
    r"(?![A-Za-z0-9.]|\.[0-9])"
)

_IPV6_RE = re.compile(r"(?<![A-Za-z0-9:])[0-9A-Fa-f:]{2,39}(?![A-Za-z0-9:])")

_IBAN_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2})\d{2}")

_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9.\-/])"
    r"(?:\d{13,19}|\d{4}(?: \d{4}){2,3}(?: \d{1,3})?|\d{4}(?:-\d{4}){2,3}(?:-\d{1,3})?"
    r"|\d{4} \d{6} \d{5}|\d{4}-\d{6}-\d{5})"
    r"(?![A-Za-z0-9.\-/])"
)

_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9+.\-/])(?<!\d )"
    r"(?:"
    r"\+\d{1,3}(?:[ .\-/]?\(\d{1,5}\)|[ .\-/]?\d{1,6}){1,6}"
    r"|00\d{1,9}[ .\-]\d{1,6}(?:[ .\-]\d{1,6}){0,5}"
    r"|\(\d{2,5}\)[ .\-]?\d{2,8}(?:[ .\-]\d{2,6}){0,3}"
    r"|0\d{1,5}[ .\-/]\d{2,8}(?:[ .\-]\d{2,6}){0,4}"
    r")"
    r"(?![A-Za-z0-9]|[-./]\d| \d)"
)

_DATE_RE = re.compile(r"^\d{2}[./-]\d{2}[./-](?:19|20)\d{2}$")

_RULE_PRIORITY: dict[EntityType, int] = {
    EntityType.EMAIL: 0,
    EntityType.IP_ADDRESS: 1,
    EntityType.FINANCIAL_ACCOUNT: 2,
    EntityType.PHONE: 3,
}

# ISO 13616 official IBAN lengths by two-letter country code.
IBAN_LENGTHS: dict[str, int] = {
    "AD": 24,
    "AE": 23,
    "AL": 28,
    "AT": 20,
    "AZ": 28,
    "BA": 20,
    "BE": 16,
    "BG": 22,
    "BH": 22,
    "BR": 29,
    "BY": 28,
    "CH": 21,
    "CR": 22,
    "CY": 28,
    "CZ": 24,
    "DE": 22,
    "DK": 18,
    "DO": 28,
    "EE": 20,
    "ES": 24,
    "FI": 18,
    "FO": 18,
    "FR": 27,
    "GB": 22,
    "GE": 22,
    "GI": 23,
    "GL": 18,
    "GR": 27,
    "GT": 28,
    "HR": 21,
    "HU": 28,
    "IE": 22,
    "IL": 23,
    "IQ": 23,
    "IS": 26,
    "IT": 27,
    "JO": 30,
    "KW": 30,
    "KZ": 20,
    "LB": 28,
    "LI": 21,
    "LT": 20,
    "LU": 20,
    "LV": 21,
    "MC": 27,
    "MD": 24,
    "ME": 22,
    "MK": 19,
    "MR": 27,
    "MT": 31,
    "MU": 30,
    "NL": 18,
    "NO": 15,
    "PK": 24,
    "PL": 28,
    "PS": 29,
    "PT": 25,
    "QA": 29,
    "RO": 24,
    "RS": 22,
    "SA": 24,
    "SE": 24,
    "SI": 19,
    "SK": 24,
    "SM": 27,
    "TN": 24,
    "TR": 26,
    "UA": 29,
    "VA": 22,
    "VG": 24,
    "XK": 20,
}


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def _url_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in _URL_RE.finditer(text):
        end = match.end()
        while end > match.start() and text[end - 1] in _URL_TRAILING:
            end -= 1
        spans.append((match.start(), end))
    return spans


def _in_any(start: int, end: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(_overlaps(start, end, r_start, r_end) for r_start, r_end in ranges)


def _valid_iban(compact: str) -> bool:
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(expanded) % 97 == 1


def _valid_luhn(digits: str) -> bool:
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _valid_card_bin(digits: str) -> bool:
    """Major payment-network IIN/BIN + length rules to avoid matching 15-digit Luhn IMEIs."""
    n = len(digits)
    if digits.startswith("4") and n in (13, 16, 19):
        return True
    if n == 16 and (51 <= int(digits[:2]) <= 55 or 2221 <= int(digits[:4]) <= 2720):
        return True
    if n == 15 and digits[:2] in ("34", "37"):
        return True
    if n in (16, 19) and (digits.startswith(("6011", "65")) or 644 <= int(digits[:3]) <= 649):
        return True
    if n == 16 and 3528 <= int(digits[:4]) <= 3589:
        return True
    return n == 14 and (300 <= int(digits[:3]) <= 305 or digits[:2] in ("36", "38", "39"))


def _detect_ibans(text: str, urls: Sequence[tuple[int, int]]) -> list[Span]:
    spans: list[Span] = []
    for match in _IBAN_PREFIX_RE.finditer(text):
        expected = IBAN_LENGTHS.get(match.group(1))
        if expected is None:
            continue
        start = match.start()
        if _in_any(start, match.end(), urls):
            continue
        chars: list[str] = []
        pos = start
        while pos < len(text) and len(chars) < expected:
            ch = text[pos]
            if ch.isalnum() and not ch.islower():
                chars.append(ch)
                pos += 1
            elif ch in (" ", "-") and chars and pos + 1 < len(text) and text[pos + 1].isalnum():
                pos += 1
            else:
                break
        if len(chars) != expected or (pos < len(text) and text[pos].isalnum()):
            continue
        if _valid_iban("".join(chars)):
            spans.append(Span(start, pos, EntityType.FINANCIAL_ACCOUNT))
    return spans


def _detect_cards(text: str, urls: Sequence[tuple[int, int]]) -> list[Span]:
    spans: list[Span] = []
    for match in _CARD_RE.finditer(text):
        if _in_any(match.start(), match.end(), urls):
            continue
        digits = "".join(ch for ch in match.group() if ch.isdigit())
        if _valid_card_bin(digits) and _valid_luhn(digits):
            spans.append(Span(match.start(), match.end(), EntityType.FINANCIAL_ACCOUNT))
    return spans


def _detect_ipv6(text: str, urls: Sequence[tuple[int, int]]) -> list[Span]:
    spans: list[Span] = []
    for match in _IPV6_RE.finditer(text):
        value = match.group()
        if value.count(":") < 2 or not any(ch in "0123456789abcdefABCDEF" for ch in value):
            continue
        if _in_any(match.start(), match.end(), urls):
            continue
        try:
            ipaddress.IPv6Address(value)
        except ipaddress.AddressValueError:
            continue
        spans.append(Span(match.start(), match.end(), EntityType.IP_ADDRESS))
    return spans


def detect_rules(text: str) -> list[Span]:
    """Detect structured PII (EMAIL, IP_ADDRESS, FINANCIAL_ACCOUNT, PHONE) without ML."""
    urls = _url_spans(text)
    candidates: list[Span] = []

    for match in _EMAIL_RE.finditer(text):
        if ".." in match.group().split("@", 1)[0]:
            continue
        if not _in_any(match.start(), match.end(), urls):
            candidates.append(Span(match.start(), match.end(), EntityType.EMAIL))

    for match in _IPV4_RE.finditer(text):
        if not _in_any(match.start(), match.end(), urls):
            candidates.append(Span(match.start(), match.end(), EntityType.IP_ADDRESS))

    candidates.extend(_detect_ipv6(text, urls))
    candidates.extend(_detect_ibans(text, urls))
    candidates.extend(_detect_cards(text, urls))

    for match in _PHONE_RE.finditer(text):
        value = match.group()
        if _in_any(match.start(), match.end(), urls) or _DATE_RE.match(value):
            continue
        if 8 <= sum(ch.isdigit() for ch in value) <= 15:
            candidates.append(Span(match.start(), match.end(), EntityType.PHONE))

    chosen: list[Span] = []
    for span in sorted(
        candidates, key=lambda s: (_RULE_PRIORITY[s.type], s.start, -(s.end - s.start))
    ):
        if not any(_overlaps(span.start, span.end, c.start, c.end) for c in chosen):
            chosen.append(span)
    return sorted(chosen)


def merge_spans(rule_spans: Sequence[Span], model_spans: Sequence[Span]) -> list[Span]:
    """Union rule and model spans; on any overlap, the deterministic rule span wins."""
    merged = list(rule_spans)
    for span in model_spans:
        if not any(_overlaps(span.start, span.end, r.start, r.end) for r in rule_spans):
            merged.append(span)
    return sorted(merged)
