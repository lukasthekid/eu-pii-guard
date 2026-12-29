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
