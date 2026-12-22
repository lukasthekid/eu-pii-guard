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
