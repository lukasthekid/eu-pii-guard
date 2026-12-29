# Label audit of the `test` split

A manual check of how reliable the ai4privacy gold labels are, so published precision and
recall come with an honest caveat. Issue #16.

## Method

- Sample: 50 examples from `data/processed/gold/test.jsonl`, drawn with
  `uv run python scripts/sample_audit.py --split test --n 50 --seed 16`. The rendered sheet
  (`results/scratch/label-audit.md`) contains ai4privacy text and is git-ignored, so this document
  cites examples by uid only.
- The sample holds 51 gold spans; 16 of the 50 examples have no gold spans.
- Each example was checked against **our 10-type schema** (`docs/superpowers/specs/2026-12-22-eu-pii-guard-design.md#3-entity-schema`),
  not against GDPR in general:
  - **Missing PII**: text that one of the 17 mapped ai4privacy labels should cover but is unlabelled.
  - **Wrong type**: a gold span whose type is wrong for its context.
  - **Wrong boundaries**: a gold span that covers only part of the entity.
- Identifiers outside the schema (IMEI, MAC, vehicle plates, passport, PIN, crypto wallet) are
  counted separately. They are personal data under GDPR but not errors for this benchmark.
- Judgment calls:
  - Secondary-address parts (unit, villa, "Pod" numbers) count as `ADDRESS`, since the type means
    the full postal address.
  - Student IDs count as `NATIONAL_ID` (an `IDCARDNUM`-style identifier), so `ai4p-512818` is
    correct and `ai4p-469553` is a wrong type.
  - Masked templates (e.g. a social security number written as `756.XXX.YYY.ZZZ` in `ai4p-329788`)
    are not PII and were not counted.
- First pass by the coding agent, then an independent second review by another model, with the
  owner's sign-off before the caveat goes into the README. Ambiguous cases (company names
  built from personal names, honorific-or-name tokens, surnames used as URL domains, and
  "Bar Shuster" in `ai4p-254738`, which may be a person or a business) were counted as correct.

## Findings

| Finding | Count | Rate | 95% Wilson CI |
|---|---:|---:|---:|
| Examples with ≥ 1 in-schema label error | 5 / 50 | 10.0% | 4.3–21.4% |
| Unlabelled in-schema PII spans (share of true PII) | 7 / 57 | 12.3% | 6.1–23.2% |
| Gold spans with wrong type or boundaries | 3 / 51 | 5.9% | 2.0–15.9% |
| Examples with unresolved mask placeholders | 9 / 50 | 18.0% | 9.8–30.8% |
| Examples with out-of-schema personal identifiers | 12 / 50 | 24.0% | n/a |

"True PII" is the 51 gold spans, minus the 1 gold span that is not PII (the project date in
`ai4p-303608`), plus the 7 missing ones.

The judgment calls above move the headline rate by one example either way: without the
secondary-address rule it is 4 / 50 (8.0%); counting "Bar Shuster" as a person makes it 6 / 50
(12.0%).

### Errors by type

| Type | Missing | Wrong type | Wrong boundaries | Examples |
|---|---:|---:|---:|---|
| `PERSON` | 2 | | | ai4p-329788 |
| `ADDRESS` | 2 | | 1 | ai4p-329788, ai4p-495933; ai4p-240688 (house number labelled, secondary-address part not) |
| `NATIONAL_ID` | 1 | | | ai4p-329788 (driver's licence field) |
| `DATE_OF_BIRTH` | 1 | 1 | | ai4p-329788; ai4p-303608 (a project date labelled as DOB) |
| `FINANCIAL_ACCOUNT` | 1 | 1 | | ai4p-303608 (IBAN unlabelled); ai4p-469553 (student ID labelled as account; should be `NATIONAL_ID`) |

Five of the seven missing spans come from a single example (ai4p-329788), a serialized
dictionary whose values are all unlabelled. Errors cluster in a few examples rather than being
spread evenly.

### Unresolved mask placeholders

Nine sampled examples (and 83 of the 1,000 `test` examples) contain literal masks from the
dataset's generation step, such as `[IPV4_2]`, `[IPV6_1]`, `[EMAIL_1]` or `(URL_6)`, where a
value should be. They carry no gold span and are not PII, so they don't distort scoring. But they
explain why `IP_ADDRESS` has zero support in `test`: IP addresses in ai4privacy mostly survive
only as placeholders.

## Impact on published numbers

- **Precision is understated.** A model that finds one of the ~12% unlabelled PII spans is
  scored a false positive. Recall against true PII can't be measured from gold alone.
- **Exact-match F1 is noisy at the boundary.** Partial F1 is the more robust comparison when
  systems are close.
- **Rankings are very unlikely to change.** The noise is not neutral between systems: the
  fine-tuned models learned ai4privacy's annotation habits, including its gaps. But even in the
  best case for Presidio, where it finds every one of the ~144 unlabelled spans in `test`
  (1,051 × 7/51) and each turns a false positive into a true positive, its Exact F1 rises from
  0.178 to about 0.28, still far below `qlora-best` at 0.557. Close pairs (`finetuned-bf16` 0.563,
  `qlora-best` 0.557, `finetuned-8bit` 0.557) should be treated as ties.

## README caveat

> A manual audit of 50 `test` examples ([`docs/label-audit.md`](docs/label-audit.md)) found
> in-schema label errors in 10% of examples (95% CI 4–21%), mostly unlabelled PII
> (~12% of true PII spans), so absolute precision is understated, but the gaps between systems are far larger than the noise.
