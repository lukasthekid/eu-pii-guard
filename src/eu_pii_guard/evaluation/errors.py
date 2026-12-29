"""Classify exact-match errors so FN + FP of the benchmark can be explained by cause."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from eu_pii_guard.schema import EntityType, Span

NONE = "NONE"
CATEGORIES = (
    "missed",
    "boundary",
    "wrong_type",
    "wrong_type_and_boundary",
    "spurious",
    "hallucinated",
)
LENGTH_BUCKETS = ((100, "<100"), (200, "100-199"), (400, "200-399"))

Error = tuple[str, EntityType]
Pair = tuple[EntityType | str, EntityType | str]


def _overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def _pair_category(gold: Span, pred: Span) -> str:
    same_offsets = (gold.start, gold.end) == (pred.start, pred.end)
    if gold.type == pred.type:
        return "boundary"
    return "wrong_type" if same_offsets else "wrong_type_and_boundary"


def classify(
    gold: Sequence[Span], pred: Sequence[Span], hallucinated: Sequence[EntityType]
) -> tuple[list[Error], list[Pair]]:
    """Errors keyed by gold type (missed, paired) or predicted type (spurious, hallucinated).

    Exact matches are taken first, as in `metrics.match_counts`. Leftover predictions are then
    paired with overlapping leftover gold spans: same-type pairs first, then other-type pairs
    preferring identical offsets.
    """
    pairs: list[Pair] = []
    unmatched_gold = list(gold)
    leftover_pred = []
    for p in sorted(pred):
        hit = next((g for g in unmatched_gold if g == p), None)
        if hit is None:
            leftover_pred.append(p)
        else:
            unmatched_gold.remove(hit)
            pairs.append((hit.type, p.type))

    errors: list[Error] = []
    for same_type in (True, False):
        for p in list(leftover_pred):
            candidates = [
                g for g in unmatched_gold if _overlaps(g, p) and (g.type == p.type) == same_type
            ]
            candidates.sort(key=lambda g: (g.start, g.end) != (p.start, p.end))
            if candidates:
                g = candidates[0]
                unmatched_gold.remove(g)
                leftover_pred.remove(p)
                errors.append((_pair_category(g, p), g.type))
                pairs.append((g.type, p.type))
    for p in leftover_pred:
        errors.append(("spurious", p.type))
        pairs.append((NONE, p.type))
    for g in unmatched_gold:
        errors.append(("missed", g.type))
        pairs.append((g.type, NONE))
    for entity_type in hallucinated:
        errors.append(("hallucinated", entity_type))
        pairs.append((NONE, entity_type))
    return errors, pairs


def length_bucket(chars: int) -> str:
    return next((label for limit, label in LENGTH_BUCKETS if chars < limit), "400+")


def _spans(dicts: Sequence[dict]) -> list[Span]:
    return [Span(d["start"], d["end"], EntityType(d["type"])) for d in dicts]


def _table(counter: Mapping[str, Counter]) -> dict[str, dict[str, int]]:
    return {key: {c: counts[c] for c in CATEGORIES} for key, counts in sorted(counter.items())}


def analyze_records(records: Sequence[dict], lengths: Mapping[str, int]) -> dict:
    totals: Counter = Counter()
    by_type: dict[str, Counter] = defaultdict(Counter)
    by_language: dict[str, Counter] = defaultdict(Counter)
    by_length: dict[str, Counter] = defaultdict(Counter)
    examples_by_length: Counter = Counter()
    confusion: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        bucket = length_bucket(lengths[r["uid"]])
        examples_by_length[bucket] += 1
        errors, pairs = classify(
            _spans(r["gold"]), _spans(r["pred"]), [EntityType(t) for t in r["hallucinated"]]
        )
        for category, entity_type in errors:
            totals[category] += 1
            by_type[entity_type.value][category] += 1
            by_language[r["language"]][category] += 1
            by_length[bucket][category] += 1
        for gold_type, pred_type in pairs:
            confusion[str(gold_type)][str(pred_type)] += 1
    length_table = _table(by_length)
    for bucket, row in length_table.items():
        row["examples"] = examples_by_length[bucket]
    return {
        "totals": {c: totals[c] for c in CATEGORIES},
        "by_type": _table(by_type),
        "by_language": _table(by_language),
        "by_length": length_table,
        "confusion": {g: dict(sorted(row.items())) for g, row in sorted(confusion.items())},
    }
