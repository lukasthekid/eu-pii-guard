"""Classify exact-match errors so FN + FP of the benchmark can be explained by cause."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from eu_pii_guard.evaluation.runner import _spans, score_records
from eu_pii_guard.infer.align import align, parse_prediction
from eu_pii_guard.schema import EntityType, Span

NONE = "NONE"
CATEGORIES = (
    "missed",
    "miscopied",
    "boundary",
    "wrong_type",
    "wrong_type_and_boundary",
    "spurious",
    "hallucinated",
)
PAIRED = ("miscopied", "boundary", "wrong_type", "wrong_type_and_boundary")
LENGTH_BUCKETS = ((100, "<100"), (200, "100-199"), (400, "200-399"))
MISCOPY_RATIO = 0.8

Error = tuple[str, EntityType]
Pair = tuple[EntityType | str, EntityType | str]


def _overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def _pair_category(gold: Span, pred: Span) -> str:
    same_offsets = (gold.start, gold.end) == (pred.start, pred.end)
    if gold.type == pred.type:
        return "boundary"
    return "wrong_type" if same_offsets else "wrong_type_and_boundary"


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def classify(
    text: str,
    gold: Sequence[Span],
    pred: Sequence[Span],
    hallucinated: Sequence[tuple[EntityType, str]],
) -> tuple[list[Error], list[Pair]]:
    """Errors keyed by gold type (missed, paired) or predicted type (spurious, hallucinated).

    Exact matches are taken first, as in `metrics.match_counts`. Leftover predictions are then
    paired greedily, in offset order, with overlapping leftover gold spans: same-type pairs
    first, then other-type pairs preferring identical offsets. Greedy pairing can shift errors
    between categories when spans overlap several others; totals are unaffected. A hallucinated
    item whose text is a near-copy (`MISCOPY_RATIO`) of a leftover gold span of the same type is
    "miscopied": the model found the entity but altered it, so it failed to align.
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
    for entity_type, value in hallucinated:
        scored = [
            (_similarity(value, text[g.start : g.end]), g)
            for g in unmatched_gold
            if g.type == entity_type
        ]
        best = max(scored, key=lambda s: s[0], default=None)
        if best is not None and best[0] >= MISCOPY_RATIO:
            unmatched_gold.remove(best[1])
            errors.append(("miscopied", best[1].type))
            pairs.append((best[1].type, entity_type))
        else:
            errors.append(("hallucinated", entity_type))
            pairs.append((NONE, entity_type))
    for g in unmatched_gold:
        errors.append(("missed", g.type))
        pairs.append((g.type, NONE))
    return errors, pairs


def length_bucket(chars: int) -> str:
    return next((label for limit, label in LENGTH_BUCKETS if chars < limit), "400+")


def check_same_run(results: dict, records: Sequence[dict], gold_sha256: str) -> None:
    """Raise unless the predictions and gold file reproduce the results file they annotate."""
    meta = results["meta"]
    if gold_sha256 != meta["gold_sha256"]:
        raise ValueError("gold file sha256 differs from the results meta")
    if len(records) != meta["n"]:
        raise ValueError(f"{len(records)} predictions but results meta says n={meta['n']}")
    if score_records(records)["metrics"] != results["metrics"]:
        raise ValueError("predictions do not reproduce the results metrics")


def hallucinated_values(record: dict, text: str) -> list[tuple[EntityType, str]]:
    """Re-derive the unaligned items (type and text) from the raw model output."""
    _, unaligned = align(text, parse_prediction(record["raw"]) or [])
    if [t.value for t, _ in unaligned] != record["hallucinated"]:
        raise ValueError(f"{record['uid']}: raw output does not reproduce the hallucinated items")
    return unaligned


def _table(
    counter: Mapping[str, Counter], order: Sequence[str] | None = None
) -> dict[str, dict[str, int]]:
    keys = [k for k in order if k in counter] if order else sorted(counter)
    return {key: {c: counter[key][c] for c in CATEGORIES} for key in keys}


def analyze_records(records: Sequence[dict], texts: Mapping[str, str]) -> dict:
    totals: Counter = Counter()
    by_type: dict[str, Counter] = defaultdict(Counter)
    by_language: dict[str, Counter] = defaultdict(Counter)
    by_length: dict[str, Counter] = defaultdict(Counter)
    examples_by_length: Counter = Counter()
    gold_by_length: Counter = Counter()
    confusion: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        text = texts[r["uid"]]
        bucket = length_bucket(len(text))
        examples_by_length[bucket] += 1
        gold_by_length[bucket] += len(r["gold"])
        errors, pairs = classify(
            text, _spans(r["gold"]), _spans(r["pred"]), hallucinated_values(r, text)
        )
        for category, entity_type in errors:
            totals[category] += 1
            by_type[entity_type.value][category] += 1
            by_language[r["language"]][category] += 1
            by_length[bucket][category] += 1
        for gold_type, pred_type in pairs:
            confusion[str(gold_type)][str(pred_type)] += 1
    length_table = _table(by_length, [*(label for _, label in LENGTH_BUCKETS), "400+"])
    for bucket, row in length_table.items():
        row["examples"] = examples_by_length[bucket]
        row["gold"] = gold_by_length[bucket]
    return {
        "totals": {c: totals[c] for c in CATEGORIES},
        "by_type": _table(by_type),
        "by_language": _table(by_language),
        "by_length": length_table,
        "confusion": {g: dict(sorted(row.items())) for g, row in sorted(confusion.items())},
    }
