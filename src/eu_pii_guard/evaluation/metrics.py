from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from eu_pii_guard.schema import EntityType, Span

MatchMode = Literal["exact", "partial"]


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn


def _matches(gold: Span, pred: Span, mode: MatchMode) -> bool:
    if gold.type != pred.type:
        return False
    if mode == "exact":
        return (gold.start, gold.end) == (pred.start, pred.end)
    return pred.start < gold.end and gold.start < pred.end


def match_counts(
    gold: Sequence[Span], pred: Sequence[Span], mode: MatchMode
) -> dict[EntityType, Counts]:
    counts: dict[EntityType, Counts] = defaultdict(Counts)
    unmatched = list(gold)
    for p in sorted(pred):
        hit = next((g for g in unmatched if _matches(g, p, mode)), None)
        if hit is None:
            counts[p.type].fp += 1
        else:
            unmatched.remove(hit)
            counts[p.type].tp += 1
    for g in unmatched:
        counts[g.type].fn += 1
    return dict(counts)


def evaluate(
    records: Iterable[tuple[str, Sequence[Span], Sequence[Span], Sequence[EntityType]]],
    mode: MatchMode = "exact",
) -> dict[str, Counts]:
    report: dict[str, Counts] = defaultdict(Counts)
    for language, gold, pred, hallucinated in records:
        per_type = match_counts(gold, pred, mode)
        for entity_type in hallucinated:
            per_type.setdefault(entity_type, Counts()).fp += 1
        for entity_type, counts in per_type.items():
            for key in ("ALL", f"type:{entity_type.value}", f"lang:{language}"):
                report[key].add(counts)
    return dict(report)
