import hashlib
import random
from collections import Counter
from collections.abc import Iterable
from typing import Literal

from eu_pii_guard.schema import LANGUAGES, Example

VALID_BUCKETS = 34


def bucket(uid: str, n_buckets: int = 100) -> int:
    return int(hashlib.sha256(uid.encode()).hexdigest(), 16) % n_buckets


def eval_split(uid: str) -> Literal["valid", "test"]:
    return "valid" if bucket(uid) < VALID_BUCKETS else "test"


def sample_per_language(examples: Iterable[Example], per_language: int, seed: int) -> list[Example]:
    rng = random.Random(seed)
    reservoirs: dict[str, list[Example]] = {language: [] for language in LANGUAGES}
    seen: Counter[str] = Counter()
    for example in examples:
        reservoir = reservoirs.get(example.language)
        if reservoir is None:
            continue
        seen[example.language] += 1
        if len(reservoir) < per_language:
            reservoir.append(example)
        else:
            j = rng.randrange(seen[example.language])
            if j < per_language:
                reservoir[j] = example
    return [example for language in LANGUAGES for example in reservoirs[language]]
