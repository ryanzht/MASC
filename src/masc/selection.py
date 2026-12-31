"""Select a carrier from one ordered budget of paraphrases."""

import math
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import numpy as np

from .channel import Channel, Reading
from .sentences import is_single_complete_sentence


class Paraphraser(Protocol):
    """Both methods may receive parallel calls. Ordinals start at zero."""

    def rewrite(self, source: str, ordinal: int) -> str: ...
    def equivalent(self, source: str, candidate: str) -> bool: ...


Embedder = Callable[[str], np.ndarray]
Scorer = Callable[[list[str]], list[float]]


@dataclass(frozen=True)
class Candidate:
    text: str
    ordinal: int
    reading: Reading
    similarity: float


def shortlist(pool, judge, executor):
    """Stop only once every candidate within four of the best pass was judged."""
    queue = deque(sorted(pool, key=lambda c: (-c.reading.margin, c.ordinal)))
    passed = []
    while queue:
        anchor = (passed[0] if passed else queue[0]).reading.margin
        batch = []
        while queue and queue[0].reading.margin >= anchor - 4:
            batch.append(queue.popleft())
        if not batch:
            break
        verdicts = executor.map(judge, [c.text for c in batch])
        passed.extend(c for c, ok in zip(batch, verdicts, strict=True) if ok)
    return passed


def select(
    source: str,
    target: int,
    budget: int,
    api: Paraphraser,
    channel: Channel,
    embed: Embedder,
    score: Scorer,
    executor: ThreadPoolExecutor,
) -> tuple[Candidate, float] | None:
    original = embed(source).astype(np.float64)
    # map preserves raw ordinal even if requests complete out of order.
    rewrites = executor.map(partial(api.rewrite, source), range(budget))
    seen = set()
    pool = []
    for ordinal, raw in enumerate(rewrites):
        text = raw.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        if not is_single_complete_sentence(text):
            continue
        vector = embed(text).astype(np.float64)
        reading = channel.read(vector)
        if reading.bit != target:
            continue
        similarity = float(original @ vector)
        if similarity >= 0.85:
            pool.append(Candidate(text, ordinal, reading, similarity))

    choices = shortlist(pool, partial(api.equivalent, source), executor)
    if not choices:
        return None
    scores = score([c.text for c in choices])
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("nonfinite mean NLL")
    return min(
        zip(choices, scores, strict=True),
        key=lambda pair: (pair[1], -pair[0].reading.margin, -pair[0].similarity, pair[0].ordinal),
    )
