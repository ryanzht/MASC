"""Claimed-ID verification on ordered sentence readings."""

import hmac
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .channel import Reading


def id_bits(key_id: str, count: int, sentence_ids: Sequence[str] | None = None) -> str:
    """Derive one reference bit per stable sentence ID, defaulting to decimal positions."""
    if not isinstance(key_id, str) or not key_id:
        raise ValueError("expected a nonempty ID")
    if type(count) is not int or count < 1:
        raise ValueError("expected a positive sentence count")
    if sentence_ids is None:
        sentence_ids = [str(i) for i in range(count)]
    if (
        isinstance(sentence_ids, str)
        or len(sentence_ids) != count
        or not all(isinstance(s, str) and s for s in sentence_ids)
        or len(set(sentence_ids)) != count
    ):
        raise ValueError("provide one distinct nonempty sentence ID per sentence")
    key = key_id.encode()
    return "".join(
        str(hmac.digest(key, b"semantic-embed-zerobit-v1\0" + sid.encode(), "sha256")[0] & 1)
        for sid in sentence_ids
    )


@dataclass(frozen=True)
class Verification:
    score: float
    count: int
    matched: bool | None


def verify_readings(
    readings: Iterable[Reading], bits: str, threshold: float | None = None
) -> Verification:
    """Score aligned wire bits. Preserve integer sums until the final RMS division."""
    if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
        raise ValueError("expected a nonempty binary string")
    if threshold is not None and not -1 <= threshold <= 1:
        raise ValueError("threshold must be in [-1, 1]")
    total = squares = 0
    for reading, bit in zip(readings, bits, strict=True):
        weight = int(reading.margin)
        total += weight if reading.bit == int(bit) else -weight
        squares += weight * weight
    ratio = total * total / (len(bits) * squares) if squares else 0.0
    score = math.copysign(math.sqrt(ratio), total)
    return Verification(score, len(bits), None if threshold is None else score > threshold)
