"""Least Informative Bit. All arithmetic after the embedding step runs on CPU."""

from dataclasses import dataclass

import numpy as np


def unit(vector) -> np.ndarray:
    x = np.asarray(vector, dtype=np.float64)
    if x.ndim != 1 or not x.size:
        raise ValueError("expected a nonempty vector")
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("expected a finite nonzero vector")
    return x / norm


@dataclass(frozen=True)
class Reading:
    cosine: float
    quantized: int
    bit: int
    margin: int


class Channel:
    """Use either a Gaussian projection seed or an explicit secret direction."""

    def __init__(self, secret_key: int | np.ndarray, k: int = 8):
        if type(k) is not int or not 0 <= k <= 8:
            raise ValueError("k must be an integer from 0 to 8")
        self.k = k
        if type(secret_key) is int:
            if secret_key < 0:
                raise ValueError("expected a nonnegative projection seed")
            secret_key = unit(np.random.default_rng(secret_key).standard_normal(1024))
        self._direction = unit(secret_key)

    def read(self, embedding) -> Reading:
        vector = unit(embedding)
        if vector.shape != self._direction.shape:
            raise ValueError("embedding and projection dimensions differ")
        score = float(vector @ self._direction)
        q = int(np.rint(10_000 * score))
        width = 1 << self.k
        residue = q % width
        margin = min(residue + 1, width - residue)
        return Reading(score, q, (q >> self.k) & 1, margin)
