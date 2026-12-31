"""Optional 128-sentence Polar code with log-domain successive cancellation list decoding."""

import math

import numpy as np

N = 128
CROSSOVER = 0.09375
LIST_SIZE = 8

# Genie-aided all-zero BSC construction, seed 9132026, 4096 samples in batches
# of 256. At N=128 there is no puncturing. All rows are independent.
# fmt: off
_ORDER = (
    127, 125, 123, 126, 119, 111, 95, 63, 124, 121, 122, 118, 117, 110, 109, 93,
    115, 62, 61, 94, 107, 103, 87, 120, 116, 91, 59, 108, 55, 79, 113, 114,
    47, 106, 92, 105, 102, 60, 90, 31, 86, 101, 89, 58, 85, 99, 57, 54,
    112, 53, 78, 83, 77, 46, 104, 51, 45, 75, 100, 30, 43, 88, 29, 98,
    71, 56, 84, 39, 27, 97, 82, 52, 76, 23, 81, 50, 15, 74, 44, 49,
    42, 73, 28, 70, 41, 26, 69, 96, 38, 25, 37, 22, 67, 80, 21, 35,
    14, 13, 19, 48, 72, 11, 7, 40, 68, 66, 24, 36, 20, 34, 17, 65,
    12, 10, 8, 2, 64, 32, 0, 1, 4, 16, 3, 6, 18, 9, 5, 33,
)
# fmt: on


def _active(size: int) -> list[int]:
    if type(size) is not int or not 1 <= size < N:
        raise ValueError("Polar payload length must be 1–127 bits")
    return sorted(_ORDER[:size])


def encode(bits: str) -> str:
    """Apply the tensor power of F without bit reversal."""
    if set(bits) - {"0", "1"}:
        raise ValueError("expected a binary string")
    wire = np.zeros(N, dtype=np.uint8)
    wire[_active(len(bits))] = list(map(int, bits))
    step = 1
    while step < N:
        pairs = wire.reshape(-1, 2 * step)
        pairs[:, :step] ^= pairs[:, step:]
        step *= 2
    return "".join(map(str, wire))


def decode(wire: str, payload_size: int) -> str:
    """Keep eight paths in parent-major order and reject a tied best metric."""
    if len(wire) != N or set(wire) - {"0", "1"}:
        raise ValueError("expected exactly 128 wire bits")
    active = _active(payload_size)
    magnitude = math.log((1 - CROSSOVER) / CROSSOVER)
    llr = np.array([[magnitude if b == "0" else -magnitude for b in wire]])

    def visit(alpha, metrics, start):
        # Return path metrics, input path indices, encoded partial sums and decisions.
        paths, width = alpha.shape
        if width == 1:
            if start in active:
                costs = metrics[:, None] + np.logaddexp(0.0, alpha * [-1.0, 1.0])
                order = np.argsort(costs.ravel(), kind="stable")[:LIST_SIZE]
                parent = order // 2
                bits = (order & 1)[:, None]
                updated = costs.ravel()[order]
            else:
                parent = np.arange(paths)
                bits = np.zeros((paths, 1), dtype=int)
                updated = metrics + np.logaddexp(0.0, -alpha[:, 0])
            return updated, parent, bits, bits

        a, b = np.split(alpha, 2, axis=1)
        left = np.logaddexp(0.0, a + b) - np.logaddexp(a, b)
        costs, parents, sums, decisions = visit(left, metrics, start)
        right = b[parents] + (1.0 - 2.0 * sums) * a[parents]
        costs, keep, tail, rest = visit(right, costs, start + width // 2)
        combined = np.hstack((sums[keep] ^ tail, tail))
        return costs, parents[keep], combined, np.hstack((decisions[keep], rest))

    costs, _, _, paths = visit(llr, np.zeros(1), 0)
    winners = np.flatnonzero(costs == costs.min())
    if len(winners) != 1:
        raise ValueError("ambiguous Polar decode")
    return "".join(map(str, paths[winners[0], active]))
