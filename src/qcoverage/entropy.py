"""Task 2: information-theoretic balance of item coverage.

    pi_j = C_j / sum_l C_l
    H(Q) = -(1/log m) sum_j pi_j log pi_j,   with 0 log 0 = 0
    D    = m ** H(Q)   effective number of equally covered items (1 <= D <= m)

H is undefined when every C_j is 0; we raise instead of returning a number.
"""

from __future__ import annotations

import numpy as np


def normalized_entropy(coverage) -> float:
    c = np.asarray(coverage, dtype=float)
    if c.ndim != 1 or c.size < 2:
        raise ValueError("need a 1-D coverage vector with at least 2 items")
    if (c < 0).any():
        raise ValueError("coverage values must be non-negative")
    total = c.sum()
    if total == 0:
        raise ValueError("entropy is undefined when all coverage values are zero")
    p = c / total
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum() / np.log(c.size))


def entropy_or_nan(coverage) -> float:
    """normalized_entropy, but NaN when it is undefined (fewer than 2 items, or all zero)."""
    c = np.asarray(coverage, dtype=float)
    if c.size < 2 or c.sum() == 0:
        return float("nan")
    return normalized_entropy(c)


def effective_items(coverage) -> float:
    c = np.asarray(coverage, dtype=float)
    return float(c.size ** normalized_entropy(c))
