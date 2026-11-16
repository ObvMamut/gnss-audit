"""Multiplicity: Holm for the primary family, Benjamini-Hochberg for the per-bin atlas.

Both return adjusted p-values in the input order and the rejections at the given level; a hypothesis is rejected iff
its adjusted p-value is at most the level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Adjusted:
    p_adjusted: FloatArray
    reject: NDArray[np.bool_]


def _p_values(p: ArrayLike) -> FloatArray:
    x = np.asarray(p, dtype=np.float64).ravel()
    if np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 1)):
        raise ValueError("p-values must be finite and in [0, 1]")
    return x


def holm(p: ArrayLike, alpha: float = 0.05) -> Adjusted:
    """Holm's step-down procedure (Holm 1979), familywise error rate alpha. Sorted ascending, the adjusted value of the
    i-th smallest (i = 1..m) is max over j <= i of min(1, (m - j + 1) p_(j))."""
    x = _p_values(p)
    m = x.size
    order = np.argsort(x, kind="stable")
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * x[order]))
    adj = np.empty(m)
    adj[order] = adj_sorted
    return Adjusted(adj, adj <= alpha)


def bh(p: ArrayLike, q: float = 0.10) -> Adjusted:
    """Benjamini-Hochberg's step-up procedure, false discovery rate q (independent or positively dependent tests).
    Sorted ascending, the adjusted value of the i-th smallest is min over j >= i of min(1, m p_(j) / j)."""
    x = _p_values(p)
    m = x.size
    order = np.argsort(x, kind="stable")
    raw = m * x[order] / np.arange(1, m + 1)
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    adj = np.empty(m)
    adj[order] = adj_sorted
    return Adjusted(adj, adj <= q)
