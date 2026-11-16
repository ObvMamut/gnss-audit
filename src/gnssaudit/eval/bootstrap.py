"""Hierarchical block bootstrap, and the crossed realization x window-block bootstrap.

Nested (`Hierarchy`): levels are resampled with replacement from the outside in (recording, event, arc, ...); within
the innermost level, moving blocks of length block_len are drawn. Observations must be in time order inside each
innermost group. `stat` receives the resampled index array, so a paired comparison applies the same indices to both
models.

Crossed (`Crossed`): for twin ensembles whose realizations share the recording and the jammer design, so that window j
of every realization sees the same slow structure. Nesting windows inside realizations resamples that shared structure
independently per realization and under-covers (tests/property/test_crossed_bootstrap.py). The crossed design draws
realizations and moving blocks of windows on the common time axis independently (the pigeonhole bootstrap, Owen 2007):
a row (one ghost's window in one realization) gets weight c_r m_j, the times its realization and its window were drawn.
`stat` receives these integer frequency weights.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Hierarchy:
    levels: Sequence[NDArray[np.int64]]  # one group label per observation and level, outermost first
    block_len: int  # moving-block length in observations, ceil(3 tau_int / T_s)


@dataclass(frozen=True)
class Interval:
    estimate: float
    lo: float
    hi: float


def _moving_blocks(idx: IntArray, block_len: int, rng: np.random.Generator) -> IntArray:
    n = idx.size
    b = min(block_len, n)
    starts = rng.integers(0, n - b + 1, -(-n // b))
    return np.concatenate([idx[s : s + b] for s in starts])[:n]


def resample(h: Hierarchy, rng: np.random.Generator) -> IntArray:
    def draw(idx: IntArray, depth: int) -> list[IntArray]:
        if depth == len(h.levels):
            return [_moving_blocks(idx, h.block_len, rng)]
        labels = h.levels[depth][idx]
        _, first = np.unique(labels, return_index=True)
        groups = [idx[labels == labels[f]] for f in np.sort(first)]
        picks = rng.integers(0, len(groups), len(groups)) if len(groups) > 1 else [0]
        return [part for p in picks for part in draw(groups[p], depth + 1)]

    n = h.levels[0].size if h.levels else 0
    return np.concatenate(draw(np.arange(n), 0))


def bootstrap_ci(
    stat: Callable[[IntArray], float], hierarchy: Hierarchy, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> Interval:
    """Percentile interval of stat over n_boot hierarchical resamples."""
    rng = np.random.default_rng(seed)
    n = hierarchy.levels[0].size
    reps = np.array([stat(resample(hierarchy, rng)) for _ in range(n_boot)])
    alpha = (1 - level) / 2
    return Interval(stat(np.arange(n)), float(np.quantile(reps, alpha)), float(np.quantile(reps, 1 - alpha)))


# --------------------------------------------------------------------------------------------- crossed design
@dataclass(frozen=True)
class Crossed:
    """The crossed design's labels, one per row (one ghost's window in one realization; `WindowStats.design`).

    realization: the independent unit (a receiver run); its ghosts are fixed strata, never drawn, so rows that share a
    realization and a window share a weight. window: the index on the time axis every realization shares.
    block_windows: the moving-block length in windows, at least 1 (`block_windows()`). stratum: optional, the stratum
    a realization is drawn within, so each replicate keeps every stratum's number of realizations.

    Under Y = mu + a_r + b_j + e_rj with independent b_j the replicates' variance of the mean is sigma_a^2/K +
    sigma_b^2/J + 3 sigma_e^2/(KJ): exact for the shared terms, conservative for e (true: sigma_e^2/(KJ)). A b_j that
    lasts several windows is not resolved: at K = 21, J = 30 and AR(1) b_j with tau_int = 4 windows the 95 % interval
    covers 0.74 to 0.85 over blocks of 1 to 12 windows (tests/property/test_crossed_bootstrap.py).
    """

    realization: IntArray
    window: IntArray
    block_windows: int
    stratum: IntArray | None = None

    def __post_init__(self) -> None:
        n = np.asarray(self.realization).size
        if np.asarray(self.window).size != n or (self.stratum is not None and np.asarray(self.stratum).size != n):
            raise ValueError("realization, window and stratum need one label per row")
        if self.block_windows < 1:
            raise ValueError(f"block_windows must be at least 1 (blocks of at least W), got {self.block_windows}")
        if self.stratum is not None:
            pairs = np.unique(np.stack([np.asarray(self.realization), np.asarray(self.stratum)]), axis=1)
            if np.unique(pairs[0]).size != pairs.shape[1]:
                raise ValueError("a realization lies in more than one stratum")


@dataclass(frozen=True)
class CrossedInterval(Interval):
    se: float  # standard deviation of the replicates


def block_windows(tau_int_s: float, window_s: float) -> int:
    """Moving-block length in windows: at least one window (W) and at least 3 tau_int, with tau_int that of the
    epoch-level series being scored (eval.dependence.tau_int_s, for example on the 20 ms exceedance indicators)."""
    return max(1, math.ceil(3.0 * tau_int_s / window_s - 1e-9))


def crossed_weights(design: Crossed, rng: np.random.Generator) -> IntArray:
    """One replicate's frequency weight per row: c_r m_j. Realizations are drawn with replacement, K of K (within each
    stratum; a stratum of one realization keeps it); windows by ceil(J / L) moving blocks of L = block_windows on the
    axis min(window)..max(window), cut to J windows, as Hierarchy's innermost level draws epochs."""
    real = np.asarray(design.realization)
    strata = np.zeros(real.size, dtype=np.int64) if design.stratum is None else np.asarray(design.stratum)
    reals, r_idx = np.unique(real, return_inverse=True)
    r_stratum = np.zeros(reals.size, dtype=np.int64)
    r_stratum[r_idx] = strata
    counts = np.zeros(reals.size, dtype=np.int64)
    for s in np.unique(r_stratum):
        members = np.flatnonzero(r_stratum == s)
        picks = rng.integers(0, members.size, members.size) if members.size > 1 else np.zeros(1, dtype=np.int64)
        counts[members] = np.bincount(picks, minlength=members.size)
    win = np.asarray(design.window)
    w0 = int(win.min())
    j = int(win.max()) - w0 + 1
    b = min(design.block_windows, j)
    starts = rng.integers(0, j - b + 1, -(-j // b))
    mult = np.bincount((starts[:, None] + np.arange(b)).ravel()[:j], minlength=j)
    return counts[r_idx] * mult[win - w0]


def crossed_replicates(
    stat: Callable[[IntArray], float | FloatArray], design: Crossed, n_boot: int = 2000, seed: int = 0
) -> FloatArray:
    """stat over n_boot crossed replicates, shape (n_boot, *stat's shape). The replicates depend only on the design
    and the seed, so calls with the same seed resample alike: differences between them are paired."""
    rng = np.random.default_rng(seed)
    return np.array([stat(crossed_weights(design, rng)) for _ in range(n_boot)], dtype=np.float64)


def crossed_bootstrap(
    stat: Callable[[IntArray], float], design: Crossed, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> CrossedInterval:
    """Percentile interval and SE of a scalar stat over n_boot crossed replicates; the estimate is stat at unit
    weights."""
    reps = crossed_replicates(stat, design, n_boot, seed)
    alpha = (1 - level) / 2
    est = float(stat(np.ones(np.asarray(design.realization).size, dtype=np.int64)))
    return CrossedInterval(est, float(np.quantile(reps, alpha)), float(np.quantile(reps, 1 - alpha)),
                           float(reps.std(ddof=1)))  # fmt: skip
