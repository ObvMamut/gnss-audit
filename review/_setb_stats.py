"""Set B's intervals and p-values: t-calibrated with Hall's (1992) skewness correction, its guard and degenerate cases.

**The interval.** theta-hat is the statistic on the full data, theta* its B replicates and s* their standard deviation
(ddof 1), K the distinct realizations carrying data (`k_with_data`). SE_t = sqrt(K / (K - 1)) s*, q = t_{K-1}(1 - alpha)
for the 1 - 2 alpha interval, gamma-hat = scipy.stats.skew(theta*, bias=False), a = gamma-hat / 3, b = gamma-hat / 6 and
g(x) = x + a x^2 + a^2 x^3 / 3 + b. Hall's interval is [theta-hat - SE_t g^-1(q), theta-hat - SE_t g^-1(-q)]; the
t-calibrated one, theta-hat -/+ q SE_t, is its gamma-hat = 0 form, and decides when |gamma-hat| > 6q (the guard), where
g(0) = b lies beyond +-q and theta-hat leaves its own Hall interval, or when the replicates are bitwise equal (s* = 0).

**The p-values**, u = (theta-hat - c) / SE_t and F_{K-1} Student's t cdf: p = F_{K-1}(g(u)) for a rule theta < c,
1 - F_{K-1}(g(u)) for theta > c, the larger one-sided p for a band, g at gamma-hat = 0 under the guard. Each p is dual
to its own level's interval (p <= 0.025 exactly when the 95 % interval lies beyond c): p_below and p_above take a 95 %
Interval, p_band a 90 % one. A non-finite replicate or theta-hat, K below 2, or fewer than 3 replicates left gives NaN
ends and p = 1; an empty replicate (0/0) is left out and counted. `crossed_factors` repeats the draws of
eval.bootstrap.crossed_weights from the same stream, redrawing a flagged stratum to hold two distinct realizations.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Set
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import special, stats

from gnssaudit.eval.bootstrap import Crossed, FloatArray, IntArray

SEED = 20261104  # set B's root (the manifest's analysis.bootstrap)
N_BOOT = 2000
BOUND_LEVEL = 0.95  # a bound rule's p is dual to the 95 % interval
BAND_LEVEL = 0.90  # a band's p is dual to the 90 % interval


@dataclass(frozen=True)
class Interval:
    """lo, hi are the deciding ends: Hall's, or the t-calibrated ones when guard. Every end is NaN when theta or a
    replicate is non-finite, or k < 2 (no interval is formed, and p = 1), or fewer than 3 replicates remain once the
    empty ones are left out. gamma_warning: gamma-hat is non-finite (s* = 0, scipy's NaN, a non-finite input, or no
    interval formed, where it is not computed), or scipy warned while computing it (near-constant replicates); it is
    reported beside and changes no reading. no_spread: the replicates read are all equal, read with s* = 0 exactly.
    nonfinite counts the non-finite replicates among those read. left_out: the empty replicates left out; item5_p:
    the reading with them kept, p = 1, wherever at least one was left out (None otherwise); both beside, deciding
    nothing."""

    theta: float
    lo: float
    hi: float
    se_t: float
    k: int
    level: float
    gamma: float
    guard: bool
    nonfinite: int
    t_lo: float
    t_hi: float
    hall_lo: float
    hall_hi: float
    gamma_warning: bool
    no_spread: bool
    left_out: int
    item5_p: float | None


def _skew(r: FloatArray) -> tuple[float, bool]:
    """gamma-hat, scipy.stats.skew(r, bias=False), and whether scipy warned while computing it (catastrophic
    cancellation, when the replicates are nearly constant). The warning is recorded here, not raised to the caller."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gamma = float(stats.skew(r, bias=False))
    return gamma, bool(caught)


def hall_g(x: float, a: float, b: float) -> float:
    """g(x) = x + a x^2 + a^2 x^3 / 3 + b, which is ((1 + a x)^3 - 1) / (3 a) + b; x + b at a = 0."""
    if a == 0.0:
        return x + b
    return x + a * x * x + a * a * x**3 / 3.0 + b


def hall_g_inverse(y: float, a: float, b: float) -> float:
    """g^-1(y). The pre-registered form ((1 + 3a (y - b))^(1/3) - 1) / a, written as 3 (y - b) / (c^2 + c + 1) with
    c = (1 + 3a (y - b))^(1/3): the same function (c^3 - 1 = 3a (y - b)), without the cancellation near a = 0, and
    y - b at a = 0."""
    c = float(np.cbrt(1.0 + 3.0 * a * (y - b)))
    return 3.0 * (y - b) / (c * c + c + 1.0)


def interval(theta: float, reps: FloatArray, k: int, level: float, empty: NDArray[np.bool_] | None = None) -> Interval:
    """The two-sided interval at level (0.95 or 0.90) from theta-hat and its B replicates, K distinct realizations
    (k_with_data's K). K is a count, an integer of at least 0 and not a bool. Below K = 2 no interval is formed: every
    end is NaN, as for a non-finite replicate, and p = 1. `empty` flags the empty replicates (empty_replicates or
    empty_of_factors on the statistic's own weights and rows), one boolean per replicate: they are left out, and fewer
    than 3 remaining forms no interval (p = 1). Every flagged replicate must be non-finite (0/0): a finite one is
    refused, since the mask is then not the statistic's."""
    if not (isinstance(k, int | np.integer) and not isinstance(k, bool) and k >= 0):
        raise ValueError(f"K must be a count of realizations, an integer of at least 0, got {k!r}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}")
    r = np.asarray(reps, dtype=np.float64)
    if r.ndim != 1 or r.size < 3:
        raise ValueError(f"replicates must be one-dimensional with at least 3 values, got shape {r.shape}")
    gone = np.zeros(r.size, dtype=bool) if empty is None else np.asarray(empty)
    if gone.dtype != np.bool_ or gone.shape != r.shape:
        raise ValueError(f"empty must be one boolean per replicate ({r.size}), got dtype {gone.dtype}, shape "
                         f"{gone.shape}")  # fmt: skip
    if np.isfinite(r[gone]).any():
        n = int(np.isfinite(r[gone]).sum())
        raise ValueError(f"{n} replicates flagged empty are finite: only replicates on which the statistic is 0/0 are "
                         "left out, so the flags are not the statistic's")  # fmt: skip
    left_out = int(np.count_nonzero(gone))
    item5_p = 1.0 if left_out else None
    # left out, not redrawn: the draw is unchanged, so paired statistics stay paired; theta-hat and K are unchanged
    r = r[~gone]
    k, level, theta = int(k), float(level), float(theta)
    nonfinite = int(np.count_nonzero(~np.isfinite(r)))
    # K < 2 first: at K = 1 equal replicates only mean the windows do not move the statistic, and no_spread would read
    # theta-hat as known exactly; fewer than 3 replicates read forms no interval
    if k < 2 or nonfinite or not math.isfinite(theta) or r.size < 3:
        nan = math.nan
        return Interval(theta, nan, nan, nan, k, level, nan, False, nonfinite, nan, nan, nan, nan, True, False,
                        left_out, item5_p)  # fmt: skip
    q = float(special.stdtrit(k - 1, 1.0 - (1.0 - level) / 2.0))  # scipy.stats.t.ppf, without its wrapper
    # no tolerance reads a tiny s* as 0, and none is needed: with SE_t about 1e-16, p is within 3e-5 of 0 or 1 for any c
    # 1e-15 or more from theta-hat; gamma_warning records near-constant replicates instead
    no_spread = bool(np.all(r == r[0]))  # exactly: np.std need not give 0 for equal replicates
    s = 0.0 if no_spread else float(np.std(r, ddof=1))
    se_t = math.sqrt(k / (k - 1)) * s
    gamma, warned = _skew(r) if s > 0.0 else (math.nan, False)
    t_lo, t_hi = theta - q * se_t, theta + q * se_t
    if math.isfinite(gamma):
        a, b = gamma / 3.0, gamma / 6.0
        hall_lo, hall_hi = theta - se_t * hall_g_inverse(q, a, b), theta - se_t * hall_g_inverse(-q, a, b)
        guard = abs(gamma) > 6.0 * q
    else:
        hall_lo = hall_hi = math.nan
        guard = True
    lo, hi = (t_lo, t_hi) if guard else (hall_lo, hall_hi)
    gamma_warning = warned or not math.isfinite(gamma)
    return Interval(theta, lo, hi, se_t, k, level, gamma, guard, nonfinite, t_lo, t_hi, hall_lo, hall_hi,
                    gamma_warning, no_spread, left_out, item5_p)  # fmt: skip


def _g_of_u(iv: Interval, c: float) -> float | None:
    """g(u), u = (theta-hat - c) / SE_t, with gamma-hat 0 under the guard; u = +-inf when SE_t = 0 and theta != c.
    None when theta-hat or a replicate read is non-finite, K < 2, or no interval was formed on the replicates that
    remain: p = 1."""
    if not math.isfinite(c):
        raise ValueError(f"the rule's bound must be finite, got {c}")
    if iv.k < 2 or iv.nonfinite or not math.isfinite(iv.theta) or math.isnan(iv.se_t):
        return None
    d = iv.theta - c
    u = 0.0 if d == 0.0 else (d / iv.se_t if iv.se_t > 0.0 else math.copysign(math.inf, d))
    gamma = 0.0 if iv.guard else iv.gamma
    return hall_g(u, gamma / 3.0, gamma / 6.0)


def _p_lower(iv: Interval, c: float) -> float:
    """F_{K-1}(g(u)), with the interval's own guard."""
    gu = _g_of_u(iv, c)
    return 1.0 if gu is None else float(special.stdtr(iv.k - 1, gu))  # scipy.stats.t.cdf


def _p_upper(iv: Interval, c: float) -> float:
    """1 - F_{K-1}(g(u)), with the interval's own guard."""
    gu = _g_of_u(iv, c)
    return 1.0 if gu is None else float(special.stdtr(iv.k - 1, -gu))  # scipy.stats.t.sf


def _require_level(iv: Interval, level: float, name: str) -> None:
    """A p is dual to one level's interval, guard included: read on another level's Interval, it takes that level's
    guard, and where |gamma-hat| lies between the two levels' 6q it can contradict the interval it stands for."""
    if iv.level != level:
        raise ValueError(f"{name} reads the {level * 100:g} % interval (level {level}), got one at level {iv.level}")


def p_below(iv: Interval, c: float) -> float:
    """p for a rule bounding theta above, theta < c (support when the upper end is below c): F_{K-1}(g(u)). On the
    95 % interval only."""
    _require_level(iv, BOUND_LEVEL, "p_below")
    return _p_lower(iv, c)


def p_above(iv: Interval, c: float) -> float:
    """p for a rule bounding theta below, theta > c (support when the lower end is above c): 1 - F_{K-1}(g(u)). On
    the 95 % interval only."""
    _require_level(iv, BOUND_LEVEL, "p_above")
    return _p_upper(iv, c)


def p_band(iv: Interval, lo: float, hi: float) -> float:
    """p for a rule that needs theta inside (lo, hi), TOST: the larger one-sided p, at most 0.05 exactly when the 90 %
    interval lies inside the band. On the 90 % interval only."""
    _require_level(iv, BAND_LEVEL, "p_band")
    if not lo < hi:
        raise ValueError(f"a band needs lo < hi, got ({lo}, {hi})")
    return max(_p_upper(iv, lo), _p_lower(iv, hi))


def _realization_strata(design: Crossed) -> tuple[IntArray, IntArray]:
    """Each distinct realization's stratum (aligned to np.unique(design.realization)), and each row's realization
    index, as crossed_weights builds them."""
    real = np.asarray(design.realization)
    strata = np.zeros(real.size, dtype=np.int64) if design.stratum is None else np.asarray(design.stratum)
    reals, r_idx = np.unique(real, return_inverse=True)
    r_stratum = np.zeros(reals.size, dtype=np.int64)
    r_stratum[r_idx] = strata
    return r_stratum, r_idx


def k_of(design: Crossed) -> int:
    """K: the number of distinct realizations the design resamples, the smallest over its strata. The design's own K;
    an interval reads k_with_data's."""
    r_stratum, _ = _realization_strata(design)
    return int(np.bincount(np.unique(r_stratum, return_inverse=True)[1]).min())


def k_with_data(design: Crossed, carries: NDArray[np.bool_]) -> tuple[int, int]:
    """(K, the realizations without data). `carries` is one boolean per row of the design, True where the row carries
    data as the statistic reads it; a realization carries data when one of its rows does. K is the smallest count of
    realizations with data over the strata holding any (0 when no row does); the second value counts every realization
    of the design without data. The draw is unchanged: crossed_factors still draws every realization of the design."""
    flags, r_stratum, r_idx = _carrying_strata(design, carries)
    has_data = np.zeros(r_stratum.size, dtype=bool)
    has_data[r_idx[flags]] = True
    counts = [int(np.count_nonzero(has_data[r_stratum == s])) for s in np.unique(r_stratum)]
    k = min((n for n in counts if n), default=0)
    return k, int(r_stratum.size - np.count_nonzero(has_data))


def _carrying_strata(design: Crossed, carries: NDArray[np.bool_]) -> tuple[NDArray[np.bool_], IntArray, IntArray]:
    """The checked mask, each realization's stratum and each row's realization index (_realization_strata's)."""
    flags = np.asarray(carries)
    rows = np.asarray(design.realization).size
    if flags.dtype != np.bool_ or flags.shape != (rows,):
        raise ValueError(
            f"carries must be one boolean per row of the design ({rows}), got dtype {flags.dtype}, shape {flags.shape}"
        )
    r_stratum, r_idx = _realization_strata(design)
    return flags, r_stratum, r_idx


def _zero_on_data(
    zero: Callable[[NDArray[np.bool_]], NDArray[np.bool_]], flags: NDArray[np.bool_], row_stratum: IntArray,
    each_stratum: bool, n_boot: int,
) -> NDArray[np.bool_]:  # fmt: skip
    """The empty replicates by `zero` (per replicate, whether a row selection has zero total weight): over every row
    carrying data (the statistic pools its strata), or, with each_stratum, in some stratum holding such a row."""
    if not each_stratum:
        return zero(flags) if flags.any() else np.zeros(n_boot, dtype=bool)
    empty = np.zeros(n_boot, dtype=bool)
    for s in np.unique(row_stratum[flags]):
        empty |= zero(flags & (row_stratum == s))
    return empty


def empty_replicates(
    design: Crossed, carries: NDArray[np.bool_], w: NDArray[np.integer] | FloatArray, *, each_stratum: bool = False
) -> NDArray[np.bool_]:  # fmt: skip
    """Per replicate, whether it is empty where its statistic is 0/0 on it, from its row weights `w` (B, rows of the
    design; frequency weights, finite and at least 0) and the rows carrying data (k_with_data's mask). By default the
    statistic pools its strata: empty when its weights give zero total weight to every row carrying data. With
    each_stratum it divides by each stratum's data: empty when some stratum holding a row that carries data has zero
    total weight on those rows. Read from the weights alone, before the statistic is computed; no row carrying data
    flags none."""
    flags, r_stratum, r_idx = _carrying_strata(design, carries)
    row_stratum = r_stratum[r_idx]
    raw = np.asarray(w)
    if raw.ndim != 2 or raw.shape[1] != flags.size or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"w must be numeric (B, {flags.size}), got dtype {raw.dtype}, shape {raw.shape}")
    ww = raw.astype(np.float64)  # frequencies: exact in float64 up to 2^53
    if not np.all(np.isfinite(ww) & (ww >= 0)):
        raise ValueError("w must be frequency weights, finite and at least 0")

    def zero(sel: NDArray[np.bool_]) -> NDArray[np.bool_]:
        return ~(ww[:, sel] > 0).any(axis=1)

    return _zero_on_data(zero, flags, row_stratum, each_stratum, ww.shape[0])


def empty_of_factors(
    design: Crossed, carries: NDArray[np.bool_], counts: NDArray[np.integer], mult: NDArray[np.integer], *,
    each_stratum: bool = False,
) -> NDArray[np.bool_]:  # fmt: skip
    """empty_replicates from crossed_factors's factors, without forming the (B, rows) weights: `counts` (B,
    realizations, aligned to np.unique(design.realization)) and `mult` (B, windows from min(window) to max(window)).
    A row's weight counts[r] mult[j] is positive exactly when both are, so rows carrying data have zero total weight
    exactly when no (realization, window) pair among them has both drawn."""
    flags, r_stratum, r_idx = _carrying_strata(design, carries)
    row_stratum = r_stratum[r_idx]
    c, m = np.asarray(counts), np.asarray(mult)
    win = np.asarray(design.window)
    w0 = int(win.min())
    n_r, n_j = r_stratum.size, int(win.max()) - w0 + 1
    if c.ndim != 2 or m.ndim != 2 or c.shape != (m.shape[0], n_r) or m.shape[1] != n_j:
        raise ValueError(f"counts must be (B, {n_r}) and mult (B, {n_j}), got {c.shape} and {m.shape}")
    if (c < 0).any() or (m < 0).any():
        raise ValueError("counts and mult are frequencies, at least 0")
    drawn, live = (c > 0).astype(np.int64), m > 0

    def zero(sel: NDArray[np.bool_]) -> NDArray[np.bool_]:
        pairs = np.zeros((n_r, n_j), dtype=np.int64)
        pairs[r_idx[sel], win[sel] - w0] = 1
        return ~(((drawn @ pairs) > 0) & live).any(axis=1)

    return _zero_on_data(zero, flags, row_stratum, each_stratum, c.shape[0])


def crossed_factors(
    design: Crossed, rng: np.random.Generator, *, variance_strata: Set[int] = frozenset()
) -> tuple[IntArray, IntArray, int]:
    """One replicate's realization counts (aligned to np.unique(design.realization)), its window multipliers (one per
    window from min(window) to max(window)) and the number of repeated realization draws. The row weights are
    counts[r_idx] * mult[window - min(window)], crossed_weights's, when variance_strata is empty. A stratum in
    variance_strata (its statistic needs a variance across realizations) is redrawn, from the same stream, until it
    holds two distinct realizations. The redraw count is reported in the record."""
    r_stratum, _ = _realization_strata(design)
    labels = np.unique(r_stratum)
    unknown = sorted(set(variance_strata) - {int(s) for s in labels})
    if unknown:
        raise ValueError(f"flagged strata {unknown} are not a stratum of the design")
    sizes = {int(s): int(np.count_nonzero(r_stratum == s)) for s in labels}
    short = sorted(s for s in variance_strata if sizes[s] < 2)
    if short:
        raise ValueError(f"flagged strata {short} hold fewer than two realizations: no draw can hold two")
    counts = np.zeros(r_stratum.size, dtype=np.int64)
    redraws = 0
    for s in labels:
        members = np.flatnonzero(r_stratum == s)
        if members.size > 1:
            picks = rng.integers(0, members.size, members.size)
            if int(s) in variance_strata:
                while np.all(picks == picks[0]):
                    redraws += 1
                    picks = rng.integers(0, members.size, members.size)
        else:
            picks = np.zeros(1, dtype=np.int64)
        counts[members] = np.bincount(picks, minlength=members.size)
    win = np.asarray(design.window)
    w0 = int(win.min())
    j = int(win.max()) - w0 + 1
    b = min(design.block_windows, j)
    starts = rng.integers(0, j - b + 1, -(-j // b))
    mult = np.bincount((starts[:, None] + np.arange(b)).ravel()[:j], minlength=j)
    return counts, mult, redraws
