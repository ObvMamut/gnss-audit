"""The ghost oracle recomputed in every bootstrap replicate, for H3.1's bias and EIV-slope and H3.3's phi / phi_pred.

On one ghost of one cell, E is the K x T matrix of the realizations' errors on the 20 ms grid (`error_matrix`), NaN
where realization k holds no valid, non-transient record. A replicate's realization counts c_k are frequency weights
(the window multipliers weigh the rows, never the oracle), and per grid point, over the realizations present,

    n = sum c_k,  Q = sum c_k^2,  S1 = sum c_k (e_k - a),  S2 = sum c_k (e_k - a)^2,
    var = (S2 - S1^2 / n) n / (n^2 - Q)

with a any shift, is the mean of (e_i - e_j)^2 / 2 over the ordered pairs of distinct realizations in the sample that
repeats each realization c_k times; ddof 1, S / (n - 1) with S = S2 - S1^2 / n, also pairs each copy with its own
copies, (K - 1)/K of this on average over draws of K of K. At unit counts Q = n and the two agree, so theta-hat is
unchanged. a, the unweighted mean of the present errors, removes their shared offset: unshifted sums lose about eps
(offset / SD)^2 relative, shifted ones are exact to about 1e-12. Fewer than two distinct drawn realizations give NaN;
nothing here redraws, fills or drops: the caller drops such a window from that replicate only (`dropped_windows`)
and flags the oracle's strata in crossed_factors' variance_strata, so that no draw leaves one realization.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyarrow as pa
from numpy.typing import ArrayLike, NDArray

from gnssaudit.eval.ghost_scoring import GRID_S, RECORD_S, WindowStats, snap_to_grid, window_of

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
Channel = tuple[str, int, str]  # (sys, prn, signal), WindowStats's channel

CHUNK = 128  # replicates per block: a few CHUNK x T temporaries, about 143 MB at peak for K = 21, T = 6 000, B = 2 000


def error_matrix(truths: Sequence[pa.Table], ghost: int) -> tuple[FloatArray, FloatArray, Channel]:
    """One ghost's errors e_cyc, K x T on the 20 ms grid (row k is truths[k], snapped as eval.oracle_cal.ghost_oracle
    snaps it), the grid times (sorted) and the ghost's one channel (sys, prn, signal). `ghost` is the PRN. The columns
    are every grid point any realization holds a record at, ghost_oracle's keys bit for bit; NaN where a realization
    holds no valid, non-transient record there. A PRN that no realization holds, or on several channels, is refused."""
    if not truths:
        raise ValueError("no realizations")
    times: list[FloatArray] = []  # every record's grid time is a column, valid or not (oracle_moments keeps the key)
    kept: list[tuple[FloatArray, FloatArray]] = []
    channels: set[tuple[str, str]] = set()
    for tr in truths:
        s = snap_to_grid(tr, GRID_S, RECORD_S)
        s = s.filter(pa.array(s.column("prn").to_numpy(zero_copy_only=False) == ghost))
        channels |= set(zip(s.column("sys").to_pylist(), s.column("signal").to_pylist(), strict=True))
        ok = s.column("valid").to_numpy(zero_copy_only=False) & ~s.column("transient").to_numpy(zero_copy_only=False)
        t = s.column("t_rx_s").to_numpy(zero_copy_only=False).astype(np.float64)
        e = s.column("e_cyc").to_numpy(zero_copy_only=False).astype(np.float64)
        if not np.isfinite(e[ok]).all():
            raise ValueError(f"ghost {ghost}: a valid, non-transient record has a non-finite error")
        times.append(t)
        kept.append((t[ok], e[ok]))
    if not channels:
        raise ValueError(f"ghost {ghost}: no realization holds a record of it (the PRN, not a ghost channel number)")
    if len(channels) > 1:
        raise ValueError(f"ghost {ghost} is on {sorted(channels)}: one channel per call")
    ((sys, signal),) = channels
    grid = np.unique(np.concatenate(times))
    out = np.full((len(kept), grid.size), np.nan)
    for k, (t_ok, e_ok) in enumerate(kept):
        out[k, np.searchsorted(grid, t_ok)] = e_ok
    return out, grid, (str(sys), int(ghost), str(signal))


def counts_of_truths(counts: ArrayLike, design_realizations: ArrayLike, truth_realizations: Sequence[int]) -> IntArray:
    """The draw's realization counts in the truths' order, for weighted_var. counts, of shape (L,) or (B, L), are
    aligned to np.unique(design_realizations), as review._setb_stats.crossed_factors gives them.
    truth_realizations[k] is truths[k]'s realization (s43's unit_truths returns them, leaving out a unit with no
    truth). A drawn realization with no truth adds nothing to the oracle, as at theta-hat. Refused: a truth of a
    realization the design does not hold, and two truths of one realization."""
    c = np.asarray(counts)
    labels = np.unique(np.asarray(design_realizations))
    reals = np.asarray(truth_realizations)
    if c.ndim not in (1, 2) or c.shape[-1] != labels.size:
        raise ValueError(f"counts must give one count per design realization ({labels.size}), shape (L,) or (B, L)")
    if reals.ndim != 1 or np.unique(reals).size != reals.size:
        raise ValueError("each truth must be of its own realization")
    unknown = sorted(set(reals.tolist()) - set(labels.tolist()))
    if unknown:
        raise ValueError(f"truths of realizations {unknown} are not in the design")
    return c[..., np.searchsorted(labels, reals)]


def _check_chunk(chunk: int) -> None:
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1 replicate, not {chunk}")


def weighted_var(e: FloatArray, counts: ArrayLike, *, chunk: int = CHUNK) -> FloatArray:
    """Per grid point, the variance of E's columns with the realization counts as frequency weights, over pairs of
    distinct realizations: n S / (n^2 - sum c^2) over the realizations present, ddof 1 at unit counts (module
    docstring). counts has shape (K,), giving (T,), or (B, K) for B replicates, giving (B, T), computed in blocks of
    `chunk` replicates; counts[..., k] belongs to e[k] (counts_of_truths orders them; a permuted order is silent: wrong
    but finite). NaN at a grid point with fewer than two distinct drawn realizations present."""
    e = np.asarray(e, dtype=np.float64)
    c = np.asarray(counts)
    if e.ndim != 2:
        raise ValueError("e must be K realizations x T grid points")
    if not np.issubdtype(c.dtype, np.integer):
        raise ValueError("counts must be integer frequencies")
    if c.ndim not in (1, 2) or c.shape[-1] != e.shape[0]:
        raise ValueError(f"counts must give one count per realization ({e.shape[0]}), shape (K,) or (B, K)")
    if (c < 0).any():
        raise ValueError("counts must not be negative")
    _check_chunk(chunk)
    present = np.isfinite(e)
    p = present.astype(np.float64)
    held = p.sum(axis=0)
    total = np.where(present, e, 0.0).sum(axis=0)
    shift = np.divide(total, held, out=np.zeros_like(total), where=held > 0)
    d = np.where(present, e - shift, 0.0)
    d2 = d * d
    reps = np.atleast_2d(c)
    out = np.empty((reps.shape[0], e.shape[1]))
    for lo in range(0, reps.shape[0], chunk):
        cf = reps[lo : lo + chunk].astype(np.float64)
        n = cf @ p
        q = (cf * cf) @ p  # sum c_k^2 over the realizations present: n^2 - q ordered pairs of distinct realizations
        distinct = (cf > 0).astype(np.float64) @ p
        s1 = cf @ d
        s2 = cf @ d2
        with np.errstate(invalid="ignore", divide="ignore"):
            out[lo : lo + chunk] = np.where(distinct >= 2, (s2 - s1 * s1 / n) * n / (n * n - q), np.nan)
    return out[0] if c.ndim == 1 else out


def oracle_per_window(
    var: FloatArray, t: FloatArray, stats: WindowStats, ghost_rows: BoolArray, *, channel: Channel, chunk: int = CHUNK
) -> tuple[IntArray, FloatArray, IntArray]:
    """sigma^2_oracle per window of the rows ghost_rows selects, which must be on `channel`, error_matrix's channel of
    the truths `var` was computed from (refused otherwise, as any other mismatch). Per window, the mean of the finite
    variances `var` (weighted_var's, on error_matrix's grid times t) over each window, the windows `stats` was scored
    with, as eval.oracle_cal.window_oracle computes it. NaN where the window has none (the caller drops that window from
    that replicate). Returns the windows (sorted labels of stats.window[ghost_rows]), the oracle of shape (W,) for var
    (T,) or (B, W) for var (B, T), and the inverse index: oracle[..., inverse] is window_oracle_rep's, one value per
    selected row in the rows' order."""
    v = np.asarray(var, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    rows = np.asarray(ghost_rows)
    if rows.dtype != np.bool_ or rows.shape != (stats.rows,):
        raise ValueError(f"ghost_rows must be a boolean mask over the {stats.rows} rows of stats")
    if t.ndim != 1 or v.ndim not in (1, 2) or v.shape[-1] != t.size:
        raise ValueError("var must hold one value per grid time of t, shape (T,) or (B, T)")
    _check_chunk(chunk)
    chans = set(zip(stats.sys[rows].tolist(), stats.prn[rows].tolist(), stats.signal[rows].tolist(), strict=True))
    if chans - {channel}:
        raise ValueError(f"ghost_rows must select the variance's one channel {channel}, not {sorted(chans)}")
    win = window_of(t, stats.t0_s, stats.window_s)
    wins, inv = np.unique(stats.window[rows], return_inverse=True)
    onehot = (win[:, None] == wins[None, :]).astype(np.float64)
    flat = v.reshape(-1, t.size)
    out = np.empty((flat.shape[0], wins.size))
    for lo in range(0, flat.shape[0], chunk):
        blk = flat[lo : lo + chunk]
        fin = np.isfinite(blk)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[lo : lo + chunk] = (np.where(fin, blk, 0.0) @ onehot) / (fin.astype(np.float64) @ onehot)
    return wins.astype(np.int64), out.reshape((*v.shape[:-1], wins.size)), inv.astype(np.int64)


def window_oracle_rep(
    var: FloatArray, t: FloatArray, stats: WindowStats, ghost_rows: BoolArray, *, channel: Channel, chunk: int = CHUNK
) -> FloatArray:
    """sigma^2_oracle of the rows ghost_rows selects (on `channel`, as oracle_per_window): per row, its value for
    the row's window, as eval.oracle_cal.window_oracle gives it per row. NaN where the window has none. var has shape
    (T,) or (B, T); the result has shape (n,) or (B, n), n = ghost_rows.sum(), in the rows' order."""
    _, orc, inv = oracle_per_window(var, t, stats, ghost_rows, channel=channel, chunk=chunk)
    return orc[..., inv]


def dropped_windows(orc: FloatArray, orc_hat: FloatArray) -> IntArray:
    """Per replicate, the number of windows whose oracle is finite at theta-hat and not in the replicate: the windows
    dropped from that replicate only (module docstring). orc_hat is oracle_per_window's (W,) at unit counts, orc its
    (B, W) at the replicates' counts, on the same windows. A window can have an oracle in a replicate only where it has
    one at theta-hat (distinct drawn realizations are never more than the valid ones), so the contrary is refused as
    inputs that do not belong together."""
    rep = np.asarray(orc, dtype=np.float64)
    hat = np.asarray(orc_hat, dtype=np.float64)
    if hat.ndim != 1 or rep.ndim != 2 or rep.shape[1] != hat.size:
        raise ValueError(f"orc must be (B, {hat.size}) replicates of orc_hat's windows, not {rep.shape}")
    fin, fin_hat = np.isfinite(rep), np.isfinite(hat)
    if (fin & ~fin_hat).any():
        raise ValueError("a window has an oracle in a replicate and none at theta-hat: not the same windows")
    return (fin_hat & ~fin).sum(axis=1).astype(np.int64)
