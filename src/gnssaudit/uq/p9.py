"""P9, the differenced in-phase witness: the variance of the tracking error's increment over an epoch pair.

TDCP-RAIM needs Var(e(t + Delta) - e(t)). P9 predicts it per window j from the shadow filter h = H_phi m~ (steps 1 to
4 of `uq.iw.iw_windows_multi`): P9_j is the mean of (h_j(t + Delta) - h_j(t))^2 over the pairs with t in window j and
both ends on one arc of records. Differencing removes a constant, so no window mean is removed. For noise whose
witness law is the error's, E[P9] = 2 int |H_phi|^2 S_m (1 - cos w Delta) dw / 2 pi = Var(delta e).

Both ends of a pair are under window j's normalisation (`_span_witness`): h_j is filtered from zero state from M records
before window j (`_memory`) to Delta after it, with window j's constants of IW's steps 2 to 3b on every record, so on
window j's own records m~_j is IW's m~ bit for bit. With each end under its own window's constants, a step between
window means would enter every pair across a boundary: at GNSS-SDR's default loop, Delta = 1 s, W = 1 to 5 s and white
or AR(1) witness noise of SD 0.05 rad (corners 0.03 to 3 Hz), E[P9] / Var(delta e) would be 0.38 to 1.13; this way it
is 1 within 5e-6 to first order (the second-order term, about 3 Var(mbar_j) (1 + 2 rho^2), is positive: at most
+0.008). P9 is the noise term only; `gate` shows where IW adds its dynamics term.
The causal variant is refused: a pair reads the witness past the window that holds t.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
from numpy.typing import ArrayLike, NDArray

from gnssaudit.uq import iw
from gnssaudit.uq.baselines import Flag
from gnssaudit.uq.loop import CarrierLoop
from gnssaudit.uq.prompts import BlockSeries, wipe_bits

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

P9_WINDOWS = pa.schema(
    [
        ("channel", pa.int16()),
        ("t0_s", pa.float64()),  # the window [t0, t0 + W) that holds the pairs' first epoch t
        ("window_s", pa.float64()),  # W
        ("lag_s", pa.float64()),  # Delta
        ("p9_rad2", pa.float64()),  # mean of (h(t + Delta) - h(t))^2, rad^2; NaN without a pair
        ("n_pairs", pa.int32()),
        ("gate", pa.bool_()),  # IW adds its dynamics term in this window; beside: P9 never adds it
        ("flags", pa.uint32()),  # IW's flags of the window; MISSING_INPUT also without a pair
    ],
    metadata={"table": "p9_windows"},
)


TAIL_TOL = 1e-6  # M: H_phi's impulse response past M records has an L1 norm below this share of its whole
N_IMPULSE = 200_000  # records of the impulse response M is read from (as `iw.noise_term_moments`)
_MEMORY: dict[tuple[object, ...], int] = {}


def _memory(loop: CarrierLoop) -> int:
    """M in records: the first lag past which sum |g_k| <= TAIL_TOL sum |g_k| (2 770 at GNSS-SDR's default loop). h_j
    starts from zero state M records before window j, so on an arc that holds those M records it misses at most
    TAIL_TOL ||g||_1 max |m~| at any pair end. Where an arc, or the data, starts inside them, h_j starts there, as IW's
    h does, and window j's constant cancels in a pair only as H_phi's step response G settles: the pair's
    increment keeps -mbar_j (G(t + Delta) - G(t)), t counted from the arc's start, at most 1.7e-2 |mbar_j| from 500
    records on (IW's default warm-up) and 1.5e-3 |mbar_j| from 1 000 at the default loop and Delta = 1 s."""
    key = (loop.name, loop.bn_hz, loop.t_s, loop.a.tobytes(), loop.b.tobytes(), loop.c_psi.tobytes())
    if key not in _MEMORY:
        a = np.abs(loop.impulse_response(N_IMPULSE))
        tail = np.cumsum(a[::-1])[::-1]
        below = np.flatnonzero(tail <= TAIL_TOL * tail[0])
        if below.size == 0:
            raise ValueError(f"the loop's impulse response does not fall below {TAIL_TOL} within {N_IMPULSE} records")
        _MEMORY[key] = int(below[0])
    return _MEMORY[key]


@dataclass(frozen=True, eq=False)
class _Prep:
    """IW's steps 1 to 3b on every channel, with the per-window constants P9 applies over each window's span."""

    tg: FloatArray
    k: iw.WindowConstants
    cfg: iw.IWConfig
    chans: Mapping[int, iw._Channel]  # IW's prepared channels: m~ after every step
    out_keys: list[int]
    mem: int  # M, records
    i_w: Mapping[int, FloatArray]  # the wiped in-phase prompt (`iw._prepare`'s i_w), every channel
    a_hat: Mapping[int, FloatArray]  # A^_j per local window (`iw._prepare`'s a_hat), every channel
    cols: Mapping[int, IntArray]  # common mode: each channel's grid column (`iw._grid_index`); empty when off
    amp: Mapping[int, tuple[FloatArray, FloatArray, FloatArray, NDArray[np.bool_]]]  # code_err: per output channel,
    # (coef_j, mean_j |code_err|, |code_err|, finite)


def _prepared(
    series_by_ch: Mapping[int, BlockSeries],
    targets: ArrayLike,
    loop: CarrierLoop,
    cfg: iw.IWConfig,
    outputs: Iterable[int] | None,
) -> _Prep:
    """IW's steps 1 to 3b on every channel, as `iw.iw_windows_multi` runs them, keeping the constants P9 re-applies."""
    if cfg.causal:
        raise ValueError("P9 has no causal form: a pair reads the witness past the window that holds t")
    if cfg.window is not None or cfg.gate_hz is not None or not cfg.normalise or not cfg.gated:
        raise ValueError("window, gate_hz, normalise and gated are harness fields: P9 reads the production witness")
    tg = iw._targets(targets, cfg.window_s)
    n = round(cfg.window_s / loop.t_s)
    if not np.isclose(n * loop.t_s, cfg.window_s):
        raise ValueError(f"W = {cfg.window_s} s is not a whole number of T = {loop.t_s} s")
    k = iw.window_constants(loop, n, cfg.fg_mult)
    out_keys = list(series_by_ch) if outputs is None else list(outputs)
    if not out_keys:
        raise ValueError("no channel to estimate")
    if not set(out_keys) <= set(series_by_ch):
        raise ValueError(f"outputs {sorted(set(out_keys) - set(series_by_ch))} are not in series_by_ch")
    g0 = iw._g0(tg, cfg)
    chans = {c: iw._prepare(s, g0, float(tg[0]), cfg, loop) for c, s in series_by_ch.items()}
    # step 1's output and step 2's constant, which `iw._prepare` does not keep: its wipe-off (non-causal: no fit
    # records, no cuts) and its window mean
    i_w = {c: np.asarray(wipe_bits(s.prompt, s.rec).prompt.real, dtype=np.float64) for c, s in series_by_ch.items()}
    a_hat = {c: iw._wmean(chans[c].wi, i_w[c], chans[c].count) for c in chans}
    cols: dict[int, IntArray] = {}
    if cfg.common_mode == "loo":
        iw._common_mode(chans, out_keys, g0, cfg.window_s, n, loop.t_s)
        cols = {c: iw._grid_index(chans[c], g0, cfg.window_s, n, loop.t_s) for c in chans}
    amp: dict[int, tuple[FloatArray, FloatArray, FloatArray, NDArray[np.bool_]]] = {}
    if cfg.amp == "code_err":
        for c in out_keys:
            amp[c] = iw._amplitude(chans[c])  # the fit on m~ after the common mode
    return _Prep(tg=tg, k=k, cfg=cfg, chans=chans, out_keys=out_keys, mem=_memory(loop), i_w=i_w, a_hat=a_hat,
                 cols=cols, amp=amp)  # fmt: skip


def _window_constant(ch: iw._Channel, a_hat: FloatArray, jg: int) -> float:
    """A^_j of global window jg for one channel; NaN where the channel has no record in it."""
    lj = jg - ch.w0
    return float(a_hat[lj]) if 0 <= lj < ch.count.size and ch.count[lj] > 0 else float("nan")


def _median_j(p: _Prep, c: int, jg: int, lo: int, hi: int) -> FloatArray:
    """The leave-one-out median for channel c's records [lo, hi), every channel under its window-jg constant: IW's
    step 3 (`iw._common_mode`) on the columns those records fall in."""
    keys = list(p.chans)
    own = p.cols[c][lo:hi]
    c_lo, c_hi = int(own.min()), int(own.max())
    mat = np.full((len(keys), c_hi - c_lo + 1), np.nan)
    for r, key in enumerate(keys):
        a, b = (int(x) for x in np.searchsorted(p.cols[key], [c_lo, c_hi + 1]))  # grid columns never decrease
        a_j = _window_constant(p.chans[key], p.a_hat[key], jg)
        if b > a and np.isfinite(a_j):
            with np.errstate(invalid="ignore", divide="ignore"):
                mat[r, p.cols[key][a:b] - c_lo] = p.i_w[key][a:b] / a_j - 1.0
    return np.nan_to_num(iw.loo_median(mat)[keys.index(c), own - c_lo])


def _span_witness(p: _Prep, c: int, jg: int, lag: int) -> tuple[int, int, FloatArray]:
    """m~_j of global window jg on channel c's records [lo, hi): from M records before the window's first record to lag
    after its last, with window jg's constants of steps 2 to 3b on every record (module docstring); lo == hi when the
    window holds no record. m~_j = i_w / A^_j - 1 (step 2), minus cm_beta_j times the leave-one-out median of the
    other channels' i_w / A^_j - 1, each under its own window-j constant (step 3), minus coef_j (|code_err| -
    mean_j |code_err|) (step 3b). A^_j is one constant over the span, so a change of the true amplitude between t and
    t + Delta enters P9, as it enters a within-window pair under IW's normalisation."""
    ch = p.chans[c]
    start, end = (int(x) for x in np.searchsorted(ch.win, [jg, jg + 1]))
    if end == start:
        return start, start, np.zeros(0)
    lj = jg - ch.w0
    lo, hi = max(start - p.mem, 0), min(end - 1 + lag, ch.win.size - 1) + 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mt = p.i_w[c][lo:hi] / p.a_hat[c][lj] - 1.0
    if p.cols:
        mt = mt - ch.cm_beta[lj] * _median_j(p, c, jg, lo, hi)
    if c in p.amp:
        coef, cbar, a, ok = p.amp[c]
        mt = mt - coef[lj] * np.where(ok[lo:hi], a[lo:hi] - cbar[lj], 0.0)
    return lo, hi, mt


def _window_rows(p: _Prep, c: int, loop: CarrierLoop, lag: int) -> tuple[FloatArray, IntArray]:
    """(P9, pair count) per target for channel c: each window's pairs (i, i + lag) on one arc, differenced in h_j."""
    ch = p.chans[c]
    arc = np.zeros(ch.win.size, dtype=np.int64)
    arc[ch.arc_starts[1:]] = 1
    arc = np.cumsum(arc)
    jgs = np.rint((p.tg - p.tg[0]) / p.cfg.window_s).astype(np.int64)  # global window index, as `iw._windows` maps
    value, n_pairs = np.full(jgs.size, np.nan), np.zeros(jgs.size, dtype=np.int64)
    for r, jg in enumerate(jgs):
        lo, hi, mt = _span_witness(p, c, int(jg), lag)
        start, end = (int(x) for x in np.searchsorted(ch.win, [jg, jg + 1]))
        i = np.arange(start, end)
        i = i[i + lag < hi]
        i = i[arc[i + lag] == arc[i]]  # one arc: every record between present, so i + lag is t + Delta
        if i.size == 0:
            continue
        starts = ch.arc_starts[(ch.arc_starts > lo) & (ch.arc_starts < hi)] - lo
        h = iw._per_arc(mt, np.r_[0, starts], lambda x: loop.filter(x, "phase"))
        value[r] = float(np.mean((h[i + lag - lo] - h[i - lo]) ** 2))
        n_pairs[r] = i.size
    return value, n_pairs


def p9_windows(
    series_by_ch: Mapping[int, BlockSeries],
    targets: ArrayLike,
    loop: CarrierLoop,
    cfg: iw.IWConfig,
    *,
    lag_s: float = 1.0,
    outputs: Iterable[int] | None = None,
) -> pa.Table:
    """P9 (module docstring) on the channels of `series_by_ch`, one row per output channel and target window
    [t0, t0 + W) (`P9_WINDOWS`): the inputs, targets and configuration of `iw.iw_windows_multi` (every channel feeds the
    common mode; `outputs`, default all, are estimated), and the lag Delta, a whole number of T."""
    lag = round(lag_s / loop.t_s) if np.isfinite(lag_s) else 0
    if not (lag_s > 0 and lag >= 1 and np.isclose(lag * loop.t_s, lag_s, rtol=0.0, atol=1e-9)):
        raise ValueError(f"lag_s = {lag_s} s must be a positive whole number of T = {loop.t_s} s")
    prep = _prepared(series_by_ch, targets, loop, cfg, outputs)
    parts: dict[str, list[NDArray[np.generic]]] = {f.name: [] for f in P9_WINDOWS}
    tg, m = prep.tg, prep.tg.size
    for c in prep.out_keys:
        ch = prep.chans[c]
        own = iw._windows(ch, tg, loop, cfg, prep.k)  # IW's window: its gate and flags
        value, n_pairs = _window_rows(prep, c, loop, lag)
        flags = np.asarray(own["flags"], dtype=np.uint32)
        flags = flags | np.where(np.isfinite(value), np.uint32(0), np.uint32(Flag.MISSING_INPUT)).astype(np.uint32)
        for name, x in (("channel", np.full(m, ch.s.channel)), ("t0_s", tg), ("window_s", np.full(m, cfg.window_s)),
                        ("lag_s", np.full(m, lag_s)), ("p9_rad2", value), ("n_pairs", n_pairs),
                        ("gate", np.asarray(own["gate"], dtype=bool)), ("flags", flags)):  # fmt: skip
            parts[name].append(np.asarray(x))
    arrays = [pa.array(np.concatenate(parts[f.name])).cast(f.type, safe=False) for f in P9_WINDOWS]
    return pa.Table.from_arrays(arrays, schema=P9_WINDOWS)
