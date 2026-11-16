"""S41: E5-cal on segment A, the circularity statistic Lambda's window AUC and the confusion table.

Pre-registered analysis code, committed before E5-cal's data existed. It reads E4-cal's run only through
`_e4_run.load_run`, which refuses any other run and anything held out, and writes review/results/s41_e5_cal.json.
- **Lambda per 2 s window** (NW = 4), from onset + 2 s to the unit's last whole window, d and m from each block's own
  prompt on s42's 1 ms grid (`on_grid`); the null is fitted on the clean twins of realizations 1-5.
- **The cells** (GROUPS): P1 and P2, ghost phase screens of 0.6 and 0.1 rad; P3 and P4, common-mode oscillator phase,
  0.875 and 0.146 rad. The negatives: N60 (main noise-60, and the slow envelope at a mean 60 dB-Hz on ghost 0) and N50
  (E5's noise at 50 dB-Hz). A cell whose truth was not kept, or a run whose gates failed, is reported and not scored.
- **The endpoint:** the window AUC of P1-N60, P3-N60, P2-N50 and P4-N50 (Mann-Whitney, ties one half), their mean and a
  95 % crossed-bootstrap interval (B = 2 000, seed 20261029, cells as strata, each unit a realization, windows in moving
  blocks). Lambda leaves the method claims if the mean is below 0.75.
- **Beside, deciding nothing:** the unit-level AUC; the confusion table of `circularity.verdict`'s classes by true class
  (alpha = 0.05, low band floored at 4 Hz) over the ghosts and the real satellites GNSS-SDR's stock lock rule keeps
  locked; each additive cell's false-"phase" rate; s42's numbers; the limitations.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from scipy import stats

from gnssaudit.eval.bootstrap import Crossed, block_windows, crossed_replicates
from gnssaudit.eval.dependence import tau_int_s
from gnssaudit.experiments import e4
from gnssaudit.inject.families import PHASE_KINDS
from gnssaudit.paths import results_root
from gnssaudit.provenance import canonical_json, git_describe, is_dirty
from gnssaudit.sdr.lock import GAP_SPACINGS, LockRule, replay, stock_rule
from gnssaudit.uq import circularity as circ
from gnssaudit.uq.iw import EDGE_EPS_S
from gnssaudit.uq.loop import CarrierLoop
from gnssaudit.uq.prompts import BlockSeries, block_series
from review import _e4_run as er
from review._common import save
from review.s42_segment_a_clean_structure import on_grid, window_origin

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
StrArray = NDArray[np.str_]

REPO = Path(__file__).resolve().parents[1]
STUDY = "s41_e5_cal"
LABEL = e4.LABEL  # on every result
LOOP = e4.LOOP  # E4-cal's default carrier loop, 35 Hz at T = 1 ms
W_S = 2.0  # Lambda's window is 2 s whatever W the design study picks
NW = circ.NW_DEFAULT  # 4
ALPHA = 0.05  # the confusion table's level
DROP_BELOW = 0.75  # Lambda leaves the method claims if the mean window AUC is below it
COH_Z = 2.326  # coh_high = the clean null's mean + 2.326 SD (one-sided 1 %)
COH_FLOOR_HZ = 4.0  # the coherence band's floor
N_BOOT = 2000
SEED = 20261029  # every interval
LOCK_RULE = stock_rule("1C")  # GNSS-SDR v0.0.22's stock lock rule for E4-cal's template (1C): 0.7 and 25 dB-Hz
NULL_LAYOUT, NULL_REALIZATIONS = "data", (1, 2, 3, 4, 5)  # the clean twins of realizations 1-5, main layout
S42_JSON = REPO / "review" / "results" / "s42_segment_a_clean_structure.json"
S42_SHA256 = "5d7edcc11a9cead8c217762fad00f508e2d20e3590c2e29289eb79a8dbe44d81"  # SHA-256 pin of s42's result JSON
S42_NULL = "headline.lambda_null.ghosts_pooled"  # s42's measured clean null, +0.027 +- 0.020
S42_BESIDE_DECIDES = "nothing (R-P3-7, docs/12:855)"
S42_BESIDE = {  # s42's other numbers, reported beside E5-cal; each real channel's null is added
    "headline.clock_ghost_ghost_r45": "the front-end clock's level as a multiple of thermal (r45 = S_c / TH45 at 45 "
    "dB-Hz, by band): ghost-ghost",
    "headline.clock_ghost_real_r45": "the front-end clock's level as a multiple of thermal: ghost-real",
    "headline.clock_real_real_r45": "the front-end clock's level as a multiple of thermal: real-real",
    "headline.common_amplitude_ghost_ghost": "the common amplitude, ghost-ghost (the cross-covariance of m by lag)",
    "headline.common_amplitude_ghost_real": "the common amplitude, ghost-real",
    "headline.common_amplitude_real_real": "the real satellites' common amplitude (RMS 0.101 over lags -1..1)",
    "headline.iw_loo": "the common amplitude's removal: what IW's leave-one-out common-mode step removes, per channel "
    "(s42's question 2: cm_beta, cm_share, the noise term's ratio loo / off)",
}


@dataclass(frozen=True)
class CellRef:
    """One E5-cal cell as E4-cal.yaml runs it: its block, family, level (None for a phase cell) and the ghost indices
    it is read on."""

    block: str
    family: str
    level: float | None
    ghosts: tuple[int, ...]

    @property
    def name(self) -> str:
        """The loader's `Cell.cell`: family-level, or the family alone."""
        return self.family if self.level is None else f"{self.family}-{self.level:g}"


# the positive cells and their matched negatives
GROUPS: dict[str, tuple[CellRef, ...]] = {
    "P1": (CellRef("e5", "p1_screen", None, (0, 1)),),
    "P2": (CellRef("e5", "p2_screen", None, (0, 1)),),
    "P3": (CellRef("e5", "p3_clock", None, (0, 1)),),
    "P4": (CellRef("e5", "p4_clock", None, (0, 1)),),
    "N60": (CellRef("main", "noise", 60.0, (0, 1)), CellRef("slow", "slow_envelope", 60.0, (0,))),
    "N50": (CellRef("e5", "noise", 50.0, (0, 1)),),
}
PAIRS = (("P1", "N60"), ("P3", "N60"), ("P2", "N50"), ("P4", "N50"))  # the endpoint's pairs
CLASSES = ("additive", "per-satellite phase", "common-mode phase")  # the confusion table's rows
COLUMNS = tuple(k.name.lower() for k in circ.Circularity)

LIMITATIONS = (  # E5-cal's stated limitations
    "1. No amplitude-only process: no mode A family modulates the signal's amplitude, so H4's amplitude-only flag "
    "(the R << 1 rows of docs/4 section 3.8) is untested at calibration.",
    "2. The weak pair's mismatch: N50's Delta Var(d) is 3.26 times the weak positives' (P2, P4), because 45 dB-Hz is "
    "not an allowed level (R-5).",
    "3. The forecast sits near the kill line: a mean window AUC of 0.772 against 0.75. The weak pairs decide it (0.569 "
    "and 0.537), and the additive cells' own small shift, left out of the forecast, would lower it.",
)

RULING = "Ruling (controller, 9 Nov 2026)"
READINGS = {  # where the rules leave room: the ruling on each of s41's readings
    "lock_flag": {
        "status": RULING + ": changed from s41's first reading",
        "reading": "A real satellite enters the coherence set when GNSS-SDR's lock flag is set at every record of the "
        "scored span: the receiver's own lock state, the stock lock rule for the template (sdr.lock.stock_rule: the "
        "carrier lock test at 0.7 with its fail counter, the C/N0 test at 25 dB-Hz with its counter) replayed record "
        "by record as e0b.lock_report applies it (sdr.lock.replay). Locked at a record: the rule judges it (past the "
        "pull-in of its tracking episode, which starts at the first record, after a re-acquisition gap and after a "
        "would-be drop) and does not drop the channel on it; a cell of the span with no record is not locked. The "
        "same on every unit, from the reduced columns (iw_ch, lock_test and cn0_dbhz kept) or a clean twin's full "
        "track.",
        "beside": "The strict set, deciding nothing: the lock test passing at every record of the span (carrier lock "
        "statistic >= 0.7 and C/N0 >= 25 dB-Hz), with no record missing; both sets are recorded per unit.",
        "sub_reading": {
            "reading": "Locked at a record = judged (past the stock pull-in of its tracking episode) and not dropped.",
            "alternative": "~drop alone: every record the rule does not drop the channel on counts as held, the "
            "records of a pull-in included.",
            "ruling": "Ruling (controller, 9 Nov 2026): s41's reading kept. GNSS-SDR's stock lock state is not yet "
            "judged during the pull-in, and counting such a record as held would admit a channel the receiver has "
            "not confirmed: the conservative choice.",
            "beside": "confusion.pull_in_alternative: the count of (unit, channel) pairs, over every unit read with "
            "its set, whose coherence-set membership differs under the alternative; each unit's set under it is "
            "recorded as undropped_set.",
        },
    },
    "block_length": {
        "status": RULING + ": accepted",
        "reading": "R-P3-6's rule applied to Lambda's own per-window series: tau_int is tau_int_s of each (unit, "
        "ghost) channel's window series at T = 2 s, its median over the endpoint's channels, and L = "
        "block_windows(tau_int, 2 s).",
    },
    "clean_windows": {
        "status": RULING + ": accepted",
        "reading": "The clean null on the jammed units' span (onset + 2 s to the last whole window), so the null and "
        "the positives share recording time; the null on s42's span (every whole window after the warm-up) is "
        "reported beside.",
    },
    "missing_pair": {
        "status": RULING + ": accepted",
        "reading": "A pair with no scored window on a side (a cell cut under R-P3-8, not run, or whose truth was not "
        "kept) means the mean is not shown, so Lambda is dropped (conservative, as the 5 Nov ruling that a missing "
        "baseline fails its comparison).",
    },
    "truth_kept": {
        "status": RULING + ": accepted",
        "reading": "R-P3-2 applies to E5's cells and their negatives: a cell whose truth was not kept is reported and "
        "not scored, in the ROC and in the confusion table.",
    },
    "additive_row": {
        "status": RULING + ": accepted",
        "reading": "The confusion table's additive row is N60 and N50; every additive cell's false-phase rate is "
        "reported beside.",
    },
    "coh_z": {"status": RULING + ": accepted", "reading": "COH_Z = 2.326 as written (z(0.99) = 2.32635)."},
    "units_without_a_clean_twin": {
        "status": RULING + ": accepted",
        "reading": "A unit with no clean twin (realization above 5, or a layout with fewer twins) is reported with its "
        "set and compared with none.",
    },
    "real_satellite_row": {
        "status": RULING + ": accepted",
        "reading": "The real satellites' descriptive row reads each real satellite of the ROC's units in the coherence "
        "set against the ghosts' null and coh_high.",
    },
    "realizations_and_strata": {
        "status": RULING + ": accepted",
        "reading": "Each unit is a realization and the cells are the strata, so pairing across cells that share a "
        "realization index is not used (conservative).",
    },
    "partly_cut_side": {
        "status": RULING + ": added in fix round 1",
        "reading": "A side read on part of its R-P3-7 cells is scored on the cells that remain: if R-P3-8 cuts the "
        "slow envelope (the slow class's first cut), N60 is main noise-60 alone (E4's main noise-60 cell). The "
        "drop rule's reason says so, and the cell is listed in cells_missing (in not_scored if its truth was not kept).",
        "alternative": "The side counted as missing, so the mean is not shown and Lambda dropped "
        "(READINGS['missing_pair']).",
    },
    "coherence_set_source": {
        "status": RULING + ": added in fix round 1",
        "reading": 'docs/12 section 1.3 says of the coherence set "(task 8 records the set)"; that is inaccurate: '
        "E4 records no coherence set. s41 computes it per unit from the iw_ch files (a clean twin's track files) "
        "with the stock lock replay (READINGS['lock_flag']; docs/12's correction of 9 Nov 2026).",
    },
}
BLOCK_NOTE = (  # stated beside the interval
    "Geyer's initial-positive-sequence truncation reads a short series high: on 31 windows of white Lambda its median "
    "tau_int is about 1.08 windows, so L = 4 where the white value is 3. The interval is a little wider for it."
)


# ------------------------------------------------------------------------------------------------ the band
def coherence_band(loop: CarrierLoop, window_s: float, floor_hz: float = COH_FLOOR_HZ) -> circ.Band:
    """The coherence band: `uq.circularity.low_band` with its bins below floor_hz removed (the reference form is
    tests/unit/test_p3_rules.py's `coherence_band`)."""
    b = circ.low_band(loop, window_s)
    f = np.fft.rfftfreq(circ.window_samples(loop, window_s), loop.t_s)
    keep = f[b.mask] >= floor_hz - 1e-9
    if not keep.any():
        raise ValueError(f"no bin of the low band at W = {window_s} s lies at or above {floor_hz} Hz")
    mask = b.mask.copy()
    mask[np.flatnonzero(b.mask)[~keep]] = False
    idx = np.flatnonzero(mask)
    return circ.Band(float(f[idx[0]]), float(f[idx[-1]]), int(idx.size), mask, b.hd2[keep])


# ------------------------------------------------------------------------------------------------ the AUC
class _PairAUC:
    """Mann-Whitney's AUC of fixed values under changing frequency weights: the negatives are ranked once, so each
    replicate costs one cumulative sum."""

    def __init__(self, pos: FloatArray, neg: FloatArray) -> None:
        self.order = np.argsort(neg, kind="stable")
        y = neg[self.order]
        self.lo = np.searchsorted(y, pos, "left")
        self.hi = np.searchsorted(y, pos, "right")

    def __call__(self, w_pos: FloatArray, w_neg: FloatArray) -> float:
        cw = np.r_[0.0, np.cumsum(w_neg[self.order])]
        below, equal = cw[self.lo], cw[self.hi] - cw[self.lo]
        return float(np.sum(w_pos * (below + 0.5 * equal)) / (np.sum(w_pos) * cw[-1]))


def window_auc(pos: Any, neg: Any, w_pos: Any = None, w_neg: Any = None) -> float:
    """P(Lambda_pos > Lambda_neg) + P(equal) / 2 over every (positive, negative) pair, each counted with the product of
    its frequency weights (1 by default)."""
    p, n = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if p.size == 0 or n.size == 0:
        raise ValueError("an AUC needs a positive and a negative")
    wp = np.ones(p.size) if w_pos is None else np.asarray(w_pos, dtype=np.float64)
    wn = np.ones(n.size) if w_neg is None else np.asarray(w_neg, dtype=np.float64)
    return _PairAUC(p, n)(wp, wn)


def lambda_dropped(mean: float | None) -> bool:
    """The drop rule: Lambda leaves the method claims if the mean window AUC is below 0.75. A mean that could not be
    computed shows nothing: dropped (READINGS["missing_pair"])."""
    return mean is None or bool(mean < DROP_BELOW)


# ------------------------------------------------------------------------------------------------ windows
@dataclass(frozen=True)
class Rows:
    """One row per 2 s window of one channel of one unit: its cell (the summary's key), unit, realization, window index
    from onset + 2 s, channel, Lambda, and the channel's coherence of d and m (NaN where not computed)."""

    cell: StrArray
    unit: StrArray
    realization: IntArray
    window: IntArray
    channel: IntArray
    lam: FloatArray
    coh_d: FloatArray
    coh_m: FloatArray

    @staticmethod
    def concat(parts: Sequence[Rows]) -> Rows:
        if not parts:
            e = np.zeros(0)
            return Rows(e.astype(np.str_), e.astype(np.str_), e.astype(np.int64), e.astype(np.int64),
                        e.astype(np.int64), e, e, e)  # fmt: skip
        return Rows(*(np.concatenate([getattr(p, f) for p in parts]) for f in Rows.__dataclass_fields__))

    def take(self, mask: Any) -> Rows:
        return Rows(*(getattr(self, f)[mask] for f in Rows.__dataclass_fields__))

    @property
    def channel_key(self) -> StrArray:
        """unit|channel: one key per (unit, channel) series."""
        return np.char.add(np.char.add(self.unit, "|"), self.channel.astype(np.str_))


@dataclass(frozen=True)
class UnitWindows:
    """One unit on the 2 s grid from onset + 2 s. `channels` is the coherence set: the ghosts, then each real
    satellite locked at every record of the span. `lam` holds every ghost's and each real satellite's of the set, per
    window, NaN where the channel is incomplete; `coh_d` and `coh_m` each channel of the set's, NaN where a channel of
    the set is incomplete (empty when not computed, `coherent` False)."""

    channels: tuple[int, ...]
    lam: Mapping[int, FloatArray]
    coh_d: Mapping[int, FloatArray]
    coh_m: Mapping[int, FloatArray]
    coherent: bool

    def rows(self, cell: str, unit: str, realization: int, channels: Sequence[int]) -> Rows:
        n = next(iter(self.lam.values())).size
        nan = np.full(n, np.nan)
        return Rows.concat([Rows(np.full(n, cell), np.full(n, unit), np.full(n, realization, dtype=np.int64),
                                 np.arange(n, dtype=np.int64), np.full(n, ch, dtype=np.int64), self.lam[ch],
                                 self.coh_d.get(ch, nan), self.coh_m.get(ch, nan)) for ch in channels])  # fmt: skip


def _span(t: FloatArray, g0: float, n_windows: int, t_s: float) -> tuple[NDArray[np.bool_], bool]:
    """The records in the span [g0, g0 + n_windows W) by on_grid's cell rule, and whether each of its 1 ms cells holds
    exactly one."""
    n_cells = n_windows * round(W_S / t_s)
    col = np.floor((t - g0 + EDGE_EPS_S) / t_s).astype(np.int64)
    span = (col >= 0) & (col < n_cells)
    return span, bool(np.array_equal(np.bincount(col[span], minlength=n_cells), np.ones(n_cells, dtype=np.int64)))


@dataclass(frozen=True)
class LockState:
    """GNSS-SDR's stock lock state per record, in time order: its time, whether the rule's counters judge it (whole
    seconds past the pull-in of its tracking episode) and whether the rule drops the channel on it. The drops are
    `sdr.lock.replay`'s, the record E4's `stock_lock_verdict` is made of (`e0b.lock_report`)."""

    t: FloatArray
    judged: NDArray[np.bool_]
    drop: NDArray[np.bool_]

    @property
    def locked(self) -> NDArray[np.bool_]:
        """Held in lock (READINGS["lock_flag"], its sub-reading): judged and not dropped."""
        return self.judged & ~self.drop


def stock_lock_state(track: pa.Table, rule: LockRule = LOCK_RULE) -> LockState:
    """GNSS-SDR's stock lock state at every record (READINGS["lock_flag"]): `sdr.lock.replay`'s drops, and a record
    judged where it lies whole seconds past the pull-in of its tracking episode, which starts at the first record, at
    a re-acquisition gap and after a would-be drop, as the replay restarts its counters."""
    r = replay(track, rule)
    t = np.asarray(r.column("t_rx_s").to_numpy(), dtype=np.float64)
    drop = np.asarray(r.column("drop").to_numpy(zero_copy_only=False), dtype=bool)
    if t.size == 0:
        return LockState(t, np.zeros(0, dtype=bool), drop)
    dt = np.diff(t)
    spacing = float(np.median(dt)) if dt.size else 0.0
    begins = np.r_[True, dt > GAP_SPACINGS * spacing]  # the first record, and each one after a re-acquisition gap
    start = np.maximum(np.where(begins, t, -np.inf), np.r_[-np.inf, np.where(drop[:-1], t[:-1], -np.inf)])
    start = np.maximum.accumulate(start)
    return LockState(t, np.floor(t - start) > rule.pull_in_s, drop)


def _lock_over_span(track: pa.Table, g0: float, n_windows: int, rule: LockRule, t_s: float) -> tuple[bool, bool]:
    """One replay, two readings, each needing one record in every 1 ms cell of the span: locked at every record (the
    deciding rule), and dropped at none (the pull-in sub-reading's alternative)."""
    state = stock_lock_state(track, rule)
    span, full = _span(state.t, g0, n_windows, t_s)
    return full and bool(np.all(state.locked[span])), full and not bool(np.any(state.drop[span]))


def stock_locked_over_span(
    track: pa.Table, g0: float, n_windows: int, *, rule: LockRule = LOCK_RULE, t_s: float = LOOP.t_s
) -> bool:
    """The deciding rule (READINGS["lock_flag"]): one record in each 1 ms cell of the span, and the replayed stock
    state locked (judged, not dropped) at every one."""
    return _lock_over_span(track, g0, n_windows, rule, t_s)[0]


def undropped_over_span(
    track: pa.Table, g0: float, n_windows: int, *, rule: LockRule = LOCK_RULE, t_s: float = LOOP.t_s
) -> bool:
    """Beside, deciding nothing: the pull-in sub-reading's alternative (READINGS["lock_flag"]["sub_reading"]), one
    record in each 1 ms cell of the span and the rule dropping the channel on none, judged or not."""
    return _lock_over_span(track, g0, n_windows, rule, t_s)[1]


def strict_locked_over_span(
    track: pa.Table, g0: float, n_windows: int, *, rule: LockRule = LOCK_RULE, t_s: float = LOOP.t_s
) -> bool:
    """Beside, deciding nothing: one record in each 1 ms cell of the span, and at every one the lock test passes (the
    smoothed carrier lock statistic >= carrier_lock_th, the C/N0 >= cn0_min)."""
    t = np.asarray(track.column("t_rx_s").to_numpy(), dtype=np.float64)
    lock = np.asarray(track.column("lock_test").to_numpy(zero_copy_only=False), dtype=np.float64)
    cn0 = np.asarray(track.column("cn0_dbhz").to_numpy(zero_copy_only=False), dtype=np.float64)
    span, full = _span(t, g0, n_windows, t_s)
    return full and bool(np.all(lock[span] >= rule.carrier_lock_th) and np.all(cn0[span] >= rule.cn0_min_dbhz))


def channel_sets(
    tracks: Mapping[int, pa.Table], ghosts: Sequence[int], g0: float, n_windows: int, *, rule: LockRule = LOCK_RULE,
    t_s: float = LOOP.t_s,
) -> dict[str, tuple[int, ...]]:  # fmt: skip
    """A unit's coherence set from its kept channels' records: the ghosts, then each real channel whose replayed
    stock state is locked over the span ("stock", deciding); beside, the strict set ("strict") and the pull-in
    sub-reading's alternative ("undropped")."""
    reals = [ch for ch in sorted(tracks) if ch not in ghosts]
    lock = {ch: _lock_over_span(tracks[ch], g0, n_windows, rule, t_s) for ch in reals}
    strict = [ch for ch in reals if strict_locked_over_span(tracks[ch], g0, n_windows, rule=rule, t_s=t_s)]
    return {"stock": (*ghosts, *(ch for ch in reals if lock[ch][0])), "strict": (*ghosts, *strict),
            "undropped": (*ghosts, *(ch for ch in reals if lock[ch][1]))}  # fmt: skip


def pull_in_alternative(sets: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    """Beside, deciding nothing (READINGS["lock_flag"]["sub_reading"]): over every unit read with its set, the (unit,
    channel) pairs whose coherence-set membership differs between the deciding stock set and the alternative's."""
    pairs = [{"unit": name, "channel": ch, "stock": ch in s["stock"], "undropped": ch in s["undropped"]}
             for name, s in sorted(sets.items()) for ch in sorted(set(s["stock"]) ^ set(s["undropped"]))]  # fmt: skip
    return {"label": LABEL, "decides": "nothing", "reading": READINGS["lock_flag"]["sub_reading"],
            "n_units": len(sets), "n_pairs_differ": len(pairs), "pairs_differ": pairs}  # fmt: skip


def unit_windows(
    series: Mapping[int, BlockSeries],
    ghosts: Sequence[int],
    g0: float,
    n_windows: int,
    *,
    reals: Sequence[int] = (),
    coherence: bool = True,
    loop: CarrierLoop = LOOP,
) -> UnitWindows:
    """One unit's Lambda per window (every ghost; with coherence, also each real channel of the set) and, with
    coherence, the coherence of d and m over the set, the ghosts then `reals` (the real channels `channel_sets` lets
    in), on the floored band (module docstring). `series` holds the set's channels at least."""
    ghosts = tuple(ghosts)
    missing = [ch for ch in ghosts if ch not in series]
    if missing:
        raise ValueError(f"ghost channels {missing} have no series: E4 keeps every ghost (G-warmup-lock)")
    reals = tuple(reals) if coherence else ()
    if missing := [ch for ch in reals if ch not in series or ch in ghosts]:
        raise ValueError(f"real channels {missing} of the set have no series, or are ghosts")
    chans = (*ghosts, *reals)
    grids = {ch: on_grid({ch: series[ch]}, g0, n_windows, window_s=W_S, t_s=loop.t_s) for ch in chans}

    def lam(ch: int) -> FloatArray:
        g = grids[ch]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = circ.lambda_windows(g.d, g.m, loop, window_s=W_S, nw=NW)[0]
        return np.where(g.complete, x, np.nan)

    lams = {ch: lam(ch) for ch in (chans if coherence else ghosts)}
    if not coherence:
        return UnitWindows(ghosts, lams, {}, {}, False)
    rows = sorted(chans)  # on_grid's channel order: the set's coherence is on_grid's of the set, bit for bit
    d = np.stack([grids[ch].d[0] for ch in rows])
    m = np.stack([grids[ch].m[0] for ch in rows])
    complete = np.logical_and.reduce([grids[ch].complete for ch in rows])
    with np.errstate(divide="ignore", invalid="ignore"):
        coh = circ.coherence(d, m, loop, window_s=W_S, nw=NW, band=coherence_band(loop, W_S))
    cd = {ch: np.where(complete, coh.coh_d[rows.index(ch)], np.nan) for ch in chans}
    cm = {ch: np.where(complete, coh.coh_m[rows.index(ch)], np.nan) for ch in chans}
    return UnitWindows(chans, lams, cd, cm, True)


# ------------------------------------------------------------------------------------------------ the endpoint
def block_length(rows: Rows) -> tuple[float, int]:
    """The moving-block length for Lambda (READINGS["block_length"]): the median over the rows' (unit, channel)
    series of tau_int_s of the series' finite windows in time order at T = W, and L = block_windows(tau_int, W)."""
    key = rows.channel_key
    taus = []
    for k in np.unique(key):
        sel = np.flatnonzero((key == k) & np.isfinite(rows.lam))
        if sel.size >= 2:
            taus.append(tau_int_s(rows.lam[sel[np.argsort(rows.window[sel], kind="stable")]], W_S))
    if not taus:
        raise ValueError("no channel has two windows: tau_int is undefined")
    tau = float(np.median(taus))
    return tau, block_windows(tau, W_S)


def _sides(rows: Rows, sides: Mapping[str, Sequence[str]]) -> dict[str, IntArray]:
    return {s: np.flatnonzero(np.isin(rows.cell, list(cells))) for s, cells in sides.items()}


def endpoint(
    rows: Rows, sides: Mapping[str, Sequence[str]], *, n_boot: int = N_BOOT, seed: int = SEED, block: int | None = None,
    partial: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The endpoint on the rows of the sides' cells (finite Lambda only): each pair's window AUC, their mean, and
    their 95 % crossed-bootstrap percentile intervals from one set of replicates (each unit a realization, drawn
    within its cell, its ghosts sharing its weight; windows in moving blocks of `block`, by default `block_length`'s),
    and the drop rule. A pair with an empty side is reported with no AUC, and the mean is then not computed
    (READINGS["missing_pair"]). `partial` maps a side read on part of its cells to the cells it lacks; the drop rule's
    reason states each (READINGS["partly_cut_side"])."""
    cells = sorted({c for cs in sides.values() for c in cs})
    rows = rows.take(np.isin(rows.cell, cells) & np.isfinite(rows.lam))
    idx = _sides(rows, sides)
    names = [f"{p}-{n}" for p, n in PAIRS]
    live = [i for i, (p, n) in enumerate(PAIRS) if idx[p].size and idx[n].size]
    missing = [names[i] for i in range(len(PAIRS)) if i not in live]
    out: dict[str, Any] = {"label": LABEL, "unit": "the 2 s window, ghost windows only (R-P3-7)", "pairs": {}}
    for (p, n), name in zip(PAIRS, names, strict=True):
        out["pairs"][name] = {"auc": None, "ci95": None, "se": None, "n_positive": int(idx[p].size),
                              "n_negative": int(idx[n].size), "positive_cells": list(sides[p]),
                              "negative_cells": list(sides[n])}  # fmt: skip
    settings = {"n_boot": n_boot, "seed": seed, "level": 0.95, "kind": "percentile", "block_length_note": BLOCK_NOTE}
    if not live:
        out["mean"] = {"value": None, "ci95": None, "se": None}
        out["bootstrap"] = settings | {"block_windows": None, "tau_int_s": None, "strata": [], "realizations": 0,
                                       "windows": 0, "rows": int(rows.lam.size), "run": False}  # fmt: skip
        out["drop_rule"] = _drop(None, missing, sides, partial or {})
        return out
    tau, length = block_length(rows) if block is None else (None, block)
    lam = rows.lam
    aucs = [(_PairAUC(lam[idx[PAIRS[i][0]]], lam[idx[PAIRS[i][1]]]), idx[PAIRS[i][0]], idx[PAIRS[i][1]]) for i in live]
    whole = len(live) == len(PAIRS)

    def stat(w: IntArray) -> FloatArray:
        wf = w.astype(np.float64)
        a = [f(wf[ip], wf[i_n]) for f, ip, i_n in aucs]
        return np.array([*a, float(np.mean(a))] if whole else a)

    _, real = np.unique(rows.unit, return_inverse=True)
    _, strata = np.unique(rows.cell, return_inverse=True)
    design = Crossed(realization=real, window=rows.window, block_windows=length, stratum=strata)
    est = stat(np.ones(lam.size, dtype=np.int64))
    reps = crossed_replicates(stat, design, n_boot, seed)

    def interval(j: int) -> dict[str, Any]:
        lo, hi = np.quantile(reps[:, j], [0.025, 0.975])
        return {"value": float(est[j]), "ci95": [float(lo), float(hi)], "se": float(reps[:, j].std(ddof=1))}

    for j, i in enumerate(live):
        iv = interval(j)
        out["pairs"][names[i]] |= {"auc": iv["value"], "ci95": iv["ci95"], "se": iv["se"]}
    out["mean"] = interval(len(live)) if whole else {"value": None, "ci95": None, "se": None}
    out["bootstrap"] = settings | {"block_windows": length, "tau_int_s": tau, "strata": sorted(np.unique(rows.cell).tolist()),
                                   "realizations": int(np.unique(rows.unit).size),
                                   "windows": int(np.unique(rows.window).size), "rows": int(lam.size), "run": True}  # fmt: skip
    out["drop_rule"] = _drop(out["mean"]["value"], missing, sides, partial or {})
    return out


def _drop(
    mean: float | None, missing: Sequence[str], sides: Mapping[str, Sequence[str]], partial: Mapping[str, Sequence[str]]
) -> dict[str, Any]:
    if mean is None:
        reason = f"not shown: no scored window on a side of {', '.join(missing)}, so the mean is not computed"
    else:
        reason = f"the mean window AUC {mean:.4f} is {'below' if mean < DROP_BELOW else 'at or above'} {DROP_BELOW}"
    for side, gone in sorted(partial.items()):  # a side read on part of its cells (READINGS["partly_cut_side"])
        reason += (f"; {side} is {' and '.join(sides[side])} alone, without {', '.join(gone)} "
                   f"(READINGS['partly_cut_side'])")  # fmt: skip
    return {"threshold": DROP_BELOW, "dropped": lambda_dropped(mean), "reason": reason,
            "rule": "R-P3-7: Lambda is dropped from the method claims if the mean is below 0.75"}  # fmt: skip


def unit_level(rows: Rows, sides: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Beside the endpoint, deciding nothing: each pair's AUC over the channels' mean Lambda (one value per unit and
    ghost, over its finite windows), and their mean."""
    rows = rows.take(np.isfinite(rows.lam))
    keys, inv = np.unique(rows.channel_key, return_inverse=True)
    means = np.bincount(inv, rows.lam) / np.bincount(inv)
    cell = np.empty(keys.size, dtype=rows.cell.dtype)
    cell[inv] = rows.cell
    out: dict[str, Any] = {"label": LABEL, "decides": "nothing", "unit": "a channel's mean Lambda over its windows",
                           "pairs": {}}  # fmt: skip
    vals = []
    for p, n in PAIRS:
        pos, neg = means[np.isin(cell, list(sides[p]))], means[np.isin(cell, list(sides[n]))]
        a = window_auc(pos, neg) if pos.size and neg.size else None
        out["pairs"][f"{p}-{n}"] = {"auc": a, "n_positive": int(pos.size), "n_negative": int(neg.size)}
        vals.append(a)
    out["mean"] = None if any(v is None for v in vals) else float(np.mean([v for v in vals if v is not None]))
    return out


# ------------------------------------------------------------------------------------------------ the table
def true_class(kind: str) -> str:
    """The true class of a family kind: a ghost phase screen is per-satellite phase, a common-mode phase process
    common-mode phase, every additive kind additive."""
    if kind == e4.SCREEN:
        return "per-satellite phase"
    if kind in PHASE_KINDS:
        return "common-mode phase"
    if kind in e4.ADDITIVE:
        return "additive"
    raise ValueError(f"no true class for the family kind {kind!r}")


def coh_threshold(coh_d: Any, coh_m: Any) -> dict[str, Any]:
    """coh_high: per coherence (d, m), `NullCalibration.fit` on the clean twins' ghost windows and its mean + 2.326
    SD; the larger of the two. COH_HIGH (0.5) is reported beside."""
    out: dict[str, Any] = {}
    for name, x in (("coh_d", coh_d), ("coh_m", coh_m)):
        f = circ.NullCalibration.fit(np.asarray(x, dtype=np.float64))
        out[name] = {"mean": f.mean, "sd": math.sqrt(f.var), "n_windows": f.n_windows,
                     "threshold": f.mean + COH_Z * math.sqrt(f.var)}  # fmt: skip
    out["coh_high"] = max(out["coh_d"]["threshold"], out["coh_m"]["threshold"])
    out["fixed_beside"] = circ.COH_HIGH
    return out


def confusion(
    rows: Rows, classes: Mapping[str, str], null: circ.NullCalibration, coh_high: float, *, alpha: float = ALPHA
) -> dict[str, Any]:
    """Counts of `uq.circularity.verdict`'s class per cell and per true class (`classes`: cell -> class) on the rows
    with a finite Lambda and coherence; rows with Lambda but no coherence are counted apart, per cell."""
    rows = rows.take(np.isfinite(rows.lam))
    ok = np.isfinite(rows.coh_d) & np.isfinite(rows.coh_m)
    kind = circ.verdict(rows.lam[ok], circ.Coherence(rows.coh_d[ok], rows.coh_m[ok]), null, alpha=alpha,
                        coh_high=coh_high).kind  # fmt: skip
    cells = rows.cell[ok]

    def counts(sel: NDArray[np.bool_]) -> dict[str, int]:
        return {col: int(np.sum(kind[sel] == k)) for col, k in zip(COLUMNS, circ.Circularity, strict=True)}

    per_cell = {str(c): counts(cells == c) for c in np.unique(rows.cell)}
    names = sorted({classes[c] for c in per_cell}, key=lambda c: CLASSES.index(c) if c in CLASSES else len(CLASSES))
    per_class = {cl: counts(np.isin(cells, [c for c in per_cell if classes[c] == cl])) for cl in names}
    no_coh = {
        str(c): int(np.sum(~ok & (rows.cell == c))) for c in np.unique(rows.cell) if np.any(~ok & (rows.cell == c))
    }
    return {"alpha": alpha, "coh_high": coh_high, "columns": list(COLUMNS), "classes": per_class, "cells": per_cell,
            "no_coherence": no_coh}  # fmt: skip


def false_phase_rate(lam: Any, null: circ.NullCalibration, *, alpha: float = ALPHA) -> float:
    """The share of windows `verdict` reads as phase (common or per-satellite): calibrated z above the two-sided
    alpha critical value, whatever the coherence."""
    z = null.z(np.asarray(lam, dtype=np.float64))
    return float(np.mean(z > stats.norm.ppf(1 - alpha / 2)))


# ------------------------------------------------------------------------------------------------ the run
S42Json = tuple[str, Mapping[str, Any]]  # s42's JSON at the S42_SHA256 pin: its SHA-256 and what its bytes parse to


def s42_json() -> S42Json:
    """s42's JSON read once, its bytes checked against S42_SHA256, and those bytes parsed."""
    raw = S42_JSON.read_bytes()
    got = hashlib.sha256(raw).hexdigest()  # the bytes parsed are the bytes checked
    if got != S42_SHA256:
        raise er.RunRefused(f"{S42_JSON}: SHA-256 {got}, not the rules' pin {S42_SHA256}")
    return got, json.loads(raw)


def _at(doc: Any, key: str) -> Any:
    for part in key.split("."):
        doc = doc[part]
    return doc


def s42_null(s42: S42Json | None = None) -> dict[str, Any]:
    """s42's measured clean null of the ghosts (`headline.lambda_null.ghosts_pooled`), from its JSON at S42_SHA256."""
    got, doc = s42_json() if s42 is None else s42
    v = _at(doc, S42_NULL)
    return {"key": S42_NULL, "sha256": got, **{k: v[k] for k in ("mean", "se", "sd", "n_windows", "se_window_means")}}


def s42_beside(s42: S42Json | None = None) -> dict[str, Any]:
    """s42's other numbers beside E5-cal, each deciding nothing, copied by key from its JSON at S42_SHA256: the
    front-end clock's level as a multiple of thermal, the common amplitude and its removal (S42_BESIDE), and Lambda's
    measured clean null against C/N0, whole (`headline.lambda_null`): each channel, real and ghost, with its effective
    C/N0, and the ghosts' pooled null (its mean and SE are also `lambda_null_vs_s42`'s)."""
    got, doc = s42_json() if s42 is None else s42
    null = _at(doc, "headline.lambda_null")
    chans = sorted((ch for ch, v in null.items() if isinstance(v, Mapping) and "role" in v), key=int)
    what = dict(S42_BESIDE) | {f"headline.lambda_null.{ch}": f"Lambda's measured clean null against C/N0: "
                               f"{null[ch]['role']} channel {ch}, PRN {null[ch]['prn']}" for ch in chans}  # fmt: skip
    what |= {f"headline.lambda_null.{k}": "Lambda's measured clean null against C/N0: the ghosts pooled"
             for k in null if k not in chans}  # fmt: skip
    return {"label": LABEL, "decides": S42_BESIDE_DECIDES,
            "source": {"path": S42_JSON.relative_to(REPO).as_posix(), "sha256": got},
            "values": {k: {"label": LABEL, "decides": S42_BESIDE_DECIDES, "what": w, "value": _at(doc, k)}
                       for k, w in what.items()}}  # fmt: skip


class UnitReader:
    """Each unit's windows, read once (with coherence when any caller needs it), and the time each took."""

    def __init__(self, run: er.E4Run, rule: LockRule = LOCK_RULE) -> None:
        self.run, self.rule = run, rule
        self.done: dict[str, UnitWindows] = {}
        self.sets: dict[str, dict[str, tuple[int, ...]]] = {}
        self.seconds: dict[str, float] = {}

    def __call__(self, u: er.E4Unit, coherence: bool) -> UnitWindows:
        hit = self.done.get(u.name)
        if hit is not None and (hit.coherent or not coherence):
            return hit
        t = time.perf_counter()
        targets = e4.iw_targets(u.onset_s, u.end_s, W_S)
        if targets.size == 0 or targets[0] != u.first_target_s:
            raise ValueError(f"{u.name}: no whole 2 s window from its first target {u.first_target_s} s")
        chans = (*u.ghost_ch, *(u.real_ch if coherence else ()))
        tracks = {ch: self.run.iw_series(u, ch) for ch in chans if u.channels[ch].present}
        series = {ch: block_series(tab) for ch, tab in tracks.items()}
        g0, n = u.first_target_s, int(targets.size)
        reals: tuple[int, ...] = ()
        if coherence:
            self.sets[u.name] = channel_sets(tracks, u.ghost_ch, g0, n, rule=self.rule)
            reals = self.sets[u.name]["stock"][len(u.ghost_ch) :]
        uw = unit_windows(series, u.ghost_ch, g0, n, reals=reals, coherence=coherence)
        self.seconds[u.name] = self.seconds.get(u.name, 0.0) + time.perf_counter() - t
        self.done[u.name] = uw
        return uw


def warmup_end_s(run: er.E4Run, u: er.E4Unit) -> float:
    """The end of the unit's warm-up on recording time, as `e4._times` gives it (the segment's start + warmup_s)."""
    return u.onset_s - float(run.spec["onset_s"]) + float(run.spec["warmup_s"])


def s42_span(run: er.E4Run, u: er.E4Unit) -> tuple[float, int]:
    """s42's span on a unit (beside the null; READINGS["clean_windows"]): the first window start at or after the
    warm-up on the grid through onset + 2 s (`window_origin`), and the whole windows from it to the unit's end."""
    g0 = window_origin(u.onset_s, u.first_target_s - u.onset_s, warmup_end_s(run, u), W_S)
    return g0, int(np.floor((u.end_s - g0) / W_S + 1e-9))


def s42_span_null(run: er.E4Run, cleans: Sequence[er.E4Unit]) -> dict[str, Any]:
    """Beside, deciding nothing: `NullCalibration.fit` on the same clean twins' ghost windows over s42's span."""
    lam = []
    spans = {}
    for u in cleans:
        g0, n = s42_span(run, u)
        spans[u.name] = {"g0_s": g0, "n_windows": n}
        series = {ch: block_series(run.iw_series(u, ch)) for ch in u.ghost_ch}
        uw = unit_windows(series, u.ghost_ch, g0, n, coherence=False)
        lam += [uw.lam[ch] for ch in u.ghost_ch]
    x = np.concatenate(lam)
    f = circ.NullCalibration.fit(x[np.isfinite(x)])
    return {"label": LABEL, "decides": "nothing", "span": "s42's: every whole window after the warm-up",
            "mean": f.mean, "var": f.var, "n_windows": f.n_windows, "units": spans}  # fmt: skip


def scored_cells(run: er.E4Run) -> tuple[dict[str, list[er.Cell]], dict[str, list[str]], list[dict[str, Any]]]:
    """Each side's scored cells (mode A, truth kept), the GROUPS cells not in the run, and those not scored."""
    scored: dict[str, list[er.Cell]] = {}
    absent: dict[str, list[str]] = {}
    unscored = []
    for side, refs in GROUPS.items():
        scored[side] = []
        for ref in refs:
            hits = [c for c in run.cells.values() if c.block == ref.block and c.cell == ref.name and c.mode == "A"]
            if not hits:
                absent.setdefault(side, []).append(f"{ref.block} {ref.name}")
            for c in hits:
                if c.truth_kept:
                    scored[side].append(c)
                else:
                    unscored.append({"side": side, "cell": c.key, "reason": "truth not kept (R-P3-2)",
                                       "lost_ghost_s_max": c.lost_ghost_s_max, "c1_rms_max_cyc": c.c1_rms_max_cyc})  # fmt: skip
    return scored, absent, unscored


def _ghosts(run: er.E4Run, cell: er.Cell, ref: CellRef) -> tuple[int, ...]:
    seg = run.segments[run.units[cell.units[0]].segment]
    return tuple(seg.ghost_ch[i] for i in ref.ghosts)


def _ref(side: str, cell: er.Cell) -> CellRef:
    return next(r for r in GROUPS[side] if r.block == cell.block and r.name == cell.cell)


def analyse(run: er.E4Run, *, n_boot: int | None = None) -> dict[str, Any]:
    """E5-cal on a verified E4-cal run (module docstring); every block carries the study label."""
    t_start = time.perf_counter()
    n_boot = N_BOOT if n_boot is None else n_boot
    s42_doc = s42_json()
    s42 = s42_null(s42_doc)
    read = UnitReader(run, stock_rule(str(run.spec.get("template", "1C"))))

    # the null and coh_high: the clean twins of realizations 1-5 in the main layout, their ghost windows
    cleans = run.select(block="clean", layout=NULL_LAYOUT, realizations=NULL_REALIZATIONS)
    if not cleans:
        raise ValueError(f"run {run.run_id} has no clean twin of realizations 1-5 in the main layout: no null")
    clean = Rows.concat([read(u, True).rows("clean", u.name, u.realization, u.ghost_ch) for u in cleans])
    lam0 = clean.lam[np.isfinite(clean.lam)]
    null = circ.NullCalibration.fit(lam0)
    ok0 = np.isfinite(clean.coh_d) & np.isfinite(clean.coh_m)
    thr = coh_threshold(clean.coh_d[ok0], clean.coh_m[ok0])

    # the ROC's cells and their ghost windows
    scored, absent, unscored = scored_cells(run)
    parts, real_parts = [], []
    classes: dict[str, str] = {}
    for side, cells in scored.items():
        for c in cells:
            chans = _ghosts(run, c, _ref(side, c))
            fam = run.units[c.units[0]].family
            if fam is None:
                raise ValueError(f"{c.key}: its unit {c.units[0]} records no family, so it has no true class")
            classes[c.key] = true_class(e4.family_kind(run.spec, fam))
            for name in c.units:
                u = run.units[name]
                uw = read(u, True)
                parts.append(uw.rows(c.key, u.name, u.realization, chans))
                real_parts.append(uw.rows(c.key, u.name, u.realization, [ch for ch in uw.channels
                                                                         if ch not in u.ghost_ch]))  # fmt: skip
    rows = Rows.concat(parts)
    sides = {side: [c.key for c in cells] for side, cells in scored.items()}
    # a side read on part of its cells: the cells it lacks (READINGS["partly_cut_side"])
    partial: dict[str, list[str]] = {}
    for side, refs in GROUPS.items():
        gone = [f"{r.block} {r.name}" for r in refs if not any(c.block == r.block and c.cell == r.name
                                                               for c in scored[side])]  # fmt: skip
        if scored[side] and gone:
            partial[side] = gone
    end = endpoint(rows, sides, n_boot=n_boot, seed=SEED, partial=partial)

    # the confusion table: the ROC's ghost windows, by true class; the real satellites beside, unscored
    reals = Rows.concat(real_parts)
    real_class = dict.fromkeys(np.unique(reals.cell).tolist(), "real satellites")
    sets: dict[str, dict[str, Any]] = {}
    for cells in scored.values():
        for c in cells:
            for name in c.units:
                u = run.units[name]
                twin = run.clean_twin(u)
                read(u, True)
                mine, theirs = read.sets[name], None
                if twin is not None:
                    read(twin, True)
                    theirs = read.sets[twin.name]
                sets[name] = {"set": list(mine["stock"]), "strict_set": list(mine["strict"]),
                              "undropped_set": list(mine["undropped"]),
                              "clean_twin": None if twin is None else twin.name,
                              "clean_set": None if theirs is None else list(theirs["stock"]),
                              "clean_strict_set": None if theirs is None else list(theirs["strict"]),
                              "differs": theirs is not None and mine["stock"] != theirs["stock"],
                              "strict_differs": theirs is not None and mine["strict"] != theirs["strict"]}  # fmt: skip
    table = {
        "label": LABEL,
        "decides": "nothing",
        "rows": "true class, on the ROC's ghost windows: additive = N60 and N50 (READINGS['additive_row'])",
        "band": _band_record(coherence_band(LOOP, W_S)),
        "threshold": thr,
        "significance": confusion(rows, classes, null, thr["coh_high"]),
        "fixed_0.5": confusion(rows, classes, null, circ.COH_HIGH),
        "real_satellites": {
            "label": LABEL,
            "decides": "nothing (descriptive, unscored; not in the ROC)",
            "significance": confusion(reals, real_class, null, thr["coh_high"]),
            "fixed_0.5": confusion(reals, real_class, null, circ.COH_HIGH),
        },
        "channel_sets": sets,
        "differs": sorted(n for n, s in sets.items() if s["differs"]),
        "strict_differs": sorted(n for n, s in sets.items() if s["strict_differs"]),
        "pull_in_alternative": pull_in_alternative(read.sets),
        "set_rule": READINGS["lock_flag"],
    }

    # beside: every additive cell's false-"phase" rate, and the clean null against s42's
    false_phase: dict[str, Any] = {}
    for key, c in sorted(run.cells.items()):
        u0 = run.units[c.units[0]]
        if u0.family is None or e4.family_kind(run.spec, u0.family) not in e4.ADDITIVE:
            continue
        lam = np.concatenate([read(run.units[n], False).lam[ch] for n in c.units for ch in c.scored_ghost_ch])
        lam = lam[np.isfinite(lam)]
        false_phase[key] = {"label": LABEL, "decides": "nothing", "block": c.block, "cell": c.cell,
                            "mode": c.mode, "layout": c.layout, "truth_kept": c.truth_kept,
                            "scored_ghost_ch": list(c.scored_ghost_ch),
                            "n_windows": int(lam.size), "lambda_mean": float(np.mean(lam)) if lam.size else None,
                            "rate": false_phase_rate(lam, null) if lam.size else None}  # fmt: skip
    se = math.sqrt(null.var / null.n_windows)
    on_s42 = s42_span_null(run, cleans)
    vs_s42 = {"label": LABEL, "decides": "nothing", "mean": null.mean, "se": se, "s42": s42,
              "difference": null.mean - s42["mean"],
              "z": (null.mean - s42["mean"]) / math.hypot(se, s42["se"])}  # fmt: skip

    secs = list(read.seconds.values())
    return {
        "label": run.label,
        **er.deviation_record(run),
        "decides": "whether Lambda stays in the method's claims (R-P3-7): the mean window AUC of the four pairs "
        "against 0.75",
        "run": {"run_id": run.run_id, "experiment": run.experiment, "dev": run.dev},
        "cells": {side: [c.key for c in cells] for side, cells in scored.items()},
        "cells_missing": absent,
        "not_scored": unscored,
        "null": {
            "label": LABEL,
            "units": [u.name for u in cleans],
            "mean": null.mean,
            "var": null.var,
            "sd": math.sqrt(null.var),
            "n_windows": null.n_windows,
            "fit": "uq.circularity.NullCalibration.fit (F16's empirical variance)",
        },
        "endpoint": end,
        "unit_level": unit_level(rows, sides),
        "confusion": table,
        "beside": {
            "label": LABEL,
            "decides": "nothing",
            "false_phase": false_phase,
            "lambda_null_vs_s42": vs_s42,
            "lambda_null_on_s42_span": on_s42,
            "s42_other_numbers": s42_beside(s42_doc),
            "limitations": list(LIMITATIONS),
        },
        "readings": READINGS,
        "timing": {
            "n_units": len(secs),
            "seconds_total": time.perf_counter() - t_start,
            "seconds_per_unit_median": float(np.median(secs)) if secs else None,
            "seconds_per_unit": read.seconds,
        },
    }


def _band_record(b: circ.Band) -> dict[str, Any]:
    return {"lo_hz": b.lo_hz, "hi_hz": b.hi_hz, "n_bins": b.n_bins, "floor_hz": COH_FLOOR_HZ,
            "rule": "R-P3-7 (fix round 1): uq.circularity.low_band with its bins below 4 Hz removed"}  # fmt: skip


def not_scored(run: er.FailedGates) -> dict[str, Any]:
    """A run whose gates failed: its gate record and the verdict, nothing scored."""
    return {"label": run.label, "verdict": f"not scored: {', '.join(run.failed)}", "failed_gates": list(run.failed),
            "gates": run.gates, "run": {"run_id": run.run_id, "experiment": run.experiment}}  # fmt: skip


def _sha256_as_loaded(path: Path, holds: Any) -> str:
    """The SHA-256 of the file's bytes, read once, refused unless they still hold what the loader parsed and verified
    (`holds(parsed)`): the loader does not expose the bytes it read, so these are bytes that parse to its record."""
    raw = path.read_bytes()
    if not holds(json.loads(raw)):
        raise er.RunRefused(f"{path}: {path.name} no longer holds what the loader read: it changed after the load")
    return hashlib.sha256(raw).hexdigest()


def provenance(run: er.E4Run | er.FailedGates) -> dict[str, Any]:
    """The run id, the SHA-256 of started.json, summary.json and s42's JSON, and the analysis code's commit.
    summary.json's is the loader's, of the bytes it parsed (a failed-gate run's: its bytes, holding the gates and label
    the loader returned); started.json's is of its bytes, holding the record the loader parsed (`E4Run.started`),
    with that record's canonical JSON hashed beside. No recorded hash anchors started.json (the loader checks its
    keys, types and values, and manifest.json repeats only started_utc and git_describe), so a rewrite that parses to
    the same record passes and changes started_json_sha256: started_parsed_sha256 is the identity of what was
    analysed."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True,
                          timeout=30).stdout.strip()  # fmt: skip
    started = _sha256_as_loaded(run.run_dir / "started.json", lambda d: d == run.started)
    if isinstance(run, er.E4Run):
        summary = run.summary_sha256
    else:
        summary = _sha256_as_loaded(run.run_dir / "summary.json",
                                    lambda d: d.get("gates") == run.gates and d.get("label") == run.label)  # fmt: skip
    return {"run_id": run.run_id, "experiment": run.experiment, "label": run.label, "started_json_sha256": started,
            "started_parsed_sha256": hashlib.sha256(canonical_json(run.started).encode()).hexdigest(),
            "summary_json_sha256": summary, "s42_json_sha256": s42_json()[0],
            "analysis": {"commit": head, "describe": git_describe(REPO), "dirty": is_dirty(REPO)}}  # fmt: skip


def main(run_dir: Path | None = None, *, allow_dev: bool = False) -> Path:
    """Read E4-cal's run through the loader (by default results/E4/<E4-cal's run id>) and write
    review/results/s41_e5_cal.json."""
    run_dir = results_root() / er.CAL_EXPERIMENT / er.e4_cal_run_id() if run_dir is None else Path(run_dir)
    run = er.load_run(run_dir, allow_dev=allow_dev)
    payload = not_scored(run) if isinstance(run, er.FailedGates) else analyse(run)
    return save(STUDY, payload, {"provenance": provenance(run)})


if __name__ == "__main__":
    main()
