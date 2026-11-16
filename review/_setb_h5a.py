"""H5a on set B: TDCP-RAIM weighted by P9 (IW) against C/N0 weighting (B1, B2, B3c).

The units (`units_read`) are main's CW and swept CW cells, the chirp, the slow and the pulsed blocks (mode A, truth
kept). A unit's epoch pairs (`unit_pairs`) are (t, t + Delta), Delta = 1 s, t every Delta from its first target through
IW's last whole window; each scored ghost gives a row y = lambda (e(t + Delta) - e(t)) from its own-track truth, with
zero line of sight and no clock term. The deciding test (`ghost_test`) alarms when sum_g y_g^2 / r_g(w) exceeds
chi2_d(1 - alpha), d = n_ghost, with no exclusion; r_g(w) is IW's P9 of the window holding t, or a baseline's
sigma^2(t) + sigma^2(t + Delta) from the reported C/N0. A pair is a fault (`is_fault`) with a slip on a scored ghost or
a ghost increment above 5 cm; FA counts alarms on fault-free pairs, MD the share of faults missed.

For each Bk, D1 = FA(IW) - FA(Bk) and D2 = FA(IW) - 0.5 FA(Bk) (`score_pairs`, alpha_FA = 1e-3, 95 % crossed-bootstrap
intervals stratified by block): Bk supports when D1's upper end is below 0, the point D2 <= 0 and MD(IW) - MD(Bk)'s
upper end is at most 0.02; falsifies when D2's lower end is above 0, and is set aside when MD(Bk) - MD(IW)'s lower end
is above 0.02. The comparators left are all needed (`_setb_decide.every_needed`); the quasi-Poisson clause (`clause_qp`)
is ANDed into the rule and ORed into the falsification. Beside: alpha_FA = 1e-2, the clean-twin ratio, and the full
TDCP-RAIM over ghost and real rows, real rows referenced to the clean twins ("not computed" without their geometry).
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from numpy.typing import NDArray
from scipy import special, stats

from gnssaudit.eval import raim as rm
from gnssaudit.eval.bootstrap import Crossed, block_windows
from gnssaudit.eval.dependence import tau_int_s
from gnssaudit.experiments import e4
from gnssaudit.experiments.admit import OBS_INTERVAL_S, OBS_K0
from gnssaudit.geometry import (
    OMEGA_E,
    WEEK_S,
    Ephemerides,
    KeplerEphemeris,
    ecef_to_geodetic,
    elev_azim_deg,
    geometric_range,
    sat_pos_clock,
)
from gnssaudit.io.rinex import gps_seconds, read_rinex_nav
from gnssaudit.io.schemas import OBS_EPOCH_SAT, build
from gnssaudit.paths import data_root
from gnssaudit.signals import C_M_S, wavelength_m
from gnssaudit.truth.route_d import receiver_clock_s
from gnssaudit.truth.rxtime import TwinClock
from gnssaudit.truth.twin import _slips_on_grid
from gnssaudit.uq import baselines as bl
from gnssaudit.uq.p9 import p9_windows
from gnssaudit.uq.prompts import block_series
from review import _e4_models as em
from review import _e4_run as er
from review import _setb_decide as dec
from review import _setb_fa_clause as fa
from review import _setb_frozen as fz
from review import _setb_stats as st
from review._setb_h3_score import b1_record

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

COMPARATORS = ("B1", "B2", "B3c")  # C/N0 weighting, an intersection-union test
WEIGHTINGS = ("IW", *COMPARATORS)
B1_ABSENT = ("C_i is not finite, so B1 has no valid variance anywhere and leaves the weightings present (s40's rule): "
             "the pairs are those valid for IW, B2 and B3c, and B1's comparison fails for IW at p = 1, so H5a cannot "
             "be supported; the clause, B2 and B3c can still falsify it (docs/15 §4.5 item 51)")  # fmt: skip
LAG_S = 1.0  # Delta, the epoch pair's lag (P9's)
ALERT_LIMIT_M = 0.05  # the alert limit: a ghost increment above it is a fault
ALPHA_FA = fa.ALPHA_FA  # decides
ALPHA_BESIDE = 1e-2  # reported beside
R_FA_BOUND = 1.0  # R_FA's rule, read beside: the 95 % upper end below 1 ...
R_FA_POINT = 0.5  # ... and the point at most 0.5 support it,
R_FA_FALSIFIED = 0.5  # the 95 % lower end above 0.5 falsifies it; the decision reads it on D1 and D2
MD_MARGIN = 0.02  # MD(IW) - MD(Bk): the 95 % upper end at most 0.02; MD(Bk) - MD(IW)'s lower end above it: set aside
SLIP_CYC = 0.5  # a Costas loop's slip on C/A (experiments.e0b.SLIP_CYC["1C"])
TAU_LOOP_S = 0.03  # the slip rule's transient constant, as E0b passes it
SHIFT_M = 5.0
SHIFTS = ("E+5", "E-5", "N+5", "N-5", "U+5", "U-5")  # the position moved by 5 m, beside
GROSS_M = 1.0  # a clean twin's referenced real residual this large about its pair's median, at its median pair, fails
REF_HALF_S = 5.0  # the reference's +-5 s moving mean of the clean twins' increments
REF_TOL_S = 1e-6  # the window's ends against the 20 ms epochs' rounding
GAP_SPACINGS = 1.5  # sdr.lock's: a tracking-record gap above this many median spacings starts a new arc
ELEV_BINS = (0.0, 10.0, 15.0, 20.0, 30.0, 45.0, 90.0)  # the clean twins' residual RMS by elevation, degrees
READ = ("cw", "swept_cw", "chirp", "slow", "slow_cw_0p1", "pulsed_noise", "pulsed_cw")  # R_FA's classes, controls
ADMISSION_SPEC = "experiments/admit-fgi-jt2023-JT23_16.1.1-B.yaml"  # segment B's sky: nav file and day
REPO = Path(__file__).resolve().parents[1]
REAL_LABEL = "the frozen IW configuration with its amplitude step off on real channels (docs/15 §4.5 item 11)"
REALIZATION_BASE = 1000  # a realization's label in a pooled design: stratum index * 1000 + realization
LAMBDA_M = em.LAMBDA_M
T_S = em.T_S
DOCS = {
    "rule": "docs/15 §2.7 and §2.9 (H5a); §4.5 items 5, 6, 13, 27, 38, 40, 42, 45, 46, 49, 50 and 51",
    "d_rule": "docs/15 §4.5 item 42 (R_FA's rule read on D1 and D2), K by items 45 and 46",
    "clause": "docs/15 §2.7, the false-alarm clause re-ruled; §4.5 item 14 (the faults), item 32 (the pairs it "
    "counts), item 38 (its d) and item 41 (its p)",
    "qp": "docs/15 §4.5 item 41 (the clause's Poisson p, phi and the blocks' counts, beside)",
    "slip_only": "docs/15 §4.5 item 32 (the clause over the pairs without a slip, beside)",
    "ratio": "docs/15 §4.5 item 42 (R_FA's point and interval, beside)",
    "empty": "docs/15 §4.5 item 50 (a replicate on which MD or R_FA is 0/0, no pair it reads weighed, is left out of "
    "its interval and counted, left_out, with item 5's reading as it stood, item5_p = 1; D1 and D2 are sums and leave "
    "none out)",
    "equal_md": "docs/15 §4.5 item 40 (MD(Bk) - MD(IW): a lower end above 0.02 sets Bk aside)",
    "md_matched": "docs/15 §4.5 item 40 (each comparator's false alarms at the threshold matching IW's MD, beside)",
    "full": "docs/15 §4.5 item 39 (the full TDCP-RAIM over ghost and real rows, referenced to the clean twins, beside)",
    "whole": "docs/15 §4.5 item 48 (a pair whose +-5 s reference window is not whole inside the record is dropped from "
    "the full reading, and counted)",
    "alpha": "docs/15 §2.7 (alpha_FA = 1e-2 reported beside, N-5)",
    "clean": "docs/15 §2.7 (the clean-twin ratio, beside since I-5)",
    "exact": "docs/15 §2.7 (the clause's null of exact calibration, beside)",
    "shifts": "docs/15 §4.5 items 11 and 39 (the position moved by +-5 m, beside)",
    "gate": "docs/15 §4.5 item 12 (P9's gated windows, beside)",
    "route_b": "docs/15 §2.7 (faults on real satellites: Route B, exploratory) and §4.5 item 14",
}


class GeometryRefused(ValueError):
    """The real satellites' geometry or phase cannot be built from the unit's observables, or the clean twins'
    referenced rows are gross: the full reading beside is then not computed."""


# ------------------------------------------------------------------------------------------------- the units
def read_families(frozen: fz.Frozen) -> dict[str, frozenset[str]]:
    """Each block -> the families R_FA reads there, among those the frozen manifest holds."""
    out: dict[str, set[str]] = defaultdict(set)
    for table in (fz.SETB_CLASSES, fz.SETB_CONTROLS):
        for name, (block, _) in table.items():
            if name in READ and name in frozen.families:
                out[block].update(frozen.families[name])
    return {b: frozenset(f) for b, f in out.items()}


def reads(block: str, family: str | None, mode: str, frozen: fz.Frozen) -> bool:
    """Whether R_FA reads a unit of this block, family and mode (clean twins have no family)."""
    return mode == "A" and family is not None and family in read_families(frozen).get(block, frozenset())


def units_read(run: er.E4Run, frozen: fz.Frozen) -> tuple[list[er.E4Unit], dict[str, Any]]:
    """The jammed units R_FA reads, and the record: how many, and the cells left out for their truth."""
    named = [u for u in run.units.values() if not u.is_clean and reads(u.block, u.family, u.mode, frozen)]
    kept = [u for u in named if run.truth_kept(u)]
    lost = sorted({str(u.cell_key) for u in named if not run.truth_kept(u)})
    kept.sort(key=lambda u: (u.block, u.cell or "", u.layout, u.realization))
    read_names = {u.name for u in named}
    others = Counter(u.block for u in run.units.values() if not u.is_clean and u.name not in read_names)
    return kept, {
        "read": len(kept), "left_out": {"units": len(named) - len(kept), "cells": lost},
        "families": {b: sorted(f) for b, f in sorted(read_families(frozen).items())},
        "not_read": dict(sorted(others.items())), "absent": dict(frozen.absent),
        "docs15": "docs/15 §4.5 item 9",
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------- the ghosts
@dataclass(frozen=True, eq=False)
class GhostSeries:
    """One scored ghost's own-track truth: every record's time, error (cycles), arc and C/N0 (dB-Hz, the dump's), where
    the truth holds (`ok`: valid, settled, finite, before any ambiguous step) and its slip times."""

    ch: int
    t: FloatArray
    e_cyc: FloatArray
    ok: BoolArray
    arc: IntArray
    cn0: FloatArray
    slips: FloatArray
    ambiguous_from_s: float | None


@dataclass(frozen=True)
class GhostPair:
    """A ghost's row over one pair: its records' times, y = lambda (e_b - e_a) (m), a slip between them, C/N0 at both."""

    ch: int
    t_a: float
    t_b: float
    y_m: float
    slip: bool
    cn0: tuple[float, float]


def ghost_series(truth: pa.Table, cn0: FloatArray, *, ch: int, name: str) -> GhostSeries:
    """The ghost's series, its slips found by truth.twin's slip rule on the records where the truth holds."""
    t = em._floats(truth, "t_rx_s")
    e = em._floats(truth, "e_cyc")
    ok = em.settled(truth).copy()
    idx = np.flatnonzero(ok)
    ev: dict[str, list[object]] = defaultdict(list)
    excluded: dict[tuple[str, str, int, str], list[float]] = defaultdict(list)
    ambiguous = None
    if idx.size >= 2:
        key = (str(truth.column("sys")[0].as_py()), int(truth.column("prn")[0].as_py()),
               str(truth.column("signal")[0].as_py()))  # fmt: skip
        _, _, _, keep = _slips_on_grid(t[idx], e[idx], SLIP_CYC, TAU_LOOP_S, key, name, ev, excluded)
        if not keep.all():
            ambiguous = float(t[idx][~keep].min())
        ok[idx[~keep]] = False
    arc = np.asarray(truth.column("arc_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    return GhostSeries(ch=ch, t=t, e_cyc=e, ok=ok, arc=arc, cn0=np.asarray(cn0, dtype=np.float64),
                       slips=np.asarray(ev["t"], dtype=np.float64),
                       ambiguous_from_s=ambiguous)  # fmt: skip


def nearest(t: FloatArray, want: FloatArray, tol: float) -> tuple[IntArray, BoolArray]:
    """For each wanted time, the index of the nearest of the sorted times t and whether it lies within tol."""
    t, want = np.asarray(t, dtype=np.float64), np.asarray(want, dtype=np.float64)
    if t.size == 0:
        return np.zeros(want.size, dtype=np.int64), np.zeros(want.size, dtype=bool)
    hi = np.clip(np.searchsorted(t, want), 0, t.size - 1)
    lo = np.clip(hi - 1, 0, t.size - 1)
    idx = np.where(np.abs(t[lo] - want) <= np.abs(t[hi] - want), lo, hi).astype(np.int64)
    with np.errstate(invalid="ignore"):
        ok = np.abs(t[idx] - want) <= tol
    return idx, np.asarray(ok, dtype=bool)


def ghost_pair(g: GhostSeries, tau: float) -> GhostPair | str:
    """The ghost's row over (tau, tau + Delta) at its records (within T / 2, 1 000 records apart), or why there is none."""
    (i,), (ok,) = nearest(g.t, np.array([tau]), T_S / 2)
    if not ok:
        return "a scored ghost has no record at t"
    j = int(i) + round(LAG_S / T_S)
    if j >= g.t.size or abs(g.t[j] - g.t[i] - LAG_S) > T_S / 2:
        return "a scored ghost has no record at t + Delta"
    if not (g.ok[i : j + 1].all() and g.arc[i] == g.arc[j]):
        return "a scored ghost's truth does not hold over the pair"
    slip = bool(np.any((g.slips > g.t[i]) & (g.slips <= g.t[j])))
    return GhostPair(ch=g.ch, t_a=float(g.t[i]), t_b=float(g.t[j]), y_m=float(LAMBDA_M * (g.e_cyc[j] - g.e_cyc[i])),
                     slip=slip, cn0=(float(g.cn0[i]), float(g.cn0[j])))  # fmt: skip


def is_fault(p: GhostPair) -> bool:
    """A fault: a slip on the ghost in the pair, or its increment above the alert limit."""
    return p.slip or abs(p.y_m) > ALERT_LIMIT_M


def pair_rows(*, ghosts: Sequence[tuple[int, float, float]],
              reals: Sequence[tuple[int, float, FloatArray, float]]) -> rm.Rows:  # fmt: skip
    """One pair's rows (`eval.raim.Rows`): ghosts as (id, y, r) with zero line of sight and no clock term, real
    satellites as (id, y, line of sight, r)."""
    n = len(ghosts) + len(reals)
    los = np.zeros((n, 3))
    for i, (_, _, e, _) in enumerate(reals):
        los[len(ghosts) + i] = e
    return rm.Rows(
        y_m=np.array([g[1] for g in ghosts] + [r[1] for r in reals], dtype=np.float64), los=los,
        clock=np.array([0.0] * len(ghosts) + [1.0] * len(reals)),
        r_m2=np.array([g[2] for g in ghosts] + [r[3] for r in reals], dtype=np.float64),
        sat=np.array([g[0] for g in ghosts] + [r[0] for r in reals], dtype=np.int64),
    )  # fmt: skip


def ghost_test(rows: rm.Rows, alpha: float) -> tuple[float, int, bool]:
    """The deciding test on a pair's ghost rows: T = sum y^2 / r over the scored ghosts, d = n_ghost, and the alarm
    at T > chi2_d(1 - alpha) (`eval.raim`'s T and threshold; no exclusion)."""
    if rows.y_m.size == 0 or np.any(rows.los != 0.0) or np.any(rows.clock != 0.0):
        raise ValueError(
            "the deciding test reads ghost rows only: zero line of sight and no clock term, one row or more"
        )
    t = float(np.sum(rows.y_m**2 / rows.r_m2))
    d = int(rows.y_m.size)
    return t, d, bool(t > stats.chi2.isf(alpha, d))


# ------------------------------------------------------------------------------------------------- the sky
@dataclass(frozen=True, eq=False)
class Real:
    """A real satellite at the wanted times: its observables epoch's recording time (NaN without one), carrier phase
    (cycles), geometric term rho - c dt_sat (m), unit line of sight (n x 3) and elevation, and where all are valid."""

    prn: int
    lam_m: float
    t_s: FloatArray
    cp_cyc: FloatArray
    geo_m: FloatArray
    los: FloatArray
    elev_deg: FloatArray
    valid: BoolArray


class Sky(Protocol):
    """Where the real satellites' geometry comes from: segment B's broadcast orbits (`Broadcast`), or a test's."""

    def position(self, run: er.E4Run) -> tuple[FloatArray, dict[str, Any]]: ...

    def real(self, run: er.E4Run, u: er.E4Unit, position_ecef: FloatArray, t_s: FloatArray) -> Mapping[int, Real]: ...

    def phases(self, run: er.E4Run, u: er.E4Unit) -> Mapping[int, Phase]: ...


def elevation_deg(rx_ecef: FloatArray, sat_ecef: FloatArray) -> float:
    return float(elev_azim_deg(rx_ecef, sat_ecef)[0])


def shift_vectors(position_ecef: FloatArray) -> dict[str, FloatArray]:
    """The six +-5 m moves east, north and up at the position, in ECEF."""
    lat, lon, _ = ecef_to_geodetic(np.asarray(position_ecef, dtype=np.float64))
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    axes = {
        "E": np.array([-so, co, 0.0]),
        "N": np.array([-sl * co, -sl * so, cl]),
        "U": np.array([cl * co, cl * so, sl]),
    }
    return {s: (1.0 if s[1] == "+" else -1.0) * SHIFT_M * axes[s[0]] for s in SHIFTS}


def epoch_recording_time(*, n_rows: int, n_ch: int, clock: TwinClock) -> FloatArray:
    """The recording time of each observables row (rows in the dump's order, n_ch per epoch): epoch i sits at the
    twin's sample (i + 1) x step, step = fs / decim x 20 ms (`experiments.admit`'s sample-counter clock)."""
    if n_ch < 1 or n_rows % n_ch:
        raise GeometryRefused(f"{n_rows} observables rows are not whole epochs of {n_ch} channels")
    step = round(clock.fs_native_hz / clock.decim * OBS_INTERVAL_S)
    return clock.file_time((np.arange(n_rows, dtype=np.int64) // n_ch + OBS_K0) * step)


def _seen(rec: KeplerEphemeris, rx_ecef: FloatArray, t_rx_s: float) -> tuple[float, float, FloatArray]:
    """`geometry.geometric_range`'s range and satellite clock at receive time t, and the satellite's position in the
    receive-time frame (the Sagnac rotation of its transmit-time position), for the line of sight."""
    rho, clock = geometric_range(rec, rx_ecef, t_rx_s)
    tau = rho / C_M_S
    pos, _ = sat_pos_clock(rec, t_rx_s - tau)
    th = OMEGA_E * tau
    rot = np.array([pos[0] * math.cos(th) + pos[1] * math.sin(th), -pos[0] * math.sin(th) + pos[1] * math.cos(th),
                    pos[2]])  # fmt: skip
    return rho, clock, rot


def spp_epoch(t_gps_s: float, sats: Sequence[tuple[str, int]], pr_m: FloatArray, eph: Ephemerides,
              x0: FloatArray | None = None) -> tuple[FloatArray, float]:  # fmt: skip
    """One epoch's single-point solution: position (ECEF, m) and receiver clock (s) from its pseudoranges, by
    Gauss-Newton from x0 (the Earth's centre by default), the geometry at the tag less the clock. A satellite without
    a healthy broadcast record at the epoch makes the SPP refuse (`GeometryRefused`), so the full reading is "not
    computed" with that reason and the decision goes on."""
    x = np.zeros(3) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    cb = 0.0
    use = [(s, float(p)) for s, p in zip(sats, pr_m, strict=True) if math.isfinite(float(p))]
    if len(use) < 4:
        raise GeometryRefused(f"an SPP epoch needs four pseudoranges, got {len(use)}")
    for _ in range(30):
        h, v = [], []
        for (sys, prn), p in use:
            t = t_gps_s - cb / C_M_S
            try:
                rec = eph.select(sys, prn, t)
            except KeyError as err:
                why = err.args[0] if err.args else repr(err)
                raise GeometryRefused(f"an SPP epoch has no broadcast record: {why}") from err
            rho, clk, sat = _seen(rec, x, t)
            e = (sat - x) / np.linalg.norm(sat - x)
            h.append([-e[0], -e[1], -e[2], 1.0])
            v.append(p - (rho + cb - C_M_S * clk))
        dx = np.linalg.lstsq(np.array(h), np.array(v), rcond=None)[0]
        x, cb = x + dx[:3], cb + float(dx[3])
        if float(np.linalg.norm(dx)) < 1e-6:
            break
    else:
        raise GeometryRefused("an SPP epoch did not converge")
    return x, cb / C_M_S


def broadcast_real(obs: pa.Table, t_rec: FloatArray, t_s: FloatArray, *, eph: Ephemerides, week_start_s: float,
                   day_start_s: float, position_ecef: FloatArray,
                   channels: Mapping[int, tuple[str, str, int]]) -> dict[int, Real]:  # fmt: skip
    """Each channel's Real at the wanted recording times t_s, from an observables dump (rows in file order, the recording
    time of each row t_rec) and the broadcast orbits: the epoch nearest each wanted time (within half the 20 ms
    interval), GPS time week_start + TOW (refused outside the day), the receiver clock from the epoch's pseudoranges at
    the position (`truth.route_d.receiver_clock_s`), and the geometry at the tag less that clock."""
    t_rec = np.asarray(t_rec, dtype=np.float64)
    n_ch = int(np.count_nonzero(t_rec == t_rec[0])) if t_rec.size else 0
    if n_ch < 1 or t_rec.size % n_ch or not np.all(t_rec.reshape(-1, n_ch) == t_rec[::n_ch, None]):
        raise GeometryRefused("the observables rows are not whole epochs on the recording's time")
    t_ep = t_rec[::n_ch]
    ep, ok = nearest(t_ep, t_s, OBS_INTERVAL_S / 2)
    tow = obs.column("t_gps_s").to_numpy(zero_copy_only=False).astype(np.float64)
    t_gps = week_start_s + tow
    valid_row = obs.column("valid").to_numpy(zero_copy_only=False).astype(bool) & np.isfinite(tow)
    if valid_row.any() and not np.all((t_gps[valid_row] >= day_start_s) & (t_gps[valid_row] < day_start_s + 86_400.0)):
        raise GeometryRefused("the observables' receiver time (TOW) does not put them in the admission spec's day")
    prn_col = obs.column("prn").to_numpy(zero_copy_only=False).astype(np.int64)
    pr = obs.column("pr_m").to_numpy(zero_copy_only=False).astype(np.float64)
    cp = obs.column("cp_cyc").to_numpy(zero_copy_only=False).astype(np.float64)
    sys_col = obs.column("sys").to_pylist()
    rows = np.unique((ep[ok][:, None] * n_ch + np.arange(n_ch)[None, :]).ravel())
    clock = receiver_clock_s(t_gps[rows], [sys_col[i] for i in rows], prn_col[rows].astype(np.int16), pr[rows], eph,
                             np.asarray(position_ecef, dtype=np.float64))  # fmt: skip
    out: dict[int, Real] = {}
    for ch, (sys, sig, prn) in sorted(channels.items()):
        n = t_s.size
        cols = {"t": np.full(n, np.nan), "cp": np.full(n, np.nan), "geo": np.full(n, np.nan),
                "el": np.full(n, np.nan)}  # fmt: skip
        los = np.zeros((n, 3))
        good = np.zeros(n, dtype=bool)
        for i in np.flatnonzero(ok):
            r = int(ep[i]) * n_ch + ch
            if not (valid_row[r] and math.isfinite(cp[r])):
                continue
            if prn_col[r] != prn:
                raise GeometryRefused(f"channel {ch} reports PRN {prn_col[r]} at an epoch, assigned PRN {prn}")
            b = clock.get(round(float(t_gps[r]), 6))
            if b is None:
                continue
            try:
                rec = eph.select(sys, prn, float(t_gps[r]) - b)
            except KeyError:
                continue
            rho, clk, sat = _seen(rec, np.asarray(position_ecef, dtype=np.float64), float(t_gps[r]) - b)
            d = sat - position_ecef
            cols["t"][i], cols["cp"][i], cols["geo"][i] = t_ep[ep[i]], cp[r], rho - C_M_S * clk
            los[i] = d / np.linalg.norm(d)
            cols["el"][i] = elevation_deg(np.asarray(position_ecef, dtype=np.float64), sat)
            good[i] = True
        out[ch] = Real(prn=prn, lam_m=wavelength_m(sys, sig), t_s=cols["t"], cp_cyc=cols["cp"], geo_m=cols["geo"],
                       los=los, elev_deg=cols["el"], valid=good)  # fmt: skip
    return out


def unit_obs(u: er.E4Unit) -> pa.Table:
    """The unit's observables (obs.parquet), only if the loader verified it."""
    if "obs.parquet" not in u.files:
        raise GeometryRefused(f"{u.name}: obs.parquet is not among the unit's verified files")
    return pq.read_table(u.dir / "obs.parquet")


def segment_b_nav() -> tuple[str, float]:
    """The broadcast navigation file (relative to the data root) and the GPS second at 0 h of the day, from segment B's
    admission spec. Nothing under the data root is opened here."""
    spec = yaml.safe_load((REPO / ADMISSION_SPEC).read_text())
    y, m, d = (int(x) for x in str(spec["sky"]["day"]).split("-"))
    return str(spec["sky"]["nav"]), gps_seconds(y, m, d, 0, 0, 0.0)


class Broadcast:
    """Segment B's sky from its broadcast orbits and the day of its admission spec. Production only: the tests use
    synthetic orbits.

    The observables epochs sit on the twin's sample counter (`epoch_recording_time`); GPS time is the receiver's TOW in
    the day's week; the receiver clock comes from the pseudoranges at the known position (`truth.route_d`), and the
    geometry is taken at the tag less that clock. The static position is the mean of single-epoch SPP solutions
    (`spp_epoch`) over set B's clean twins. Every row read checks its PRN against the channel's."""

    def __init__(self, eph: Ephemerides, day_start_s: float, record: Mapping[str, Any]) -> None:
        self.eph, self.day_start_s, self.record = eph, day_start_s, dict(record)
        self.week_start_s = math.floor(day_start_s / WEEK_S) * WEEK_S

    @classmethod
    def segment_b(cls) -> Broadcast:
        """The admission spec's navigation file, read as it lies under the data root: its content is not checked against
        a hash here, since the admission only hashes it into its own manifest and the reading it feeds decides
        nothing."""
        nav, day = segment_b_nav()
        try:
            eph, skipped = read_rinex_nav(data_root() / nav)
        except OSError as e:
            raise GeometryRefused(f"segment B's broadcast orbits cannot be read ({nav}): {e}") from e
        return cls(eph, day, {"nav": nav, "day_start_gps_s": day, "skipped": dict(skipped),
                              "source": ADMISSION_SPEC})  # fmt: skip

    def _epochs(self, run: er.E4Run, u: er.E4Unit) -> tuple[pa.Table, FloatArray]:
        obs = unit_obs(u)
        n_ch = len(run.segments[u.segment].channels)
        return obs, epoch_recording_time(n_rows=obs.num_rows, n_ch=n_ch, clock=TwinClock(**u.record["clock"]))

    def position(self, run: er.E4Run) -> tuple[FloatArray, dict[str, Any]]:
        """The mean of the SPP solutions of set B's clean twins, every Delta from each twin's first target."""
        sols, used = [], []
        x0: FloatArray | None = None
        for u in run.select(block="clean"):
            obs, t_rec = self._epochs(run, u)
            n_ch = len(run.segments[u.segment].channels)
            tow = obs.column("t_gps_s").to_numpy(zero_copy_only=False).astype(np.float64)
            pr = obs.column("pr_m").to_numpy(zero_copy_only=False).astype(np.float64)
            valid = obs.column("valid").to_numpy(zero_copy_only=False).astype(bool)
            seg = run.segments[u.segment]
            reals = [ch for ch in u.real_ch if u.channels[ch].present]
            t_ep = t_rec[::n_ch]
            want = np.arange(u.first_target_s, u.end_s, LAG_S)
            ep, ok = nearest(t_ep, want, OBS_INTERVAL_S / 2)
            prn_col = obs.column("prn").to_numpy(zero_copy_only=False).astype(np.int64)
            for e in ep[ok]:
                rows = [int(e) * n_ch + ch for ch in reals if valid[int(e) * n_ch + ch]]
                for r in rows:  # the row's PRN must be the channel's, as broadcast_real checks it
                    if prn_col[r] != seg.channels[r % n_ch][2]:
                        raise GeometryRefused(f"{u.name}: channel {r % n_ch} reports PRN {prn_col[r]} at an epoch, "
                                              f"assigned PRN {seg.channels[r % n_ch][2]}")  # fmt: skip
                if len(rows) < 4:
                    continue
                t_gps = self.week_start_s + float(tow[rows[0]])
                if not self.day_start_s <= t_gps < self.day_start_s + 86_400.0:
                    raise GeometryRefused(f"{u.name}: its receiver time is not in the admission spec's day")
                x, _ = spp_epoch(t_gps, [(seg.channels[r % n_ch][0], seg.channels[r % n_ch][2]) for r in rows],
                                 pr[rows], self.eph, x0)  # fmt: skip
                x0 = x
                sols.append(x)
            used.append(u.name)
        if not sols:
            raise GeometryRefused("no clean twin gives an SPP epoch: no static position")
        arr = np.array(sols)
        return arr.mean(axis=0), {**self.record, "spp_epochs": len(sols), "clean_twins": used,
                                  "sd_m": arr.std(axis=0, ddof=1).tolist() if len(sols) > 1 else None,
                                  "docs15": "docs/15 §4.5 item 11"}  # fmt: skip

    def real(self, run: er.E4Run, u: er.E4Unit, position_ecef: FloatArray, t_s: FloatArray) -> dict[int, Real]:
        obs, t_rec = self._epochs(run, u)
        seg = run.segments[u.segment]
        channels = {ch: seg.channels[ch] for ch in u.real_ch if u.channels[ch].present}
        return broadcast_real(obs, t_rec, t_s, eph=self.eph, week_start_s=self.week_start_s,
                              day_start_s=self.day_start_s, position_ecef=position_ecef, channels=channels)  # fmt: skip

    def phases(self, run: er.E4Run, u: er.E4Unit) -> dict[int, Phase]:
        """Each present real channel's phase at every observables epoch, on recording time, its PRN checked at every
        valid row."""
        obs, t_rec = self._epochs(run, u)
        seg = run.segments[u.segment]
        n_ch = len(seg.channels)
        prn_col = obs.column("prn").to_numpy(zero_copy_only=False).astype(np.int64)
        cp = obs.column("cp_cyc").to_numpy(zero_copy_only=False).astype(np.float64)
        valid = obs.column("valid").to_numpy(zero_copy_only=False).astype(bool) & np.isfinite(cp)
        out = {}
        for ch in u.real_ch:
            if not u.channels[ch].present:
                continue
            sys, sig, prn = seg.channels[ch]
            wrong = valid[ch::n_ch] & (prn_col[ch::n_ch] != prn)
            if wrong.any():
                raise GeometryRefused(f"{u.name}: channel {ch} reports PRN {prn_col[ch::n_ch][wrong][0]} at an "
                                      f"epoch, assigned PRN {prn}")  # fmt: skip
            out[ch] = Phase(prn=int(prn), lam_m=wavelength_m(sys, sig), t_s=t_rec[ch::n_ch], cp_cyc=cp[ch::n_ch],
                            valid=valid[ch::n_ch])  # fmt: skip
        return out


# ------------------------------------------------------------------------------------------------- the reference
@dataclass(frozen=True, eq=False)
class Phase:
    """A real channel's carrier phase at every observables epoch of a unit, on recording time: its PRN, wavelength,
    epoch times (s), phase (cycles) and where the phase is valid."""

    prn: int
    lam_m: float
    t_s: FloatArray
    cp_cyc: FloatArray
    valid: BoolArray


NO_INCREMENT = "the channel has no observables epoch Delta after t"
NOT_VALID = "the channel is not valid at every observables epoch between the pair's ends"
NOT_ONE_ARC = "the channel's tracking records are not on one arc between the pair's ends"
INC_REASONS = ("", NO_INCREMENT, NOT_VALID, NOT_ONE_ARC)
NO_TWIN = "no clean twin covers the window on one arc"
NO_EPOCH = "the channel has no observables epoch at t"
NO_GEOMETRY = "the real satellite has no valid geometry at both ends"
NO_VARIANCE = "the real satellite has no valid variance in every weighting"


@dataclass(frozen=True, eq=False)
class Increments:
    """A channel's 1 s carrier increments x = lambda (Phi(t_i + Delta) - Phi(t_i)) (m, NaN where not kept) from every
    observables epoch t_i, each epoch's tracking arc (-1 off every arc) and why each increment is not kept (an index
    into INC_REASONS, 0 when kept)."""

    prn: int
    t_s: FloatArray
    x_m: FloatArray
    arc: IntArray
    why: NDArray[np.int8]


def track_arcs(track: pa.Table) -> tuple[FloatArray, IntArray]:
    """The tracking records' times, sorted, and each one's arc: a new arc at a record gap above 1.5 median spacings or
    at a change of PRN, the tracking episodes of `sdr.lock` (GAP_SPACINGS)."""
    t = track.column("t_rx_s").to_numpy(zero_copy_only=False).astype(np.float64)
    prn = track.column("prn").to_numpy(zero_copy_only=False).astype(np.int64)
    order = np.argsort(t, kind="stable")
    t, prn = t[order], prn[order]
    if t.size == 0:
        return t, np.zeros(0, dtype=np.int64)
    d = np.diff(t)
    spacing = float(np.median(d)) if d.size else 0.0
    new = np.r_[False, (d > GAP_SPACINGS * spacing) | (prn[1:] != prn[:-1])]
    return t, np.cumsum(new).astype(np.int64)


def epoch_arcs(t_s: FloatArray, track_t: FloatArray, track_arc: IntArray) -> IntArray:
    """Each observables epoch's arc: the arc of the tracking record nearest it, within one record (T); -1 without."""
    idx, ok = nearest(track_t, np.asarray(t_s, dtype=np.float64), T_S)
    return np.where(ok, np.asarray(track_arc, dtype=np.int64)[idx] if track_arc.size else -1, -1).astype(np.int64)


def increments(ph: Phase, arc: IntArray) -> Increments:
    """The channel's 1 s increments, each kept only with an epoch Delta later (within 10 ms), the channel valid at
    every epoch between its ends and those epochs on one arc."""
    t = np.asarray(ph.t_s, dtype=np.float64)
    cp = np.asarray(ph.cp_cyc, dtype=np.float64)
    arc = np.asarray(arc, dtype=np.int64)
    n = t.size
    i = np.arange(n)
    ok = np.asarray(ph.valid, dtype=bool) & np.isfinite(cp) & np.isfinite(t)
    j, has = nearest(t, t + LAG_S, OBS_INTERVAL_S / 2)
    has &= j > i
    jj = np.where(has, j, i)
    bad = np.r_[0, np.cumsum(~ok)]
    change = np.r_[0, np.cumsum(arc[1:] != arc[:-1])]
    invalid = (bad[jj + 1] - bad[i]) > 0
    broken = ((change[jj] - change[i]) > 0) | (arc < 0)
    why = np.where(~has, 1, np.where(invalid, 2, np.where(broken, 3, 0))).astype(np.int8)
    x = np.where(why == 0, ph.lam_m * (cp[jj] - cp[i]), np.nan)
    return Increments(prn=int(ph.prn), t_s=t, x_m=x, arc=arc, why=why)


class Reference:
    """The reference for each real channel: the mean over the clean twins covering the window of their 1 s increments at
    every observables epoch whose increment starts within +-5 s of the pair's start (so centred on the pair; one-sided
    at the record's ends, the last increment ending at the record's last epoch). A twin covers the window when every
    increment in it is kept and all lie on one arc. The twins must track the same PRN on a channel. The full reading
    drops the pairs whose window is not whole inside the record (`whole`), so no pair it reads takes a one-sided
    window."""

    def __init__(self, twins: Mapping[str, Mapping[int, Increments]]) -> None:
        prn: dict[int, int] = {}
        for name, chans in sorted(twins.items()):
            for ch, inc in sorted(chans.items()):
                if prn.setdefault(ch, inc.prn) != inc.prn:
                    raise GeometryRefused(
                        f"the clean twins' channel {ch} tracks PRN {prn[ch]} and PRN {inc.prn} ({name}): no reference"
                    )
        self.prn = prn
        self.twins = sorted(twins)
        self._of: dict[int, list[tuple[Increments, float]]] = defaultdict(list)
        for _, chans in sorted(twins.items()):
            for ch, inc in sorted(chans.items()):
                starts = np.flatnonzero(inc.why != 1)
                if starts.size:
                    self._of[ch].append((inc, float(inc.t_s[starts[-1]])))
        spans = [(float(inc.t_s[0]), t_last) for held in self._of.values() for inc, t_last in held]
        self.record: tuple[float, float] | None = (
            (max(a for a, _ in spans), min(b for _, b in spans)) if spans else None
        )  # the record the window must lie inside: from the first observables epoch to the last increment's start

    def whole(self, tau: float) -> bool:
        """Whether a pair starting at tau has its +-5 s window whole inside the record: tau - 5 s at or after the clean
        twins' first observables epoch, and tau + 5 s at or before their last increment's start (inside every twin's
        record). True when no twin holds an increment: every real row is then dropped (NO_TWIN)."""
        if self.record is None:
            return True
        first, last = self.record
        return tau - REF_HALF_S >= first - REF_TOL_S and tau + REF_HALF_S <= last + REF_TOL_S

    def at(self, ch: int, tau: float) -> tuple[float, int]:
        """The reference at a pair starting at tau, and the number of twins it averages; (NaN, 0) when none covers."""
        means = []
        for inc, t_last in self._of.get(ch, []):
            a = int(np.searchsorted(inc.t_s, tau - REF_HALF_S - REF_TOL_S, side="left"))
            b = int(np.searchsorted(inc.t_s, min(tau + REF_HALF_S, t_last) + REF_TOL_S, side="right"))
            if b <= a or np.any(inc.why[a:b]) or np.any(inc.arc[a:b] != inc.arc[a]):
                continue
            means.append(float(np.mean(inc.x_m[a:b])))
        return (float(np.mean(means)), len(means)) if means else (math.nan, 0)


def referenced(inc: Increments, i: int, ref: Reference, ch: int) -> tuple[float, str]:
    """A real row's residual: the jammed unit's increment from epoch i less the reference, or why there is none (NaN and
    the reason). No range is subtracted: the geometry, the atmosphere and the position cancel."""
    if ch in ref.prn and ref.prn[ch] != inc.prn:
        raise GeometryRefused(f"channel {ch} tracks PRN {inc.prn}, the clean twins' PRN {ref.prn[ch]}")
    if inc.why[i]:
        return math.nan, INC_REASONS[int(inc.why[i])]
    value, n = ref.at(ch, float(inc.t_s[i]))
    if n == 0:
        return math.nan, NO_TWIN
    return float(inc.x_m[i] - value), ""


def unit_increments(run: er.E4Run, u: er.E4Unit, sky: Sky) -> dict[int, Increments]:
    """Each present real channel's increments, its arcs from the unit's tracking records."""
    out = {}
    for ch, ph in sky.phases(run, u).items():
        tt, arc = track_arcs(run.iw_series(u, ch))
        out[ch] = increments(ph, epoch_arcs(ph.t_s, tt, arc))
    return out


def build_reference(run: er.E4Run, sky: Sky) -> Reference:
    """The reference from set B's clean twins."""
    return Reference({u.name: unit_increments(run, u, sky) for u in run.select(block="clean")})


# ------------------------------------------------------------------------------------------------- the pairs
@dataclass(frozen=True, eq=False)
class Pair:
    """One epoch pair of a unit: its grid index, t and window, why it was dropped ("" if kept), each weighting's
    deciding rows (the scored ghosts'), its full rows (ghost and real; None when not formed) and those at each
    shifted position (beside), the C/N0 at both ends per channel, the real rows' residuals and elevations, why real
    rows were dropped, what the scorer reads, and whether the pair is out of the full reading because its +-5 s
    reference window is not whole inside the record (its full rows are then None)."""

    k: int
    t_s: float
    window: int
    reason: str
    rows: Mapping[str, rm.Rows]
    full: Mapping[str, rm.Rows] | None
    shifted: Mapping[str, Mapping[str, rm.Rows]]
    cn0: Mapping[int, tuple[float, float]]
    n_real: int
    n_ghost: int
    real_dropped: int
    slip: bool
    ghost_max_m: float
    fault: bool
    gate: bool
    real_y: Mapping[int, float]
    real_elev: Mapping[int, float]
    real_drops: tuple[str, ...]
    ref_not_whole: bool = False


def _p9(series: Mapping[int, Any], tg: FloatArray, frozen: fz.Frozen, ghosts: Sequence[int],
        reals: Sequence[int]) -> dict[tuple[int, int], tuple[float, bool]]:  # fmt: skip
    """(channel, window) -> (P9 in rad^2, gate): the ghosts on the frozen configuration and the real channels on
    iw_real, in separate calls, so the ghosts' P9 is the same whether or not the real rows are formed."""
    out: dict[tuple[int, int], tuple[float, bool]] = {}
    for cfg, outs in ((frozen.iw, list(ghosts)), (frozen.iw_real, list(reals))):
        if not outs:
            continue
        tab = p9_windows(series, tg, em.LOOP, cfg, lag_s=LAG_S, outputs=outs)
        ch = tab.column("channel").to_numpy().astype(np.int64)
        t0 = tab.column("t0_s").to_numpy()
        val = tab.column("p9_rad2").to_numpy(zero_copy_only=False).astype(np.float64)
        gate = tab.column("gate").to_numpy(zero_copy_only=False).astype(bool)
        for c, t, v, g in zip(ch, t0, val, gate, strict=True):
            j = int(np.searchsorted(tg, t))
            if j >= tg.size or tg[j] != t:
                raise RuntimeError(f"P9's window {t} s is not one of IW's targets")
            out[(int(c), j)] = (float(v), bool(g))
    return out


def _baseline_r(entries: Sequence[tuple[int, str, str, int, tuple[float, float], tuple[float, float]]],
                c_i: float) -> dict[str, FloatArray]:  # fmt: skip
    """B1, B2 and B3c's sigma^2(t) + sigma^2(t + Delta) (m^2, NaN where invalid) for entries (id, sys, signal, prn,
    C/N0 at both ends, elevation at both ends), as `_e4_models.predict` builds the models: B1 at set B's C_i, B2 at
    the given elevation (90 degrees on a ghost), B3c on the default loop's B_n,eff at T = 1 ms."""
    n = len(entries)
    if n == 0:
        return {m: np.zeros(0) for m in COMPARATORS}
    both = [*range(n), *range(n)]
    end = [0] * n + [1] * n
    obs = build(OBS_EPOCH_SAT, {
        **dict.fromkeys(OBS_EPOCH_SAT.names), "source_id": ["h5a"] * 2 * n, "receiver_id": ["e4"] * 2 * n,
        "t_gps_s": np.zeros(2 * n), "sys": [entries[i][1] for i in both], "prn": [entries[i][3] for i in both],
        "signal": [entries[i][2] for i in both], "cn0_dbhz": [entries[i][4][e] for i, e in zip(both, end, strict=True)],
        "elev_deg": [entries[i][5][e] for i, e in zip(both, end, strict=True)], "valid": np.ones(2 * n, dtype=bool),
    }, 2 * n)  # fmt: skip
    models = {"B1": bl.B1(c_i_m2hz={em.BAND_KEY: c_i} if math.isfinite(c_i) else {}), "B2": bl.B2(),
              "B3c": bl.B3(bn_eff_hz=em.BN_EFF_HZ, t_s=em.T_S, bias_corrected=True)}  # fmt: skip
    lam = np.array([wavelength_m(entries[i][1], entries[i][2]) for i in both])
    out = {}
    for m, model in models.items():
        pred = model.predict(obs)
        s = np.where(em.valid(pred), em._floats(pred, "scale_cyc") * lam, np.nan)
        out[m] = s[:n] ** 2 + s[n:] ** 2
    return out


def _positive(v: float) -> bool:
    return math.isfinite(v) and v > 0


def present_weightings(c_i: float) -> tuple[str, ...]:
    """The weightings with a variance: B1 leaves them where its constant C_i is not finite."""
    return WEIGHTINGS if math.isfinite(c_i) else tuple(w for w in WEIGHTINGS if w != "B1")


def unit_pairs(run: er.E4Run, u: er.E4Unit, frozen: fz.Frozen, position_ecef: FloatArray | None = None, *,
               sky: Sky | None = None, c_i: float, reference: Reference | None = None,
               shifts: bool = True) -> list[Pair]:  # fmt: skip
    """The unit's epoch pairs: the deciding rows always, the full rows when a position is given (module docstring).
    Without a reference, the full rows take one built from the run's clean twins."""
    w_s = frozen.iw.window_s
    tg = em.targets(u, w_s)
    if tg.size == 0:
        return []
    ks = np.arange(int(np.ceil((tg[-1] + w_s - tg[0]) / LAG_S)) + 1)
    tau_all = tg[0] + LAG_S * ks
    on = (tau_all < tg[-1] + w_s - 1e-9) & (tau_all + LAG_S <= u.end_s + 1e-9)
    ks, tau = ks[on], tau_all[on]
    window = np.floor((tau - tg[0]) / w_s + 1e-9).astype(np.int64)
    present = {ch for ch, f in u.channels.items() if f.present}
    ghosts = [g for g in u.scored_ghost_ch if g in present and f"ghost_truth_ch{g}.parquet" in u.files]
    full = position_ecef is not None
    reals = [ch for ch in u.real_ch if ch in present] if full else []
    no_real: dict[str, Any] = {"full": None, "real_y": {}, "real_elev": {}, "real_drops": (), "ref_not_whole": False}
    empty: dict[str, Any] = {"rows": {}, "shifted": {}, "cn0": {}, "n_real": 0, "n_ghost": 0, "real_dropped": 0,
                             "slip": False, "ghost_max_m": math.nan, "fault": False, "gate": False, **no_real}  # fmt: skip
    if not ghosts:
        return [Pair(k=int(k), t_s=float(t), window=int(j), reason="the unit keeps no scored ghost with truth", **empty)
                for k, t, j in zip(ks, tau, window, strict=True)]  # fmt: skip
    tables = {ch: run.iw_series(u, ch) for ch in sorted(present)}
    series = {ch: block_series(tab) for ch, tab in tables.items()}
    p9 = _p9(series, tg, frozen, ghosts, reals)
    gs = {}
    for g in ghosts:
        truth = run.truth(u, g)
        gs[g] = ghost_series(truth, em._record_values(tables[g], em._floats(truth, "t_rx_s"), "cn0_dbhz"), ch=g,
                             name=u.name)  # fmt: skip
    n = tau.size
    nominal: Mapping[int, Real] = {}
    moved: dict[str, Mapping[int, Real]] = {}
    inc: dict[int, Increments] = {}
    if full:
        sky = Broadcast.segment_b() if sky is None else sky
        position = np.asarray(position_ecef, dtype=np.float64)
        reference = build_reference(run, sky) if reference is None else reference
        t_ends = np.concatenate([tau, tau + LAG_S])
        nominal = sky.real(run, u, position, t_ends)
        if shifts:
            moved = {s: sky.real(run, u, position + v, t_ends) for s, v in shift_vectors(position).items()}
        inc = unit_increments(run, u, sky)
    track_t = {ch: em._floats(tables[ch], "t_rx_s") for ch in reals}
    track_cn0 = {ch: em._floats(tables[ch], "cn0_dbhz") for ch in reals}
    seg = run.segments[u.segment]

    drafts: list[dict[str, Any]] = []
    entries: list[tuple[int, str, str, int, tuple[float, float], tuple[float, float]]] = []
    for k in range(n):
        d: dict[str, Any] = {"k": int(ks[k]), "t": float(tau[k]), "j": int(window[k]), "reason": "", "drops": []}
        drafts.append(d)
        got = {g: ghost_pair(gs[g], float(tau[k])) for g in ghosts}
        bad = [v for v in got.values() if isinstance(v, str)]
        if bad:
            d["reason"] = bad[0]
            continue
        d["ghosts"] = {g: v for g, v in got.items() if isinstance(v, GhostPair)}
        d["reals"] = {}
        # a pair whose +-5 s reference window is not whole inside the record is out of the full reading (no real row
        # formed), counted; its deciding rows are formed as for every pair
        d["cut"] = full and not cast(Reference, reference).whole(float(tau[k]))
        for ch in [] if d["cut"] else reals:
            r, ph = nominal.get(ch), inc.get(ch)
            a, b = k, n + k
            if r is None or ph is None or not (r.valid[a] and r.valid[b]
                                               and abs(r.t_s[b] - r.t_s[a] - LAG_S) <= OBS_INTERVAL_S / 2):  # fmt: skip
                d["drops"].append(NO_GEOMETRY)
                continue
            if r.prn != ph.prn:
                raise GeometryRefused(
                    f"{u.name}: channel {ch} has PRN {r.prn} in its geometry, PRN {ph.prn} in its phase"
                )
            (i,), (at,) = nearest(ph.t_s, np.array([tau[k]]), OBS_INTERVAL_S / 2)
            if not at:
                d["drops"].append(NO_EPOCH)
                continue
            y, why = referenced(ph, int(i), cast(Reference, reference), ch)
            if why:
                d["drops"].append(why)
                continue
            idx, ok = nearest(track_t[ch], np.array([r.t_s[a], r.t_s[b]]), T_S / 2)
            cn0 = (float(track_cn0[ch][idx[0]]), float(track_cn0[ch][idx[1]])) if ok.all() else (math.nan, math.nan)
            d["reals"][ch] = (r, cn0, y)
        for g, p in d["ghosts"].items():
            entries.append((g, "G", "1C", int(seg.channels[g][2]), p.cn0, (em.B2_ELEVATION_DEG, em.B2_ELEVATION_DEG)))
            d.setdefault("entry", {})[g] = len(entries) - 1
        for ch, (r, cn0, _) in d["reals"].items():
            sys, sig, prn = seg.channels[ch]
            entries.append((ch, sys, sig, int(prn), cn0, (float(r.elev_deg[k]), float(r.elev_deg[n + k]))))
            d.setdefault("entry", {})[ch] = len(entries) - 1
    base_r = _baseline_r(entries, c_i)
    present = present_weightings(c_i)  # without C_i, B1 leaves the weightings and the pairs are the others'

    def iw_r(ch: int, j: int, lam: float) -> float:
        v = p9.get((ch, j), (math.nan, False))[0]
        return v * (lam / (2 * np.pi)) ** 2 if _positive(v) else math.nan

    out: list[Pair] = []
    for k, d in enumerate(drafts):
        if d["reason"]:
            out.append(Pair(k=d["k"], t_s=d["t"], window=d["j"], reason=d["reason"], **empty))
            continue
        j = d["j"]
        r_of: dict[int, dict[str, float]] = {}
        for ch in [*d["ghosts"], *d["reals"]]:
            lam = LAMBDA_M if ch in d["ghosts"] else d["reals"][ch][0].lam_m
            r_of[ch] = {"IW": iw_r(ch, j, lam), **{m: float(base_r[m][d["entry"][ch]]) for m in COMPARATORS}}
        lacking = [(ch, w) for ch in d["ghosts"] for w, v in r_of[ch].items() if w in present and not _positive(v)]
        if lacking:
            ch, w = lacking[0]
            out.append(
                Pair(k=d["k"], t_s=d["t"], window=j, reason=f"a scored ghost has no valid {w} variance", **empty)
            )
            continue
        drops = list(d["drops"])
        kept = []
        for ch in d["reals"]:
            if all(_positive(r_of[ch][w]) for w in present):
                kept.append(ch)
            else:
                drops.append(NO_VARIANCE)
        gp: dict[int, GhostPair] = d["ghosts"]
        g_rows = {w: [(g, p.y_m, r_of[g][w]) for g, p in gp.items()] for w in present}
        rows = {w: pair_rows(ghosts=g_rows[w], reals=[]) for w in present}
        full_rows: dict[str, rm.Rows] | None = None
        shifted: dict[str, dict[str, rm.Rows]] = {}
        if full and not d["cut"]:
            y_of = {ch: d["reals"][ch][2] for ch in kept}
            full_rows = {w: pair_rows(ghosts=g_rows[w], reals=[(ch, y_of[ch], d["reals"][ch][0].los[k], r_of[ch][w])
                                                               for ch in kept]) for w in present}  # fmt: skip
            for s, rs in moved.items():
                chans = [ch for ch in kept if ch in rs and rs[ch].valid[k] and rs[ch].valid[n + k]]
                shifted[s] = {w: pair_rows(ghosts=g_rows[w], reals=[(ch, y_of[ch], rs[ch].los[k], r_of[ch][w])
                                                                    for ch in chans]) for w in present}  # fmt: skip
        cn0 = {g: p.cn0 for g, p in gp.items()} | {ch: d["reals"][ch][1] for ch in kept}
        out.append(Pair(k=d["k"], t_s=d["t"], window=j, reason="", rows=rows, full=full_rows, shifted=shifted, cn0=cn0,
                        n_real=len(kept), n_ghost=len(gp), real_dropped=len(drops),
                        slip=any(p.slip for p in gp.values()), ghost_max_m=max(abs(p.y_m) for p in gp.values()),
                        fault=any(is_fault(p) for p in gp.values()),
                        gate=any(p9.get((g, j), (math.nan, False))[1] for g in gp),
                        real_y={ch: d["reals"][ch][2] for ch in kept},
                        real_elev={ch: float(d["reals"][ch][0].elev_deg[k]) for ch in kept},
                        real_drops=tuple(drops), ref_not_whole=bool(d["cut"])))  # fmt: skip
    return out


_BASE = [("unit", pa.string()), ("stratum", pa.string()), ("block", pa.string()), ("cell", pa.string()),
         ("realization", pa.int16()), ("k", pa.int32()), ("window", pa.int32()), ("t_s", pa.float64()),
         ("reason", pa.string()), ("full", pa.bool_()), ("ref_not_whole", pa.bool_()), ("n_real", pa.int16()),
         ("n_ghost", pa.int16()), ("real_dropped", pa.int16()), ("d", pa.int16()), ("d_full", pa.int16()),
         ("slip", pa.bool_()), ("ghost_max_m", pa.float64()), ("fault", pa.bool_()), ("gate", pa.bool_())]  # fmt: skip
PAIRS = pa.schema(
    [*_BASE, *[(f"t_{w}", pa.float64()) for w in WEIGHTINGS], *[(f"alarm_{w}", pa.bool_()) for w in WEIGHTINGS],
     *[(f"alarm2_{w}", pa.bool_()) for w in WEIGHTINGS], *[(f"t_full_{w}", pa.float64()) for w in WEIGHTINGS],
     *[(f"alarm_full_{w}", pa.bool_()) for w in WEIGHTINGS],
     *[(f"alarm_full_{w}_{s}", pa.bool_()) for w in WEIGHTINGS for s in SHIFTS],
     ("real_ch", pa.list_(pa.int16())), ("real_y_m", pa.list_(pa.float64())),
     ("real_elev_deg", pa.list_(pa.float64())), ("real_drops", pa.list_(pa.string()))],
    metadata={"table": "setb_h5a_pairs"},
)  # fmt: skip


def stratum_of(u: er.E4Unit) -> str:
    """The stratum a unit's realization is drawn within: its block, a clean twin's layout."""
    return f"clean-{u.layout}" if u.is_clean else u.block


def epoch_pairs(run: er.E4Run, u: er.E4Unit, frozen: fz.Frozen, position_ecef: FloatArray | None = None, *,
                sky: Sky | None = None, c_i: float | None = None, reference: Reference | None = None,
                shifts: bool = True) -> pa.Table:  # fmt: skip
    """The unit's pairs as PAIRS rows: the deciding test on the deciding rows per weighting at alpha_FA = 1e-3
    (`alarm_<w>`, d = n_ghost) and 1e-2 (`alarm2_<w>`, beside); with a position, TDCP-RAIM (`eval.raim.raim`) on the
    full rows at 1e-3 (`alarm_full_<w>`, d_full = n - rank, the same for every weighting) and at each shifted position,
    beside."""
    c_i = em.fit_b1_constant(run)[0] if c_i is None else c_i
    parts = unit_pairs(run, u, frozen, position_ecef, sky=sky, c_i=c_i, reference=reference, shifts=shifts)
    present = present_weightings(c_i)
    cols: dict[str, list[Any]] = {f.name: [] for f in PAIRS}
    for p in parts:
        live, formed = not p.reason, p.full is not None and not p.reason
        for name, v in (("unit", u.name), ("stratum", stratum_of(u)), ("block", u.block), ("cell", u.cell or ""),
                        ("realization", u.realization), ("k", p.k), ("window", p.window), ("t_s", p.t_s),
                        ("reason", p.reason), ("full", formed), ("ref_not_whole", p.ref_not_whole),
                        ("n_real", p.n_real), ("n_ghost", p.n_ghost),
                        ("real_dropped", p.real_dropped), ("d", p.n_ghost if live else 0), ("slip", p.slip),
                        ("ghost_max_m", p.ghost_max_m), ("fault", p.fault), ("gate", p.gate),
                        ("real_ch", sorted(p.real_y)), ("real_y_m", [p.real_y[c] for c in sorted(p.real_y)]),
                        ("real_elev_deg", [p.real_elev[c] for c in sorted(p.real_y)]),
                        ("real_drops", list(p.real_drops))):  # fmt: skip
            cols[name].append(v)
        ds = set()
        for w in WEIGHTINGS:
            if w not in present:  # no variance, so no test; score_pairs reads it as absent
                for c, v in ((f"t_{w}", math.nan), (f"alarm_{w}", False), (f"alarm2_{w}", False),
                             (f"t_full_{w}", math.nan), (f"alarm_full_{w}", False)):  # fmt: skip
                    cols[c].append(v)
                for sft in SHIFTS:
                    cols[f"alarm_full_{w}_{sft}"].append(False)
                continue
            t1, _, a1 = ghost_test(p.rows[w], ALPHA_FA) if live else (math.nan, 0, False)
            a2 = ghost_test(p.rows[w], ALPHA_BESIDE)[2] if live else False
            cols[f"t_{w}"].append(t1)
            cols[f"alarm_{w}"].append(a1)
            cols[f"alarm2_{w}"].append(a2)
            tf = rm.raim(cast(Mapping[str, rm.Rows], p.full)[w], ALPHA_FA) if formed else None
            cols[f"t_full_{w}"].append(math.nan if tf is None else tf.t)
            cols[f"alarm_full_{w}"].append(False if tf is None else tf.alarm)
            if tf is not None:
                ds.add(tf.d)
            for s in SHIFTS:
                sh = p.shifted.get(s) if formed else None
                cols[f"alarm_full_{w}_{s}"].append(False if sh is None else rm.raim(sh[w], ALPHA_FA).alarm)
        if len(ds) > 1:
            raise RuntimeError(f"{u.name}: the weightings' full tests have different degrees of freedom {sorted(ds)}")
        cols["d_full"].append(ds.pop() if ds else 0)
    return pa.Table.from_pydict(cols, schema=PAIRS)


# ------------------------------------------------------------------------------------------------- the decision
def _np(t: pa.Table, name: str) -> NDArray[Any]:
    return t.column(name).to_numpy(zero_copy_only=False)


class _Boot:
    """The crossed design of one set of scored pairs (realizations within strata, windows crossed) and its replicate
    factors per block length, every length drawn from the same seed. Every statistic is read on this one draw; its K
    counts only the realizations that carry its data, over the strata that hold any (`k_data`)."""

    def __init__(self, pairs: pa.Table, window_s: float, n_boot: int, seed: int) -> None:
        names = sorted(set(pairs.column("stratum").to_pylist()))
        s_idx = np.array([names.index(s) for s in pairs.column("stratum").to_pylist()], dtype=np.int64)
        real = _np(pairs, "realization").astype(np.int64)
        if real.size and int(real.max()) >= REALIZATION_BASE:
            raise ValueError(f"a realization label of {REALIZATION_BASE} or more does not fit the pooled labels")
        self.label = s_idx * REALIZATION_BASE + real
        self.stratum, self.strata = s_idx, names
        self.win = _np(pairs, "window").astype(np.int64)
        self.reals, self.r_idx = np.unique(self.label, return_inverse=True)
        self.j_idx = self.win - int(self.win.min()) if self.win.size else self.win
        self.n_j = int(self.j_idx.max()) + 1 if self.win.size else 0
        self.unit = np.array(pairs.column("unit").to_pylist(), dtype=object)
        self.k_grid = _np(pairs, "k").astype(np.int64)
        self.window_s, self.n_boot, self.seed = window_s, n_boot, seed
        self.k = st.k_of(self.design(1)) if self.win.size else 0
        self._cache: dict[int, tuple[IntArray, IntArray]] = {}

    def design(self, block: int) -> Crossed:
        return Crossed(realization=self.label, window=self.win, block_windows=block, stratum=self.stratum)

    def k_data(self, rows: BoolArray) -> tuple[int, int, list[str]]:
        """K for a statistic whose rows carrying data are `rows`, and the design's realizations holding none of them:
        `_setb_stats.k_with_data` on the design (per stratum, then the smallest over the strata that hold any); with
        the strata holding none, counted beside (k_with_data does not name them)."""
        rows = np.asarray(rows, dtype=bool)
        empty = [name for i, name in enumerate(self.strata) if not rows[self.stratum == i].any()]
        k, without = st.k_with_data(self.design(1), rows)
        return k, without, empty

    def block_length(self, z: FloatArray, rows: BoolArray) -> tuple[int, float]:
        """L and tau_int: the median over the units of tau_int of z on their rows, in time order (Delta apart)."""
        taus = []
        for unit in sorted(set(self.unit[rows].tolist())):
            sel = np.flatnonzero(rows & (self.unit == unit))
            taus.append(tau_int_s(np.asarray(z[sel[np.argsort(self.k_grid[sel])]], dtype=np.float64), LAG_S))
        tau = float(np.median(taus)) if taus else LAG_S
        return block_windows(tau, self.window_s), tau

    def factors(self, block: int) -> tuple[IntArray, IntArray]:
        if block not in self._cache:
            rng = np.random.default_rng(self.seed)
            design = self.design(block)
            counts = np.empty((self.n_boot, self.reals.size), dtype=np.int64)
            mult = np.empty((self.n_boot, self.n_j), dtype=np.int64)
            for b in range(self.n_boot):
                counts[b], mult[b], _ = st.crossed_factors(design, rng)
            self._cache[block] = (counts, mult)
        return self._cache[block]

    def empty(self, rows: BoolArray, block: int) -> NDArray[np.bool_]:
        """The empty replicates of a statistic that pools the strata into one ratio over `rows` (the pairs it reads): no
        such pair carries weight in the replicate (`_setb_stats.empty_of_factors`, pooled), on the draw at `block`."""
        counts, mult = self.factors(block)
        return st.empty_of_factors(self.design(block), np.asarray(rows, dtype=bool), counts, mult)

    def sums(self, x: FloatArray, block: int) -> FloatArray:
        """Each replicate's weighted sum of x (row weights counts[r] mult[j])."""
        s = np.zeros((self.reals.size, self.n_j))
        np.add.at(s, (self.r_idx, self.j_idx), x)
        counts, mult = self.factors(block)
        return np.einsum("br,rj,bj->b", counts.astype(np.float64), s, mult.astype(np.float64))


def _iv(iv: st.Interval) -> dict[str, Any]:
    return dataclasses.asdict(iv)


def as_interval(rec: Mapping[str, Any]) -> st.Interval:
    """The Interval an interval's record holds (its fields as `_iv` writes them)."""
    return st.Interval(**{f.name: rec[f.name] for f in dataclasses.fields(st.Interval)})


_NAN_IV = {"theta": math.nan, "lo": math.nan, "hi": math.nan, "nonfinite": 0, "no_spread": False}


def _few(k: int) -> str:
    return (f"K = {k}: fewer than two realizations carry the statistic's data in a stratum that holds any (docs/15 "
            "§4.5 item 45, the strata without data left out by item 46), so no interval is formed: its ends are "
            "undefined, p = 1, and it neither supports nor falsifies (item 46)")  # fmt: skip


def _sums(boot: _Boot, a: BoolArray, b: BoolArray, rows: BoolArray) -> tuple[int, float, FloatArray, FloatArray]:
    """L and tau_int of a - b on the rows, and each replicate's sums of a and of b over them."""
    block, tau = boot.block_length(a.astype(np.float64) - b, rows)
    return (block, tau, boot.sums((a & rows).astype(np.float64), block),
            boot.sums((b & rows).astype(np.float64), block))  # fmt: skip


def _ratio(n_a: int, n_b: int, s_a: FloatArray, s_b: FloatArray, k: int, empty: BoolArray) -> dict[str, Any]:
    """FA(IW) / FA(Bk) and its 95 % interval on the replicates, the empty ones (no fault-free pair weighed) left out;
    undefined when FA(Bk) is 0 at the point."""
    if n_b == 0:
        return _NAN_IV | {"defined": False, "k": k}
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = s_a / s_b
    return _iv(st.interval(n_a / n_b, reps, k, st.BOUND_LEVEL, empty)) | {"defined": True}


def _r_fa(boot: _Boot, a_iw: BoolArray, a_k: BoolArray, ff: BoolArray) -> dict[str, Any]:
    """The rule against one comparator: D1 = FA(IW) - FA(Bk) and D2 = FA(IW) - 0.5 FA(Bk) on the fault-free rows, on
    one draw, K the realizations holding a fault-free pair. Supported if D1's 95 % upper end is below 0 and the point
    D2 <= 0, p = p_below(D1, 0); falsified if D2's lower end is above 0. R_FA's point and interval are beside. Below
    K = 2 `_setb_stats.interval` forms no interval (NaN ends, p = 1: neither holds nor falsifies), and R_FA's block
    length is still computed, since the clause reads it."""
    n_iw, n_k = int(a_iw[ff].sum()), int(a_k[ff].sum())
    k, without, empty = boot.k_data(ff)
    out: dict[str, Any] = {"n_iw": n_iw, "n_cn0": n_k, "k": k, "without_data": without, "strata_without_data": empty,
                           "docs15": DOCS["d_rule"]}  # fmt: skip
    ratio_rec = {"decides": "nothing", "docs15": DOCS["ratio"]}
    block, tau, s_iw, s_k = _sums(boot, a_iw, a_k, ff)
    d1 = st.interval(float(n_iw - n_k), s_iw - s_k, k, st.BOUND_LEVEL)  # sums: no replicate is 0/0
    d2 = st.interval(n_iw - 0.5 * n_k, s_iw - 0.5 * s_k, k, st.BOUND_LEVEL)
    ratio = _ratio(n_iw, n_k, s_iw, s_k, k, boot.empty(ff, block))
    ratio_rec |= ratio | {"supports": bool(ratio["defined"] and ratio["hi"] < R_FA_BOUND
                                           and ratio["theta"] <= R_FA_POINT),
                          "falsifies": bool(ratio["defined"] and ratio["lo"] > R_FA_FALSIFIED)}  # fmt: skip
    if not ratio["defined"]:
        ratio_rec["reading"] = "undefined: FA(Bk) = 0 at the point (§4.5 item 13), which no longer decides (item 42)"
    holds = bool(d1.hi < 0.0 and d2.theta <= 0.0)  # D1's upper end below 0 and the point D2 at most 0
    falsifies = bool(d2.lo > 0.0)  # D2's lower end above 0
    return out | {"d1": _iv(d1), "d2": _iv(d2), "p": float(st.p_below(d1, 0.0)), "holds": holds,
                  "falsifies": falsifies, "block_windows": block, "tau_int_s": tau, "ratio": ratio_rec,
                  "reading": _few(k) if k < 2 else ""}  # fmt: skip


def _md(boot: _Boot, miss_iw: BoolArray, miss_k: BoolArray, fault: BoolArray) -> dict[str, Any]:
    """MD(IW) - MD(Bk) on the fault pairs (supports if its 95 % upper end is at most 0.02, p = p_below(0.02)), and the
    gap MD(Bk) - MD(IW) on the same replicates: its lower end above 0.02 shows Bk not at equal MD. K counts the
    realizations holding a fault pair; below K = 2 `_setb_stats.interval` forms no interval (NaN ends, p = 1), so
    neither the condition holds nor the gap is shown. With no fault pair MD is undefined, and its point is not formed:
    it divides by the fault pairs."""
    n_fault = int(fault.sum())
    k, without, empty = boot.k_data(fault)
    out: dict[str, Any] = {"n_fault": n_fault, "k": k, "without_data": without, "strata_without_data": empty,
                           "md_iw": float(miss_iw[fault].mean()) if n_fault else math.nan,
                           "md_cn0": float(miss_k[fault].mean()) if n_fault else math.nan}  # fmt: skip
    if n_fault == 0:
        return out | _NAN_IV | {"defined": False, "p": 1.0, "holds": False, "block_windows": None, "tau_int_s": None,
                                "gap": _NAN_IV | {"shown": False, "docs15": DOCS["equal_md"]},
                                "reading": "undefined: no fault pair (§4.5 item 5)"}  # fmt: skip
    diff = miss_iw.astype(np.float64) - miss_k
    block, tau = boot.block_length(diff, fault)
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = boot.sums(np.where(fault, diff, 0.0), block) / boot.sums(fault.astype(np.float64), block)
    theta = float(diff[fault].sum()) / n_fault
    empty = boot.empty(fault, block)  # no fault pair weighed: the ratio is 0/0
    iv = st.interval(theta, reps, k, st.BOUND_LEVEL, empty)
    gap = st.interval(-theta, -reps, k, st.BOUND_LEVEL, empty)
    return out | _iv(iv) | {"defined": True, "p": float(st.p_below(iv, MD_MARGIN)), "holds": bool(iv.hi <= MD_MARGIN),
                            "block_windows": block, "tau_int_s": tau, "reading": _few(k) if k < 2 else "",
                            "gap": _iv(gap) | {"shown": bool(gap.lo > MD_MARGIN), "docs15": DOCS["equal_md"]}}  # fmt: skip


@dataclass(frozen=True)
class QuasiClause:
    """The quasi-Poisson false-alarm clause: the Poisson clause (`base`), the dispersion phi over the blocks, its p
    and verdict, the number of blocks and each block's count."""

    base: fa.Clause
    phi: float
    p: float
    holds: bool
    blocks: int
    counts: tuple[int, ...]


def clause_qp(alarm: BoolArray, d_e: IntArray, block: IntArray, alpha: float) -> QuasiClause:
    """The false-alarm clause under dependence across units on the fault-free pairs' alarms, their d and block labels:
    C_b the alarms per block, m = n / B, phi = max(1, sum (C_b - m)^2 / m / (B - 1)) (1 at n = 0, or with one block), p
    = P(X >= ceil(n / phi)), X ~ Poisson(lambda0 / phi); it holds if p > 0.025. At phi = 1 p is the Poisson clause's
    p."""
    alarm = np.asarray(alarm, dtype=bool)
    base = fa.clause(int(alarm.sum()), np.asarray(d_e, dtype=np.int64), alpha)
    labels, idx = np.unique(np.asarray(block, dtype=np.int64), return_inverse=True)
    counts = np.bincount(idx, weights=alarm.astype(np.float64), minlength=labels.size)
    n, b = base.n_fa, int(labels.size)
    phi = 1.0
    if n > 0 and b >= 2:
        m = n / b
        phi = max(1.0, float(np.sum((counts - m) ** 2)) / m / (b - 1))
    if phi == 1.0:
        p = base.p
    else:
        p = float(stats.poisson.sf(math.ceil(n / phi) - 1, base.lambda0 / phi))
    return QuasiClause(base=base, phi=phi, p=p, holds=p > fa.P_FAIL, blocks=b, counts=tuple(int(c) for c in counts))


def _clause_rec(q: QuasiClause, d: IntArray, alpha: float) -> dict[str, Any]:
    return {"n_fa": q.base.n_fa, "n_pairs": q.base.n_pairs, "lambda0": q.base.lambda0, "phi": q.phi, "p": q.p,
            "holds": q.holds, "p_poisson": q.base.p, "p_exact_null": q.base.p_exact_null, "alpha": alpha,
            "rho": _rho(d, alpha), "blocks": q.blocks}  # fmt: skip


def log_tail(t: FloatArray, d: IntArray) -> FloatArray:
    """ln P(chi2_d > t), finite where scipy's logsf underflows: -t / 2 at d = 2, ln erfcx(z) - z^2 with z = sqrt(t / 2)
    at d = 1 (P = erfc(z)), scipy's logsf otherwise."""
    t = np.asarray(t, dtype=np.float64)
    d = np.broadcast_to(np.asarray(d, dtype=np.int64), t.shape)
    out = np.empty(t.shape)
    one, two = d == 1, d == 2
    out[two] = -t[two] / 2.0
    z = np.sqrt(np.maximum(t[one], 0.0) / 2.0)
    out[one] = np.log(special.erfcx(z)) - z * z
    other = ~(one | two)
    out[other] = stats.chi2.logsf(t[other], d[other])
    return out


def _md_matched(t: Mapping[str, FloatArray], d: IntArray, a_iw: BoolArray, fault: BoolArray,
                ff: BoolArray, comparators: Sequence[str] = COMPARATORS) -> dict[str, Any]:  # fmt: skip
    """Each comparator's false alarms at the threshold matching IW's MD on the fault pairs (beside): on the log tail
    probability of its T at the pair's d, the threshold flags the n - M faults it finds most extreme (M IW's misses), so
    its MD is IW's up to ties."""
    out: dict[str, Any] = {"decides": "nothing", "docs15": DOCS["md_matched"]}
    n_fault = int(fault.sum())
    if n_fault == 0:
        return out | {"computed": False, "reason": "no fault pair: IW's MD is undefined"}
    if not all(np.all(np.isfinite(v)) for v in t.values()):
        return out | {"computed": False, "reason": "a scored pair's T is not finite"}
    m = int((~a_iw[fault]).sum())
    comps = {}
    for k in comparators:
        q = log_tail(t[k], d)
        n_flag = n_fault - m
        thr = float(np.sort(q[fault])[n_flag - 1]) if n_flag else -math.inf
        flag = q <= thr
        comps[k] = {"log10_alpha": thr / math.log(10.0), "fa": int((flag & ff).sum()),
                    "md": float((~flag[fault]).mean())}  # fmt: skip
    return out | {"computed": True, "md_iw": m / n_fault, "comparators": comps}


def _rho(ds: Iterable[int], alpha: float) -> dict[str, float]:
    return {str(d): fa.rho(int(d), alpha) for d in sorted(set(int(x) for x in ds))}


def _kept(t: pa.Table) -> pa.Table:
    return t.filter(pa.array([r == "" for r in t.column("reason").to_pylist()]))


def _spread(ys: Sequence[Sequence[float]]) -> list[float]:
    """Each pair's largest real residual about its median, over the pairs with two real rows or more."""
    return [float(np.max(np.abs(np.asarray(y) - np.median(y)))) for y in ys if len(y) >= 2]


def gross_check(clean: pa.Table) -> dict[str, Any]:
    """The 1 m gross check on the clean twins' referenced rows: per twin, the median over its pairs of the largest real
    residual about the pair's median; it fails if any twin's is 1 m or more (the carrier phase's sign, the time map or
    the reference is then wrong, not the weighting). With the twins' real-row RMS by elevation (beside)."""
    kept = _kept(clean)
    # the clean twins' scored pairs out of the full reading, counted
    out: dict[str, Any] = {"decides": "nothing", "docs15": DOCS["full"], "bar_m": GROSS_M,
                           "pairs_ref_not_whole": int(_np(kept, "ref_not_whole").astype(bool).sum())}  # fmt: skip
    kept = kept.filter(pa.array(_np(kept, "full").astype(bool)))
    per: dict[str, float] = {}
    for name in sorted(set(kept.column("unit").to_pylist())):
        sel = kept.filter(pa.array([x == name for x in kept.column("unit").to_pylist()]))
        s = _spread(sel.column("real_y_m").to_pylist())
        if s:
            per[name] = float(np.median(s))
    ys = np.array([v for y in kept.column("real_y_m").to_pylist() for v in y], dtype=np.float64)
    el = np.array([v for e in kept.column("real_elev_deg").to_pylist() for v in e], dtype=np.float64)
    bins = []
    for lo, hi in zip(ELEV_BINS[:-1], ELEV_BINS[1:], strict=True):
        sel = (el >= lo) & (el < hi) if hi < ELEV_BINS[-1] else (el >= lo) & (el <= hi)
        bins.append({"lo_deg": lo, "hi_deg": hi, "rows": int(sel.sum()),
                     "rms_m": float(np.sqrt(np.mean(ys[sel] ** 2))) if sel.any() else None})  # fmt: skip
    out |= {"twins": per, "clean_rms_by_elevation": {"decides": "nothing", "bins": bins}}
    if not per:
        return out | {"passes": False, "reason": "no clean twin's pair has two referenced real rows: the 1 m gross "
                                                 "check cannot run"}  # fmt: skip
    worst = max(per, key=lambda x: per[x])
    if per[worst] >= GROSS_M:
        return out | {"passes": False, "reason": (
            f"{worst}: the clean twin's referenced real rows spread by {per[worst]:.3g} m about each pair's median "
            f"(its median pair; {GROSS_M:g} m refuses): the carrier phase's sign, the time map or the reference is "
            "wrong (docs/15 §4.5 item 39)")}  # fmt: skip
    return out | {"passes": True}


FULL_READING = ("The full reading tests every ghost and real row through gnssaudit.eval.raim at d = n - rank: n rows "
                "less the unknowns the real rows identify (3 position and 1 clock at full geometry); a ghost row adds to "
                "n and not to the rank, so d = n_ghost + n_real - 4 at full geometry (docs/15 §4.5 items 10 and 39). "
                "It decides nothing.")  # fmt: skip


def _full_raim(kept: pa.Table, boot: _Boot, fault: BoolArray, refused: str | None,
               gross: Mapping[str, Any] | None, comparators: Sequence[str] = COMPARATORS) -> dict[str, Any]:  # fmt: skip
    """The full TDCP-RAIM beside: its counts, its comparisons and clause on the fault-free pairs that carry the full
    rows, the real rows kept and dropped, the pairs dropped because their reference window is not whole inside the
    record (whenever the pairs were built with the full rows, `refused` None), the jammed units' spread,
    the gross check and the clean twins' RMS by elevation, the share of alarms at epochs alarming in more than one
    unit, and the position moved by +-5 m."""
    out: dict[str, Any] = {"decides": "nothing", "docs15": DOCS["full"], "reading": FULL_READING}
    if gross is not None:
        out |= {"gross_check": dict(gross), "clean_rms_by_elevation": gross["clean_rms_by_elevation"]}
    full = _np(kept, "full").astype(bool)
    if refused is None:
        cut = _np(kept, "ref_not_whole").astype(bool)
        out["ref_not_whole"] = {"pairs": int(cut.sum()), "fault_free": int((cut & ~fault).sum()),
                                "docs15": DOCS["whole"],
                                "reading": "scored pairs whose +-5 s reference window is not whole inside the record "
                                           "(from the clean twins' first observables epoch to their last increment's "
                                           "start): out of this reading, in the deciding one"}  # fmt: skip
    reason = refused or (None if gross is None or gross["passes"] else gross["reason"])
    if reason is None and gross is None:
        reason = "no clean twin's pairs were given: no gross check"
    if reason is None and not full.any():
        reason = "no pair carries the full rows"
    if reason is not None:
        return out | {"computed": False, "reason": reason}
    rows = full & ~fault
    weightings = ("IW", *comparators)
    af = {w: _np(kept, f"alarm_full_{w}").astype(bool) & full for w in weightings}
    d_full = _np(kept, "d_full").astype(np.int64)
    comps = {k: {"r_fa": _r_fa(boot, af["IW"], af[k], rows) | {"decides": "nothing"}} for k in comparators}
    length = max(int(c["r_fa"]["block_windows"]) for c in comps.values())  # R_FA's L, at any K
    q = clause_qp(af["IW"][rows], d_full[rows], (boot.win // length)[rows], ALPHA_FA)
    t_key = np.round(_np(kept, "t_s").astype(np.float64), 3)
    unit = np.array(kept.column("unit").to_pylist(), dtype=object)
    share = {}
    for w in weightings:
        hit = af[w] & rows
        units_at = defaultdict(set)
        for tk, un in zip(t_key[hit], unit[hit], strict=True):
            units_at[float(tk)].add(un)
        multi = sum(1 for tk in t_key[hit] if len(units_at[float(tk)]) > 1)
        share[w] = {"alarms": int(hit.sum()), "at_multi_unit_epochs": multi,
                    "share": multi / int(hit.sum()) if hit.any() else None}  # fmt: skip
    drops = Counter(r for rs in kept.column("real_drops").to_pylist() for r in rs)
    spread = _spread([y for y, f in zip(kept.column("real_y_m").to_pylist(), full, strict=True) if f])
    return out | {
        "computed": True, "pairs": int(full.sum()), "fault_free": int(rows.sum()),
        "counts": {w: int(af[w][rows].sum()) for w in weightings}, "comparators": comps,
        "clause": {"decides": "nothing", "docs15": DOCS["qp"], "block_windows": length,
                   **_clause_rec(q, d_full[rows], ALPHA_FA)},
        "d_full": {str(k): v for k, v in sorted(Counter(int(x) for x in d_full[full]).items())},
        "real_rows": {"kept": int(_np(kept, "n_real").astype(np.int64)[full].sum()), "dropped": dict(drops)},
        "jammed_spread_m": {"median": float(np.median(spread)) if spread else None,
                            "max": float(np.max(spread)) if spread else None},
        "multi_unit_share": share,
        "multi_unit_share_reading": "an epoch is a pair's recording time t rounded to 1 ms: units whose pair grids "
                                    "(first target + k Delta) are offset by a fraction of Delta share no epoch, even "
                                    "where they overlap in time (the re-review's M-4)",
        "position_shifts": {"decides": "nothing", "docs15": DOCS["shifts"], "alpha": ALPHA_FA,
                            "nominal": {w: int(af[w][rows].sum()) for w in weightings},
                            "counts": {s: {w: int((_np(kept, f"alarm_full_{w}_{s}").astype(bool) & rows).sum())
                                           for w in weightings} for s in SHIFTS}},
    }  # fmt: skip


BESIDE = {"alpha_1e-2": "alpha", "clause_slip_only": "slip_only", "clean_ratio": "clean", "exact_null": "exact",
          "md_matched": "md_matched", "full_raim": "full", "gate": "gate", "route_b": "route_b"}  # fmt: skip


def _not_computed(reason: str, pairs_rec: Mapping[str, Any]) -> dict[str, Any]:
    nothing = {"decides": "nothing", "computed": False, "reason": reason}
    return {
        "decision": {"rule_holds": False, "falsified": False, "p": 1.0,
                     "components": [{"name": k, "p": 1.0, "holds": False, "falsifies": False} for k in COMPARATORS],
                     "set_aside": [], "computed": False, "reason": reason},
        "comparators": {k: {"computed": False, "reason": reason} for k in COMPARATORS},
        "clause": {"computed": False, "reason": reason, "decides": None, "beside": nothing | {"docs15": DOCS["qp"]},
                   "docs15": DOCS["clause"]},
        "beside": {name: nothing | {"docs15": DOCS[key]} for name, key in BESIDE.items()},
        "pairs": dict(pairs_rec), "docs15": DOCS["rule"],
    }  # fmt: skip


def _clean_ratio(clean: pa.Table | None, window_s: float, n_boot: int, seed: int,
                 comparators: Sequence[str] = COMPARATORS) -> dict[str, Any]:  # fmt: skip
    out: dict[str, Any] = {"decides": "nothing", "docs15": DOCS["clean"],
                           "reading": "the clean-twin clause would hold if the ratio's 95 % interval includes 1 or lies "
                                      "below it"}  # fmt: skip
    if clean is None:
        return out | {"computed": False, "reason": "no clean pairs given", "pairs": 0}
    kept = _kept(clean)
    out["pairs"] = kept.num_rows
    out["dropped"] = dict(Counter(r for r in clean.column("reason").to_pylist() if r))
    if kept.num_rows == 0:
        return out | {"computed": False, "reason": "no clean epoch pair was scored"}
    boot = _Boot(kept, window_s, n_boot, seed)
    ff = ~_np(kept, "fault").astype(bool)
    k, without, empty = boot.k_data(ff)
    a_iw = _np(kept, "alarm_IW").astype(bool)
    comps = {}
    for name in comparators:
        a_k = _np(kept, f"alarm_{name}").astype(bool)
        rec: dict[str, Any] = {"n_iw": int(a_iw[ff].sum()), "n_cn0": int(a_k[ff].sum()), "k": k,
                               "without_data": without, "strata_without_data": empty}  # fmt: skip
        block, tau, s_iw, s_k = _sums(boot, a_iw, a_k, ff)
        r = _ratio(rec["n_iw"], rec["n_cn0"], s_iw, s_k, k, boot.empty(ff, block))  # below K = 2: NaN ends
        comps[name] = rec | r | {"block_windows": block, "tau_int_s": tau,
                                 "includes_1_or_below": bool(r["lo"] <= 1.0) if math.isfinite(r["lo"]) else None}  # fmt: skip
        if k < 2:
            comps[name]["reading"] = _few(k)
    return out | {"computed": True, "comparators": comps, "k": k, "without_data": without,
                  "strata_without_data": empty, "k_design": boot.k}  # fmt: skip


def score_pairs(pairs: pa.Table, *, window_s: float, clean: pa.Table | None = None, n_boot: int = st.N_BOOT,
                seed: int = st.SEED, full_refused: str | None = None,
                absent: Sequence[str] = ()) -> dict[str, Any]:  # fmt: skip
    """H5a's reading of the PAIRS rows of the units R_FA reads (and the clean twins', beside): module docstring.
    `full_refused` is why the full reading beside cannot be computed (the geometry or the SPP refused), if it cannot.
    `absent` names the comparators with no variance (B1 where C_i is not finite): each fails for IW at p = 1,
    never supports or falsifies, and is read nowhere else."""
    unknown = sorted(set(absent) - set(COMPARATORS))
    if unknown:
        raise ValueError(f"absent comparators {unknown} are not H5a's {COMPARATORS}")
    present = tuple(k for k in COMPARATORS if k not in absent)
    reason = pairs.column("reason").to_pylist()
    kept = pairs.filter(pa.array([r == "" for r in reason], type=pa.bool_()))
    fault = _np(kept, "fault").astype(bool)
    slip = _np(kept, "slip").astype(bool)
    pairs_rec = {"scored": kept.num_rows, "dropped": dict(Counter(r for r in reason if r)),
                 "faults": int(fault.sum()), "fault_free": int((~fault).sum()), "slip": int(slip.sum()),
                 "increment_only": int((fault & ~slip).sum()),
                 "real_dropped": int(_np(kept, "real_dropped").astype(np.int64).sum())}  # fmt: skip
    if kept.num_rows == 0:
        return _not_computed("no epoch pair was scored", pairs_rec)
    # no design-level K: each statistic is read at its own K, the clause at none; the design's own K is reported
    boot = _Boot(kept, window_s, n_boot, seed)
    ff = ~fault
    if not ff.any():
        return _not_computed("no fault-free epoch pair: no false-alarm rate", pairs_rec)
    d = _np(kept, "d").astype(np.int64)
    weightings = ("IW", *present)
    a = {w: _np(kept, f"alarm_{w}").astype(bool) for w in weightings}
    a2 = {w: _np(kept, f"alarm2_{w}").astype(bool) for w in weightings}

    comparators: dict[str, dict[str, Any]] = {}
    needed: list[dec.Component] = []
    set_aside: list[str] = []
    for k in COMPARATORS:
        if k in absent:  # no variance, so the comparison fails for IW, as H3.2 reads a model not present
            comparators[k] = {"computed": False, "absent": True, "reason": B1_ABSENT,
                              "component": {"p": 1.0, "holds": False, "falsifies": False}}  # fmt: skip
            needed.append(dec.Component(name=k, p=1.0, holds=False, falsifies=False))
            continue
        r_fa = _r_fa(boot, a["IW"], a[k], ff)
        md = _md(boot, fault & ~a["IW"], fault & ~a[k], fault)
        c = dec.Component(name=k, p=max(r_fa["p"], md["p"]), holds=bool(r_fa["holds"] and md["holds"]),
                          falsifies=bool(r_fa["falsifies"]))  # fmt: skip
        equal = not md["gap"]["shown"]
        comparators[k] = {"r_fa": r_fa, "md": md, "equal_md": equal,
                          "component": {"p": c.p, "holds": c.holds, "falsifies": c.falsifies}}  # fmt: skip
        if equal:
            needed.append(c)
        else:
            set_aside.append(k)
            comparators[k]["label"] = (
                "not at equal MD: MD(Bk) - MD(IW)'s 95 % lower end is above 0.02, so it neither supports, blocks nor "
                "falsifies H5a; its FA, MD and comparison are reported under this label (docs/15 §4.5 item 40)"
            )

    # the clause's blocks: L W consecutive pairs, L the largest of R_FA's three block lengths (one L for the one
    # clause), each from its own tau_int whatever its K (no fallback to 1 where R_FA's K < 2)
    length = max(int(comparators[k]["r_fa"]["block_windows"]) for k in present)
    blocks = boot.win // length
    q = clause_qp(a["IW"][ff], d[ff], blocks[ff], ALPHA_FA)
    clause = {"decides": _clause_rec(q, d[ff], ALPHA_FA) | {"block_windows": length},
              "beside": {"decides": "nothing", "docs15": DOCS["qp"], "p_poisson": q.base.p,
                         "holds_poisson": q.base.holds, "phi": q.phi, "block_counts": list(q.counts)},
              "reading": "item 32: N is the pairs without a fault in item 14's sense, which excludes every slip; "
                         "item 38: each at d = n_ghost; item 41: p is the quasi-Poisson p, and its B counts the blocks "
                         "that hold a fault-free pair (a block of L W consecutive pairs without one has no count; the "
                         "re-review's M-4)",
              "docs15": DOCS["clause"]}  # fmt: skip
    for key in ("p_poisson", "p_exact_null"):
        clause["decides"].pop(key)
    # the comparators at equal MD are needed whatever happens, falsified against any one; the clause is ANDed into
    # the rule and ORed into the falsification outside them, and enters no p
    rule_c, falsified_c, p = dec.every_needed(needed, "any")
    if needed:
        falsified = falsified_c or not q.holds
        rule, reading = rule_c and q.holds and not falsified, ""
    elif not q.holds:  # with no comparator at equal MD, the clause's failure still falsifies
        rule, falsified = False, True
        reading = ("no comparator is at equal MD and the false-alarm clause fails (p <= 0.025): H5a is falsified "
                   "(docs/15 §4.5 item 49)")  # fmt: skip
    else:
        rule = falsified = False
        reading = "no comparator is at equal MD: H5a is inconclusive (docs/15 §4.5 item 40)"
    decision = {"rule_holds": rule, "falsified": falsified, "p": p,
                "components": [{"name": c.name, "p": c.p, "holds": c.holds, "falsifies": c.falsifies} for c in needed],
                "set_aside": set_aside, "computed": True, "reading": reading}  # fmt: skip

    qs = clause_qp(a["IW"][~slip], d[~slip], blocks[~slip], ALPHA_FA)
    slip_only = {"decides": "nothing", "docs15": DOCS["slip_only"], "alpha": ALPHA_FA, "n_fa": qs.base.n_fa,
                 "n_pairs": qs.base.n_pairs, "lambda0": qs.base.lambda0, "p_poisson": qs.base.p, "p": qs.p,
                 "phi": qs.phi, "increment_only_pairs": int((fault & ~slip).sum())}  # fmt: skip
    q2 = clause_qp(a2["IW"][ff], d[ff], blocks[ff], ALPHA_BESIDE)
    alpha2 = {"decides": "nothing", "docs15": DOCS["alpha"], "alpha": ALPHA_BESIDE,
              "comparators": {k: _r_fa(boot, a2["IW"], a2[k], ff) for k in present},
              "clause": _clause_rec(q2, d[ff], ALPHA_BESIDE)}  # fmt: skip
    gate = _np(kept, "gate").astype(bool)
    t_cols = {w: _np(kept, f"t_{w}").astype(np.float64) for w in weightings}
    beside = {
        "alpha_1e-2": alpha2,
        "clause_slip_only": slip_only,
        "clean_ratio": _clean_ratio(clean, window_s, n_boot, seed, present),
        "exact_null": {"decides": "nothing", "docs15": DOCS["exact"], "p": q.base.p_exact_null,
                       "lambda": ALPHA_FA * q.base.n_pairs},
        "md_matched": _md_matched(t_cols, d, a["IW"], fault, ff, present),
        "full_raim": _full_raim(kept, boot, fault, full_refused, None if clean is None else gross_check(clean),
                                present),
        "gate": {"decides": "nothing", "docs15": DOCS["gate"], "pairs": int(gate.sum()),
                 "iw_alarms_fault_free": int((gate & ff & a["IW"]).sum())},
        "route_b": {"decides": "nothing", "docs15": DOCS["route_b"], "computed": False,
                    "reason": "faults on real satellites are Route B, exploratory; not computed by this scorer"},
    }  # fmt: skip
    return {"decision": decision, "comparators": comparators, "clause": clause, "beside": beside, "pairs": pairs_rec,
            "design": {"k": boot.k, "strata": sorted(set(kept.column("stratum").to_pylist())), "n_boot": n_boot,
                       "seed": seed, "window_s": window_s, "lag_s": LAG_S,
                       "reading": "k is the full design's; each interval's K counts the realizations carrying its "
                                  "data, over the strata that hold any (docs/15 §4.5 items 45 and 46)"},
            "docs15": DOCS["rule"]}  # fmt: skip


def triple(result: Mapping[str, Any]) -> tuple[bool, bool, float]:
    """H5a's (rule holds, falsified, p) for `_setb_decide.decide_family`."""
    d = result["decision"]
    return bool(d["rule_holds"]), bool(d["falsified"]), float(d["p"])


def h5a(run: er.E4Run, frozen: fz.Frozen, *, sky: Sky | None = None) -> dict[str, Any]:
    """H5a on set B's run: the pairs of the units R_FA reads and of the clean twins, scored (module docstring). The
    geometry, the SPP or a unit's geometry refusing makes the full reading beside "not computed", with its reason;
    the decision, which needs no real row, goes on."""
    c_i, b1 = em.fit_b1_constant(run)
    absent = tuple(w for w in COMPARATORS if w not in present_weightings(c_i))  # B1 without C_i
    units, units_rec = units_read(run, frozen)
    refused: str | None = None
    position: FloatArray | None = None
    reference: Reference | None = None
    pos_rec: dict[str, Any] = {}
    try:
        sky = Broadcast.segment_b() if sky is None else sky
        x, pos_rec = sky.position(run)
        position = np.asarray(x, dtype=np.float64)
        reference = build_reference(run, sky)
    except GeometryRefused as e:
        refused = str(e)

    def pairs_of(us: Sequence[er.E4Unit], shifts: bool) -> pa.Table:
        nonlocal refused
        out = [pa.Table.from_pydict({f.name: [] for f in PAIRS}, schema=PAIRS)]
        for u in us:
            table = None
            if refused is None:
                try:
                    table = epoch_pairs(run, u, frozen, position, sky=sky, c_i=c_i, reference=reference, shifts=shifts)
                except GeometryRefused as e:
                    refused = str(e)
            out.append(epoch_pairs(run, u, frozen, c_i=c_i) if table is None else table)
        return pa.concat_tables(out)

    clean = pairs_of(sorted(run.select(block="clean"), key=lambda x: x.name), False)
    pairs = pairs_of(units, True)
    result = score_pairs(pairs, window_s=frozen.iw.window_s, clean=clean, full_refused=refused, absent=absent)
    where = {"ecef_m": position.tolist(), **pos_rec} if position is not None else {"computed": False,
                                                                                   "reason": refused}  # fmt: skip
    return result | {
        "label": e4.LABEL, "units": units_rec, "position": where,
        "b1": b1_record(c_i, {"source": "fitted on the run's clean twins 1-5 (docs/15 §4.5 item 18)", **b1},
                        B1_ABSENT),
        "configuration": {"iw": em.config_json(frozen.iw), "real_channels": em.config_json(frozen.iw_real),
                          "real_label": REAL_LABEL, "lag_s": LAG_S, "alert_limit_m": ALERT_LIMIT_M,
                          "alpha_fa": ALPHA_FA, "alpha_beside": ALPHA_BESIDE, "slip_cyc": SLIP_CYC,
                          "tau_loop_s": TAU_LOOP_S, "b2_ghost_elevation_deg": em.B2_ELEVATION_DEG,
                          "b2_real_elevation": "the satellite's, at the static position",
                          "reference_half_s": REF_HALF_S},
    }  # fmt: skip
