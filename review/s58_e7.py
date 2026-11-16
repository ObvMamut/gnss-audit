"""s58, E7's scorer: E7 tests E3's capture reading (s54, exploratory, after scoring). Written before E7's data exist,
tested on synthetic runs only (tests/unit/test_s58_e7.py), and run once on E7's confirmatory run.

What it reads: E7's run through `review._e7_run.load_e7_run` (development data refused unless a test passes
`allow_dev`, held-out material refused unread, every unit's hashes verified, a confirmatory run's pre-registered files
committed before its start and borne out by git). It writes `review/results/s58_e7.json` only. On a confirmatory run it
refuses a dirty tree under its analysis paths (`check_clean`, s50's rule), files at HEAD other than those
`registry/e7-analysis.yaml` pins (`check_analysis`, s50's rule; `--write-analysis` writes the record at the design
commit) and any deciding threshold left unset (`THRESHOLDS`); its provenance says whether HEAD's analysis record is the
one started.json recorded (`analysis_as_started`, both SHA-256s). The runner refuses the start already when the files
at HEAD are not those the record pins (`experiments.e7.check_analysis_pins`).

1. Lock points (no data). Per swept-CW family, s54's line structure (`s54.line_structure`, the sweep's centre f_hz
   included): the despread comb and, at T = 1 ms, the Costas lock grid (500 Hz where the despread lines allow one, else
   none). A shift f_hz moves every line and every lock point by f_hz. Per ghost (its survey Doppler f_g), the nearest
   lock point and delta = f_g - lock point (signed, on (-250, 250]: a ghost midway between two lock points takes +250,
   as R-P7-1 and `experiments.e7.lock_points` do, `nearest_lock`; None without a grid); beside, the same without the
   shift.
2. Per receive (unit x configuration x ghost), s54's readings by import: the capture rule on the ghost-truth error
   (`s54.window_offsets`, `s54.capture`: 1 s windows; final offset the median of the last five; settled within 0.5 Hz;
   captured when settled and more than 1 Hz from 0; the capture time the start of the final run, never before onset),
   the receiver's carrier at the end (the ghost's Doppler plus the final offset) and its signed distance to the nearest
   lock point (shifted, and unshifted beside); the code error (`s54.code_error_chips`: the ghost's true code phase at the
   receiver's PRN-start stamps), its drift from 2 s after capture to the end (2 s at least; s54's `_drift`), so the
   replica's code Doppler (the ghost's code Doppler minus the drift), its value at the last record and its largest
   |value| after onset; the medians of the reported C/N0 and lock test before onset (20 s), on the ghost after onset
   (to the capture) and captured (from 2 s after capture); s54's truth-free windows; at T = 1 ms the stock lock rule
   replayed (`s54.stock_drops`) beside the runner's verdict; at the stock-lock configuration, every truth arc that
   starts after onset (a drop and re-acquisition, or a reset), with the frequency it holds and whether that is the
   ghost, a lock point or elsewhere. A ghost without a track (no iw file, as the runner keeps none for a ghost still
   unlocked after every attempt, `e4._truth`'s "no track"; or a file without a record) is not read: its truth is not
   computed, its reason "no track", and it is counted with its keys (`no_track`).

The questions (C1 to C4 decide; pure functions of the rows, their thresholds as arguments, `THRESHOLDS` the values fixed
before any E7 data, the pilot included). Each reports its statistic, its n, its status (holds, does not hold, not
assessed) and how many receives it would read lack truth (`no_truth`, set aside); none is ever dropped. Beside each,
deciding nothing (`windows_beside`): among the receives it reads, those whose truth is not kept and those whose last
finite 1 s window ends more than EARLY_END_S (2 s) before the track's last record, or that have none, since s54's
capture rule judges the last five finite windows wherever they lie. A receive whose ghost sits within `on_lock_hz`
(2 Hz) of a lock point is set aside from C1, C2 and C3, since its capture cannot be seen in the carrier, and read
beside on its code ("on the lock point"; R-P7-2 as amended before any E7 data).
- C1 (where): among captured receives at the baseline with a lock grid, the share whose carrier ends within c1_tol_hz
  of a lock point. Holds iff the share is at least c1_min_share; not assessed with fewer than c1_min_n receives.
- C2 (code): (a) among captured receives at the baseline with a drift (2 s at least from 2 s after capture; those
  without are counted and set aside), the share with |replica code Doppler| <= c2_code_doppler_tol and |code error at
  the end| > c2_min_end_chips; (b) among the baseline's receives in jammed cells that are not captured, the share whose
  |code error| stays <= c2_max_held_chips after onset. Holds iff both shares are at least c2_min_share; not assessed
  without a receive in (a) or in (b). Beside (b), deciding nothing (`held_beside`): its share by block, and settled
  against unsettled; C2 decides on the pooled share.
- C3 (distance): the shift block at the baseline, |delta| >= on_lock_hz. The statistic is the maximum-likelihood
  slope of a logistic regression of captured on |delta| (`logistic_slope`; -inf or +inf when the outcomes are
  separated by |delta|, 0 when they carry no information: one outcome, or one |delta|). Its one-sided test is a
  permutation test clustered by unit: the family labels (the shift values) are permuted across the block's units
  (within each level), each unit keeping its two receives' outcomes while their |delta| are re-assigned from the
  permuted family, c3_permutations times from c3_seed; p = (1 + #{slope_perm <= slope_obs}) / (1 + B). Why this test:
  the two receives of a unit share one jammer draw and one code-offset draw, so they are not independent, and with E7's
  design (near ghosts captured, far ones not) the outcomes are likely separated by |delta|, where the MLE runs to -inf
  and a Wald or likelihood-ratio p has no valid reference; the unit is the exchangeable item under the null that
  capture does not depend on the shift, and the slope in the extended reals orders every permuted design, ties
  counted against the hypothesis. Holds iff p < c3_alpha and the fraction captured with on_lock_hz <= |delta| <=
  c3_near_hz is at least c3_near_min; not assessed without such a receive. Capture fractions per |delta| band beside.
- C4 (geometry): the geometry block (the non-commensurate sweep) at the baseline: the one-sided Clopper-Pearson upper
  bound at c4_conf on its capture fraction. Holds iff the bound is at most c4_max; not assessed under c4_min_n receives.
- The outcome: "capture confirmed" iff C1 to C4 all hold; "refuted" iff C1 or C2 is assessed and does not hold;
  otherwise "partly confirmed", with the questions that failed or were not assessed.

Read beside, deciding nothing: C5, the reported C/N0 and lock test while captured against the clean twins (the draft
prediction: within 2 dB of the clean twins' C/N0 or above, lock at least 0.85); C6, captures at T = 20 ms; C7, the
fraction by level; C8, the fast families; C9, the stock lock rule's drops and what the channel re-acquired, with what
the receiver did by the runner's tracking episodes (`tracking_counts`: drops, re-acquisitions, and channels lost and
never re-acquired, which start no new truth arc); C10, the
same capture rule on the second receiver's files (Pocket SDR; `pocket_rows`), its error the receiver's carrier phase
minus the ghost's true phase (`inject.families.ghost_phase_rad` on the GhostSpec), the phase's sign read before onset
(the sign whose error drifts least there); a receive whose error still drifts by more than 1 Hz before onset is not
read (its conventions differ from the truth's), and says so. `mechanics_check` is the pilot's reading (E7-dev;
decides nothing).

Labels: every result is "conditional, exploratory; front-end premise unresolved" (the simulated front end),
"design committed locally; no third-party timestamp" and "new realizations on the development segment"; the
readings beside are "read beside; decides nothing"; a development run's are its mechanics only.

Against the runner (`experiments.e7`, tests/unit/test_s58_e7.py): the configuration names (BASELINE, ANCHOR, SLOW,
STOCK) are its E7_CONFIGS and the block names (SHIFT, LEVEL, GEOMETRY, FAST, CLEAN) its spec's; the ghosts' Doppler
rates are read as it reads them (`e7.ghost_rates`, one per ghost); the second receiver's `t_s` is recording time, as
the truth's t_rx_s is (`sdr.pocket.track_twin` given the twin's clock).

Run: `uv run python -m review.s58_e7 --run-dir <results>/E7/<run id>` on a clean tree.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from numpy.typing import NDArray
from scipy import stats
from scipy.special import expit

from gnssaudit.experiments import e3, e4, e7
from gnssaudit.inject.families import GhostSpec, ghost_chips_at, ghost_phase_rad
from gnssaudit.paths import results_root
from gnssaudit.signals import carrier_hz
from review import _common
from review import s50_e3 as s50
from review import s54_e3_capture as s54
from review._e7_run import DEV_SET, EXPERIMENT, E7Run, load_e7_run
from review.s40_e4_cal import git_state

FloatArray = NDArray[np.float64]
Row = dict[str, Any]

STUDY = "s58_e7"
REPO = Path(__file__).resolve().parents[1]
ANALYSIS = "registry/e7-analysis.yaml"  # E7's analysis record, written at the design commit (`write_analysis`)
CODE_PATHS = ("review/s58_e7.py", "review/_e7_run.py", "review/s54_e3_capture.py", "review/_e3_run.py",
              "review/_e4_run.py")  # fmt: skip
ANALYSIS_PATHS = ("review/__init__.py", "review/s58_e7.py", "review/_e7_run.py", "review/s54_e3_capture.py",
                  "review/s50_e3.py", "review/_e3_run.py", "review/_e3_ratio.py", "review/_e3_cn0.py",
                  "review/_setb_stats.py", "review/_setb_oracle.py", "review/_e4_run.py", "review/_common.py",
                  "review/s40_e4_cal.py", "review/_e4_models.py", "src/gnssaudit", "pyproject.toml", "uv.lock",
                  "registry/intervals.yaml")  # fmt: skip

BASELINE = e3.config_name("bn15-t1", 0.002)  # the baseline, which decides
ANCHOR = e3.config_name("default", 0.002)
SLOW = e3.config_name("bn15-t20", 0.002)
STOCK = f"{BASELINE}-stock"  # the baseline under the stock carrier lock-fail rule
SHIFT, LEVEL, GEOMETRY, FAST, CLEAN = "shift", "level", "geometry", "fast", "clean"
HOLDS, FAILS, NOT_ASSESSED = "holds", "does not hold", "not assessed"
CONFIRMED, REFUTED, PARTLY = "capture confirmed", "refuted", "partly confirmed"
QUESTIONS = ("C1", "C2", "C3", "C4")

# The deciding thresholds, fixed before any E7 data, the pilot included. A confirmatory run is refused while any is
# None.
THRESHOLDS: dict[str, float | int | None] = {
    "on_lock_hz": 2.0,
    "c1_tol_hz": 0.5, "c1_min_share": 0.9, "c1_min_n": 20,
    "c2_code_doppler_tol": 0.02, "c2_min_end_chips": 2.0, "c2_max_held_chips": 1.0, "c2_min_share": 0.9,
    "c3_near_hz": 15.0, "c3_near_min": 0.8, "c3_alpha": 0.01, "c3_permutations": 9999, "c3_seed": 20261116,
    "c4_conf": 0.95, "c4_max": 0.2, "c4_min_n": 10,
}  # fmt: skip
MECHANICS = {"tol_hz": 0.5, "min_n": 5, "min_share": 0.8}  # the pilot's stop rule (E7-dev; decides nothing)
C3_BANDS_HZ = (2.0, 15.0, 50.0, 100.0, 250.0)  # |delta| bands, beside: [2, 15], (15, 50], (50, 100], (100, 250]
C5_CN0_WITHIN_DB, C5_LOCK_MIN = 2.0, 0.85  # C5's draft prediction, read beside
ARC_SKIP_S = 1.0  # a re-acquired arc's frequency is read from 1 s after its start, over 1 s at least
NO_TRACK = "no track"  # `e4._truth`'s reason for a ghost still unlocked after every attempt, which keeps no iw file
EARLY_END_S = 2.0  # beside each question: a last finite window ending more than this before the track's last record

LABEL = "E7's scorer: C1 to C4 decide; C5 to C10 are read beside and decide nothing"
FRONT_END_LABEL = e4.LABEL  # "conditional, exploratory; front-end premise unresolved"
DESIGN_LABEL = "design committed locally; no third-party timestamp"
SEGMENT_LABEL = "new realizations on the development segment"  # segment A, E3's kind of seeds and ghosts
BESIDE = "read beside; decides nothing"
DEV_LABEL = "development data (E7-dev): its mechanics only; decides nothing"
NOT_CONFIRMATORY_LABEL = "not a confirmatory run: decides nothing"
OUTCOME_RULE = (f"{CONFIRMED!r} iff C1 to C4 all hold; {REFUTED!r} iff C1 or C2 is assessed and does not hold; "
                f"otherwise {PARTLY!r}, with the questions that failed or were not assessed")  # fmt: skip


class ScoreRefused(RuntimeError):
    """s58 does not score: a confirmatory run's tree, analysis record or thresholds are not what the design fixed."""


# --------------------------------------------------------------------------------------- 1. lock points
def _despread(fam: Mapping[str, Any], shifted: bool = True) -> s54.Comb:
    f_hz = float(fam.get("f_hz", 0.0)) if shifted else 0.0
    return s54.despread(s54.comb(float(fam["span_hz"]), float(fam["period_s"]), f_hz))


def nearest_lock(c: s54.Comb, f_hz: float) -> dict[str, Any] | None:
    """s54's nearest 1 ms lock point to f_hz (`s54.lock_point`: its frequency, kind and offset from f_hz). A tie, midway
    between two lock points, takes the one below f_hz as `experiments.e7.lock_points` does (delta = f_hz - lock point =
    +step / 2, on (-step / 2, step / 2]); s54's half-to-even rounding may name the one above. None without a grid."""
    lp = s54.lock_point(c, f_hz, s54.LOCK_T_S)
    step = s54.costas_grid(c, s54.LOCK_T_S)
    if lp is None or step is None:
        return lp
    f = s54._q(f_hz)
    if ((f - c.offset) / step - Fraction(1, 2)).denominator != 1:
        return lp
    p = f - step / 2
    return {"hz": float(p), "kind": s54._kind(c, p), "offset_hz": float(p - f)}


def family_lock(fam: Mapping[str, Any], ghosts: Sequence[tuple[int, float]]) -> dict[str, Any] | None:
    """One swept-CW family's line structure (s54's, the shift included) and, per ghost, its nearest 1 ms lock point
    (`nearest_lock`), delta = Doppler - lock point, and the same without the shift; None for a family that is not a
    swept CW."""
    if fam.get("kind") != "swept_cw":
        return None
    ls = s54.line_structure(fam, ghosts)
    per = []
    for g in ls["ghosts"]:
        lp, up = (nearest_lock(_despread(fam, shifted), g["doppler_hz"]) for shifted in (True, False))
        per.append({"prn": g["prn"], "doppler_hz": g["doppler_hz"], "lock_point_hz": None if lp is None else lp["hz"],
                    "kind": None if lp is None else lp["kind"],
                    "delta_hz": None if lp is None else 0.0 - lp["offset_hz"],
                    "unshifted_lock_point_hz": None if up is None else up["hz"],
                    "unshifted_delta_hz": None if up is None else 0.0 - up["offset_hz"]})  # fmt: skip
    return {**{k: v for k, v in ls.items() if k != "ghosts"}, "grid_hz": ls["costas"]["grid_hz"], "ghosts": per}


def lock_table(run: E7Run) -> dict[str, dict[str, Any] | None]:
    ghosts = s54.survey_ghosts(run)
    return {name: family_lock(fam, ghosts) for name, fam in sorted(run.families.items())}


def end_offsets(fam: Mapping[str, Any] | None, carrier_hz_: float | None) -> tuple[float | None, float | None]:
    """The carrier's signed distance to the nearest 1 ms lock point of the family's despread comb (`nearest_lock`),
    with the shift and without it; None without a grid."""
    if fam is None or fam.get("kind") != "swept_cw" or carrier_hz_ is None or not math.isfinite(carrier_hz_):
        return None, None
    out = []
    for shifted in (True, False):
        lp = nearest_lock(_despread(fam, shifted), carrier_hz_)
        out.append(None if lp is None else 0.0 - lp["offset_hz"])
    return out[0], out[1]


def _lock_fields(lock: Mapping[str, Any] | None, g: int) -> dict[str, Any]:
    gl = None if lock is None else lock["ghosts"][g]
    return {"grid_hz": None if lock is None else lock["grid_hz"],
            **{k: None if gl is None else gl[src] for k, src in (
                ("lock_point_hz", "lock_point_hz"), ("lock_kind", "kind"), ("delta_hz", "delta_hz"),
                ("unshifted_lock_point_hz", "unshifted_lock_point_hz"), ("unshifted_delta_hz", "unshifted_delta_hz"))}}  # fmt: skip


# --------------------------------------------------------------------------------------- 2. per receive
def ghost_spec(run: E7Run, unit: str, g: int) -> GhostSpec:
    """Ghost g of the unit as the injector drew it (s54's), at its own Doppler rate as the runner reads the spec's
    (`experiments.e7.ghost_rates`: one per ghost, 0 without the key)."""
    gs = s54.ghost_spec(run, unit, g)
    rate = e7.ghost_rates(run.spec)[g]
    return replace(gs, doppler_rate_hzps=rate) if rate else gs


def code_doppler(doppler_hz: float) -> float:
    """The ghost's code Doppler (chips/s): 1.023 MHz f_D / f_L1."""
    return s54.CHIP_RATE * doppler_hz / carrier_hz("G", "1C")


def capture_reading(t: FloatArray, e_cyc: FloatArray, ok: Any, t_s: float, onset_s: float) -> dict[str, Any]:
    """s54's capture rule on 1 s windows from the first valid record; beside, where its last finite window ends (None
    without one) and the track's last record, since the rule judges the last finite windows wherever they lie."""
    starts = np.arange(np.floor(t[ok].min()), t[-1] - s54.WINDOW_S, s54.WINDOW_S)
    df = s54.window_offsets(t, e_cyc, ok, starts, t_s)
    fin = np.flatnonzero(np.isfinite(df))
    return {**s54.capture(starts, df, onset_s), "last_record_s": float(t[-1]),
            "last_window_end_s": float(starts[fin[-1]] + s54.WINDOW_S) if fin.size else None}  # fmt: skip


def code_reading(t: FloatArray, code: FloatArray, onset_s: float, t_cap: float | None, ghost_cd: float) -> dict:
    """The code error (chips) before onset, at the end and after onset; its drift after capture and over the last
    10 s; the replica's code Doppler from each drift."""
    pre = (t >= onset_s - s54.PRE_S) & (t < onset_s)
    last = t >= t[-1] - s54.LAST_S
    after = t >= onset_s
    cap = t >= t_cap + s54.CAPTURED_MARGIN_S if t_cap is not None else np.zeros(t.size, dtype=bool)
    drift, drift_last = s54._drift(t, code, cap), s54._drift(t, code, last)
    return {"pre_median_chips": s54._median(code[pre]), "last_10s_median_chips": s54._median(code[last]),
            "end_chips": float(code[-1]), "abs_end_chips": abs(float(code[-1])),
            "max_abs_after_onset_chips": float(np.max(np.abs(code[after]))) if after.any() else None,
            "drift_after_capture_chips_s": drift, "drift_last_10s_chips_s": drift_last,
            "ghost_code_doppler_chips_s": ghost_cd,
            "replica_code_doppler_chips_s": None if drift is None else ghost_cd - drift,
            "replica_code_doppler_last_10s_chips_s": None if drift_last is None else ghost_cd - drift_last}  # fmt: skip


def _indicators(t: FloatArray, cn0: FloatArray, lock: FloatArray, onset_s: float, t_cap: float | None) -> dict:
    pre = (t >= onset_s - s54.PRE_S) & (t < onset_s)
    on = (t >= onset_s) & (t < (t_cap if t_cap is not None else math.inf))
    cap = t >= t_cap + s54.CAPTURED_MARGIN_S if t_cap is not None else np.zeros(t.size, dtype=bool)
    return {f"{name}_{w}": s54._median(x[m]) for name, x in (("cn0", cn0), ("lock", lock))
            for w, m in (("pre", pre), ("on_ghost", on), ("captured", cap))}  # fmt: skip


def _finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def arcs_after_onset(run: E7Run, unit: str, config: str, ch: int, onset_s: float, doppler_hz: float,
                     fam: Mapping[str, Any] | None) -> list[dict[str, Any]]:  # fmt: skip
    """Every truth arc starting after onset (a drop and re-acquisition, or a reset): its start, the gap before it, and
    the frequency it holds from ARC_SKIP_S after its start (the slope of its error, whose constant is its own), read as
    the ghost (within 1 Hz), a lock point (within 0.5 Hz) or elsewhere."""
    path = run.run_dir / "units" / unit / config / f"ghost_truth_ch{ch}.parquet"
    tab = pq.read_table(path, columns=["t_rx_s", "e_cyc", "arc_id"])
    t, e = (np.asarray(tab.column(c).to_numpy(), dtype=np.float64) for c in ("t_rx_s", "e_cyc"))
    arc = tab.column("arc_id").to_numpy()
    out = []
    for a in np.unique(arc):
        m = arc == a
        start = float(t[m][0])
        if start < onset_s:
            continue
        before = t[t < start]
        fit = m & (t >= start + ARC_SKIP_S)
        off = s54.slope(t[fit], e[fit]) if fit.sum() > 1 and t[fit][-1] - t[fit][0] >= s54.WINDOW_S else None
        carrier = None if off is None else doppler_hz + off
        end, _ = end_offsets(fam, carrier)
        if off is None:
            reading = "unread: under 1 s of records"
        elif abs(off) <= s54.MIN_OFFSET_HZ:
            reading = "on the ghost"
        elif end is not None and abs(end) <= s54.TOL_HZ:
            reading = "at a lock point"
        else:
            reading = "elsewhere"
        out.append({"arc": int(a), "start_s": start, "end_s": float(t[m][-1]), "records": int(m.sum()),
                    "gap_before_s": float(start - before[-1]) if before.size else None, "offset_hz": off,
                    "rx_carrier_hz": carrier, "end_lock_offset_hz": end, "reading": reading})  # fmt: skip
    return out


def track_records(run: E7Run, unit: str, config: str, ch: int) -> int | None:
    """The records of a ghost channel's iw file; None without the file: the runner writes none for a ghost still
    unlocked after every attempt (`e4._truth` records "no track")."""
    path = run.run_dir / "units" / unit / config / f"iw_ch{ch}.parquet"
    return pq.read_metadata(path).num_rows if path.is_file() else None


def receive_row(run: E7Run, unit: str, config: str, g: int, locks: Mapping[str, Any], doppler_hz: float) -> Row:
    """Part 2 for one (unit, configuration, ghost). A ghost without a track (no iw file, or one without a record) has
    no truth and nothing is read on it: its reason is NO_TRACK."""
    ch, prn = run.ghosts[g]
    rx, u = run.receivers[config], run.units[unit]
    t0 = s54.onset_s(run, unit)
    fam = None if u.family is None else run.families[u.family]
    row: Row = {"unit": unit, "block": u.block, "family": u.family, "level": u.level, "realization": u.realization,
                "f_hz": u.f_hz, "jammed": u.family is not None, "config": config, "t_s": rx.t_s, "ghost": g,
                "channel": ch, "prn": prn, "doppler_hz": doppler_hz,
                **_lock_fields(None if u.family is None else locks.get(u.family), g),
                "tracking": (run.receive(unit, config).get("tracking") or {}).get(str(ch))}  # fmt: skip
    records = track_records(run, unit, config, ch)
    if not records:
        return row | {"truth_free": None, "truth": {"computed": False, "kept": run.kept(unit, config, ch),
                                                    "reason": NO_TRACK, "iw_records": records},
                      "stock": None, "arcs": None}  # fmt: skip
    trk = s54.read_track(run, unit, config, ch)
    row["truth_free"] = s54.truth_free(trk, rx.t_s, onset_s=t0)
    truth: dict[str, Any] = {"computed": trk.err_cyc is not None, "kept": run.kept(unit, config, ch)}
    t_cap = None
    if trk.err_cyc is not None and trk.ok is not None and trk.ok.any():
        t, e, ok = trk.t, trk.err_cyc, trk.ok
        gs = ghost_spec(run, unit, g)
        cap = capture_reading(t, e, ok, rx.t_s, t0)
        t_cap = cap["t_capture_s"]
        carrier = _finite(gs.doppler_hz + cap["final_offset_hz"])
        end, end_plain = end_offsets(fam, carrier)
        truth |= {**cap, "rx_carrier_hz": carrier, "end_lock_offset_hz": end, "end_unshifted_lock_offset_hz": end_plain,
                  "max_step_cyc": s54.max_step(t, e, ok, rx.t_s, t0), "end_error_cyc": float(e[ok][-1]),
                  "indicators": _indicators(t, trk.cn0, trk.lock, t0, t_cap),
                  "code": code_reading(t, s54.code_error_chips(gs, t), t0, t_cap, code_doppler(gs.doppler_hz))}  # fmt: skip
    row["truth"] = truth
    row["stock"] = None
    if rx.t_s == s54.STOCK_T_S:
        drops = s54.stock_drops(
            trk.t, trk.lock, trk.cn0, channel=ch, prn=prn, signal=str(run.spec.get("template", "1C"))
        )
        runner = (run.receive(unit, config).get("stock_lock_verdict") or {}).get(str(ch))
        row["stock"] = {"drops_after_onset_s": [float(x) for x in drops if x >= t0], **s54.split_drops(drops, t0, t_cap),
                        "runner_whole_track": runner}  # fmt: skip
    row["arcs"] = arcs_after_onset(run, unit, config, ch, t0, doppler_hz, fam) if (
        config == STOCK and truth["computed"]) else None  # fmt: skip
    return row


def _order(run: E7Run) -> list[str]:
    def key(n: str) -> tuple[Any, ...]:
        u = run.units[n]
        return (u.block, u.family or "", u.level or 0.0, u.realization, n)

    return sorted(run.units, key=key)


def rows_of(run: E7Run, locks: Mapping[str, Any], log: Callable[[str], None] = print) -> list[Row]:
    ghosts = s54.survey_ghosts(run)
    rows = []
    for unit in _order(run):
        for config in run.receivers:
            rows += [receive_row(run, unit, config, g, locks, ghosts[g][1]) for g in range(len(run.ghosts))]
        log(f"   {unit}")
    return rows


def pocket_row(run: E7Run, unit: str, g: int, tab: pa.Table, locks: Mapping[str, Any], doppler_hz: float) -> Row:
    """C10: s54's capture rule on the second receiver's records of one ghost (module docstring)."""
    ch, prn = run.ghosts[g]
    u = run.units[unit]
    fam = None if u.family is None else run.families[u.family]

    def col(name: str) -> FloatArray:
        return np.asarray(tab.column(name).to_numpy(), dtype=np.float64)

    t = col("t_s")
    if not np.all(np.diff(t) > 0):
        raise ScoreRefused(f"{unit}: the second receiver's records of PRN {prn} are not in time order")
    t0 = s54.onset_s(run, unit)
    gs = ghost_spec(run, unit, g)
    fs = u.clock.fs_native_hz
    row: Row = {"receiver": "Pocket SDR", "unit": unit, "block": u.block, "family": u.family, "level": u.level,
                "realization": u.realization, "f_hz": u.f_hz, "jammed": u.family is not None, "ghost": g,
                "channel": ch, "prn": prn, "doppler_hz": doppler_hz,
                **_lock_fields(None if u.family is None else locks.get(u.family), g), "phase_sign": None,
                "pre_residual_hz": None}  # fmt: skip
    phase = col("carrier_phase_cyc")
    theta = ghost_phase_rad(gs, np.rint(t * fs).astype(np.int64), fs) / (2 * np.pi)
    pre = (t >= t0 - s54.PRE_S) & (t < t0) & np.isfinite(phase)
    if pre.sum() < 2:
        row["truth"] = {"computed": False, "reason": "no records before onset to read the carrier phase's sign"}
        return row
    fits = {s: s54.slope(t[pre], s * phase[pre] - theta[pre]) for s in (1.0, -1.0)}
    sign = min(fits, key=lambda s: abs(fits[s]))
    row |= {"phase_sign": sign, "pre_residual_hz": fits[sign]}
    if abs(fits[sign]) > s54.MIN_OFFSET_HZ:  # the conventions disagree: no capture is read against a wrong reference
        row["truth"] = {"computed": False, "reason": f"the receiver's phase is {fits[sign]:.3g} Hz off the ghost's "
                        f"before onset (more than {s54.MIN_OFFSET_HZ} Hz)"}  # fmt: skip
        return row
    e = sign * phase - theta
    ok = np.isfinite(e)
    source = "carrier_phase_cyc against the ghost's true phase (inject.families)"
    t_s = float(np.median(np.diff(t)))
    cap = capture_reading(t, e, ok, t_s, t0)
    t_cap = cap["t_capture_s"]
    carrier = _finite(gs.doppler_hz + cap["final_offset_hz"])
    end, end_plain = end_offsets(fam, carrier)
    code = np.unwrap(np.mod(ghost_chips_at(gs, t) - col("code_phase_chips") + 511.5, 1023.0) - 511.5, period=1023.0)
    row["t_s"] = t_s
    row["truth"] = {"computed": True, "source": source, **cap, "rx_carrier_hz": carrier, "end_lock_offset_hz": end,
                    "end_unshifted_lock_offset_hz": end_plain,
                    "indicators": _indicators(t, col("cn0_dbhz"), col("pli"), t0, t_cap),
                    "code": code_reading(t, code, t0, t_cap, code_doppler(gs.doppler_hz))}  # fmt: skip
    return row


def pocket_rows(run: E7Run, locks: Mapping[str, Any]) -> list[Row]:
    ghosts = s54.survey_ghosts(run)
    out = []
    for unit in _order(run):
        for g, (_, prn) in enumerate(run.ghosts):
            tab = run.pocket(unit, prn)
            if tab is not None:
                out.append(pocket_row(run, unit, g, tab, locks, ghosts[g][1]))
    return out


# --------------------------------------------------------------------------------------- reading rows
def _evaluated(r: Row) -> bool:
    return bool(r["truth"].get("computed")) and "captured" in r["truth"]


def _captured(r: Row) -> bool | None:
    return bool(r["truth"]["captured"]) if _evaluated(r) else None


def _code(r: Row) -> dict[str, Any]:
    return r["truth"]["code"]


def _share(k: int, n: int) -> float | None:
    return k / n if n else None


def _med(xs: Iterable[float | None]) -> float | None:
    v = [float(x) for x in xs if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else None


def counts(rows: Sequence[Row]) -> dict[str, Any]:
    ev = [r for r in rows if _evaluated(r)]
    cap = [r for r in ev if _captured(r)]
    return {"receives": len(rows), "evaluated": len(ev), "captured": len(cap), "fraction": _share(len(cap), len(ev)),
            "settled": sum(bool(r["truth"].get("settled")) for r in ev), "no_truth": len(rows) - len(ev)}  # fmt: skip


def no_track(rows: Sequence[Row]) -> dict[str, Any]:
    """The receives without a track (`receive_row`): set aside from every question, as every receive without truth is,
    and counted here with their keys."""
    sel = [r for r in rows if r["truth"].get("reason") == NO_TRACK]
    return {"n": len(sel), "receives": [{"unit": r["unit"], "config": r["config"], "ghost": r["ghost"],
                                         "iw_records": r["truth"]["iw_records"]} for r in sel]}  # fmt: skip


def grouped(rows: Iterable[Row], key: Callable[[Row], str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Row]] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    return {k: counts(v) for k, v in sorted(groups.items())}


def _status(assessed: bool, holds: bool) -> tuple[str, bool | None]:
    return (HOLDS if holds else FAILS, holds) if assessed else (NOT_ASSESSED, None)


def _key(r: Row) -> dict[str, Any]:
    return {"unit": r["unit"], "config": r["config"], "ghost": r["ghost"]}


def _early_end(r: Row, early_s: float) -> bool:
    last, end = r["truth"].get("last_record_s"), r["truth"].get("last_window_end_s")
    return last is not None and (end is None or last - end > early_s)


def windows_beside(rs: Sequence[Row], early_s: float = EARLY_END_S) -> dict[str, Any]:
    """Beside a question, deciding nothing (the receives it reads are rs, unchanged): those whose truth is not kept
    (`E3Run.kept`) and those whose last finite 1 s window ends more than early_s before the track's last
    record, or that have none, so that s54's capture rule (the last N_FINAL finite windows) judged earlier windows."""
    early = [_key(r) | {k: r["truth"][k] for k in ("last_window_end_s", "last_record_s")} for r in rs
             if _early_end(r, early_s)]  # fmt: skip
    not_kept = [_key(r) for r in rs if not r["truth"].get("kept")]
    return {"label": BESIDE, "early_s": early_s, "not_kept": {"n": len(not_kept), "receives": not_kept},
            "early_end": {"n": len(early), "receives": early}}  # fmt: skip


# --------------------------------------------------------------------------------------- 3. the questions
def c1_where(rows: Sequence[Row], *, tol_hz: float, min_share: float, min_n: int, on_lock_hz: float,
             config: str = BASELINE) -> dict[str, Any]:  # fmt: skip
    """C1: the share of captured baseline receives with a lock grid whose carrier ends within tol_hz of a lock point."""
    cap = [r for r in rows if r["config"] == config and _captured(r)]
    no_truth = [r for r in rows if r["config"] == config and not _evaluated(r) and r["delta_hz"] is not None
                and abs(r["delta_hz"]) >= on_lock_hz]  # fmt: skip
    no_grid = [r for r in cap if r["delta_hz"] is None]
    on = [r for r in cap if r["delta_hz"] is not None and abs(r["delta_hz"]) < on_lock_hz]
    sel = [r for r in cap if r["delta_hz"] is not None and abs(r["delta_hz"]) >= on_lock_hz]
    end = [r["truth"].get("end_lock_offset_hz") for r in sel]
    within = sum(x is not None and abs(x) <= tol_hz for x in end)
    share = _share(within, len(sel))
    status, holds = _status(len(sel) >= min_n, share is not None and share >= min_share)
    return {"question": "C1", "statistic": "share of captured baseline receives with a lock grid ending within tol_hz "
            "of a 1 ms lock point", "n": len(sel), "within": within, "share": share, "status": status, "holds": holds,
            "reason": None if len(sel) >= min_n else f"{len(sel)} receives, fewer than {min_n}",
            "excluded": {"on_lock_point": len(on), "no_grid": len(no_grid), "no_truth": len(no_truth)},
            "thresholds": {"tol_hz": tol_hz, "min_share": min_share, "min_n": min_n, "on_lock_hz": on_lock_hz},
            "receives": [{"unit": r["unit"], "ghost": r["ghost"], "delta_hz": r["delta_hz"], "end_lock_offset_hz": x}
                         for r, x in zip(sel, end, strict=True)], "windows_beside": windows_beside(sel)}  # fmt: skip


def c2_code(rows: Sequence[Row], *, code_doppler_tol: float, min_end_chips: float, max_held_chips: float,
            min_share: float, on_lock_hz: float, config: str = BASELINE) -> dict[str, Any]:  # fmt: skip
    """C2: (a) captured baseline receives whose replica sits at zero code Doppler with the code error far from the
    ghost at the end; (b) baseline receives in jammed cells, not captured, whose code error stays near the ghost.
    Both leave out the receives on a lock point."""
    cfg = [r for r in rows if r["config"] == config]
    on = [r for r in cfg if r["delta_hz"] is not None and abs(r["delta_hz"]) < on_lock_hz]
    base = [r for r in cfg if r["delta_hz"] is None or abs(r["delta_hz"]) >= on_lock_hz]
    cap = [r for r in base if _captured(r)]
    drift = [r for r in cap if _code(r)["replica_code_doppler_chips_s"] is not None]
    a_ok = sum(abs(_code(r)["replica_code_doppler_chips_s"]) <= code_doppler_tol
               and _code(r)["abs_end_chips"] > min_end_chips for r in drift)  # fmt: skip
    jammed = [r for r in base if r["jammed"]]
    held = [r for r in jammed if _captured(r) is False]

    def kept(r: Row) -> bool:
        m = _code(r)["max_abs_after_onset_chips"]
        return m is not None and m <= max_held_chips

    def part(rs: Sequence[Row]) -> dict[str, Any]:
        k = sum(kept(r) for r in rs)
        return {"n": len(rs), "passing": k, "share": _share(k, len(rs))}

    b_ok = sum(kept(r) for r in held)
    sa, sb = _share(a_ok, len(drift)), _share(b_ok, len(held))
    held_beside = {"label": BESIDE, "by_block": {b: part([r for r in held if r["block"] == b])
                                                 for b in sorted({str(r["block"]) for r in held})},
                   "settled": part([r for r in held if r["truth"].get("settled")]),
                   "unsettled": part([r for r in held if not r["truth"].get("settled")])}  # fmt: skip
    assessed = bool(drift) and bool(held)
    status, holds = _status(assessed, assessed and sa is not None and sb is not None and sa >= min_share
                            and sb >= min_share)  # fmt: skip
    return {"question": "C2", "n": len(drift) + len(held), "status": status, "holds": holds,
            "reason": None if assessed else "no captured receive with a drift, or no receive held, at the baseline",
            "captured": {"n": len(drift), "passing": a_ok, "share": sa, "no_drift": len(cap) - len(drift)},
            "held": {"n": len(held), "passing": b_ok, "share": sb, "no_truth": sum(not _evaluated(r) for r in jammed)},
            "held_beside": held_beside,
            "excluded": {"on_lock_point": len(on)}, "windows_beside": windows_beside([*drift, *held]),
            "thresholds": {"code_doppler_tol": code_doppler_tol, "min_end_chips": min_end_chips,
                           "max_held_chips": max_held_chips, "min_share": min_share, "on_lock_hz": on_lock_hz}}  # fmt: skip


def _grouped_slope(x: FloatArray, s: FloatArray, n: NDArray[np.int64]) -> float:
    """The maximum-likelihood slope of logit P(y) = a + b x on grouped data (x distinct and rising, s successes of n)."""
    keep = n > 0
    x, s, nf = x[keep], s[keep], n[keep].astype(np.float64)
    if x.size < 2 or s.sum() == 0 or s.sum() == nf.sum():
        return 0.0
    pos, neg = s > 0, s < nf
    if x[pos].max() <= x[neg].min():
        return -math.inf
    if x[pos].min() >= x[neg].max():
        return math.inf
    mu = float(np.sum(nf * x) / nf.sum())
    sd = float(np.sqrt(np.sum(nf * (x - mu) ** 2) / nf.sum()))
    z = (x - mu) / sd

    def ll(a: float, b: float) -> float:
        eta = a + b * z
        return float(np.sum(s * eta - nf * np.logaddexp(0.0, eta)))

    p0 = float(s.sum() / nf.sum())
    a, b = math.log(p0 / (1 - p0)), 0.0
    for _ in range(200):
        p = expit(a + b * z)
        w, r = nf * p * (1 - p), s - nf * p
        hess = np.array([[w.sum(), (w * z).sum()], [(w * z).sum(), (w * z * z).sum()]])
        da, db = np.linalg.solve(hess, np.array([r.sum(), (r * z).sum()]))
        step, cur = 1.0, ll(a, b)
        while ll(a + step * da, b + step * db) < cur and step > 1e-12:
            step /= 2
        a, b = a + step * da, b + step * db
        if max(abs(step * da), abs(step * db)) < 1e-13:
            break
    return b / sd


def logistic_slope(x: FloatArray, y: FloatArray) -> float:
    """The maximum-likelihood slope of a logistic regression of y (0 or 1) on x, with an intercept: -inf or +inf when
    x separates the outcomes (completely or quasi-completely), 0 with one outcome or one x."""
    xu, inv = np.unique(np.asarray(x, dtype=np.float64), return_inverse=True)
    return _grouped_slope(xu, np.bincount(inv, weights=np.asarray(y, dtype=np.float64), minlength=xu.size),
                          np.bincount(inv, minlength=xu.size).astype(np.int64))  # fmt: skip


def _bands(x: FloatArray, y: FloatArray, edges: Sequence[float]) -> list[dict[str, Any]]:
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        m = ((x >= lo) if i == 0 else (x > lo)) & (x <= hi)
        k = int(y[m].sum())
        out.append({"lo_hz": lo, "hi_hz": hi, "lo_closed": i == 0, "n": int(m.sum()), "captured": k,
                    "fraction": _share(k, int(m.sum()))})  # fmt: skip
    return out


def c3_distance(rows: Sequence[Row], *, near_hz: float, near_min: float, alpha: float, permutations: int, seed: int,
                on_lock_hz: float, bands: Sequence[float] = C3_BANDS_HZ, block: str = SHIFT,
                config: str = BASELINE) -> dict[str, Any]:  # fmt: skip
    """C3: does capture fall with |delta|? The permutation test clustered by unit (module docstring) and the near
    band's fraction."""
    th = {"near_hz": near_hz, "near_min": near_min, "alpha": alpha, "permutations": permutations, "seed": seed,
          "on_lock_hz": on_lock_hz}  # fmt: skip
    sel = [r for r in rows if r["config"] == config and r["block"] == block]
    units = sorted({r["unit"] for r in sel})
    fams = sorted({r["family"] for r in sel})
    ghosts = sorted({int(r["ghost"]) for r in sel})
    delta: dict[tuple[str, int], float | None] = {(r["family"], int(r["ghost"])): r["delta_hz"] for r in sel}
    excluded = {"on_lock_point": sum(_evaluated(r) and r["delta_hz"] is not None and abs(r["delta_hz"]) < on_lock_hz
                                     for r in sel),
                "no_grid": sum(_evaluated(r) and r["delta_hz"] is None for r in sel),
                "no_truth": sum(not _evaluated(r) for r in sel)}  # fmt: skip
    xu = np.asarray(sorted({abs(d) for d in delta.values() if d is not None and abs(d) >= on_lock_hz}), np.float64)
    code = np.full((len(fams), len(ghosts)), -1, dtype=np.int64)
    for (f, g), d in delta.items():
        if d is not None and abs(d) >= on_lock_hz:
            code[fams.index(f), ghosts.index(g)] = int(np.searchsorted(xu, abs(d)))
    y = np.full((len(units), len(ghosts)), -1, dtype=np.int64)
    fam_of, level_of = {}, {}
    for r in sel:
        i = units.index(r["unit"])
        fam_of[i], level_of[i] = fams.index(r["family"]), r["level"]
        c = _captured(r)
        if c is not None:
            y[i, ghosts.index(int(r["ghost"]))] = int(c)
    obs = np.asarray([fam_of[i] for i in range(len(units))], dtype=np.int64)

    def data(assign: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        c = code[assign]
        m = (c >= 0) & (y >= 0)
        return c[m], y[m]

    def stat(assign: NDArray[np.int64]) -> float:
        c, yy = data(assign)
        return _grouped_slope(xu, np.bincount(c, weights=yy.astype(np.float64), minlength=xu.size),
                              np.bincount(c, minlength=xu.size).astype(np.int64))  # fmt: skip

    c_obs, y_obs = data(obs)
    x_obs = xu[c_obs] if c_obs.size else np.zeros(0)
    near = (x_obs >= on_lock_hz) & (x_obs <= near_hz)
    k_near = int(y_obs[near].sum())
    out: dict[str, Any] = {"question": "C3", "n": int(c_obs.size), "units": len(units), "excluded": excluded,
                           "near": {"n": int(near.sum()), "captured": k_near, "fraction": _share(k_near, int(near.sum()))},
                           "bands": _bands(x_obs, y_obs.astype(np.float64), bands), "slope": None, "p": None,
                           "windows_beside": windows_beside([r for r in sel if _evaluated(r)
                                                             and r["delta_hz"] is not None
                                                             and abs(r["delta_hz"]) >= on_lock_hz]),
                           "permutations": int(permutations), "seed": int(seed), "thresholds": th,
                           "statistic": "maximum-likelihood logistic slope of captured on |delta| (1/Hz), its "
                                        "one-sided p by permuting the family labels across units within each level"}  # fmt: skip
    if not c_obs.size or not near.any():
        out |= {"status": NOT_ASSESSED, "holds": None,
                "reason": "no receive in the shift block at the baseline" if not c_obs.size else
                f"no receive with {on_lock_hz} <= |delta| <= {near_hz} Hz"}  # fmt: skip
        return out
    slope_obs = stat(obs)
    rng = np.random.default_rng(int(seed))
    strata = [np.flatnonzero([level_of[i] == lv for i in range(len(units))])
              for lv in sorted({level_of[i] for i in range(len(units))}, key=lambda v: (v is None, v or 0.0))]  # fmt: skip
    hits = 0
    for _ in range(int(permutations)):
        perm = obs.copy()
        for idx in strata:
            perm[idx] = obs[idx][rng.permutation(idx.size)]
        hits += stat(perm) <= slope_obs
    p = (1 + hits) / (1 + int(permutations))
    frac = out["near"]["fraction"]
    status, holds = _status(True, p < alpha and frac >= near_min)
    return out | {"slope": slope_obs, "p": p, "status": status, "holds": holds, "reason": None}


def clopper_pearson_upper(x: int, n: int, conf: float) -> float:
    """The one-sided Clopper-Pearson upper bound at conf on a binomial fraction, x of n."""
    return 1.0 if x >= n else float(stats.beta.ppf(conf, x + 1, n - x))


def c4_geometry(rows: Sequence[Row], *, conf: float, max_upper: float, min_n: int, block: str = GEOMETRY,
                config: str = BASELINE) -> dict[str, Any]:  # fmt: skip
    """C4: the non-commensurate sweep's capture fraction at the baseline, its one-sided upper bound."""
    sel = [r for r in rows if r["config"] == config and r["block"] == block and _evaluated(r)]
    no_truth = sum(r["config"] == config and r["block"] == block and not _evaluated(r) for r in rows)
    x = sum(bool(_captured(r)) for r in sel)
    upper = clopper_pearson_upper(x, len(sel), conf) if sel else None
    status, holds = _status(len(sel) >= min_n, upper is not None and upper <= max_upper)
    return {"question": "C4", "n": len(sel), "captured": x, "fraction": _share(x, len(sel)), "upper": upper,
            "status": status, "holds": holds,
            "reason": None if len(sel) >= min_n else f"{len(sel)} receives, fewer than {min_n}",
            "excluded": {"no_truth": no_truth},
            "families": {f: {"grid_hz": next(r["grid_hz"] for r in sel if r["family"] == f)}
                         for f in sorted({r["family"] for r in sel})}, "windows_beside": windows_beside(sel),
            "thresholds": {"conf": conf, "max_upper": max_upper, "min_n": min_n}}  # fmt: skip


ASKS: dict[str, tuple[Callable[..., dict[str, Any]], dict[str, str]]] = {
    "C1": (c1_where, {"tol_hz": "c1_tol_hz", "min_share": "c1_min_share", "min_n": "c1_min_n",
                      "on_lock_hz": "on_lock_hz"}),
    "C2": (c2_code, {"code_doppler_tol": "c2_code_doppler_tol", "min_end_chips": "c2_min_end_chips",
                     "max_held_chips": "c2_max_held_chips", "min_share": "c2_min_share", "on_lock_hz": "on_lock_hz"}),
    "C3": (c3_distance, {"near_hz": "c3_near_hz", "near_min": "c3_near_min", "alpha": "c3_alpha",
                         "permutations": "c3_permutations", "seed": "c3_seed", "on_lock_hz": "on_lock_hz"}),
    "C4": (c4_geometry, {"conf": "c4_conf", "max_upper": "c4_max", "min_n": "c4_min_n"}),
}  # fmt: skip


def ask(rows: Sequence[Row], thresholds: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """C1 to C4 with their thresholds; a question with a threshold unset is not assessed, and says which."""
    out = {}
    for q, (fn, keys) in ASKS.items():
        used = {k: thresholds.get(k) for k in keys.values()}
        unset = sorted(k for k, v in used.items() if v is None)
        if unset:
            out[q] = {"question": q, "status": NOT_ASSESSED, "holds": None, "n": None,
                      "reason": f"thresholds unset: {unset}"}  # fmt: skip
        else:
            out[q] = fn(rows, **{arg: thresholds[k] for arg, k in keys.items()})
        out[q]["thresholds"] = used
    return out


def overall(answers: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    st = {q: str(answers[q]["status"]) for q in QUESTIONS}
    if all(s == HOLDS for s in st.values()):
        outcome = CONFIRMED
    elif FAILS in (st["C1"], st["C2"]):
        outcome = REFUTED
    else:
        outcome = PARTLY
    return {"outcome": outcome, "statuses": st, "failed": [q for q in QUESTIONS if st[q] == FAILS],
            "not_assessed": [q for q in QUESTIONS if st[q] == NOT_ASSESSED], "rule": OUTCOME_RULE}  # fmt: skip


def on_lock_point(rows: Sequence[Row], *, on_lock_hz: float, min_end_chips: float, config: str = BASELINE) -> dict:
    """Beside: the baseline's receives whose ghost sits within on_lock_hz of a lock point, read on their code."""
    sel = [r for r in rows if r["config"] == config and _evaluated(r) and r["delta_hz"] is not None
           and abs(r["delta_hz"]) < on_lock_hz]  # fmt: skip
    left = [r for r in sel if _code(r)["abs_end_chips"] > min_end_chips]
    return {"label": BESIDE, "n": len(sel), "code_left": len(left), "on_lock_hz": on_lock_hz,
            "min_end_chips": min_end_chips,
            "receives": [{"unit": r["unit"], "ghost": r["ghost"], "delta_hz": r["delta_hz"],
                          "captured": r["truth"]["captured"], "abs_end_chips": _code(r)["abs_end_chips"],
                          "replica_code_doppler_last_10s_chips_s": _code(r)["replica_code_doppler_last_10s_chips_s"]}
                         for r in sel]}  # fmt: skip


def mechanics_check(rows: Sequence[Row], *, tol_hz: float = MECHANICS["tol_hz"], min_n: int = int(MECHANICS["min_n"]),
                    min_share: float = MECHANICS["min_share"], config: str = BASELINE) -> dict[str, Any]:  # fmt: skip
    """The pilot's reading (E7-dev; decides nothing): the share of captured baseline receives with a lock grid whose
    carrier ends within tol_hz of the shifted lock point, with n; E7 stops when n >= min_n and the share is under
    min_share. Beside, the same share against the unshifted lock points."""
    sel = [r for r in rows if r["config"] == config and r["grid_hz"] is not None and _captured(r)]

    def within(key: str) -> int:
        return sum(r["truth"].get(key) is not None and abs(r["truth"][key]) <= tol_hz for r in sel)

    k, ku = within("end_lock_offset_hz"), within("end_unshifted_lock_offset_hz")
    share = _share(k, len(sel))
    return {"label": "the pilot's mechanics check (E7-dev): decides nothing", "n": len(sel), "within": k,
            "share": share, "stop": len(sel) >= min_n and share is not None and share < min_share,
            "unshifted": {"within": ku, "share": _share(ku, len(sel))},
            "rule": {"tol_hz": tol_hz, "min_n": min_n, "min_share": min_share}}  # fmt: skip


# --------------------------------------------------------------------------------------- beside
def c5_indicators(rows: Sequence[Row]) -> dict[str, Any]:
    out = {}
    for config in sorted({r["config"] for r in rows}):
        rs = [r for r in rows if r["config"] == config and _evaluated(r)]
        clean = {g: _med(r["truth"]["indicators"]["cn0_on_ghost"] for r in rs if not r["jammed"] and r["ghost"] == g)
                 for g in sorted({r["ghost"] for r in rs})}  # fmt: skip
        cap = [r for r in rs if r["jammed"] and _captured(r)]
        diff = [r["truth"]["indicators"]["cn0_captured"] - clean[r["ghost"]] for r in cap
                if r["truth"]["indicators"]["cn0_captured"] is not None and clean.get(r["ghost"]) is not None]  # fmt: skip
        lock = [x for r in cap if (x := r["truth"]["indicators"]["lock_captured"]) is not None]
        out[config] = {"captured": len(cap), "cn0_captured_median": _med(r["truth"]["indicators"]["cn0_captured"]
                                                                         for r in cap),
                       "clean_cn0_after_onset_median": {f"ghost{g}": v for g, v in clean.items()},
                       "cn0_minus_clean_median_db": _med(diff),
                       "share_cn0_within": _share(sum(d >= -C5_CN0_WITHIN_DB for d in diff), len(diff)),
                       "lock_captured_median": _med(lock),
                       "share_lock_at_least": _share(sum(x >= C5_LOCK_MIN for x in lock), len(lock))}  # fmt: skip
    return {"label": BESIDE, "draft_prediction": {"cn0_within_db": C5_CN0_WITHIN_DB, "lock_min": C5_LOCK_MIN},
            "configs": out}  # fmt: skip


def tracking_counts(rs: Sequence[Row]) -> dict[str, Any]:
    """What the receiver did on each ghost channel, from the runner's tracking episodes in its kept records
    (`e7.episodes`, unit.json's `tracking`): the receives read and those with no record (a ghost never locked, or a
    run without the record); those dropped, their drops and re-acquisitions; and those lost and never re-acquired
    (`stopped_s`), with their keys."""
    read = [r for r in rs if r.get("tracking") and r["tracking"].get("records")]
    stopped = [r for r in read if r["tracking"]["stopped_s"] is not None]
    return {"read": len(read), "no_record": len(rs) - len(read),
            "dropped": sum((r["tracking"]["drops"] or 0) > 0 for r in read),
            "drops": sum(r["tracking"]["drops"] or 0 for r in read),
            "reacquisitions": sum(r["tracking"]["reacquisitions"] or 0 for r in read), "stopped": len(stopped),
            "not_reacquired": [{"unit": r["unit"], "config": r["config"], "ghost": r["ghost"],
                                "stopped_s": r["tracking"]["stopped_s"]} for r in stopped]}  # fmt: skip


def c9_stock(rows: Sequence[Row], config: str = STOCK) -> dict[str, Any]:
    rs = [r for r in rows if r["config"] == config]
    arcs = [a for r in rs for a in (r["arcs"] or [])]
    runner = [((r["stock"] or {}).get("runner_whole_track") or {}).get("drops") or 0 for r in rs]
    replay = [(r["stock"] or {}).get("after_onset") or 0 for r in rs]
    return {"label": BESIDE, "config": config, "receives": len(rs), "with_runner_drops": sum(d > 0 for d in runner),
            "runner_drops": sum(runner), "replayed_drops_after_onset": sum(replay), "reacquired": len(arcs),
            "readings": dict(Counter(a["reading"] for a in arcs)), "tracking": tracking_counts(rs),
            "baseline_replay_drops_after_onset": sum((r["stock"] or {}).get("after_onset") or 0 for r in rows
                                                     if r["config"] == BASELINE)}  # fmt: skip


def c10_pocket(prows: Sequence[Row], unverified: Mapping[str, Any]) -> dict[str, Any]:
    ev = [r for r in prows if _evaluated(r)]
    cap = [r for r in ev if _captured(r)]
    at = [r for r in cap if r["truth"]["end_lock_offset_hz"] is not None
          and abs(r["truth"]["end_lock_offset_hz"]) <= s54.TOL_HZ]  # fmt: skip
    return {"label": BESIDE, "receiver": "Pocket SDR", "receives": len(prows), "evaluated": len(ev),
            "captured": len(cap), "captured_at_a_lock_point": len(at),
            "groups": grouped(prows, lambda r: f"{r['block']}/{r['family']}"),
            "unverified_files_not_read": dict(unverified)}  # fmt: skip


def beside(rows: Sequence[Row], prows: Sequence[Row], run: E7Run) -> dict[str, Any]:
    base = [r for r in rows if r["config"] == BASELINE]
    slow = [r for r in rows if r["config"] == SLOW]
    return {"label": BESIDE, "C5": c5_indicators(rows),
            "C6": {"label": BESIDE, "config": SLOW, "groups": grouped(slow, lambda r: str(r["block"])),
                   "families": grouped(slow, lambda r: str(r["family"]))},
            "C7": {"label": BESIDE, "config": BASELINE, "block": LEVEL,
                   "levels": grouped([r for r in base if r["block"] == LEVEL], lambda r: f"{r['level']:g}")},
            "C8": {"label": BESIDE, "block": FAST,
                   "groups": grouped([r for r in rows if r["block"] == FAST], lambda r: f"{r['family']}/{r['config']}")},
            "C9": c9_stock(rows), "C10": c10_pocket(prows, run.pocket_unverified)}  # fmt: skip


# --------------------------------------------------------------------------------------- the score
def unset_thresholds(thresholds: Mapping[str, Any]) -> list[str]:
    return sorted(k for k in THRESHOLDS if thresholds.get(k) is None)


def score(run: E7Run, thresholds: Mapping[str, Any] = THRESHOLDS, *,
          log: Callable[[str], None] = print) -> dict[str, Any]:  # fmt: skip
    if run.experiment not in (EXPERIMENT, DEV_SET):
        raise ScoreRefused(f"s58 scores E7's runs, not {run.experiment}'s")
    unset = unset_thresholds(thresholds)
    if run.confirmatory and unset:
        raise ScoreRefused(f"deciding thresholds {unset} are unset: a confirmatory E7 run is never scored without them")
    dev = run.experiment == DEV_SET
    labels = [FRONT_END_LABEL, DESIGN_LABEL, SEGMENT_LABEL]
    labels += [DEV_LABEL] if dev else [] if run.confirmatory else [NOT_CONFIRMATORY_LABEL]
    log("1. lock points")
    locks = lock_table(run)
    log("2. receives")
    rows = rows_of(run, locks, log)
    prows = pocket_rows(run, locks)
    log("3. questions")
    questions = ask(rows, thresholds)
    lock_beside: dict[str, Any] = {"label": BESIDE, "reason": "thresholds unset"}
    if thresholds.get("on_lock_hz") is not None and thresholds.get("c2_min_end_chips") is not None:
        lock_beside = on_lock_point(rows, on_lock_hz=float(thresholds["on_lock_hz"]),
                                    min_end_chips=float(thresholds["c2_min_end_chips"]))  # fmt: skip
    return {
        "label": LABEL, "labels": labels, "experiment": run.experiment, "confirmatory": run.confirmatory,
        "decides": "nothing (development data)" if dev else "C1 to C4, by the outcome rule",
        "thresholds": dict(thresholds), "thresholds_unset": unset,
        "definitions": {"configurations": {"baseline": BASELINE, "anchor": ANCHOR, "slow": SLOW, "stock": STOCK},
                        "blocks": [SHIFT, LEVEL, GEOMETRY, FAST, CLEAN], "lock_points_t_s": s54.LOCK_T_S,
                        "capture": {"window_s": s54.WINDOW_S, "min_fill": s54.MIN_FILL, "final_windows": s54.N_FINAL,
                                    "tol_hz": s54.TOL_HZ, "min_offset_hz": s54.MIN_OFFSET_HZ,
                                    "captured_from_s_after_capture": s54.CAPTURED_MARGIN_S,
                                    "drift_min_s": s54.DRIFT_MIN_S},
                        "delta": "the ghost's survey Doppler minus its nearest 1 ms lock point (Hz)",
                        "c3_bands_hz": list(C3_BANDS_HZ), "arc_skip_s": ARC_SKIP_S, "outcome_rule": OUTCOME_RULE},
        "lock_points": locks, "questions": questions, "outcome": overall(questions), "no_track": no_track(rows),
        "on_lock_point": lock_beside,
        "mechanics": mechanics_check(rows), "beside": beside(rows, prows, run),
        "summary": grouped(rows, lambda r: f"{r['block']}/{r['family']}/{r['level']}/{r['config']}/ghost{r['ghost']}"),
        "rows": rows, "pocket_rows": prows,
    }  # fmt: skip


# --------------------------------------------------------------------------------------- the tree
def _git(repo: Path, *args: str) -> bytes:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, timeout=120, check=False)
    if out.returncode != 0:
        raise ScoreRefused(f"git {' '.join(args[:2])} failed in {repo}: {out.stderr.decode().strip()!r}")
    return out.stdout


def check_clean(repo: Path = REPO, paths: Sequence[str] = ANALYSIS_PATHS) -> None:
    """No uncommitted or untracked file under the analysis paths or the record, ignored files included (s50's
    `check_clean`: the files Python imports are the tree's)."""
    dirty = _git(repo, "status", "--porcelain", "-z", "--untracked-files=all", "--ignored=matching", "--",
                 *paths, ANALYSIS).decode()  # fmt: skip
    found = sorted({e[3:] for e in dirty.split("\0") if len(e) > 3 and not e.endswith("__pycache__/")
                    and "/__pycache__/" not in e and not e.endswith(".pyc")})  # fmt: skip
    if found:
        raise ScoreRefused(f"uncommitted or untracked files under s58's analysis paths: {found[:10]}")


def check_analysis(repo: Path = REPO, paths: Sequence[str] = ANALYSIS_PATHS) -> dict[str, Any]:
    """The record committed at HEAD, its working copy equal, and the files at HEAD exactly those it records (s50's
    `check_analysis` on E7's record)."""
    raw = _git(repo, "show", f"HEAD:{ANALYSIS}")
    if (repo / ANALYSIS).read_bytes() != raw:
        raise ScoreRefused(f"{ANALYSIS}: the working copy differs from HEAD")
    rec = yaml.safe_load(raw)
    if not isinstance(rec, dict) or list(rec.get("analysis_paths", [])) != list(paths):
        raise ScoreRefused(f"{ANALYSIS} does not pin s58's paths {list(paths)}")
    commit = str(rec.get("analysis_commit"))
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"], check=False,
                      capture_output=True).returncode != 0:  # fmt: skip
        raise ScoreRefused(f"the analysis commit {commit} is not an ancestor of HEAD")
    want = rec.get("analysis_files")
    if s50.analysis_files(repo, commit, paths) != want:
        raise ScoreRefused(f"{ANALYSIS}'s files are not the analysis commit's own ({commit})")
    got = s50.analysis_files(repo, "HEAD", paths)
    if got != want:
        want = want if isinstance(want, dict) else {}
        diff = sorted(p for p in set(got) | set(want) if got.get(p) != want.get(p))
        raise ScoreRefused(f"the analysis files at HEAD differ from {ANALYSIS}'s: {diff[:10]}")
    return {"path": ANALYSIS, "sha256": hashlib.sha256(raw).hexdigest(), "analysis_commit": rec["analysis_commit"]}


def analysis_as_started(started: Mapping[str, Any], analysis: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Whether HEAD's analysis record (`check_analysis`) is the one started.json recorded at the run's start (the
    pre-registered record's `analysis`), with both SHA-256s; None without HEAD's (a run that is not confirmatory)."""
    if analysis is None:
        return None
    start = ((started.get("preregistered") or {}).get("analysis") or {}).get("sha256")
    return {"same": analysis["sha256"] == start, "head_sha256": analysis["sha256"], "started_sha256": start}


def write_analysis(repo: Path = REPO, paths: Sequence[str] = ANALYSIS_PATHS) -> Path:
    """E7's analysis record for HEAD (the design commit), on a clean tree: s50's record form on s58's paths."""
    check_clean(repo, paths)
    path = repo / ANALYSIS
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "# E7's analysis record: written by `python -m review.s58_e7 --write-analysis`, never by hand.\n"
    path.write_text(head + yaml.safe_dump(s50.analysis_record(repo, "HEAD", paths), sort_keys=False))
    return path


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s58_e7", description="s58, E7's scorer")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", type=Path, help="E7's run: <results>/E7/<run id>")
    group.add_argument("--write-analysis", action="store_true", help=f"write {ANALYSIS} for HEAD (the design commit)")
    args = ap.parse_args(argv)
    if args.write_analysis:
        path = write_analysis()
        print(f"wrote {path}")
        return path
    run = load_e7_run(args.run_dir)
    analysis = None
    if run.confirmatory:
        check_clean()
        analysis = check_analysis()
    code = git_state(CODE_PATHS)
    result = score(run, THRESHOLDS)
    meta = {"provenance": {"run_dir": str(args.run_dir), "run_id": run.run_id, "experiment": run.experiment,
                           "describe": run.describe, "confirmatory": run.confirmatory,
                           "git_verified": run.git_verified, "preregistered": run.preregistered,
                           "results_root": str(results_root()), "code": code, "analysis": analysis,
                           "analysis_as_started": analysis_as_started(run.started, analysis),
                           "thresholds": dict(THRESHOLDS), "labels": result["labels"],
                           "sources_sha256": {CODE_PATHS[0]: hashlib.sha256((REPO / CODE_PATHS[0]).read_bytes())
                                              .hexdigest()}}}  # fmt: skip
    return _common.save(STUDY, result, meta)


if __name__ == "__main__":
    main()
