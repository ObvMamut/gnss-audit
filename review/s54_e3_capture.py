"""s54, E3's capture study: exploratory, after scoring; it decides nothing. H2's outcome is s50's record
(`review/results/s50_e3.json`, scored once) and s53's dated Holm re-run; nothing here re-scores anything.

Why. s50 read log10 r = +8.18 (ghost 0) and +10.10 (ghost 1) in the swept CW of 1 MHz span and 0.1 ms period, and
+5.08 and +5.96 at 2 ms. The ridge is jammer capture: after onset the channel leaves the ghost for a lock point of
the despread jammer, while the reported C/N0 and lock test return to clean values. This study makes the checks for that
in committed, tested code, so that the paper reads its numbers from a committed file.

What it reads: E3's run through `review._e3_run.load_e3_run` (every unit's hashes verified, development data refused),
`experiments/E3.yaml` (the families, part 1) and s50's committed JSON (cross-checks: s50's own values, recomputed here
with s50's functions, must come out equal, or the study stops). It writes `review/results/s54_e3_capture.json` only.

1. Line structure (no data). For each swept-CW family of E3.yaml, from the injector's waveform
   (`sim.despread.swept_cw`, a sawtooth f0 + span frac((t + offset) / P) with f0 = f_hz - span / 2): the carrier phase
   over one period, f0 P + span P / 2 = f_hz P cycles; strictly periodic when that is a whole number (then the lines
   sit at multiples of 1 / P in the recording frame, the 30.69 MHz baseband before the front end's decimation; its
   aliases are not modelled); the injector's own samples one period apart (`inject.families.unit_waveform`, late in a
   twin) as a check. Despread by the C/A code, whose lines sit every 1 kHz (the replica's code Doppler, under 1 Hz at
   the lines near the carrier, is neglected), the lines sit every gcd(1 / P, 1 kHz). A Costas loop at T = 1 ms (the
   baseline's and the anchor's T, where the capture shows) is still when every line turns by a multiple of half a
   cycle per record: when the spacing is a multiple of 1 / (2T), at the carrier frequencies offset + k / (2T), each a
   line or a midpoint between two. Per ghost: the nearest lines, the nearest midpoint and the nearest lock point, with
   their offsets from the ghost's Doppler (the run's survey, E3.yaml's reference).
2. Truth-free indicators, from the receiver's own reduced columns only (no truth column, not even its valid flag), per
   (cell, configuration, ghost, realization) for the two 1 MHz swept-CW cells and, as controls, the two 10 MHz ones at
   the same periods and the clean twins, at all seven configurations. Windows on recording time: pre [onset - 20 s,
   onset) (records are kept from 5 s before onset, so it holds [50, 55) s), early onset [onset, onset + 10 s), the
   track's last 10 s. Per window: the fraction of adjacent records whose in-phase prompt changes sign, the medians of
   the reported C/N0, the lock test and E/P (abs_e / abs_p); in the last 10 s the prompt spectrum's peak frequency
   (records on their own index, gaps zero, Hann window; +-1 / (2T) are one frequency) and its share of power within
   2 Hz of +-1 / (2T) (+-500 Hz at T = 1 ms).
3. Truth-based (ghost truth): per 1 s window from the first valid record, the receiver-minus-ghost frequency, the
   least-squares slope of the error in cycles over the window's valid, settled records (half the window's records at
   least, else none). The final offset is the median of the last five windows; settled when those five lie within
   0.5 Hz of it; captured when settled and more than 1 Hz from 0. The capture time is the start of the final run of
   windows within 0.5 Hz of the final offset, never before onset (a window without records breaks the run). Beside:
   the seconds after onset at more than 1 Hz from the ghost, the largest offset after onset. The receiver's carrier
   frequency at the end is the ghost's Doppler plus the final offset. The code error is the ghost's true code phase
   (`inject.families.ghost_chips_at`, its chip0 and the realization's code offset) at each record's PRN-start stamp,
   wrapped to +-511.5 chips and unwrapped: about 0 while the receiver tracks the ghost's code; it drifts at the ghost's
   code Doppler (1.023 MHz f_D / f_L1) under a replica at zero code Doppler. Its drift rate is read from 2 s after the
   capture to the end (2 s at least), and over the last 10 s for every receive. The largest one-record error step is
   over adjacent valid records after onset. C/N0 and lock test medians on the ghost after onset (onset to capture) and
   captured (from 2 s after capture).
4. log10 r in the two 1 MHz cells at s50's baseline against the analysis window's end, `review._e3_ratio.log10_r` on
   `s50.matrix`'s columns before each end, leave-one-realization-out (frequency weight 0) on the whole window, and
   beside it log10 of the mean square error over the mean thermal variance on the same entries (the common drift the
   variance across realizations removes).
5. Sensitivity, exploratory: R-P4-7's reading (`s50.ghost_reading`, s50's bootstrap, seed and B) on a copy of the run
   whose cells leave out the two 1 MHz swept-CW cells (`without_cells`: the run's own data, s50 untouched), with the
   triple and outcome that reading gives beside, never replacing the record. And every intervention's ridge heights
   before and after (the 95th percentile of log10 r over the structured cells, s50's pairing), on the full grid
   (whose ratios must equal s50's) and on the reduced one.
6. Lock and NWPR: the stock lock rule replayed (`sdr.lock.would_drop`, `stock_rule`; valid at T = 1 ms only) on the
   kept records, which start 5 s before onset, so the replay's pull-in skips about 6 s and a drop within a second of
   onset is not seen: the drops after onset, before and after the capture time, beside the runner's own count over
   the whole track (unit.json). At the baseline, the share of records whose NWPR C/N0 (`s50.cn0_series`, M2-NWPR) is
   undefined, over the records whole NWPR blocks cover, before onset, on the ghost and captured.

Labels: the study carries LABEL; every truth-based number is "conditional, exploratory; front-end premise unresolved;
design committed locally; no third-party timestamp" (s50.LABELS).

Run: `uv run python -m review.s54_e3_capture --run-dir <results>/E3/8e38fa9eaa18`. The JSON records git's status of
CODE_PATHS and the SHA-256 of this file as it ran.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from numpy.typing import NDArray

from gnssaudit.eval.ghost_scoring import GRID_S, grid_records
from gnssaudit.inject.families import Disturbance, GhostSpec, disturbance_seed, ghost_chips_at, unit_waveform
from gnssaudit.paths import results_root
from gnssaudit.sdr.lock import stock_rule, would_drop
from gnssaudit.signals import carrier_hz
from gnssaudit.uq.baselines import b3_sigma_rad
from review import _common
from review import s50_e3 as s50
from review._e3_ratio import log10_r, ridge_height
from review._e3_run import E3Run, load_e3_run
from review.s40_e4_cal import git_state

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
ComplexArray = NDArray[np.complex128]

STUDY = "s54_e3_capture"
REPO = Path(__file__).resolve().parents[1]
CODE_PATHS = ("review/s54_e3_capture.py", "review/s50_e3.py", "review/_e3_run.py", "review/_e3_ratio.py",
              "review/_e3_cn0.py")  # fmt: skip
S50_JSON = "review/results/s50_e3.json"
E3_YAML = "experiments/E3.yaml"
LABEL = ("exploratory, after scoring; decides nothing (H2's outcome is s50's and s53's record); conditional, "
         "exploratory; front-end premise unresolved; design committed locally; no third-party timestamp")  # fmt: skip
TRUTH_LABEL = "; ".join(s50.LABELS)
NO_DATA_LABEL = "no data: the injector's waveform and the C/A code's lines, from experiments/E3.yaml"
TRUTH_FREE_LABEL = "truth-free: the receiver's own reduced columns (prompts, reported C/N0, lock test, E and P)"

CAPTURE_CELLS = ("swept_cw-1M-0p1ms", "swept_cw-1M-2ms")
CONTROL_CELLS = ("swept_cw-10M-0p1ms", "swept_cw-10M-2ms")
CLEAN = "clean"
CA_PERIOD_S = Fraction(1, 1000)  # the C/A code repeats every 1 ms: its lines sit every 1 kHz
CHIP_RATE = 1.023e6
CHIP0 = (17.3, 101.0)  # ghost i's code phase at sample 0, 17.3 + 101 i chips (`experiments.e2`, the segment's ghosts)
LOCK_T_S = 1e-3  # the Costas lock points are read at T = 1 ms (module docstring, 1)
PERIODICITY_AT_S, PERIODICITY_SEED, PERIODICITY_N = 110.0, 54, 4096
PRE_S, EARLY_S, LAST_S = 20.0, 10.0, 10.0
GAP = 1.5  # records closer than 1.5 T are adjacent
NYQUIST_BAND_HZ = 2.0
WINDOW_S, MIN_FILL = 1.0, 0.5
TOL_HZ, MIN_OFFSET_HZ, N_FINAL = 0.5, 1.0, 5
CAPTURED_MARGIN_S, DRIFT_MIN_S = 2.0, 2.0
STOCK_T_S = 1e-3  # `sdr.lock`'s replay is valid at T = 1 ms
WINDOW_ENDS_S = (70.0, 80.0, 90.0, 100.0, 110.0)


class StudyRefused(RuntimeError):
    """s54 stops: an input is not the committed one, or a value recomputed with s50's functions is not s50's."""


# --------------------------------------------------------------------------------------- 1. line structure
def _q(x: float) -> Fraction:
    """A float as the decimal it was written as (0.0001 is 1/10000)."""
    return Fraction(repr(float(x)))


def phase_advance_cycles(span_hz: float, period_s: float, f_hz: float = 0.0) -> Fraction:
    """swept_cw's carrier phase over one period, f0 P + span P / 2 with f0 = f_hz - span / 2: that is f_hz P."""
    span, p = _q(span_hz), _q(period_s)
    return (_q(f_hz) - span / 2) * p + span * p / 2


@dataclass(frozen=True)
class Comb:
    """Lines at offset + n spacing (Hz), offset in [0, spacing)."""

    spacing: Fraction
    offset: Fraction


def comb(span_hz: float, period_s: float, f_hz: float = 0.0) -> Comb:
    """The sweep's lines: x(t + P) = x(t) exp(2 pi i a), a the phase advance, so they sit at (a + n) / P."""
    a = phase_advance_cycles(span_hz, period_s, f_hz)
    p = _q(period_s)
    return Comb(1 / p, (a - math.floor(a)) / p)


def _gcd(a: Fraction, b: Fraction) -> Fraction:
    d = a.denominator * b.denominator // math.gcd(a.denominator, b.denominator)
    return Fraction(math.gcd(int(a * d), int(b * d)), d)


def despread(c: Comb, code_period_s: Fraction = CA_PERIOD_S) -> Comb:
    """The product of the jammer's lines and the code's (every 1 / code period): offset + gcd(spacings) Z."""
    s = _gcd(c.spacing, 1 / code_period_s)
    return Comb(s, c.offset % s)


def costas_grid(c: Comb, t_s: float) -> Fraction | None:
    """The carrier frequencies at which every line turns by a multiple of half a cycle per record of T: the grid step
    1 / (2T) when the spacing is a multiple of it, else None (no carrier holds every line still mod pi)."""
    t = _q(t_s)
    return 1 / (2 * t) if (2 * c.spacing * t).denominator == 1 else None


def _kind(c: Comb, f: Fraction) -> str:
    x = (f - c.offset) / c.spacing
    if x.denominator == 1:
        return "line"
    return "midpoint" if (x - Fraction(1, 2)).denominator == 1 else "other"


def _at(f: Fraction, ref: Fraction) -> dict[str, float]:
    return {"hz": float(f), "offset_hz": float(f - ref)}


def lock_point(c: Comb, f_hz: float, t_s: float) -> dict[str, Any] | None:
    """The Costas lock point nearest f_hz, its kind (line or midpoint) and its offset from f_hz."""
    step = costas_grid(c, t_s)
    if step is None:
        return None
    f = _q(f_hz)
    p = c.offset + round((f - c.offset) / step) * step
    return {"hz": float(p), "kind": _kind(c, p), "offset_hz": float(p - f)}


def nearest(c: Comb, f_hz: float) -> dict[str, dict[str, float]]:
    """The lines either side of f_hz and the nearest midpoint between two lines."""
    f = _q(f_hz)
    below = c.offset + math.floor((f - c.offset) / c.spacing) * c.spacing
    mid = c.offset + (round((f - c.offset) / c.spacing - Fraction(1, 2)) + Fraction(1, 2)) * c.spacing
    return {"line_below": _at(below, f), "line_above": _at(below + c.spacing, f), "midpoint": _at(mid, f)}


def line_structure(family: Mapping[str, Any], ghosts: Sequence[tuple[int, float]], t_s: float = LOCK_T_S) -> dict:
    """Part 1's row for one swept-CW family and the ghosts (PRN, Doppler)."""
    span, period, f_hz = float(family["span_hz"]), float(family["period_s"]), float(family.get("f_hz", 0.0))
    a = phase_advance_cycles(span, period, f_hz)
    c = comb(span, period, f_hz)
    d = despread(c)
    grid = costas_grid(d, t_s)
    return {"span_hz": span, "period_s": period, "f_hz": f_hz, "phase_advance_cycles": float(a),
            "strictly_periodic": a.denominator == 1, "line_spacing_hz": float(c.spacing),
            "line_offset_hz": float(c.offset), "despread_spacing_hz": float(d.spacing),
            "despread_offset_hz": float(d.offset), "costas": {"t_s": t_s, "grid_hz": None if grid is None else float(grid)},
            "ghosts": [{"prn": int(prn), "doppler_hz": float(f), **nearest(d, f), "lock_point": lock_point(d, f, t_s)}
                       for prn, f in ghosts]}  # fmt: skip


def periodicity_check(family: Mapping[str, Any], fs_hz: float, at_s: float = PERIODICITY_AT_S) -> float:
    """max |x(n + N_P) - x(n)| over PERIODICITY_N samples of the injector's own unit waveform, N_P the period in
    samples, from at_s into a twin: about 0 when the sweep is strictly periodic on the sample grid."""
    n_p = float(family["period_s"]) * fs_hz
    if abs(n_p - round(n_p)) > 1e-6:
        raise ValueError(f"a period of {family['period_s']} s is not a whole number of samples at {fs_hz} Hz")
    params = {k: float(v) for k, v in family.items() if k != "kind"}
    d = Disturbance(family["kind"], params, 0.0, 0.0, 70.0, PERIODICITY_SEED)
    x = unit_waveform(d, round(at_s * fs_hz), round(n_p) + PERIODICITY_N, fs_hz)
    return float(np.max(np.abs(x[round(n_p) :] - x[:PERIODICITY_N])))


# --------------------------------------------------------------------------------------- 2. truth-free
@dataclass(frozen=True)
class Track:
    """One ghost channel of one receive, every kept record in time order; err_cyc and ok None without truth."""

    t: FloatArray
    err_cyc: FloatArray | None
    ok: BoolArray | None
    cn0: FloatArray
    prompts: ComplexArray
    lock: FloatArray
    e_over_p: FloatArray


def _median(x: FloatArray) -> float | None:
    return float(np.median(x)) if x.size else None


def flip_fraction(t: FloatArray, i: FloatArray, t_s: float) -> float:
    """The share of adjacent record pairs whose in-phase prompt changes sign (NaN without a pair)."""
    adj = np.diff(t) < GAP * t_s
    if not adj.any():
        return float("nan")
    return float(np.mean((np.sign(i[1:]) != np.sign(i[:-1]))[adj]))


def prompt_spectrum(t: FloatArray, prompts: ComplexArray, t_s: float) -> tuple[float, float]:
    """The prompts' peak frequency and the share of their power within NYQUIST_BAND_HZ of +-1 / (2T): the records on
    their own index (a gap is zeros), a Hann window."""
    n = np.rint((t - t[0]) / t_s).astype(np.int64)
    dense = np.zeros(int(n[-1]) + 1, dtype=np.complex128)
    dense[n] = prompts
    s = np.abs(np.fft.fft(dense * np.hanning(dense.size))) ** 2
    f = np.fft.fftfreq(dense.size, t_s)
    band = np.abs(np.abs(f) - 1 / (2 * t_s)) <= NYQUIST_BAND_HZ
    return float(f[np.argmax(s)]), float(s[band].sum() / s.sum())


def windows(t_end: float, onset_s: float, pre_s: float = PRE_S) -> dict[str, tuple[float, float]]:
    return {"pre": (onset_s - pre_s, onset_s), "early_onset": (onset_s, onset_s + EARLY_S),
            "last_10s": (t_end - LAST_S, math.inf)}  # fmt: skip


def truth_free(trk: Track, t_s: float, *, onset_s: float, pre_s: float = PRE_S) -> dict[str, dict[str, Any]]:
    """Part 2's windows of one track (module docstring)."""
    t = trk.t
    out: dict[str, dict[str, Any]] = {}
    for name, (lo, hi) in windows(float(t[-1]), onset_s, pre_s).items():
        m = (t >= lo) & (t < hi)
        w: dict[str, Any] = {"from_s": lo, "to_s": hi if math.isfinite(hi) else float(t[-1]), "records": int(m.sum()),
                             "first_s": float(t[m][0]) if m.any() else None,
                             "flip_fraction": flip_fraction(t[m], trk.prompts.real[m], t_s),
                             "cn0_median": _median(trk.cn0[m]), "lock_median": _median(trk.lock[m]),
                             "e_over_p_median": _median(trk.e_over_p[m])}  # fmt: skip
        if name == "last_10s" and m.sum() > 1:
            w["peak_hz"], w["nyquist_share"] = prompt_spectrum(t[m], trk.prompts[m], t_s)
        out[name] = w
    return out


# --------------------------------------------------------------------------------------- 3. truth-based
def slope(t: FloatArray, y: FloatArray) -> float:
    tc = t - t.mean()
    return float(np.dot(tc, y - y.mean()) / np.dot(tc, tc))


def window_offsets(t: FloatArray, e_cyc: FloatArray, ok: BoolArray, starts: FloatArray, t_s: float,
                   width_s: float = WINDOW_S) -> FloatArray:  # fmt: skip
    """Per window [start, start + width): the slope of the error (cycles) over its valid records, in Hz; NaN with
    fewer than MIN_FILL of the window's records. t rises."""
    need = math.ceil(MIN_FILL * width_s / t_s)
    lo = np.searchsorted(t, starts, side="left")
    hi = np.searchsorted(t, starts + width_s, side="left")
    out = np.full(starts.size, np.nan)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        m = ok[a:b]
        if np.count_nonzero(m) >= need:
            out[k] = slope(t[a:b][m], e_cyc[a:b][m])
    return out


def capture(starts: FloatArray, df: FloatArray, onset_s: float, *, tol_hz: float = TOL_HZ,
            min_offset_hz: float = MIN_OFFSET_HZ, n_final: int = N_FINAL, width_s: float = WINDOW_S) -> dict[str, Any]:  # fmt: skip
    """Part 3's capture rule on the window offsets (module docstring)."""
    fin = np.isfinite(df)
    idx = np.flatnonzero(fin)
    last = df[idx[-n_final:]]
    final = float(np.median(last)) if last.size else float("nan")
    settled = bool(last.size == n_final and np.all(np.abs(last - final) <= tol_hz))
    captured = settled and abs(final) > min_offset_hz
    t_cap = None
    if captured:
        i = int(idx[-1])
        while i > 0 and abs(df[i - 1] - final) <= tol_hz:  # a NaN window (no records) breaks the run
            i -= 1
        t_cap = float(max(starts[i], onset_s))
    post = fin & (starts >= onset_s)
    off = post & (np.abs(np.where(fin, df, 0.0)) > min_offset_hz)
    return {"final_offset_hz": final, "settled": settled, "captured": captured, "t_capture_s": t_cap,
            "off_ghost_s": float(width_s * np.count_nonzero(off)),
            "max_abs_offset_hz": float(np.max(np.abs(df[post]))) if post.any() else None}  # fmt: skip


def code_error_chips(g: GhostSpec, t: FloatArray) -> FloatArray:
    """The ghost's true code phase at the receiver's PRN-start stamps t (recording time), wrapped to +-511.5 chips and
    unwrapped: 0 when the replica sits on the ghost's code."""
    return np.unwrap(np.mod(ghost_chips_at(g, t) + 511.5, 1023.0) - 511.5, period=1023.0)


def max_step(t: FloatArray, e_cyc: FloatArray, ok: BoolArray, t_s: float, after_s: float) -> float | None:
    """The largest |error step| (cycles) between adjacent valid records, both at or after after_s."""
    pair = ok[1:] & ok[:-1] & (t[:-1] >= after_s) & (np.diff(t) < GAP * t_s)
    return float(np.max(np.abs(np.diff(e_cyc))[pair])) if pair.any() else None


def _drift(t: FloatArray, y: FloatArray, m: BoolArray) -> float | None:
    return slope(t[m], y[m]) if m.any() and t[m][-1] - t[m][0] >= DRIFT_MIN_S else None


# --------------------------------------------------------------------------------------- 6. lock and NWPR
def stock_drops(t: FloatArray, lock: FloatArray, cn0: FloatArray, *, channel: int, prn: int,
                signal: str = "1C") -> FloatArray:  # fmt: skip
    """The stock rule's would-be drops (recording time) replayed on these records (`sdr.lock.would_drop`)."""
    tab = pa.table({"channel": np.full(t.size, channel, np.int16), "prn": np.full(t.size, prn, np.int16),
                    "t_rx_s": t, "lock_test": lock, "cn0_dbhz": cn0})  # fmt: skip
    d = would_drop(tab, stock_rule(signal))
    return np.asarray(d.column("t_drop_s").to_numpy(), dtype=np.float64).reshape(-1)


def split_drops(drops: FloatArray, onset_s: float, t_capture_s: float | None) -> dict[str, int | None]:
    after = drops[drops >= onset_s]
    if t_capture_s is None:
        return {"after_onset": int(after.size), "before_capture": None, "after_capture": None}
    return {"after_onset": int(after.size), "before_capture": int(np.count_nonzero(after < t_capture_s)),
            "after_capture": int(np.count_nonzero(after >= t_capture_s))}  # fmt: skip


def nwpr_covered(t: FloatArray, prompts: ComplexArray, t_s: float) -> BoolArray:
    """The records a whole NWPR block covers, placed as `s50.cn0_series` places them (bit edge, 50 blocks of 20)."""
    n = np.rint((t - t[0]) / t_s).astype(np.int64)
    dense = np.full(int(n[-1]) + 1, np.nan + 0j)
    dense[n] = prompts
    o = s50.bit_edge(dense)
    span = s50.NWPR_M * s50.NWPR_BLOCKS
    return (n >= o) & (n < o + (dense.size - o) // span * span)


def nwpr_nan_share(t: FloatArray, prompts: ComplexArray, reported: FloatArray, t_s: float,
                   wins: Mapping[str, tuple[float, float]]) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Per window, the share of covered records whose M2-NWPR C/N0 is undefined, and how many records that reads."""
    nw = s50.cn0_series(t, prompts, reported, "M2-NWPR", t_s)
    cov = nwpr_covered(t, prompts, t_s)
    out = {}
    for name, (lo, hi) in wins.items():
        m = cov & (t >= lo) & (t < hi)
        out[name] = {"nan_share": float(np.mean(np.isnan(nw[m]))) if m.any() else None,
                     "covered_records": int(np.count_nonzero(m))}  # fmt: skip
    return out


# --------------------------------------------------------------------------------------- one receive
def onset_s(run: E3Run, unit: str) -> float:
    clock = run.units[unit].clock
    return clock.sample_start / clock.fs_native_hz + float(run.spec["onset_s"])


def survey_ghosts(run: E3Run) -> list[tuple[int, float]]:
    """(PRN, Doppler) of each ghost in the run's own survey, ghost 0 first, checked against the loader's channels."""
    (seg,) = run.spec["segments"]
    got = [(int(p), float(d)) for p, d in run.summary["survey_check"][seg]["ghosts"]]
    if [p for p, _ in got] != [p for _, p in run.ghosts]:
        raise StudyRefused(f"the survey's ghosts {got} are not the run's channels {run.ghosts}")
    return got


def ghost_spec(run: E3Run, unit: str, g: int) -> GhostSpec:
    """Ghost g of the unit as the injector drew it (`experiments.e2`'s segment ghosts, `e4.disturbances`' code offset);
    unit.json's hash was verified by the loader."""
    rec = json.loads((run.run_dir / "units" / unit / "unit.json").read_text())
    prn, dop = survey_ghosts(run)[g]
    return GhostSpec(prn=prn, doppler_hz=dop, doppler_rate_hzps=0.0, cn0_db_hz=float(run.spec["ghosts"]["cn0_db_hz"]),
                     chip0=CHIP0[0] + CHIP0[1] * g, seed=disturbance_seed(int(run.spec["seed"]), 0, 0, g),
                     code_offset_chips=float(rec["unit"]["code_offsets_chips"][g]))  # fmt: skip


def read_track(run: E3Run, unit: str, config: str, ch: int) -> Track:
    r = run.receive(unit, config)
    truth = r["truth"].get(str(ch))
    path = run.run_dir / "units" / unit / config / f"iw_ch{ch}.parquet"
    iw = pq.read_table(path, columns=["sample_count", "cn0_dbhz", "lock_test", "abs_e", "abs_p", "prompt_i",
                                      "prompt_q"])  # fmt: skip

    def col(name: str) -> FloatArray:
        return iw.column(name).to_numpy().astype(np.float64)

    if truth is not None and bool(truth["computed"]):
        s = run.series(unit, config, ch)  # the loader's check: truth and reduced columns are the same records
        t, err, ok, cn0, prompts = s.t, s.err_rad / (2 * np.pi), s.ok, s.cn0_dbhz, s.prompts
    else:
        t = run.units[unit].clock.file_time(iw.column("sample_count").to_numpy())
        err, ok, cn0, prompts = None, None, col("cn0_dbhz"), col("prompt_i") + 1j * col("prompt_q")
    if not np.all(np.diff(t) > 0):
        raise StudyRefused(f"{path}: the records are not in time order")
    return Track(t, err, ok, cn0, prompts, col("lock_test"), col("abs_e") / col("abs_p"))


def receive_row(run: E3Run, unit: str, config: str, g: int, *, ghost: GhostSpec | None = None) -> dict[str, Any]:
    """Parts 2, 3 and 6 for one (unit, configuration, ghost). `ghost` overrides the unit's own ghost (tests)."""
    ch, prn = run.ghosts[g]
    rx = run.receivers[config]
    u = run.units[unit]
    t0 = onset_s(run, unit)
    trk = read_track(run, unit, config, ch)
    row: dict[str, Any] = {"unit": unit, "cell": u.family or CLEAN, "config": config, "ghost": g, "channel": ch,
                           "prn": prn, "realization": u.realization, "t_s": rx.t_s,
                           "truth_free": truth_free(trk, rx.t_s, onset_s=t0)}  # fmt: skip
    truth: dict[str, Any] = {"computed": trk.err_cyc is not None, "kept": run.kept(unit, config, ch)}
    t_cap = None
    if trk.err_cyc is not None and trk.ok is not None and trk.ok.any():
        t, e, ok = trk.t, trk.err_cyc, trk.ok
        gs = ghost or ghost_spec(run, unit, g)
        dop = gs.doppler_hz
        starts = np.arange(np.floor(t[ok].min()), t[-1] - WINDOW_S, WINDOW_S)
        cap = capture(starts, window_offsets(t, e, ok, starts, rx.t_s), t0)
        t_cap = cap["t_capture_s"]
        code = code_error_chips(gs, t)
        wins = windows(float(t[-1]), t0)
        pre, last = ((t >= a) & (t < b) for a, b in (wins["pre"], wins["last_10s"]))
        on = (t >= t0) & (t < (t_cap if t_cap is not None else math.inf))
        captured = t >= t_cap + CAPTURED_MARGIN_S if t_cap is not None else np.zeros(t.size, dtype=bool)
        truth |= {**cap, "doppler_hz": dop, "rx_carrier_hz": dop + cap["final_offset_hz"],
                  "max_step_cyc": max_step(t, e, ok, rx.t_s, t0), "end_error_cyc": float(e[ok][-1]),
                  "cn0_on_ghost": _median(trk.cn0[on]), "cn0_captured": _median(trk.cn0[captured]),
                  "lock_on_ghost": _median(trk.lock[on]), "lock_captured": _median(trk.lock[captured]),
                  "code": {"pre_median_chips": _median(code[pre]), "last_10s_median_chips": _median(code[last]),
                           "drift_after_capture_chips_s": _drift(t, code, captured),
                           "drift_last_10s_chips_s": _drift(t, code, last),
                           "ghost_code_doppler_chips_s": CHIP_RATE * dop / carrier_hz("G", "1C")}}  # fmt: skip
    row["truth"] = truth
    row["stock"] = None
    if rx.t_s == STOCK_T_S:
        drops = stock_drops(trk.t, trk.lock, trk.cn0, channel=ch, prn=prn, signal=str(run.spec.get("template", "1C")))
        runner = (run.receive(unit, config).get("stock_lock_verdict") or {}).get(str(ch))
        row["stock"] = {"drops_after_onset_s": [float(x) for x in drops if x >= t0], **split_drops(drops, t0, t_cap),
                        "runner_whole_track": runner}  # fmt: skip
    row["nwpr"] = None
    if config == s50.BASELINE:
        t_end = math.inf
        wins = {"pre": (t0 - PRE_S, t0), "on_ghost": (t0, t_cap if t_cap is not None else t_end)}
        if t_cap is not None:
            wins["captured"] = (t_cap + CAPTURED_MARGIN_S, t_end)
        row["nwpr"] = nwpr_nan_share(trk.t, trk.prompts, trk.cn0, rx.t_s, wins)
    return row


# --------------------------------------------------------------------------------------- summaries
def _span(xs: Iterable[float | None]) -> list[float] | None:
    v = [float(x) for x in xs if x is not None and math.isfinite(x)]
    return [min(v), max(v)] if v else None


def _med(xs: Iterable[float | None]) -> float | None:
    v = [float(x) for x in xs if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else None


def _sum(xs: Iterable[int | None]) -> int | None:
    v = [int(x) for x in xs if x is not None]
    return sum(v) if v else None


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per (cell, configuration, ghost): counts, ranges over realizations and medians of the realizations' medians."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(f"{r['cell']}/{r['config']}/ghost{r['ghost']}", []).append(r)
    out = {}
    for key, rs in groups.items():
        tr = [r["truth"] for r in rs if r["truth"]["computed"] and "captured" in r["truth"]]
        cap = [x for x in tr if x["captured"]]
        tf = {w: {"flip_fraction": _span(r["truth_free"][w]["flip_fraction"] for r in rs),
                  "flip_fraction_median": _med(r["truth_free"][w]["flip_fraction"] for r in rs),
                  **{k: _med(r["truth_free"][w][k] for r in rs) for k in ("cn0_median", "lock_median",
                                                                          "e_over_p_median")}}
              for w in ("pre", "early_onset", "last_10s")}  # fmt: skip
        tf["last_10s"]["nyquist_share"] = _span(r["truth_free"]["last_10s"].get("nyquist_share") for r in rs)
        tf["last_10s"]["peak_hz"] = [r["truth_free"]["last_10s"].get("peak_hz") for r in rs]
        stock = [r["stock"] for r in rs if r["stock"] is not None]
        nwpr = [r["nwpr"] for r in rs if r["nwpr"] is not None]
        out[key] = {
            "realizations": len(rs), "computed": len(tr), "kept": sum(bool(r["truth"]["kept"]) for r in rs),
            "captured": len(cap), "captured_realizations": [r["realization"] for r in rs if r["truth"].get("captured")],
            "unsettled_realizations": [r["realization"] for r in rs if r["truth"].get("settled") is False],
            "t_capture_s": _span(x["t_capture_s"] for x in cap),
            "rx_carrier_hz_captured": _span(x["rx_carrier_hz"] for x in cap),
            "final_offset_hz": _span(x["final_offset_hz"] for x in tr), "off_ghost_s": _span(x["off_ghost_s"] for x in tr),
            "max_step_cyc": _span(x["max_step_cyc"] for x in tr), "truth_free": tf,
            "cn0_on_ghost": _med(x["cn0_on_ghost"] for x in tr), "cn0_captured": _med(x["cn0_captured"] for x in cap),
            "lock_on_ghost": _med(x["lock_on_ghost"] for x in tr), "lock_captured": _med(x["lock_captured"] for x in cap),
            "code_drift_after_capture_chips_s": _span(x["code"]["drift_after_capture_chips_s"] for x in cap),
            "code_drift_last_10s_chips_s": _span(x["code"]["drift_last_10s_chips_s"] for x in tr),
            "code_pre_median_chips": _span(x["code"]["pre_median_chips"] for x in tr),
            "ghost_code_doppler_chips_s": tr[0]["code"]["ghost_code_doppler_chips_s"] if tr else None,
            "stock": None if not stock else {
                "after_onset": _sum(s["after_onset"] for s in stock),
                "before_capture": _sum(s["before_capture"] for s in stock),
                "after_capture": _sum(s["after_capture"] for s in stock),
                "runner_whole_track": _sum((s["runner_whole_track"] or {}).get("drops") for s in stock)},
            "nwpr_nan_share": None if not nwpr else {w: _span((n.get(w) or {}).get("nan_share") for n in nwpr)
                                                     for w in ("pre", "on_ghost", "captured")},
        }  # fmt: skip
    return out


# --------------------------------------------------------------------------------------- 4. window end
def grid_times(run: E3Run, units: Sequence[str], config: str, ch: int) -> FloatArray:
    """The analysis epochs (s) of `s50.matrix`'s columns, built as it builds them."""
    t_s = run.receivers[config].t_s
    keys = []
    for u in units:
        if not run.kept(u, config, ch):
            continue
        s = run.series(u, config, ch)
        sel = grid_records(s.t, GRID_S, t_s) & s.ok & (s.t >= run.analysis_start(u))
        keys.append(np.rint(s.t[sel] / GRID_S))
    return np.unique(np.concatenate(keys)) * GRID_S if keys else np.empty(0)


def window_end_table(run: E3Run, units: Sequence[str], config: str, ch: int,
                     ends: Sequence[float] = WINDOW_ENDS_S) -> dict[str, Any]:  # fmt: skip
    """Part 4 for one (cell, configuration, ghost)."""
    rx = run.receivers[config]
    m = s50.matrix(run, units, config, ch)
    times = grid_times(run, units, config, ch)
    if times.size != m.err.shape[1]:
        raise StudyRefused(f"{times.size} analysis epochs rebuilt, s50's matrix has {m.err.shape[1]}")

    def r(cols: BoolArray | None = None, counts: NDArray[np.int64] | None = None) -> float:
        e, c = (m.err, m.cn0) if cols is None else (m.err[:, cols], m.cn0[:, cols])
        return float(log10_r(e, c, rx.bn_eff_hz, rx.t_s, counts))

    k = m.err.shape[0]
    loo = [r(counts=np.where(np.arange(k) == i, 0, 1).astype(np.int64)) for i in range(k)]
    held = np.isfinite(m.err) & np.isfinite(m.cn0)
    th2 = float(np.mean(b3_sigma_rad(m.cn0[held], rx.bn_eff_hz, rx.t_s) ** 2))
    return {"present": list(m.present), "epochs": int(times.size),
            "first_epoch_s": float(times[0]) if times.size else None,
            "last_epoch_s": float(times[-1]) if times.size else None,
            "ends": {f"{t_end:g}": r(times < t_end) for t_end in ends}, "full": r(), "leave_one_out": loo,
            "leave_one_out_range": [min(loo), max(loo)],
            "log10_mse_over_thermal": float(np.log10(np.mean(m.err[held] ** 2) / th2))}  # fmt: skip


# --------------------------------------------------------------------------------------- 5. sensitivity
@dataclass(frozen=True)
class _Without(E3Run):
    """The run with some families' cells left out of `cells()`, which s50's grid reads; every other datum the run's."""

    dropped: frozenset[str] = frozenset()

    def cells(self) -> dict[tuple[str, float], tuple[str, ...]]:
        return {c: u for c, u in super().cells().items() if c[0] not in self.dropped}


def without_cells(run: E3Run, drop: Collection[str]) -> E3Run:
    return _Without(**{f.name: getattr(run, f.name) for f in fields(run)}, dropped=frozenset(drop))


def sensitivity(run: E3Run, drop: Collection[str], *, n_boot: int = s50.N_BOOT, seed: int | None = None) -> dict:
    """s50's ghost reading with the families `drop` left out of the grid, s50's bootstrap (draws by K from the seed)."""
    less = without_cells(run, drop)
    s50.check_cells(less)
    seed = int(run.spec["seed"]) if seed is None else seed
    drawn: dict[int, NDArray[np.int64]] = {}

    def counts_of(k: int) -> NDArray[np.int64]:
        if k not in drawn:
            drawn[k] = s50.draw_counts(k, n_boot, seed)
        return drawn[k]

    per = [s50.ghost_reading(less, ch, g, counts_of) for g, (ch, _) in enumerate(run.ghosts)]
    trip = s50.triple(per)
    return {"dropped": sorted(drop), "n_boot": n_boot, "seed": seed, "per_ghost": per, "triple": trip,
            "outcome": s50.outcome(trip),
            "note": "R-P4-7's reading on a reduced grid, beside the record; it decides nothing and replaces nothing"}  # fmt: skip


def intervention_thetas(run: E3Run, ch: int, ghost: int) -> dict[str, Any]:
    """log10 r per structured cell before and after each intervention, as s50's reading pairs them (point values), and
    M3's on- and off-line cells on ghost 0."""
    grid = s50._cells(run)
    by_cell = run.cells()

    def theta(
        cell: tuple[str, float], config: str, kind: str = "reported", keep: Sequence[bool] | None = None
    ) -> float:
        units = by_cell[cell]
        m = s50.matrix(run, units, config, ch, kind, keep)
        return s50.estimate(run, m, config, np.ones((1, len(units)), dtype=np.int64)).theta

    out: dict[str, Any] = {}
    base = {c: theta(c, s50.BASELINE) for c in grid["structured"]}
    for name, after_cfg in s50.CONFIG_INTERVENTIONS.items():
        if after_cfg not in run.receivers:
            continue
        pairs = {c: [run.kept(u, s50.BASELINE, ch) and run.kept(u, after_cfg, ch) for u in by_cell[c]]
                 for c in grid["structured"]}  # fmt: skip
        out[name] = {c: (theta(c, s50.BASELINE, keep=pairs[c]), theta(c, after_cfg, keep=pairs[c]))
                     for c in grid["structured"]}  # fmt: skip
    for name in s50.CN0_INTERVENTIONS:
        out[name] = {c: (base[c], theta(c, s50.BASELINE, name)) for c in grid["structured"]}
    m3 = run.spec.get("m3")
    if ghost == 0 and m3:
        out["M3"] = {
            side: {c: theta(c, s50.BASELINE) for c in grid["m3"] if c[0] in m3[side]} for side in ("off", "on")
        }
    return out


def heights(thetas: Mapping[str, Any], drop: Collection[str] = ()) -> dict[str, Any]:
    """Each intervention's ridge heights before and after and their ratio, over the structured cells not in drop that
    have a log10 r both before and after (s50's `height_ratio`); M3's over its finite on- and off-line cells."""
    out: dict[str, Any] = {}
    for name, v in thetas.items():
        if name == "M3":
            on, off = ([x for x in v[side].values() if math.isfinite(x)] for side in ("on", "off"))
            if on and off:
                hb, ha = ridge_height(off), ridge_height(on)
                out[name] = {"assessed": True, "cells": {s50._cell_name(c): x for side in ("off", "on")
                                                         for c, x in v[side].items()},
                             "height_before": hb, "height_after": ha, "ratio": ha / hb}  # fmt: skip
            continue
        kept = {c: ba for c, ba in v.items() if c[0] not in drop}
        both = [ba for ba in kept.values() if math.isfinite(ba[0]) and math.isfinite(ba[1])]
        cells = {s50._cell_name(c): {"before": ba[0], "after": ba[1]} for c, ba in kept.items()}
        if not both:
            out[name] = {"assessed": False, "cells": cells}
            continue
        hb, ha = ridge_height([b for b, _ in both]), ridge_height([a for _, a in both])
        out[name] = {"assessed": True, "cells": cells, "height_before": hb, "height_after": ha, "ratio": ha / hb}
    return out


# --------------------------------------------------------------------------------------- the study
def _units(run: E3Run, cell: str) -> tuple[str, ...]:
    if cell == CLEAN:
        return tuple(sorted((u for u, x in run.units.items() if x.family is None),
                            key=lambda u: run.units[u].realization))  # fmt: skip
    (units,) = [us for c, us in run.cells().items() if c[0] == cell]
    return units


def _check_equal(what: str, got: float, want: float) -> None:
    if got != want:
        raise StudyRefused(f"{what}: recomputed {got!r}, s50's record holds {want!r}")


def study(run: E3Run, e3_spec: Mapping[str, Any], record: Mapping[str, Any], *, n_boot: int = s50.N_BOOT,
          log: Callable[[str], None] = print) -> dict[str, Any]:  # fmt: skip
    if run.experiment != "E3" or not run.confirmatory:
        raise StudyRefused("s54 reads E3's confirmatory run only")
    ghosts = survey_ghosts(run)
    (seg,) = e3_spec["segments"]
    if [list(g) for g in ghosts] != [list(g) for g in e3_spec["survey_check"]["reference"][seg]["ghosts"]]:
        raise StudyRefused(f"the run's survey ghosts {ghosts} are not E3.yaml's reference")
    swept = {n: f for n, f in e3_spec["families"].items() if f["kind"] == "swept_cw"}
    for n in (*CAPTURE_CELLS, *CONTROL_CELLS):
        if dict(run.spec["families"][n]) != dict(swept[n]):
            raise StudyRefused(f"{n}: the run's family is not E3.yaml's")
    fs = float(e3_spec["segments"][seg]["fs_hz"])
    log("1. line structure")
    lines = {n: {**line_structure(f, ghosts), "injector_max_abs_diff_one_period": periodicity_check(f, fs)}
             for n, f in swept.items()}  # fmt: skip

    log("5b. intervention heights (cross-checked against s50's ratios)")
    hts: dict[str, Any] = {"full": {}, "reduced": {}}
    for g, (ch, _) in enumerate(run.ghosts):
        th = intervention_thetas(run, ch, g)
        full, less = heights(th), heights(th, CAPTURE_CELLS)
        for name, v in full.items():
            rec = record["per_ghost"][g]["interventions"].get(name, {})
            if v["assessed"] and rec.get("assessed"):
                _check_equal(f"ghost {g} {name} ratio", v["ratio"], rec["ratio"])
        hts["full"][f"ghost{g}"], hts["reduced"][f"ghost{g}"] = full, less

    log("4. window-end table")
    wend: dict[str, Any] = {}
    for cell in CAPTURE_CELLS:
        units = _units(run, cell)
        for g, (ch, prn) in enumerate(run.ghosts):
            tab = window_end_table(run, units, s50.BASELINE, ch)
            name = s50._cell_name((cell, run.units[units[0]].level or 0.0))
            want = record["beside"]["ridge_maps"][f"{s50.BASELINE}/PRN{prn}"][name]
            _check_equal(f"{name} ghost {g} log10 r", tab["full"], want)
            wend[f"{cell}/ghost{g}"] = {**tab, "s50_ridge_map": want}

    log("2, 3, 6. receives")
    rows = []
    for cell in (*CAPTURE_CELLS, *CONTROL_CELLS, CLEAN):
        for config in run.receivers:
            for u in _units(run, cell):
                for g in range(len(run.ghosts)):
                    rows.append(receive_row(run, u, config, g))
            log(f"   {cell} {config}")

    log("5a. sensitivity: R-P4-7's reading without the two 1 MHz swept-CW cells")
    sens = sensitivity(run, CAPTURE_CELLS, n_boot=n_boot)
    return {
        "label": LABEL, "labels": list(s50.LABELS),
        "decides": "nothing: H2's outcome is s50's record and s53's dated Holm re-run; nothing here re-scores it",
        "definitions": {
            "windows_s": {"pre": [-PRE_S, 0.0], "early_onset": [0.0, EARLY_S], "last": LAST_S,
                          "note": "pre and early onset relative to onset; last: the track's last seconds"},
            "adjacent_records": f"closer than {GAP} T", "nyquist_band_hz": NYQUIST_BAND_HZ,
            "offset_window_s": WINDOW_S, "offset_min_fill": MIN_FILL,
            "capture": {"final_windows": N_FINAL, "tol_hz": TOL_HZ, "min_offset_hz": MIN_OFFSET_HZ,
                        "captured_from_s_after_capture": CAPTURED_MARGIN_S, "drift_min_s": DRIFT_MIN_S},
            "stock_replay_t_s": STOCK_T_S, "lock_points_t_s": LOCK_T_S},
        "line_structure": {"label": NO_DATA_LABEL, "source": E3_YAML, "fs_native_hz": fs, "families": lines},
        "receives": {"labels": {"truth_free": TRUTH_FREE_LABEL, "truth": TRUTH_LABEL},
                     "cells": [*CAPTURE_CELLS, *CONTROL_CELLS, CLEAN], "configurations": list(run.receivers),
                     "ghosts": [{"ghost": g, "channel": ch, "prn": p, "doppler_hz": ghosts[g][1]}
                                for g, (ch, p) in enumerate(run.ghosts)],
                     "summary": summarize(rows), "rows": rows},
        "window_end": {"label": TRUTH_LABEL, "config": s50.BASELINE, "ends_s": list(WINDOW_ENDS_S), "cells": wend},
        "sensitivity": {"label": f"{TRUTH_LABEL}; exploratory sensitivity, never a re-score",
                        "reduced_grid": sens, "heights": hts},
    }  # fmt: skip


def _committed(path: str) -> bytes:
    """The file at HEAD, refused unless the working copy is the same bytes."""
    out = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=REPO, capture_output=True, timeout=60, check=False)
    raw = (REPO / path).read_bytes()
    if out.returncode != 0 or out.stdout != raw:
        raise StudyRefused(f"{path} is not committed at HEAD as it stands in the working tree")
    return raw


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s54_e3_capture", description="s54, E3's capture study")
    ap.add_argument("--run-dir", type=Path, required=True, help="E3's run: <results>/E3/<run id>")
    args = ap.parse_args(argv)
    code = git_state(CODE_PATHS)
    if code["dirty"]:
        print(f"note: uncommitted changes under s54's paths, recorded in the provenance: {code['dirty']}")
    s50_raw, e3_raw = _committed(S50_JSON), _committed(E3_YAML)
    run = load_e3_run(args.run_dir)
    result = study(run, yaml.safe_load(e3_raw), json.loads(s50_raw))
    sha = {p: hashlib.sha256(b).hexdigest() for p, b in ((S50_JSON, s50_raw), (E3_YAML, e3_raw))}
    sha[CODE_PATHS[0]] = hashlib.sha256((REPO / CODE_PATHS[0]).read_bytes()).hexdigest()
    meta = {"provenance": {"run_dir": str(args.run_dir), "run_id": run.run_id, "describe": run.describe,
                           "confirmatory": run.confirmatory, "git_verified": run.git_verified,
                           "preregistered": run.preregistered, "results_root": str(results_root()), "code": code,
                           "sources_sha256": sha}}  # fmt: skip
    return _common.save(STUDY, result, meta)


if __name__ == "__main__":
    main()
