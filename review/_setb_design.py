"""H1b's matched (C/N0)_eff: the despread Betz design value of every H1b cell.

(C/N0)_eff = C/N0 - 10 log10(1 + (J/N0) kappa) (`experiments.e0b.betz_loss_db`), C/N0 the ghost's (the spec's 45 dB-Hz)
and J/N0 the cell's level as the run records it, on the injector's median floor (`inject.families.render`), not e0b's
C/A-weighted floor. A design value reads the spec, the run's survey and the runner's pulsed CW reading, never a unit's
data. The noise range spans the design values of the main block's noise cells and scored ghosts, every planned cell
whatever its truth; a unit is matched when its value lies within it widened by MATCH_DB = 1 dB on each side.

kappa per class (`H1B_CELLS`, mode A): for the noise and the pulsed noise (its gate keeps unit mean power),
`inject.calibrate.ssc_kappa` of a PSD flat over bw_hz about f_hz against the ghost's C/A spectrum at its Doppler, both
on the receiver's band +-fs / (2 decim) (`flat_kappa`); for the swept CW the same over its span, a sawtooth or triangle
sweep's time average; for the pulsed CW, L rho T per realization, scored ghost and IW window, from the summary's
"pulsed_cw_reading" (`e4.pulsed_cw_line_power`), rho as recorded and the rest checked against the run. The CW, the chirp
and the slow class get none. The receiver band (7.6725 MHz on set B) holds 0.974 of the C/A power; normalising on the
unbounded envelope, or on sim.despread's lines, would move the noise range's ends by at most 0.094 dB.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from gnssaudit.experiments import e4
from gnssaudit.experiments.e0b import T_S, betz_loss_db
from gnssaudit.inject import ca_psd, ssc_kappa
from review import _e4_run as er

MATCH_DB = 1.0  # the noise cells' range is widened by 1 dB on each side
# class -> (block, family), mode A: s40's classes and the pulsed block's families; each family's kind is its class
H1B_CELLS = {"noise": ("main", "noise"), "swept_cw": ("main", "swept_cw"), "pulsed_noise": ("pulsed", "pulsed_noise"),
             "pulsed_cw": ("pulsed", "pulsed_cw")}  # fmt: skip
# The pulsed noise takes the noise's form at its mean level: its despread power does not depend on where its burst
# falls, within 2.5 %.
FLAT_KINDS = ("noise", "pulsed_noise")  # kappa on the flat bw_hz band
SWEPT_KINDS = ("swept_cw",)  # kappa on the flat span_hz band, the sweep's time average
BY_CELL = ("noise", "swept_cw", "pulsed_noise")  # one design value per cell and scored ghost
GRID_N = 100_001  # points of each of the grid's three parts: below, on and above the flat band
RECORD_DB_TOL = 1e-9  # dB: a recorded (C/N0)_eff against the Betz form of its own rho, L and level
LINE_RTOL = 1e-12  # a recorded L against e4.line_power, the same despread
READING_KEYS = ("unit", "ghost", "prn", "doppler_hz", "f_j_hz", "level_db_hz", "cn0_db_hz", "line", "windows")


@dataclass(frozen=True)
class DesignCN0:
    """Every H1b cell's design (C/N0)_eff, dB-Hz. `by_cell`: by (cell key, ghost channel), every mode A cell of the
    noise, swept CW and pulsed noise classes and each of its scored ghosts. `pulsed_cw`: by (cell key, realization,
    ghost channel, window), the window the index of its IW window at W = window_s, in e4.iw_targets' order.
    `pulsed_cw_start_s`: each of those windows' start on record time, keyed as pulsed_cw (t0 + j W, t0 = onset +
    settle), so that H1b keys IW's windows by their start and a window IW leaves out shifts no other. `noise_range`:
    by_cell's minimum and maximum over the noise cells."""

    by_cell: Mapping[tuple[str, int], float]
    pulsed_cw: Mapping[tuple[str, int, int, int], float]
    pulsed_cw_start_s: Mapping[tuple[str, int, int, int], float]
    noise_range: tuple[float, float]
    window_s: float


# ------------------------------------------------------------------------------------------------ the forms
def cn0_eff_db_hz(cn0_db_hz: float, level_db_hz: float, kappa_s: float) -> float:
    """C/N0 less the Betz loss at J/N0 = level and kappa (e0b.betz_loss_db)."""
    return cn0_db_hz - betz_loss_db(level_db_hz, kappa_s=kappa_s)


def receiver_band_hz(clock: Mapping[str, Any]) -> float:
    """The band the receiver samples: the native rate over the decimation, fs / clock.decim."""
    return float(clock["fs_native_hz"]) / int(clock["decim"])


def flat_kappa(lo_hz: float, hi_hz: float, doppler_hz: float, band_hz: float) -> float:
    """ssc_kappa of a PSD flat on [lo, hi] against the C/A spectrum at the ghost's Doppler, both on the receiver's
    band +-band / 2. The grid is three uniform parts that meet at the flat band's edges, each edge held twice (0
    outside, 1 inside), so the trapezoid takes the flat band whole, with no sloped edge."""
    half = band_hz / 2
    if not -half <= lo_hz < hi_hz <= half:
        raise ValueError(f"a flat PSD on [{lo_hz}, {hi_hz}] Hz is not inside the receiver's band +-{half} Hz")
    f = np.concatenate([np.linspace(-half, lo_hz, GRID_N), np.linspace(lo_hz, hi_hz, GRID_N),
                        np.linspace(hi_hz, half, GRID_N)])  # fmt: skip
    psd = np.concatenate([np.zeros(GRID_N), np.ones(GRID_N), np.zeros(GRID_N)])
    return ssc_kappa(f, psd, ca_psd(f - doppler_hz))


def kappa_of(kind: str, params: Mapping[str, Any], doppler_hz: float, band_hz: float) -> float:
    """kappa of a family of `kind` with the spec's `params` on a ghost at doppler_hz (module docstring): the noise
    and the pulsed noise on their flat bw_hz, the swept CW on its span_hz, each about its f_hz (0 by default)."""
    if kind in FLAT_KINDS:
        width = float(params["bw_hz"])
    elif kind in SWEPT_KINDS:
        width = float(params["span_hz"])
    else:
        raise ValueError(f"{kind!r}: no despread Betz form is defined for it")
    centre = float(params.get("f_hz", 0.0))
    return flat_kappa(centre - width / 2, centre + width / 2, doppler_hz, band_hz)


def matched(value: float, noise_range: tuple[float, float]) -> bool:
    """Whether the design value lies within the noise range widened by MATCH_DB on each side (ends included); a
    non-finite value is not matched."""
    lo, hi = noise_range
    return bool(lo - MATCH_DB <= value <= hi + MATCH_DB)


@lru_cache(maxsize=64)
def _line(prn: int, doppler_hz: float, f_j_hz: float) -> float:
    return e4.line_power(prn, doppler_hz, f_j_hz)


# ------------------------------------------------------------------------------------------------ the run
def _summary(run: er.E4Run) -> dict[str, Any]:
    """The run's summary, the one the loader verified (E4Run.summary_sha256)."""
    raw = (run.run_dir / "summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != run.summary_sha256:
        raise er.RunRefused(f"{run.run_dir}/summary.json: its SHA-256 is not the summary the loader verified")
    return er._keys(json.loads(raw), ("segments",), f"{run.run_dir}/summary.json")


def _ghosts(run: er.E4Run, summary: Mapping[str, Any]) -> dict[tuple[str, int], tuple[int, float]]:
    """(segment, ghost channel) -> (PRN, Doppler) on the run's own survey (the summary's segments' ghosts, in ghost
    order, as the runner injected them)."""
    out = {}
    for key, seg in run.segments.items():
        sm = er._keys(summary["segments"].get(key), ("ghosts",), f"summary.json's segment {key}")
        ghosts = sm["ghosts"]
        if len(ghosts) != len(seg.ghost_ch):
            raise er.RunRefused(f"segment {key}: {len(ghosts)} survey ghosts for ghost channels {seg.ghost_ch}")
        for ch, g in zip(seg.ghost_ch, ghosts, strict=True):
            if int(g["prn"]) != int(seg.channels[ch][2]):
                raise er.RunRefused(f"segment {key}: the survey's ghost PRN {g['prn']} is not channel {ch}'s")
            out[(key, ch)] = (int(g["prn"]), float(g["doppler_hz"]))
    return out


def h1b_cells(run: er.E4Run) -> dict[str, list[er.Cell]]:
    """The run's mode A cells of each H1b class with a design value (H1B_CELLS), by key."""
    out: dict[str, list[er.Cell]] = {c: [] for c in H1B_CELLS}
    for _, cell in sorted(run.cells.items()):
        fams = {run.units[n].family for n in cell.units}
        if len(fams) != 1:
            raise ValueError(f"cell {cell.key}: units of families {sorted(map(str, fams))}")
        (fam,) = fams
        for cls, (block, family) in H1B_CELLS.items():
            if cell.mode == "A" and cell.block == block and fam == family:
                if e4.family_kind(run.spec, family) != cls:
                    raise ValueError(f"cell {cell.key}: family {family} is of kind "
                                     f"{e4.family_kind(run.spec, family)!r}, not {cls!r}")  # fmt: skip
                out[cls].append(cell)
    return out


def _level(u: er.E4Unit) -> float:
    """The unit's J/N0 as the run records it, on the injector's median floor (module docstring)."""
    if u.level is None:
        raise ValueError(f"{u.name}: no level")
    return float(u.level)


def _pulsed_cw(
    run: er.E4Run, summary: Mapping[str, Any], cells: list[er.Cell], ghosts: Mapping[tuple[str, int], tuple[int, float]],
    window_s: float,
) -> tuple[dict[tuple[str, int, int, int], float], dict[tuple[str, int, int, int], float]]:  # fmt: skip
    """The pulsed CW's design values from the runner's record, and each window's start (DesignCN0.pulsed_cw_start_s):
    rho as recorded, everything else checked against the run, which is refused otherwise (module docstring).
    kappa = L rho T: L the steady CW's code line (e4.line_power), rho the window's mean despread power / L, T = T_S."""
    reading = summary.get("pulsed_cw_reading", [])  # absent: no record, as an empty list
    if not isinstance(reading, list):
        raise er.RunRefused(f"run {run.run_id}: its pulsed_cw_reading is not a list of e4.PulsedLine records")
    pcw = sorted(n for n, u in run.units.items()
                 if u.family is not None and e4.family_kind(run.spec, u.family) == "pulsed_cw")  # fmt: skip
    if pcw and not reading:
        raise er.RunRefused(f"run {run.run_id}: its summary records no pulsed_cw_reading (the key absent, or an empty "
                            f"list) for its {len(pcw)} pulsed CW units, first {pcw[0]}: the pulsed CW's design value, "
                            f"which the runner writes before any unit")  # fmt: skip
    units = {n: run.units[n] for c in cells for n in c.units}
    cn0 = float(run.spec["ghosts"]["cn0_db_hz"])
    w = f"{window_s:g}"
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    out: dict[tuple[str, int, int, int], float] = {}
    starts: dict[tuple[str, int, int, int], float] = {}
    for i, raw in enumerate(reading):
        rec = er._keys(raw, READING_KEYS, f"pulsed_cw_reading[{i}]")
        u = units.get(str(rec["unit"]))
        if u is None:
            raise er.RunRefused(f"pulsed_cw_reading[{i}]: {rec['unit']} is no pulsed CW unit of H1b's cells")
        seg = run.segments[u.segment]
        gi = int(rec["ghost"])
        if not 0 <= gi < len(seg.ghost_ch) or seg.ghost_ch[gi] not in u.scored_ghost_ch:
            raise er.RunRefused(f"pulsed_cw_reading[{i}]: ghost {gi} is not one of {u.name}'s scored ghosts")
        ch = seg.ghost_ch[gi]
        if (u.name, ch) in seen:
            raise er.RunRefused(f"pulsed_cw_reading: {u.name}, ghost {gi}, is read more than once")
        seen[(u.name, ch)] = rec
        prn, doppler = ghosts[(u.segment, ch)]
        if int(rec["prn"]) != prn or float(rec["doppler_hz"]) != doppler:
            raise er.RunRefused(f"pulsed_cw_reading[{i}]: ghost ({rec['prn']}, {rec['doppler_hz']} Hz) is not the "
                                f"run's survey ghost ({prn}, {doppler} Hz) on channel {ch}")  # fmt: skip
        if float(rec["cn0_db_hz"]) != cn0:
            raise er.RunRefused(f"pulsed_cw_reading[{i}]: C/N0 {rec['cn0_db_hz']} dB-Hz is not the ghost's C/N0, "
                                f"the spec's {cn0}")  # fmt: skip
        level = _level(u)
        if float(rec["level_db_hz"]) != level:
            raise er.RunRefused(f"pulsed_cw_reading[{i}]: level {rec['level_db_hz']} dB-Hz is not {u.name}'s J/N0 "
                                f"on the injector's median floor, {level} dB-Hz")  # fmt: skip
        f_j = float(run.spec["families"][str(u.family)]["f_hz"])
        if float(rec["f_j_hz"]) != f_j:
            raise er.RunRefused(f"pulsed_cw_reading[{i}]: f_J {rec['f_j_hz']} Hz is not the family's {f_j} Hz")
        line = _line(prn, doppler, f_j)
        if not abs(float(rec["line"]) - line) <= LINE_RTOL * line:
            raise er.RunRefused(f"pulsed_cw_reading[{i}]: L {rec['line']} is not e4.line_power's {line}")
        win = rec["windows"].get(w) if isinstance(rec["windows"], Mapping) else None
        t_w = e4.iw_targets(u.onset_s, u.end_s, window_s)
        n = t_w.size
        if (not isinstance(win, Mapping) or not isinstance(win.get("rho"), list)
                or not isinstance(win.get("cn0_eff_db_hz"), list)
                or not len(win["rho"]) == len(win["cn0_eff_db_hz"]) == n):  # fmt: skip
            raise er.RunRefused(f"pulsed_cw_reading[{i}]: {u.name} does not hold its {n} IW windows at W = {w} s")
        for j, (rho, value) in enumerate(zip(win["rho"], win["cn0_eff_db_hz"], strict=True)):
            want = cn0_eff_db_hz(cn0, level, line * float(rho) * T_S)
            if not abs(float(value) - want) <= RECORD_DB_TOL:
                raise er.RunRefused(f"pulsed_cw_reading[{i}]: window {j} at W = {w} s gives {value} dB-Hz, not the "
                                    f"Betz form at kappa = L rho T, {want} dB-Hz")  # fmt: skip
            out[(str(u.cell_key), u.realization, ch, j)] = float(value)
            starts[(str(u.cell_key), u.realization, ch, j)] = float(t_w[j])
    missing = sorted({(u.name, ch) for u in units.values() for ch in u.scored_ghost_ch} - set(seen))
    if missing:
        raise er.RunRefused(f"no pulsed CW reading for {len(missing)} unit-ghosts, first {missing[:3]} (every pulsed "
                            f"CW unit and scored ghost is read)")  # fmt: skip
    return out, starts


def design_cn0(run: er.E4Run, window_s: float) -> DesignCN0:
    """Every H1b cell's design (C/N0)_eff (module docstring), the pulsed CW's at IW's window W = window_s."""
    if window_s not in e4.PULSED_WINDOWS_S:
        raise ValueError(f"W = {window_s:g} s: the pulsed CW's reading holds W in {e4.PULSED_WINDOWS_S} s only")
    summary = _summary(run)
    ghosts = _ghosts(run, summary)
    cells = h1b_cells(run)
    cn0 = float(run.spec["ghosts"]["cn0_db_hz"])
    by_cell: dict[tuple[str, int], float] = {}
    for cls in BY_CELL:
        for cell in cells[cls]:
            u = run.units[cell.units[0]]
            params = run.spec["families"][str(u.family)]
            band = receiver_band_hz(run.segments[u.segment].clock)
            levels = {_level(run.units[n]) for n in cell.units}
            if len(levels) != 1:
                raise ValueError(f"cell {cell.key}: units at levels {sorted(levels)}, not one J/N0")
            (level,) = levels
            for ch in cell.scored_ghost_ch:
                _, doppler = ghosts[(u.segment, ch)]
                by_cell[(cell.key, ch)] = cn0_eff_db_hz(cn0, level, kappa_of(cls, params, doppler, band))
    noise = [by_cell[(c.key, ch)] for c in cells["noise"] for ch in c.scored_ghost_ch]
    if not noise:
        raise ValueError(f"run {run.run_id}: no noise cell, so H1b's noise range, and every match, is undefined")
    pulsed, starts = _pulsed_cw(run, summary, cells["pulsed_cw"], ghosts, window_s)
    return DesignCN0(by_cell=by_cell, pulsed_cw=pulsed, pulsed_cw_start_s=starts, noise_range=(min(noise), max(noise)),
                     window_s=float(window_s))  # fmt: skip
