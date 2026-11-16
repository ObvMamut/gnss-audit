"""s55, E4-cal's ghost tracks after the onset: exploratory, after scoring; it decides nothing. E4-cal is scored (G4's
verdict is s40's; s43 and s44 report beside it), and this check re-scores nothing and changes no rule, selection or
verdict.

Why. The ghost truth ends a series only at an unresolvable phase step or a gap (`truth.ghost`: a one-record step of
half a cycle or more, or a record gap, starts an arc that is not valid). A channel that walks smoothly off the ghost
therefore stays in the scored series: a loop captured by the jammer, or a frequency drift. In E3 this happened (s54,
`review/results/s54_e3_capture.json`): under the 0.1 ms, 1 MHz swept CW the 1 ms Costas loop locked between two lines
of the jammer's despread comb. The question is whether the same happened in E4-cal, the estimator's calibration run,
mainly in its CW class (the tone 7 Hz from ghost 0's Doppler) and in the slow CW class. E4-cal holds no pulsed family:
the pulsed CW is set B's alone, which this study never opens.

What it reads: E4-cal's run (results/E4/632fbcf2cf02, segment A, 378 twin units) through `review._e4_run.load_run`,
the one door E4-cal's analyses read it through: the run id must be experiments/E4-cal.yaml's, every unit file must hash
as its done.json records, the pre-registration is checked against git, and D-57's three slow-class units (r13, whose
scored ghost never locked at the warm-up) are dropped, so 375 units are read. The run's summary.json (its SHA-256 the
loader's) gives the segment's ghosts (PRN, Doppler, code phase chip0). It writes `review/results/s55_e4cal_track.json`
only.

1. Design, no data. Per CW family (cw, slow_cw_0p1, slow_cw_2) and ghost: the despread beat wrap(f_J - f_D)
   (`e4.beat_hz`), the ghost's C/A code line at f_J (`e4.line_db`) and, at each level the family's cells use, the
   despread tone's power against the ghost's in the prompt, J/N0 - C/N0 + 10 log10(line power) (dB; the ghosts sit at
   45 dB-Hz). Per sawtooth sweep (swept_cw, and the chirp, a fast sawtooth): s54's line structure
   (`s54.line_structure`): the despread comb and the 1 ms Costas lock points nearest each ghost, when there are any.
2. Per unit and ghost channel (both ghosts of every unit read, clean twins included), after the onset (55 s):
   (a) Truth-based, on the unit's own-track ghost truth (valid and not transient), s54's part 3 as s54 defines it:
       per 1 s window from the first valid record, the receiver-minus-ghost carrier frequency, the least-squares slope
       of e_cyc in cycles/s (`s54.window_offsets`, half the window's records at least); s54's capture rule
       (`s54.capture`): the final offset is the median of the last five windows, settled when those five lie within
       0.5 Hz of it, captured when settled and more than 1 Hz from 0, the capture time the start of the final run of
       windows within 0.5 Hz of it, never before onset; the seconds after onset at more than 1 Hz from the ghost and
       the largest |offset| after onset. Beside: the end error (the last valid record's e_cyc, as s54), the net drift
       (the slope of e_cyc over every valid record from onset + 2 s to the end, in Hz: it sees a steady walk-off below
       s54's 1 Hz floor, such as one at the slow CW's 0.1 Hz beat, which the capture rule cannot flag), the largest
       one-record step after onset (`s54.max_step`), the truth lost after onset + 2 s (unit.json) and the truth's
       arcs after onset. The code error as s54 reads it (`s54.code_error_chips`): the ghost's true code phase (the
       survey's chip0 and Doppler, the realization's code offset from unit.json) at each record's PRN-start stamp,
       wrapped to +-511.5 chips and unwrapped; its median in the 20 s before onset and in the last 10 s, and its drift
       over the last 10 s. On a captured channel, the C/N0, lock test and sign-change fraction from 2 s after capture.
   (b) Truth-free, the receiver's own reduced columns only, s54's part 2 (`s54.truth_free`): windows pre
       [onset - 20 s, onset), early onset [onset, onset + 10 s) and the track's last 10 s; per window the fraction of
       adjacent records (closer than 1.5 T) whose in-phase prompt changes sign, the medians of the reported C/N0, the
       lock test and E/P (abs_e / abs_p); in the last 10 s the prompt spectrum's peak and its power share within 2 Hz
       of +-500 Hz (`s54.prompt_spectrum`).
3. Summary per (block, cell, ghost), the cell being family and level (mode B is its own block); the clean twins per
   layout (data: main, chirp, oracle, mode B and E5; slow: the slow block) are each block's reference. Per group:
   counts (units, channels kept, truth computed, settled, captured), quantiles over the units (min, 25 %, median,
   75 %, max) of every quantity above, the channels the capture rule flags (unit, ghost, channel, final offset,
   capture time), the units with the largest |end error| and the largest |offset|, and how many channels exceed the
   largest value over the layout's clean twins (same ghost) in |offset|, |end error|, |net drift|, seconds off the
   ghost and the last 10 s's sign-change fraction. `overview` gives one line per group.

What it cannot show. The receiver's carrier frequency is read from the truth's phase error alone; a loop that leaves
the ghost through a step of half a cycle or more ends its valid arc, and shows as truth lost, not as an offset (a 1 ms
Costas loop on the 500 Hz alias steps half a cycle per record). Over a 1 s window the slope is a mean: a ripple at
the beat (7 Hz on ghost 0 in the CW cells) averages out, so the windows show a walk-off, not the ripple. The capture
rule's 1 Hz floor cannot flag a walk-off slower than 1 Hz; the net drift and the end error show one. The code error
comes from the injector's ghost definition (E4's truth files hold no code column), read at the stamps the receiver
reports. There are 5 clean twins per layout (realizations 1 to 5), so the clean maxima are a thin reference. D-57's
three units are not read, and set B, the pulsed CW and segment B are never opened.

Labels: the study carries LABEL; every result read through the loader is "conditional, exploratory; front-end premise
unresolved" (the run's label adds D-57's).

Run: `nice -n 19 uv run python -m review.s55_e4cal_track --run-dir /srv/gnss/results/E4/632fbcf2cf02`. The JSON
records git's status of CODE_PATHS and the SHA-256 of this file, E4-cal.yaml and the run's summary.json as it ran.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gnssaudit.experiments import e4
from gnssaudit.inject.families import GhostSpec
from gnssaudit.paths import results_root
from gnssaudit.signals import carrier_hz
from review import _common
from review import _e4_run as er
from review import s54_e3_capture as s54
from review.s40_e4_cal import git_state

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
ComplexArray = NDArray[np.complex128]

STUDY = "s55_e4cal_track"
REPO = Path(__file__).resolve().parents[1]
RUN_ID = "632fbcf2cf02"  # E4-cal's run: results/E4/632fbcf2cf02 (the hash of experiments/E4-cal.yaml)
CODE_PATHS = ("review/s55_e4cal_track.py", "review/s54_e3_capture.py", "review/_e4_run.py")
E4_YAML = "experiments/E4-cal.yaml"
LABEL = "exploratory, after scoring; decides nothing"
RUN_LABEL = e4.LABEL  # "conditional, exploratory; front-end premise unresolved"
LABELS = (LABEL, RUN_LABEL)
NO_DATA_LABEL = "no data: experiments/E4-cal.yaml's families, the survey's ghosts and the C/A code's lines"
TRUTH_FREE_LABEL = "truth-free: the receiver's own reduced columns (prompts, reported C/N0, lock test, E and P)"
TRUTH_LABEL = f"truth-based: the unit's own-track ghost truth; {RUN_LABEL}"

T_S = e4.T_S  # E4-cal's integration, 1 ms (the default loop at 35 Hz)
CHIP_RATE = s54.CHIP_RATE
SWEEP_KINDS = ("swept_cw", "chirp")  # sawtooth sweeps: the chirp is a fast one (`inject.families`)
QUANTILES = (("min", 0.0), ("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("max", 1.0))
TRUTH_KEYS = ("max_abs_offset_hz", "off_ghost_s", "final_offset_hz", "end_error_cyc", "drift_after_onset_hz",
              "max_step_cyc", "lost_truth_s")  # fmt: skip
CODE_KEYS = ("pre_median_chips", "last_10s_median_chips", "drift_last_10s_chips_s")
TF_WINDOWS = ("pre", "early_onset", "last_10s")
TF_KEYS = ("flip_fraction", "cn0_median", "lock_median", "e_over_p_median")
ABOVE_CLEAN = ("max_abs_offset_hz", "abs_end_error_cyc", "abs_drift_after_onset_hz", "off_ghost_s",
               "last_10s_flip_fraction")  # fmt: skip
OVERVIEW_COLUMNS = ("units", "truth_computed", "captured", "max_abs_offset_hz_max", "abs_end_error_cyc_max",
                    "abs_drift_after_onset_hz_max", "last_10s_flip_fraction_median", "last_10s_cn0_median",
                    "last_10s_lock_median", "pre_cn0_median")  # fmt: skip


class StudyRefused(RuntimeError):
    """s55 stops: the run is not E4-cal's run, a gate failed, or an input is not what the run records."""


# --------------------------------------------------------------------------------------- the run
def load(run_dir: Path) -> er.E4Run:
    """E4-cal's run through the loader (module docstring): refused unless it is run RUN_ID, confirmatory, its gates
    passed (or the one failed gate the loader reads under its post-data exclusion)."""
    out = er.load_run(Path(run_dir))
    return checked(out)


def checked(run: er.E4Run | er.FailedGates) -> er.E4Run:
    if isinstance(run, er.FailedGates):
        raise StudyRefused(f"run {run.run_id}: gates {list(run.failed)} failed; nothing is read")
    if run.run_id != RUN_ID or run.experiment != er.CAL_EXPERIMENT or run.dev or not run.started["confirmatory"]:
        raise StudyRefused(f"s55 reads E4-cal's confirmatory run {RUN_ID} only, not {run.experiment}/{run.run_id}")
    return run


@dataclass(frozen=True)
class Ghost:
    """One ghost of the segment: its index, channel, PRN, Doppler (Hz) and code phase at sample 0 (chips)."""

    ghost: int
    channel: int
    prn: int
    doppler_hz: float
    chip0: float


def survey_ghosts(run: er.E4Run, summary: Mapping[str, Any]) -> tuple[Ghost, ...]:
    """The segment's ghosts from the run's summary (ghost 0 first), checked against the loader's channels and
    E4-cal.yaml's survey reference."""
    (seg,) = run.segments.values()
    rec = summary["segments"][seg.key]["ghosts"]
    if [int(seg.channels[ch][2]) for ch in seg.ghost_ch] != [int(g["prn"]) for g in rec]:
        raise StudyRefused(f"the summary's ghosts {rec} are not the channels {seg.ghost_ch}' PRNs")
    ref = run.spec["survey_check"]["reference"][seg.key]["ghosts"]
    got = [[int(g["prn"]), float(g["doppler_hz"])] for g in rec]
    if got != [[int(p), float(f)] for p, f in ref]:
        raise StudyRefused(f"the run's ghosts {got} are not E4-cal.yaml's survey reference {ref}")
    return tuple(Ghost(i, ch, int(g["prn"]), float(g["doppler_hz"]), float(g["chip0"]))
                 for i, (ch, g) in enumerate(zip(seg.ghost_ch, rec, strict=True)))  # fmt: skip


def ghost_spec(g: Ghost, u: er.E4Unit) -> GhostSpec:
    """Ghost g of unit u for its code phase (`ghost_chips_at` reads chip0, the code offset and the Doppler): the
    survey's ghost with the realization's code offset (unit.json, whose hash the loader verified)."""
    off = float(u.record["unit"]["code_offsets_chips"][g.ghost])
    return GhostSpec(prn=g.prn, doppler_hz=g.doppler_hz, doppler_rate_hzps=0.0, cn0_db_hz=0.0, chip0=g.chip0, seed=0,
                     code_offset_chips=off)  # fmt: skip


# --------------------------------------------------------------------------------------- 1. design, no data
def _levels(spec: Mapping[str, Any], family: str) -> list[float]:
    return sorted({float(lv) for b in spec["blocks"].values() for lv in (b["cells"].get(family) or [])})


def cw_design(spec: Mapping[str, Any], ghosts: Sequence[Ghost]) -> dict[str, Any]:
    """Per CW family and ghost: the beat, the code line and the despread tone against the ghost at each level."""
    cn0 = float(spec["ghosts"]["cn0_db_hz"])
    out: dict[str, Any] = {}
    for name, fam in spec["families"].items():
        if e4.family_kind(spec, name) != "cw":
            continue
        f_j = float(fam["f_hz"])
        rows = []
        for g in ghosts:
            p = e4.line_power(g.prn, g.doppler_hz, f_j)
            rows.append({"ghost": g.ghost, "prn": g.prn, "doppler_hz": g.doppler_hz, "beat_hz": e4.beat_hz(f_j, g.doppler_hz),
                         "line_db": float(10 * np.log10(p * 1023)),
                         "tone_to_ghost_db": {f"{lv:g}": float(lv - cn0 + 10 * np.log10(p)) for lv in _levels(spec, name)}})  # fmt: skip
        out[name] = {"f_hz": f_j, "levels_db_hz": _levels(spec, name), "ghost_cn0_db_hz": cn0, "ghosts": rows}
    return out


def sweep_design(spec: Mapping[str, Any], ghosts: Sequence[Ghost]) -> dict[str, Any]:
    """s54's line structure for each sawtooth sweep (swept_cw, chirp) of the spec, at T = 1 ms."""
    pairs = [(g.prn, g.doppler_hz) for g in ghosts]
    return {name: {**s54.line_structure(fam, pairs, T_S), "levels_db_hz": _levels(spec, name)}
            for name, fam in spec["families"].items() if e4.family_kind(spec, name) in SWEEP_KINDS}  # fmt: skip


# --------------------------------------------------------------------------------------- 2. one channel
@dataclass(frozen=True)
class Channel:
    """One ghost channel of one unit, every kept record in time order; e_cyc, ok and arc None without truth."""

    t: FloatArray
    prompts: ComplexArray
    cn0: FloatArray
    lock: FloatArray
    e_over_p: FloatArray
    e_cyc: FloatArray | None
    ok: BoolArray | None
    arc: NDArray[np.int64] | None


def _col(tab: pa.Table, name: str) -> FloatArray:
    return np.asarray(tab.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)


def _flag(tab: pa.Table, name: str) -> BoolArray:
    return np.asarray(tab.column(name).to_numpy(zero_copy_only=False), dtype=np.bool_)


def read_channel(run: er.E4Run, u: er.E4Unit, ch: int) -> Channel:
    """Channel ch's reduced columns (`E4Run.iw_series`: a jammed unit's iw file, a clean twin's track) and, when the
    unit has it, its own-track truth, refused unless the two are the same records."""
    iw = run.iw_series(u, ch)
    t = _col(iw, "t_rx_s")
    if not np.all(np.diff(t) > 0):
        raise StudyRefused(f"{u.name} channel {ch}: the records are not in time order")
    e = ok = arc = None
    if f"ghost_truth_ch{ch}.parquet" in u.files:
        tr = run.truth(u, ch)
        tt = _col(tr, "t_rx_s")
        if tt.size != t.size or not np.allclose(tt, t, rtol=0.0, atol=1e-9):
            raise StudyRefused(f"{u.name} channel {ch}: its truth and reduced columns are not the same records")
        e, ok = _col(tr, "e_cyc"), _flag(tr, "valid") & ~_flag(tr, "transient")
        arc = np.asarray(tr.column("arc_id").to_numpy(), dtype=np.int64)
    prompts = _col(iw, "prompt_i") + 1j * _col(iw, "prompt_q")
    return Channel(t, prompts, _col(iw, "cn0_dbhz"), _col(iw, "lock_test"), _col(iw, "abs_e") / _col(iw, "abs_p"),
                   e, ok, arc)  # fmt: skip


def offsets(t: FloatArray, e_cyc: FloatArray, ok: BoolArray, t_s: float = T_S) -> tuple[FloatArray, FloatArray]:
    """s54's 1 s windows from the first valid record to the track's end, and per window the receiver-minus-ghost
    frequency (Hz): the slope of e_cyc over its valid records (`s54.window_offsets`; NaN under half filled)."""
    starts = np.arange(np.floor(t[ok].min()), t[-1] - s54.WINDOW_S, s54.WINDOW_S)
    return starts, s54.window_offsets(t, e_cyc, ok, starts, t_s)


def truth_based(t: FloatArray, e_cyc: FloatArray, ok: BoolArray, *, onset_s: float, first_target_s: float,
                t_s: float = T_S) -> dict[str, Any]:  # fmt: skip
    """Part 2 (a) on one channel's truth (module docstring): s54's capture rule and what is read beside it."""
    starts, df = offsets(t, e_cyc, ok, t_s)
    cap = s54.capture(starts, df, onset_s)
    after = ok & (t >= first_target_s)
    return {**cap, "windows_after_onset": int(np.count_nonzero(np.isfinite(df) & (starts >= onset_s))),
            "end_error_cyc": float(e_cyc[ok][-1]), "end_t_s": float(t[ok][-1]),
            "drift_after_onset_hz": s54.slope(t[after], e_cyc[after]) if np.count_nonzero(after) > 1 else None,
            "max_step_cyc": s54.max_step(t, e_cyc, ok, t_s, onset_s),
            "valid_after_target": int(np.count_nonzero(after))}  # fmt: skip


def code_error(g: GhostSpec, t: FloatArray, onset_s: float) -> dict[str, float | None]:
    """The code error (chips) as s54 reads it (module docstring): before onset, the last 10 s and its drift there."""
    code = s54.code_error_chips(g, t)
    pre = (t >= onset_s - s54.PRE_S) & (t < onset_s)
    last = t >= t[-1] - s54.LAST_S
    return {"pre_median_chips": s54._median(code[pre]), "last_10s_median_chips": s54._median(code[last]),
            "drift_last_10s_chips_s": s54._drift(t, code, last),
            "ghost_code_doppler_chips_s": CHIP_RATE * g.doppler_hz / carrier_hz("G", "1C")}  # fmt: skip


def truth_free(c: Channel, onset_s: float, t_s: float = T_S) -> dict[str, dict[str, Any]]:
    """Part 2 (b): s54's truth-free windows on the receiver's own columns (no truth column is passed)."""
    return s54.truth_free(s54.Track(c.t, None, None, c.cn0, c.prompts, c.lock, c.e_over_p), t_s, onset_s=onset_s)


def row_of(head: Mapping[str, Any], c: Channel, gs: GhostSpec, *, lost_truth_s: float | None) -> dict[str, Any]:
    """Parts 2 (a) and (b) on one channel's records; `head` names the unit and ghost and holds onset_s and
    first_target_s, gs is the ghost (its code phase)."""
    onset, target = float(head["onset_s"]), float(head["first_target_s"])
    row: dict[str, Any] = {**head, "truth_free": truth_free(c, onset)}
    if c.e_cyc is None or c.ok is None or c.arc is None or not c.ok.any():
        row["truth"] = {"computed": False, "reason": "no valid truth", "lost_truth_s": lost_truth_s}
        return row
    tb = truth_based(c.t, c.e_cyc, c.ok, onset_s=onset, first_target_s=target)
    captured = None
    if tb["captured"]:
        m = c.t >= tb["t_capture_s"] + s54.CAPTURED_MARGIN_S
        captured = {"from_s": tb["t_capture_s"] + s54.CAPTURED_MARGIN_S, "records": int(np.count_nonzero(m)),
                    "cn0_median": s54._median(c.cn0[m]), "lock_median": s54._median(c.lock[m]),
                    "flip_fraction": s54.flip_fraction(c.t[m], c.prompts.real[m], T_S)}  # fmt: skip
    row["truth"] = {"computed": True, **tb, "doppler_hz": gs.doppler_hz,
                    "rx_carrier_hz": gs.doppler_hz + tb["final_offset_hz"], "lost_truth_s": lost_truth_s,
                    "arcs_after_onset": int(np.unique(c.arc[c.t >= onset]).size),
                    "code": code_error(gs, c.t, onset), "captured_readings": captured}  # fmt: skip
    return row


def channel_row(run: er.E4Run, u: er.E4Unit, g: Ghost) -> dict[str, Any]:
    """Parts 2 (a) and (b) for one unit and ghost, read through the loader."""
    f = u.channels[g.channel]
    head: dict[str, Any] = {"unit": u.name, "block": u.block, "cell": u.cell, "family": u.family, "level": u.level,
                            "mode": u.mode, "layout": u.layout, "realization": u.realization, "clean_twin": u.clean,
                            "ghost": g.ghost, "channel": g.channel, "prn": g.prn, "scored": f.scored,
                            "present": f.present, "onset_s": u.onset_s, "first_target_s": u.first_target_s}  # fmt: skip
    if not f.present:
        return {**head, "truth_free": None, "truth": {"computed": False, "reason": "channel not kept"}}
    return row_of(head, read_channel(run, u, g.channel), ghost_spec(g, u), lost_truth_s=f.lost_truth_s)


# --------------------------------------------------------------------------------------- 3. summaries
def _finite(xs: Iterable[Any]) -> list[float]:
    return [float(x) for x in xs if x is not None and not isinstance(x, str) and math.isfinite(float(x))]


def quantiles(xs: Iterable[Any]) -> dict[str, float | int] | None:
    """min, 25 %, median, 75 % and max over the finite values (numpy's linear interpolation), with their count."""
    v = _finite(xs)
    if not v:
        return None
    q = np.quantile(np.asarray(v), [p for _, p in QUANTILES])
    return {"n": len(v), **{k: float(x) for (k, _), x in zip(QUANTILES, q, strict=True)}}


def group_key(r: Mapping[str, Any]) -> str:
    if r["block"] == "clean":
        return f"clean/{r['layout']}/ghost{r['ghost']}"
    return f"{r['block']}/{r['cell']}/ghost{r['ghost']}"


def _abs(x: Any) -> float | None:
    return None if x is None else abs(float(x))


def comparable(r: Mapping[str, Any]) -> dict[str, float | None]:
    """The values a channel is set against its layout's clean twins on (module docstring, 3)."""
    tr = r["truth"] if r["truth"]["computed"] else {}
    last = (r["truth_free"] or {}).get("last_10s") or {}
    return {"max_abs_offset_hz": tr.get("max_abs_offset_hz"), "abs_end_error_cyc": _abs(tr.get("end_error_cyc")),
            "abs_drift_after_onset_hz": _abs(tr.get("drift_after_onset_hz")), "off_ghost_s": tr.get("off_ghost_s"),
            "last_10s_flip_fraction": last.get("flip_fraction")}  # fmt: skip


def _largest(rs: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any] | None:
    v = [(x, r["unit"]) for r in rs if (x := comparable(r)[key]) is not None and math.isfinite(x)]
    if not v:
        return None
    x, unit = max(v)
    return {"unit": unit, "value": x}


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Part 3 (module docstring): per group, counts, quantiles, the captured channels and the clean comparison."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(group_key(r), []).append(r)
    out: dict[str, Any] = {}
    for key, rs in groups.items():
        r0 = rs[0]
        kept = [r for r in rs if r["present"]]
        tr = [r["truth"] for r in rs if r["truth"]["computed"]]
        cap = [r for r in rs if r["truth"].get("captured")]
        tf = {w: {k: quantiles(r["truth_free"][w][k] for r in kept) for k in TF_KEYS} for w in TF_WINDOWS}
        tf["last_10s"]["nyquist_share"] = quantiles(r["truth_free"]["last_10s"].get("nyquist_share") for r in kept)
        out[key] = {
            "block": r0["block"], "cell": r0["cell"], "family": r0["family"], "level": r0["level"],
            "mode": r0["mode"], "layout": r0["layout"], "ghost": r0["ghost"], "channel": r0["channel"],
            "prn": r0["prn"], "scored": bool(r0["scored"]),
            "clean_reference": None if r0["block"] == "clean" else f"clean/{r0['layout']}/ghost{r0['ghost']}",
            "units": len(rs), "kept": len(kept), "truth_computed": len(tr),
            "settled": sum(bool(x["settled"]) for x in tr), "captured": len(cap),
            "captured_channels": [{"unit": r["unit"], "realization": r["realization"], "ghost": r["ghost"],
                                   "channel": r["channel"], "final_offset_hz": r["truth"]["final_offset_hz"],
                                   "t_capture_s": r["truth"]["t_capture_s"],
                                   "rx_carrier_hz": r["truth"]["rx_carrier_hz"],
                                   "max_abs_offset_hz": r["truth"]["max_abs_offset_hz"]} for r in cap],
            "truth": {k: quantiles(x.get(k) for x in tr) for k in TRUTH_KEYS}
            | {"abs_end_error_cyc": quantiles(_abs(x["end_error_cyc"]) for x in tr),
               "abs_drift_after_onset_hz": quantiles(_abs(x["drift_after_onset_hz"]) for x in tr),
               "arcs_after_onset": quantiles(x["arcs_after_onset"] for x in tr)},
            "code": {k: quantiles(x["code"][k] for x in tr) for k in CODE_KEYS}
            | {"ghost_code_doppler_chips_s": tr[0]["code"]["ghost_code_doppler_chips_s"] if tr else None},
            "truth_free": tf,
            "largest": {k: _largest(rs, k) for k in ("abs_end_error_cyc", "max_abs_offset_hz",
                                                     "abs_drift_after_onset_hz")},
        }  # fmt: skip
    for key, s in out.items():
        ref = s["clean_reference"]
        if ref is None or ref not in groups:
            s["above_clean_max"] = None
            continue
        top = {k: max(_finite(comparable(r)[k] for r in groups[ref]), default=None) for k in ABOVE_CLEAN}
        s["above_clean_max"] = {k: {"clean_max": m, "channels": None if m is None else _above(groups[key], k, m)}
                                for k, m in top.items()}  # fmt: skip
    return out


def _above(rs: Sequence[Mapping[str, Any]], key: str, bound: float) -> int:
    """How many of the channels rs exceed bound in comparable()[key]."""
    return sum(1 for r in rs if (x := comparable(r)[key]) is not None and x > bound)


def _at(q: Mapping[str, Any] | None, k: str) -> float | None:
    return None if q is None else q[k]


def overview(summary: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """One line per group, OVERVIEW_COLUMNS."""
    rows = {}
    for key, s in summary.items():
        last, pre = s["truth_free"]["last_10s"], s["truth_free"]["pre"]
        rows[key] = [s["units"], s["truth_computed"], s["captured"], _at(s["truth"]["max_abs_offset_hz"], "max"),
                     _at(s["truth"]["abs_end_error_cyc"], "max"), _at(s["truth"]["abs_drift_after_onset_hz"], "max"),
                     _at(last["flip_fraction"], "median"), _at(last["cn0_median"], "median"),
                     _at(last["lock_median"], "median"), _at(pre["cn0_median"], "median")]  # fmt: skip
    return {"columns": list(OVERVIEW_COLUMNS), "rows": rows}


# --------------------------------------------------------------------------------------- the study
def study(run: er.E4Run, summary: Mapping[str, Any], *, log: Callable[[str], None] = print) -> dict[str, Any]:
    run = checked(run)
    ghosts = survey_ghosts(run, summary)
    log("1. design (no data)")
    design = {"label": NO_DATA_LABEL, "cw": cw_design(run.spec, ghosts), "sweeps": sweep_design(run.spec, ghosts)}
    log("2. channels")
    rows = []
    units = run.select()
    for i, u in enumerate(units):
        for g in ghosts:
            rows.append(channel_row(run, u, g))
        if (i + 1) % 25 == 0 or i + 1 == len(units):
            log(f"   {i + 1}/{len(units)} units")
    log("3. summaries")
    summ = summarize(rows)
    return {
        "label": LABEL, "labels": list(LABELS), "run_label": run.label,
        "decides": "nothing: E4-cal's scored record stands; nothing here re-scores it or changes a rule, a selection "
                   "or a verdict",
        "definitions": {
            "onset_s": sorted({u.onset_s for u in units}), "t_s": T_S,
            "windows_s": {"pre": [-s54.PRE_S, 0.0], "early_onset": [0.0, s54.EARLY_S], "last": s54.LAST_S,
                          "note": "pre and early onset relative to onset; last: the track's last seconds"},
            "adjacent_records": f"closer than {s54.GAP} T", "nyquist_band_hz": s54.NYQUIST_BAND_HZ,
            "offset_window_s": s54.WINDOW_S, "offset_min_fill": s54.MIN_FILL,
            "offset_sign": "receiver minus ghost: the slope of e_cyc (reported phase less the ghost's)",
            "capture": {"final_windows": s54.N_FINAL, "tol_hz": s54.TOL_HZ, "min_offset_hz": s54.MIN_OFFSET_HZ,
                        "captured_from_s_after_capture": s54.CAPTURED_MARGIN_S, "source": "s54.capture"},
            "drift_after_onset": "least-squares slope of e_cyc over the valid records from onset + 2 s to the end (Hz)",
            "end_error": "e_cyc of the last valid record (cycles)",
            "quantiles": [k for k, _ in QUANTILES],
            "groups": "block/cell/ghost<g>; clean/<layout>/ghost<g> for the clean twins, each block's reference by "
                      "layout",
        },
        "ghosts": [{"ghost": g.ghost, "channel": g.channel, "prn": g.prn, "doppler_hz": g.doppler_hz, "chip0": g.chip0}
                   for g in ghosts],
        "design": design,
        "receives": {"labels": {"truth_free": TRUTH_FREE_LABEL, "truth": TRUTH_LABEL}, "units": len(units),
                     "channels": len(rows), "overview": overview(summ), "summary": summ, "rows": rows},
        **er.deviation_record(run),
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s55_e4cal_track", description="s55, E4-cal's ghost tracks")
    ap.add_argument("--run-dir", type=Path, required=True, help=f"E4-cal's run: <results>/E4/{RUN_ID}")
    args = ap.parse_args(argv)
    code = git_state(CODE_PATHS)
    if code["dirty"]:
        print(f"note: uncommitted changes under s55's paths, recorded in the provenance: {code['dirty']}")
    run = load(args.run_dir)
    raw = (run.run_dir / "summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != run.summary_sha256:
        raise StudyRefused("summary.json changed after the loader read it")
    result = study(run, json.loads(raw))
    sha = {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in (CODE_PATHS[0], E4_YAML)}
    sha[f"{run.run_dir}/summary.json"] = run.summary_sha256
    meta = {"provenance": {
        "run_dir": str(args.run_dir), "run_id": run.run_id, "describe": str(run.started["git_describe"]),
        "started_utc": run.started["started_utc"], "confirmatory": bool(run.started["confirmatory"]),
        "git_verified": run.git_verified, "preregistered": run.preregistered, "results_root": str(results_root()),
        "spec_sha256": run.spec_sha256, "code": code, "sources_sha256": sha,
        "input": f"E4-cal, run E4/{run.run_id}: segment A's twin units, read through review._e4_run.load_run "
                 f"({len(run.units)} units after D-57's exclusion of {len((run.deviation or {}).get('units_excluded', []))}); "
                 "per unit both ghost channels: iw_ch<n>.parquet (a clean twin's track_ch<n>.parquet, through "
                 "e4.iw_input) and ghost_truth_ch<n>.parquet, with unit.json's code offsets and lost truth; the "
                 "segment's ghosts from summary.json",
    }}  # fmt: skip
    return _common.save(STUDY, result, meta)


if __name__ == "__main__":
    main()
