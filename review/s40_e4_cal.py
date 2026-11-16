"""s40, E4-cal's design study and G4 under both rules: pre-registered analysis code, committed before E4-cal's run.

`main()` reads E4-cal's run through review/_e4_run.py and writes review/results/s40_e4_cal.json (the study is not in
review/run_all.py); a run whose summary reports a failed gate is written "not scored: <gates>".
- Classes (mode A): noise, CW, swept CW and slow (the 2 Hz CW and the slow envelope); the chirp and the 0.1 Hz cell are
  controls, scored beside. A cell holds where its truth is kept and at most 5 % of its IW windows on its scored ghosts
  are flagged ASSUMPTION or BITWIPE or lack a finite sigma-hat; a class is assessed if a cell holds, on those cells.
- Design study (realizations 1-10): GRID's 144 configurations scored on [onset + 2 s, onset + 62 s) in 10 s windows,
  paired on the records where all have a valid sigma-hat. S(c), the equal-weight mean over the assessed classes of the
  pooled mean log score, picks the simplest configuration within one crossed-bootstrap SE of the best (B = 2 000, seed
  20261029); the code_err leak and each excluded fraction are reported beside.
- G4 (realizations 11-21, the chosen configuration): per assessed class and baseline, the pooled mean of LS(IW) - LS(Bk)
  and its 95 % crossed percentile interval on the comparison's own block length. The amended rule decides, the original
  is reported beside (`g4_verdicts`); B6 is labelled "idealised". Every result carries `e4.LABEL`; the provenance holds
  the run's hashes, the s39 the run pre-registered (checked before a confirmatory run is scored) and the code's commit.
"""

from __future__ import annotations

import argparse
import itertools
import math
import subprocess
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gnssaudit.eval.bootstrap import block_windows
from gnssaudit.eval.dependence import tau_int_s
from gnssaudit.eval.ghost_scoring import GRID_S, WindowStats
from gnssaudit.experiments import e4
from gnssaudit.paths import results_root
from gnssaudit.provenance import sha256_file as _sha256
from gnssaudit.uq.baselines import Flag
from gnssaudit.uq.iw import IWConfig
from review import _common
from review import _e4_models as em
from review import _e4_run as er

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

STUDY = "s40_e4_cal"
REPO = Path(__file__).resolve().parents[1]
CODE_PATHS = ("review/_common.py", "review/_e4_models.py", "review/_e4_run.py", "review/s40_e4_cal.py",
              "src/gnssaudit", "pyproject.toml", "uv.lock")  # fmt: skip
LABEL = e4.LABEL  # on every result
RULE_LABEL = "amended before data on 4 Nov 2026 (owner, D-51), after a simulated forecast (s37 q7_g4_forecast)"
ORIGINAL = "the original R-P3-4, reported beside"
AMENDED = "R-P3-4 as amended by the owner (D-51): this rule decides G4"
DESIGN_REALIZATIONS = range(1, 11)  # the design study's
G4_REALIZATIONS = range(11, 22)  # G4's
DESIGN_SPAN_S = 60.0  # [onset + 2 s, onset + 62 s): whole windows at every W of the grid
DESIGN_WINDOW_S = 10.0  # the design study's scoring window
BOOT_N = 2000
SEED = 20261029  # every interval
ASSUMPTION_MAX_SHARE = 0.05  # a cell holds with at most 5 % of its IW windows flagged
FLAGGED = int(Flag.ASSUMPTION | Flag.BITWIPE)  # the two flags the cell rule counts (uq.iw sets them)

# ----------------------------------------------------------------- the reference forms (tests/unit/test_p3_rules.py)
WINDOWS = (2.0, 1.0, 5.0)  # simplicity order: W = 2 s first (the default), then by |ln(W / 2)|
DYNS = (("gate", 5.0), ("gate", 3.0), ("gate", 8.0), ("pospart", None))  # gate before pospart; z 5 (default) first
FG = (4.0, 2.0, 8.0)  # f_G / B_n,eff: 4 (the default) first
AMPS = ("off", "code_err")
CMS = ("off", "loo")


def simplicity_key(w: float, dyn: tuple[str, float | None], fg: float, amp: str, cm: str) -> tuple[int, ...]:
    """The design study's tie-break, lexicographic: fewest options on (amp, common mode), then W, then the dynamics
    term (the gate before the positive part), then f_G, then, with one option on, the leave-one-out common mode before
    the code_err covariate."""
    return ((amp != "off") + (cm != "off"), WINDOWS.index(w), DYNS.index(dyn), FG.index(fg), int(amp != "off"))


def g4_passes(beats: Mapping[str, bool]) -> bool:
    """The original G4: IW beats the baselines in a strict majority of the classes assessed; none assessed: fail."""
    return bool(beats) and sum(beats.values()) > len(beats) / 2


DEPLOYABLE = ("B1", "B2", "B3", "B3c", "B5")  # the baselines a receiver can run; B2 at the nominal 90 degrees
BASELINES = (*DEPLOYABLE, "B6")  # the original's "every baseline": B6 (idealised) reads ghost truth increments
CLASSES = ("noise", "cw", "swept_cw", "slow")  # the classes G4 assesses
STRUCTURED = ("cw", "swept_cw", "slow")  # slow: the 2 Hz CW and the envelope; the 0.1 Hz cell is a control
NI_MARGIN = 0.02  # nats: a Gaussian predictive 16 % too wide


def _below(u: float | None, bound: float) -> bool:
    """A missing or non-finite interval end shows nothing (the comparison fails for IW)."""
    return u is not None and math.isfinite(u) and u < bound


def superior(upper: Mapping[str, float | None], baselines: tuple[str, ...]) -> bool:
    """IW beats every baseline named: each U_k below 0 (one-sided level 0.025 each, intersection-union)."""
    return all(_below(upper.get(b), 0.0) for b in baselines)


def noninferior(upper: Mapping[str, float | None], baselines: tuple[str, ...], margin: float = NI_MARGIN) -> bool:
    """IW is non-inferior to every baseline named: each U_k below the margin."""
    return all(_below(upper.get(b), margin) for b in baselines)


def g4_passes_amended(noise: bool | None, structured: Mapping[str, bool]) -> bool:
    """The amended G4: noise non-inferior AND superiority in a strict majority of the structured classes assessed;
    noise not assessed (None) or no structured class assessed: fail."""
    if not set(structured) <= set(STRUCTURED):
        raise ValueError(f"only {STRUCTURED} enter the structured count, got {sorted(structured)}")
    if noise is None or not structured:
        return False
    return noise and sum(structured.values()) > len(structured) / 2


def g4_verdicts(
    upper: Mapping[str, Mapping[str, float | None]],
    deployable: tuple[str, ...] = DEPLOYABLE,
    every: tuple[str, ...] = BASELINES,
) -> tuple[bool, bool]:
    """(the original rule's verdict, the amended rule's verdict) from one table upper[class][baseline] of the
    assessed classes."""
    if not set(upper) <= set(CLASSES):
        raise ValueError(f"G4 assesses {CLASSES}, got {sorted(upper)}")
    original = g4_passes({c: superior(u, every) for c, u in upper.items()})
    noise = noninferior(upper["noise"], deployable) if "noise" in upper else None
    amended = g4_passes_amended(noise, {c: superior(upper[c], deployable) for c in STRUCTURED if c in upper})
    return original, amended


D_TAU_MAX_EXCLUDED = 0.10  # above it the window series is too broken to read


def d_tau_flag(dbar: FloatArray, max_excluded: float = D_TAU_MAX_EXCLUDED) -> bool:
    """D-tau flag, a diagnostic that changes no verdict; dbar is the per-window mean of LS(IW) - LS(Bk). Windows with
    no scored epoch (NaN) are dropped; more than max_excluded of them, or fewer than 2 left, flags; otherwise
    tau_int (in windows) > 2 flags."""
    ok = np.isfinite(dbar)
    if ok.sum() < 2 or 1 - ok.mean() > max_excluded:
        return True
    return tau_int_s(dbar[ok], 1.0) > 2.0


MODEL_LABELS = {"B6": "idealised"}  # B6 is labelled "idealised" wherever it appears


# ----------------------------------------------------------------------------------------------- the grid
def _grid_config(w: float, dyn: tuple[str, float | None], fg: float, amp: str, cm: str) -> IWConfig:
    return IWConfig(window_s=w, dyn=dyn[0], gate_z=5.0 if dyn[1] is None else dyn[1], fg_mult=fg, amp=amp,  # type: ignore[arg-type]
                    common_mode=cm)  # type: ignore[arg-type]  # fmt: skip


GRID = tuple(_grid_config(*c) for c in sorted(itertools.product(WINDOWS, DYNS, FG, AMPS, CMS),
                                              key=lambda c: simplicity_key(*c)))  # fmt: skip
DEFAULT = GRID[0]  # the default: W 2 s, gate z 5, f_G 4 B_n,eff, amp off, common mode off
RANK = {em.config_key(c): i for i, c in enumerate(GRID)}
_BY_KEY = {em.config_key(c): c for c in GRID}


def config_simplicity(cfg: IWConfig) -> tuple[int, ...]:
    """A grid configuration's simplicity key; ValueError for any other configuration (or a causal one)."""
    key = em.config_key(cfg)
    if _BY_KEY.get(key) != cfg:
        raise ValueError(f"{key} is not a configuration of the design study's grid")
    dyn = (cfg.dyn, cfg.gate_z if cfg.dyn == "gate" else None)
    return simplicity_key(cfg.window_s, dyn, cfg.fg_mult, cfg.amp, cfg.common_mode)


# ----------------------------------------------------------------------------------------- cells and classes
CLASS_FAMILIES = {"noise": ("main", ("noise",)), "cw": ("main", ("cw",)), "swept_cw": ("main", ("swept_cw",)),
                  "slow": ("slow", ("slow_cw_2", "slow_envelope"))}  # fmt: skip
CONTROL_FAMILIES = {"chirp": ("chirp", ("chirp",)), "slow_cw_0p1": ("slow", ("slow_cw_0p1",))}
CONTROL_REASONS = {
    "chirp": "the owner's near-null control (decision 4): outside both rules, reported beside",
    "slow_cw_0p1": "A3 fails by construction (a beat below about 1/W; docs/4 section 3.1): the identifiability arm, "
                   "outside both rules, reported beside",
}  # fmt: skip
READINGS = {
    "assumption_span": "the 5 % share is over all whole IW windows of each unit (31 at W = 2 s), in the design "
                       "study's assessment too (not the design span's 30)",
    "design_tie_blocks": "L = block_windows(tau, 10 s), tau the median over the assessed classes' (unit, ghost) "
                         "channels of tau_int_s(LS(c) - LS(best)) on the common epochs, gaps closed",
    "g4_blocks": "ruled (b) by the controller on 9 Nov 2026 under D-52, before data: each comparison's interval, and "
                 "its deciding U_k, on its own L (R-P3-6: tau_int of the statistic's own per-epoch series), with seed "
                 "20261029 and B = 2 000 for every interval; the class's longest L and the U on it beside "
                 "(upper_class_block). Why: one L per class would let B6's tau_int lengthen the blocks of B1-B5's "
                 "deciding intervals, and B6 decides nothing in the amended rule (D-51); D-51's 'the same replicates "
                 "for every comparison' cites R-P3-6, whose pairing is by seed (docs/12, R-P3-6's clarification of "
                 "9 Nov 2026)",
    "tau_channel": "a channel for tau_int is one unit's scored ghost, (cell, realization, ghost): each unit's own "
                   "per-epoch series; R-P3-6's 'the class's (realization, ghost) channels' read so because a "
                   "(realization, ghost) spans several cells, whose series are not one time series (accepted by the "
                   "controller on 9 Nov 2026 under D-52, before data)",
    "d_tau_mean": "d-bar_j is the equal-weight mean of the rows' paired mean differences in window j",
    "no_class_in_s": "no class in S: the simplest configuration given is carried to G4 (selection.fallback)",
}  # fmt: skip


def class_cells(run: er.E4Run, name: str) -> list[er.Cell]:
    """The run's mode A cells of a class (CLASS_FAMILIES) or control (CONTROL_FAMILIES), by key."""
    block, families = {**CLASS_FAMILIES, **CONTROL_FAMILIES}[name]
    return mode_a_cells(run, block, families)


def mode_a_cells(run: er.E4Run, block: str, families: Collection[str]) -> list[er.Cell]:
    """The run's mode A cells of `block` whose family is one of `families`, by key."""
    out = []
    for _, cell in sorted(run.cells.items()):
        fams = {run.units[n].family for n in cell.units}
        if len(fams) != 1:
            raise ValueError(f"cell {cell.key}: units of families {sorted(map(str, fams))}")
        if cell.block == block and cell.mode == "A" and fams <= set(families):
            out.append(cell)
    return out


def _units(run: er.E4Run, cell: er.Cell, realizations: Collection[int]) -> list[er.E4Unit]:
    return sorted((run.units[n] for n in cell.units if run.units[n].realization in realizations),
                  key=lambda u: u.realization)  # fmt: skip


# ------------------------------------------------------------------------------------------------ the assessment
@dataclass(frozen=True, eq=False)
class UnitWindows:
    """One unit's IW windows at one configuration on its scored ghosts (None without one), and the scored ghosts
    not scored (not kept, or no truth)."""

    ghosts: tuple[int, ...]
    missing: tuple[int, ...]
    windows: pa.Table | None


def unit_windows_at(run: er.E4Run, unit: er.E4Unit, cfg: IWConfig) -> UnitWindows:
    inputs = em.unit_inputs(run, unit)
    return UnitWindows(inputs.ghosts, tuple(inputs.missing), em.iw_windows(inputs, cfg) if inputs.ghosts else None)


def count_windows(
    windows: pa.Table | None, *, ghosts: Sequence[int], missing: Collection[int], n_targets: int
) -> tuple[int, int, int]:
    """(windows, flagged, without sigma-hat) on a unit's scored ghosts: a window is flagged with ASSUMPTION or
    BITWIPE, or with no finite sigma-hat; a scored ghost in `missing` counts its n_targets windows as windows with no
    sigma-hat."""
    total = flagged = no_sigma = n_targets * len(missing)
    if ghosts:
        if windows is None:
            raise ValueError("windows are needed for the scored ghosts")
        ch = windows.column("channel").to_numpy()
        fl = windows.column("flags").to_numpy().astype(np.int64)
        scale = windows.column("scale_cyc").to_numpy(zero_copy_only=False).astype(np.float64)
        for g in ghosts:
            sel = ch == g
            if int(sel.sum()) != n_targets:
                raise ValueError(f"channel {g}: {int(sel.sum())} IW windows for {n_targets} targets")
            bad = ~np.isfinite(scale[sel])
            total += int(sel.sum())
            flagged += int((((fl[sel] & FLAGGED) != 0) | bad).sum())
            no_sigma += int(bad.sum())
    return total, flagged, no_sigma


def cell_passes(truth_kept: bool, flagged: int, total: int) -> bool:
    """A cell holds: its truth kept and at most 5 % of its IW windows flagged."""
    return bool(truth_kept) and total > 0 and flagged / total <= ASSUMPTION_MAX_SHARE


def assess(
    run: er.E4Run,
    name: str,
    cfg: IWConfig,
    realizations: Collection[int],
    windows_of: Callable[[er.E4Unit], UnitWindows],
) -> dict[str, Any]:
    """A class's (or control's) cells judged at cfg on the realizations by the cell rule (module docstring)."""
    cells = class_cells(run, name)
    if not cells:
        return {"assessed": False, "passing": [], "reason": "no cell of the class in the run", "cells": {},
                "configuration": em.config_key(cfg)}  # fmt: skip
    rows: dict[str, dict[str, Any]] = {}
    for cell in cells:
        units = _units(run, cell, realizations)
        rec: dict[str, Any] = {"truth_kept": cell.truth_kept, "units": [u.name for u in units]}
        if not cell.truth_kept:
            rec.update(passes=False, reason="truth lost (R-P3-2)")
        elif not units:
            rec.update(passes=False, reason=f"no unit in realizations {sorted(realizations)}")
        else:
            total = flagged = no_sigma = 0
            for u in units:
                uw = windows_of(u)
                t, f, m = count_windows(uw.windows, ghosts=uw.ghosts, missing=uw.missing,
                                        n_targets=len(em.targets(u, cfg.window_s)))  # fmt: skip
                total, flagged, no_sigma = total + t, flagged + f, no_sigma + m
            share = flagged / total if total else float("nan")
            ok = cell_passes(True, flagged, total)
            rec.update(windows=total, flagged=flagged, without_sigma=no_sigma, share=share, passes=ok,
                       reason=None if ok else f"{share:.2%} of its IW windows on its scored ghosts flagged "
                                              f"(ASSUMPTION, BITWIPE or no sigma-hat), above 5 %")  # fmt: skip
        rows[cell.key] = rec
    passing = [k for k, r in rows.items() if r["passes"]]
    reason = None if passing else "no cell holds: " + "; ".join(f"{k}: {r['reason']}" for k, r in rows.items())
    return {"assessed": bool(passing), "passing": passing, "reason": reason, "cells": rows,
            "configuration": em.config_key(cfg)}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the design study
@dataclass(frozen=True, eq=False)
class DesignUnit:
    """One unit's configurations scored together (`design_scores`): `scored` (em.Scored, the configurations as its
    models), its grid records, each configuration's records with truth and a valid sigma-hat, and the code_err leak's
    sums per code_err configuration (amp_share sum and count; noise sums of it and of its amp-off twin)."""

    scored: em.Scored
    n_grid: int
    n_valid: Mapping[str, int]
    leak: Mapping[str, tuple[float, int, float, float]]


def unit_windows(inputs: em.UnitInputs, configs: Sequence[IWConfig]) -> dict[str, pa.Table]:
    """Each configuration's IW windows on the unit, by config_key."""
    return {em.config_key(c): em.iw_windows(inputs, c) for c in configs}


def _twin(key: str) -> str:
    return em.config_key(replace(_BY_KEY[key], amp="off"))


def _leak(windows: Mapping[str, pa.Table]) -> dict[str, tuple[float, int, float, float]]:
    out = {}
    for k, tab in windows.items():
        if _BY_KEY[k].amp != "code_err":
            continue
        share = tab.column("amp_share").to_numpy(zero_copy_only=False).astype(np.float64)
        fin = np.isfinite(share)
        n_c = n_t = float("nan")
        twin = windows.get(_twin(k))
        if twin is not None:
            for col in ("channel", "t_start_s"):
                if not np.array_equal(tab.column(col).to_numpy(), twin.column(col).to_numpy()):
                    raise ValueError(f"{k} and its twin have different windows")
            a = tab.column("noise").to_numpy(zero_copy_only=False).astype(np.float64)
            b = twin.column("noise").to_numpy(zero_copy_only=False).astype(np.float64)
            both = np.isfinite(a) & np.isfinite(b)
            n_c, n_t = float(a[both].sum()), float(b[both].sum())
        out[k] = (float(share[fin].sum()), int(fin.sum()), n_c, n_t)
    return out


def design_scores(inputs: em.UnitInputs, windows: Mapping[str, pa.Table]) -> DesignUnit:
    """The configurations' windows scored together on the unit's design rows (one score_windows call: the paired
    epochs are those where every configuration has a valid sigma-hat)."""
    preds = {k: em.predict(inputs, windows=w, models=("IW",), iw_id=k)[k] for k, w in windows.items()}
    scored = em.score(inputs, preds, window_s=DESIGN_WINDOW_S)
    n_valid = {k: int((em.valid(p) & inputs.truth_ok).sum()) for k, p in preds.items()}
    return DesignUnit(scored=scored, n_grid=int(inputs.t.size), n_valid=n_valid, leak=_leak(windows))


def select(S: Mapping[str, float], se: Mapping[str, float]) -> dict[str, Any]:
    """The design study's selection from S(c) and the SE of S(c) - S(best): the best minimises S (equal S: the
    simpler); c ties if S(c) - S(best) <= se[c]; the simplest tied configuration by the key is chosen."""
    keys = sorted(S, key=RANK.__getitem__)
    if not all(math.isfinite(S[k]) for k in keys):
        raise ValueError("S is not finite for every configuration")
    best = min(keys, key=lambda k: (S[k], RANK[k]))
    tied = [k for k in keys if S[k] - S[best] <= se[k]]
    return {"best": best, "tied": tied, "chosen": tied[0]}


def _median_tau(a: FloatArray, b: FloatArray, channel: IntArray) -> float:
    """The median over the channels of tau_int_s (20 ms grid) of the per-epoch a - b, each channel in time order."""
    return float(np.median([tau_int_s(a[channel == k] - b[channel == k], GRID_S) for k in np.unique(channel)]))


def _quantiles(reps: FloatArray) -> tuple[float, float, float, int]:
    """(2.5th and 97.5th percentiles, SD, non-finite count) of the finite replicates."""
    fin = np.isfinite(reps)
    if not fin.any():
        return float("nan"), float("nan"), float("nan"), int(reps.size)
    lo, hi = np.quantile(reps[fin], [0.025, 0.975])
    sd = float(reps[fin].std(ddof=1)) if fin.sum() > 1 else float("nan")
    return float(lo), float(hi), sd, int((~fin).sum())


def design_study(
    run: er.E4Run,
    *,
    configs: Sequence[IWConfig] = GRID,
    realizations: Collection[int] = DESIGN_REALIZATIONS,
    span_s: float = DESIGN_SPAN_S,
    n_boot: int = BOOT_N,
    seed: int = SEED,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The design study on the realizations (module docstring): (its record, the selection)."""
    configs = sorted(configs, key=config_simplicity)
    keys = [em.config_key(c) for c in configs]
    if len(set(keys)) != len(keys) or not keys:
        raise ValueError("the configurations must be distinct, and at least one")
    n_win = span_s / DESIGN_WINDOW_S
    if n_win < 1 or n_win != int(n_win):
        raise ValueError(f"the design span {span_s} s is not whole {DESIGN_WINDOW_S} s windows")
    span = (DESIGN_WINDOW_S, int(n_win))
    candidates = [u for n in CLASSES for c in class_cells(run, n) for u in _units(run, c, realizations)]
    short = [u.name for u in candidates if u.end_s - u.first_target_s < span_s - 1e-9]
    if short:
        raise ValueError(f"the design span of {span_s} s is longer than units {short} score")
    assessment = {n: assess(run, n, DEFAULT, realizations, lambda u: unit_windows_at(run, u, DEFAULT))
                  for n in CLASSES}  # fmt: skip
    assessed = [n for n in CLASSES if assessment[n]["assessed"]]
    parts: dict[str, list[WindowStats]] = {n: [] for n in assessed}
    chunks: list[tuple[str, FloatArray]] = []
    n_grid, n_valid = 0, dict.fromkeys(keys, 0)
    undefined: list[dict[str, Any]] = []
    leak = {k: [0.0, 0, 0.0, 0.0] for k in keys if _BY_KEY[k].amp == "code_err"}
    for n in assessed:
        for key in assessment[n]["passing"]:
            for u in _units(run, run.cells[key], realizations):
                t = time.perf_counter()
                inputs = em.unit_inputs(run, u, span=span)
                if not inputs.ghosts:
                    continue  # no scored ghost kept: its windows are counted as flagged by the assessment
                du = design_scores(inputs, unit_windows(inputs, configs))
                parts[n].append(du.scored.stats)
                undefined += [{"unit": u.name, **e} for e in em.crps_undefined(du.scored.stats)]
                for g in inputs.ghosts:
                    sel = du.scored.ok & (inputs.channel == g)
                    if sel.any():
                        chunks.append((n, np.column_stack([du.scored.ls[k][sel] for k in keys])))
                n_grid += du.n_grid
                for k in keys:
                    n_valid[k] += du.n_valid[k]
                for k, (s, c, a, b) in du.leak.items():
                    acc = leak[k]
                    acc[0], acc[1], acc[2], acc[3] = acc[0] + s, acc[1] + c, acc[2] + a, acc[3] + b
                if progress:
                    progress(f"design {u.name}: {len(keys)} configurations in {time.perf_counter() - t:.1f} s")
    stats = {n: em.stack(parts[n]) for n in assessed}
    class_mean = {n: {k: stats[n].mean("log_score", k) for k in keys} for n in assessed}
    in_s = [n for n in assessed if all(math.isfinite(v) for v in class_mean[n].values())]
    dropped = {n: "no epoch where every configuration has a valid sigma-hat" for n in assessed if n not in in_s}
    record: dict[str, Any] = {
        "label": LABEL, "realizations": sorted(realizations), "assessed_with": em.config_json(DEFAULT),
        "span_s": span_s, "window_s": DESIGN_WINDOW_S, "n_boot": n_boot, "seed": seed, "assessment": assessment,
        "classes_in_S": in_s, "classes_dropped": dropped,
        "paired_excluded_fraction": em.stack([stats[n] for n in assessed]).excluded_fraction() if assessed else None,
        "crps_undefined": {"rule": em.CRPS_RULE, "decides": False, "records": undefined,
                           "total": sum(e["undefined"] for e in undefined)},
    }  # fmt: skip
    leak_rows = {k: {"twin": _twin(k), "windows": c, "amp_share_mean": s / c if c else float("nan"),
                     "noise_ratio_to_twin": a / b if b else float("nan")}
                 for k, (s, c, a, b) in leak.items()}  # fmt: skip
    if not in_s:
        reason = ("no class assessed on the design realizations with the default configuration" if not assessed
                  else "no assessed class has an epoch where every configuration has a valid sigma-hat")  # fmt: skip
        chosen = keys[0]
        record["configurations"] = {k: {"config": em.config_json(_BY_KEY[k]),
                                        "simplicity_key": list(config_simplicity(_BY_KEY[k])), "S": None,
                                        "excluded_fraction": 1 - n_valid[k] / n_grid if n_grid else None}
                                    for k in keys}  # fmt: skip
        selection = {"label": LABEL, "chosen": em.config_json(_BY_KEY[chosen]), "best": None, "tied": [],
                     "fallback": f"{reason}: the design study selects nothing; the simplest configuration is carried "
                                 f"to G4", "chosen_crps_undefined": [e for e in undefined if e["model"] == chosen]
                     }  # fmt: skip
        record["code_err_leak"] = _leak_record(leak_rows, chosen)
        return record, selection
    S = {k: float(np.mean([class_mean[n][k] for n in in_s])) for k in keys}
    best = min(keys, key=lambda k: (S[k], RANK[k]))
    joint = em.stack([stats[n] for n in in_s])
    rows_of = {}
    start = 0
    for n in in_s:
        rows_of[n] = np.arange(start, start + stats[n].rows)
        start += stats[n].rows
    ib = keys.index(best)
    tau: dict[str, float] = {}
    blocks: dict[str, int] = {}
    for i, k in enumerate(keys):
        if k == best:
            continue
        cols = [(ch[:, i], ch[:, ib]) for cls, ch in chunks if cls in in_s]
        tau[k] = float(np.median([tau_int_s(a - b, GRID_S) for a, b in cols]))
        blocks[k] = block_windows(tau[k], DESIGN_WINDOW_S)
    se: dict[str, float] = {best: 0.0}
    nonfinite: dict[str, int] = {best: 0}
    sums, n_rows = joint.sum_log_score, joint.n.astype(np.float64)
    m_best = joint.models.index(best)
    for length in sorted(set(blocks.values())):
        w = em.replicate_weights(joint.design(length), n_boot, seed).astype(np.float64)
        den = {n: w[:, r] @ n_rows[r] for n, r in rows_of.items()}
        for k in (k for k, v in blocks.items() if v == length):
            diff = sums[joint.models.index(k)] - sums[m_best]
            with np.errstate(invalid="ignore", divide="ignore"):
                reps = np.mean([(w[:, r] @ diff[r]) / den[n] for n, r in rows_of.items()], axis=0)
            _, _, se[k], nonfinite[k] = _quantiles(reps)
    sel = select(S, se)
    record["configurations"] = {
        k: {"config": em.config_json(_BY_KEY[k]), "simplicity_key": list(config_simplicity(_BY_KEY[k])), "S": S[k],
            "class_mean_ls": {n: class_mean[n][k] for n in in_s}, "diff_vs_best": S[k] - S[best],
            "se_vs_best": se[k], "tau_int_s": tau.get(k), "block_windows": blocks.get(k),
            "replicates_nonfinite": nonfinite[k], "tied": k in sel["tied"],
            "excluded_fraction": 1 - n_valid[k] / n_grid}
        for k in keys
    }  # fmt: skip
    record["code_err_leak"] = _leak_record(leak_rows, sel["chosen"])
    selection = {"label": LABEL, "chosen": em.config_json(_BY_KEY[sel["chosen"]]), "best": sel["best"],
                 "tied": sel["tied"], "fallback": None,
                 "chosen_crps_undefined": [e for e in undefined if e["model"] == sel["chosen"]]}  # fmt: skip
    return record, selection


def _leak_record(rows: Mapping[str, Mapping[str, Any]], chosen: str) -> dict[str, Any]:
    cfg = _BY_KEY[chosen]
    key = chosen if cfg.amp == "code_err" else em.config_key(replace(cfg, amp="code_err"))
    return {"rule": "R-P3-3: GNSS-SDR's code_err removes about 4.3 % of the witness on segment A's ghosts (task 3, "
                    "run 3's A-clean-A) and 2.4 % in simulation at 45 dB-Hz; reported beside the selected "
                    "configuration. amp_share is the share of Var_W(m~) the regression removed per window",
            "configurations": dict(rows), "chosen": {"key": key, "measured": rows.get(key)}}  # fmt: skip


# ------------------------------------------------------------------------------------------------ G4
@dataclass(frozen=True, eq=False)
class ClassScore:
    """A class's (or control's) cells scored at one configuration: `stats` on the models present (None without
    any), `missing` the models with no valid prediction on the class's scored epochs, `ls` each present model's log
    score on the common epochs with each epoch's (unit, ghost) `channel`, the grid records, and the records where
    each model (and IW with each baseline) has a valid prediction and the truth holds."""

    name: str
    cfg: IWConfig
    cells: tuple[str, ...]
    units: tuple[str, ...]
    stats: WindowStats | None
    missing: Mapping[str, str]
    ls: Mapping[str, FloatArray]
    channel: IntArray
    n_grid: int
    n_valid: Mapping[str, int]
    n_with_iw: Mapping[str, int]
    n_windows: int


def class_score(
    name: str, cfg: IWConfig, cells: Sequence[str], items: Sequence[tuple[em.UnitInputs, Mapping[str, pa.Table]]]
) -> ClassScore:
    """The units' predictions (`items`, one per unit) scored on the models present."""
    models = [m for m in em.MODELS if all(m in p for _, p in items)]
    present = tuple(m for m in models if any((em.valid(p[m]) & inp.truth_ok).any() for inp, p in items))
    missing = {m: "no valid prediction on the class's scored epochs" for m in em.MODELS if m not in present}
    parts: list[WindowStats] = []
    ls: dict[str, list[FloatArray]] = {m: [] for m in present}
    channel: list[IntArray] = []
    n_grid = 0
    n_valid: dict[str, int] = dict.fromkeys(em.MODELS, 0)
    n_with: dict[str, int] = dict.fromkeys(BASELINES, 0)
    for inp, p in items:
        masks = {m: em.valid(p[m]) & inp.truth_ok if m in p else np.zeros(inp.t.size, dtype=bool) for m in em.MODELS}
        n_grid += int(inp.t.size)
        for m in em.MODELS:
            n_valid[m] += int(masks[m].sum())
        for b in BASELINES:
            n_with[b] += int((masks["IW"] & masks[b]).sum())
        if not present:
            continue
        sc = em.score(inp, {m: p[m] for m in present}, window_s=cfg.window_s)
        parts.append(sc.stats)
        for g in inp.ghosts:
            sel = sc.ok & (inp.channel == g)
            if sel.any():
                for m in present:
                    ls[m].append(sc.ls[m][sel])
                channel.append(np.full(int(sel.sum()), len(channel), dtype=np.int64))
    stats = em.stack(parts) if parts else None
    if stats is not None and int(stats.n_grid.sum()) != n_grid:
        raise RuntimeError(f"{name}: the scored rows hold {int(stats.n_grid.sum())} grid records, not {n_grid}")
    n_windows = max((len(em.targets(inp.unit, cfg.window_s)) for inp, _ in items), default=0)
    return ClassScore(name=name, cfg=cfg, cells=tuple(cells), units=tuple(inp.unit.name for inp, _ in items),
                      stats=stats, missing=missing, ls={m: np.concatenate(v) if v else np.zeros(0)
                                                        for m, v in ls.items()},
                      channel=np.concatenate(channel) if channel else np.zeros(0, dtype=np.int64), n_grid=n_grid,
                      n_valid=n_valid, n_with_iw=n_with, n_windows=n_windows)  # fmt: skip


def score_class(
    run: er.E4Run,
    name: str,
    cfg: IWConfig,
    *,
    realizations: Collection[int],
    c_i: float,
    cells: Sequence[str] | None = None,
    windows: Mapping[str, UnitWindows] | None = None,
    progress: Callable[[str], None] | None = None,
) -> ClassScore:
    """A class scored at cfg on its cells (default: every cell of the class) and realizations: every model of
    em.MODELS on each unit's whole IW windows from onset + 2 s, B1 with the constant c_i. `windows` reuses the units'
    IW windows at cfg (G4's assessment computed them)."""
    keys = [c.key for c in class_cells(run, name)] if cells is None else list(cells)
    items = []
    for key in keys:
        for u in _units(run, run.cells[key], realizations):
            t = time.perf_counter()
            inputs = em.unit_inputs(run, u, span=(cfg.window_s, len(em.targets(u, cfg.window_s))))
            if not inputs.ghosts:
                continue  # no scored ghost kept: its windows are counted as flagged by the assessment
            w = windows[u.name].windows if windows is not None and u.name in windows else em.iw_windows(inputs, cfg)
            preds = em.predict(inputs, windows=w, c_i=c_i)
            items.append((replace(inputs, tables={}, series={}, full_truth={}), preds))
            if progress:
                progress(f"G4 {name} {u.name}: {time.perf_counter() - t:.1f} s")
    return class_score(name, cfg, keys, items)


def _d_tau(st: WindowStats, b: str, n_windows: int) -> dict[str, Any]:
    """D-tau for IW against b (READINGS["d_tau_mean"])."""
    with np.errstate(invalid="ignore"):
        diff = st.per_row("log_score", "IW") - st.per_row("log_score", b)
    j = max(n_windows, int(st.window.max()) + 1 if st.rows else 0)
    dbar = np.full(j, np.nan)
    for k in range(j):
        sel = (st.window == k) & np.isfinite(diff)
        if sel.any():
            dbar[k] = float(diff[sel].mean())
    ok = np.isfinite(dbar)
    flag = d_tau_flag(dbar)
    return {"flag": flag, "tau_w_windows": tau_int_s(dbar[ok], 1.0) if ok.sum() >= 2 else None, "windows": j,
            "excluded": int((~ok).sum()), "changes_verdict": False,
            "reading": ("conditional only: on this recording span, given the time pattern its realizations share"
                        if flag else "no time structure flagged")}  # fmt: skip


def compare(cs: ClassScore, *, n_boot: int = BOOT_N, seed: int = SEED) -> dict[str, Any]:
    """Per baseline, the pooled mean of LS(IW) - LS(Bk) and its 95 % crossed percentile interval (U_k its upper end)
    on the comparison's own block length, every interval with the one seed and B (READINGS["g4_blocks"]); beside, the
    U on the class's longest L, and D-tau. B6's comparison carries its label (MODEL_LABELS)."""
    st = cs.stats
    out: dict[str, dict[str, Any]] = {}
    own: dict[str, int] = {}
    for b in BASELINES:
        gone = [m for m in ("IW", b) if m in cs.missing]
        if gone or st is None:
            out[b] = {"upper": None, "reason": f"{' and '.join(gone) or 'every model'}: no valid prediction on the "
                                               f"class's scored epochs; the comparison fails for IW"}  # fmt: skip
        elif not cs.channel.size:
            out[b] = {"upper": None, "reason": "no epoch common to the models present; the comparison fails for IW"}
        else:
            tau = _median_tau(cs.ls["IW"], cs.ls[b], cs.channel)
            own[b] = block_windows(tau, cs.cfg.window_s)
            out[b] = {"tau_int_s": tau, "block_windows": own[b]}
        if b in MODEL_LABELS:
            out[b]["label"] = MODEL_LABELS[b]
    longest = max(own.values(), default=1)
    weights: dict[int, NDArray[np.float64]] = {}

    def w_of(n: int) -> NDArray[np.float64]:
        assert st is not None
        if n not in weights:
            weights[n] = em.replicate_weights(st.design(n), n_boot, seed).astype(np.float64)
        return weights[n]

    for b in own:
        assert st is not None
        diff = st.sum_log_score[st.models.index("IW")] - st.sum_log_score[st.models.index(b)]
        n_rows = st.n.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (w_of(own[b]) @ diff) / (w_of(own[b]) @ n_rows)
            reps_longest = reps if own[b] == longest else (w_of(longest) @ diff) / (w_of(longest) @ n_rows)
        lo, hi, se, bad = _quantiles(reps)
        out[b].update(mean=st.paired("log_score", "IW", b), lo=lo, upper=hi, se=se, replicates_nonfinite=bad,
                      upper_class_block=_quantiles(reps_longest)[1], d_tau=_d_tau(st, b, cs.n_windows))  # fmt: skip
    return {"block_windows_max": longest, "n_boot": n_boot, "seed": seed, "comparisons": out}


def class_record(cs: ClassScore, comp: Mapping[str, Any]) -> dict[str, Any]:
    st = cs.stats
    frac = (lambda k: 1 - k / cs.n_grid) if cs.n_grid else (lambda k: float("nan"))
    return {
        "label": LABEL, "cells": list(cs.cells), "units": list(cs.units),
        "models_present": list(st.models) if st is not None else [], "models_missing": dict(cs.missing),
        "grid_records": cs.n_grid, "scored_epochs": int(st.n.sum()) if st is not None else 0,
        "excluded_fraction": {"all_models": st.excluded_fraction() if st is not None else None,
                              "by_model": {m: frac(cs.n_valid[m]) for m in em.MODELS},
                              "iw_and": {b: frac(cs.n_with_iw[b]) for b in BASELINES}},
        "means": {m: {q: st.mean(q, m) for q in ("log_score", "scale", "scale2")} for m in st.models}
                 if st is not None else {},
        "block_windows_max": comp["block_windows_max"], "n_boot": comp["n_boot"], "seed": comp["seed"],
        "model_labels": dict(MODEL_LABELS), "comparisons": comp["comparisons"],
    }  # fmt: skip


def verdicts(upper: Mapping[str, Mapping[str, float | None]], not_assessed: Mapping[str, str]) -> dict[str, Any]:
    """Both verdicts from one U table of the assessed classes (`g4_verdicts`), with the amendment's label, the study
    label, and each unassessed class's reason under both rules."""
    original, amended = g4_verdicts(upper)
    noise = noninferior(upper["noise"], DEPLOYABLE) if "noise" in upper else None
    return {
        "amended": {"name": AMENDED, "decides": True, "passes": amended, "rule_label": RULE_LABEL, "label": LABEL,
                    "noise_noninferior": noise,
                    "structured_won": {c: superior(upper[c], DEPLOYABLE) for c in STRUCTURED if c in upper},
                    "not_assessed": dict(not_assessed)},
        "original": {"name": ORIGINAL, "decides": False, "passes": original, "rule_label": RULE_LABEL,
                     "label": LABEL, "classes_won": {c: superior(u, BASELINES) for c, u in upper.items()},
                     "not_assessed": dict(not_assessed)},
        "g4": "pass" if amended else "fail",
        "consequence": "freeze, with C4 as written" if amended else
                       "freeze, with C4 reframed as an identifiability finding",
    }  # fmt: skip


def g4(
    run: er.E4Run,
    cfg: IWConfig,
    *,
    realizations: Collection[int] = G4_REALIZATIONS,
    c_i: float,
    n_boot: int = BOOT_N,
    seed: int = SEED,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """G4 on the realizations at the chosen configuration (module docstring)."""
    cache: dict[str, UnitWindows] = {}

    def windows_of(u: er.E4Unit) -> UnitWindows:
        if u.name not in cache:
            cache[u.name] = unit_windows_at(run, u, cfg)
        return cache[u.name]

    assessment = {n: assess(run, n, cfg, realizations, windows_of) for n in CLASSES}
    classes = {}
    for n in CLASSES:
        if assessment[n]["assessed"]:
            cs = score_class(run, n, cfg, realizations=realizations, c_i=c_i, cells=assessment[n]["passing"],
                             windows=cache, progress=progress)  # fmt: skip
            classes[n] = class_record(cs, compare(cs, n_boot=n_boot, seed=seed))
    controls, absent = {}, {}
    for n in CONTROL_FAMILIES:
        kept = [c.key for c in class_cells(run, n) if c.truth_kept]
        if not class_cells(run, n):
            absent[n] = "no cell in the run"
            continue
        if not kept:
            absent[n] = "truth lost in every cell (R-P3-2)"
            continue
        judged = assess(run, n, cfg, realizations, windows_of)  # its flagged shares, deciding nothing
        cs = score_class(run, n, cfg, realizations=realizations, c_i=c_i, cells=kept, windows=cache,
                         progress=progress)  # fmt: skip
        controls[n] = {**class_record(cs, compare(cs, n_boot=n_boot, seed=seed)), "decides": False,
                       "reason": CONTROL_REASONS[n], "assessment": judged}  # fmt: skip
    upper = {n: {b: row["comparisons"][b]["upper"] for b in BASELINES} for n, row in classes.items()}
    v = verdicts(upper, {n: str(assessment[n]["reason"]) for n in CLASSES if not assessment[n]["assessed"]})
    v["upper_table"] = {"classes": upper, "model_labels": dict(MODEL_LABELS)}
    return {"label": LABEL, "realizations": sorted(realizations), "configuration": em.config_json(cfg),
            "n_boot": n_boot, "seed": seed, "assessment": assessment, "classes": classes, "controls": controls,
            "controls_absent": absent, "verdicts": v}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the study
def git_state(paths: Sequence[str] = CODE_PATHS) -> dict[str, Any]:
    """The analysis code's commit (HEAD) and git's porcelain status lines for its paths (empty when committed)."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout

    return {"head": git("rev-parse", "HEAD").strip(), "paths": list(paths),
            "dirty": [ln for ln in git("status", "--porcelain", "--", *paths).splitlines() if ln]}  # fmt: skip


def provenance(out: er.E4Run | er.FailedGates) -> dict[str, Any]:
    started, summary = _sha256(out.run_dir / "started.json"), _sha256(out.run_dir / "summary.json")
    if isinstance(out, er.E4Run) and summary != out.summary_sha256:
        raise er.RunRefused(f"{out.run_dir}/summary.json changed since the loader verified it")
    prereg = out.preregistered if isinstance(out, er.E4Run) else out.started.get("preregistered") or {}
    return {"run_id": out.run_id, "run_dir": str(out.run_dir), "experiment": out.experiment,
            "dev": out.experiment == er.DEV_EXPERIMENT, "confirmatory": bool(out.started["confirmatory"]),
            "git_verified": out.git_verified, "s39_checked": False, "started_json_sha256": started,
            "summary_json_sha256": summary, "spec_sha256": out.spec_sha256 if isinstance(out, er.E4Run) else None,
            "s39_sha256": prereg.get("s39", {}).get("sha256"), "s39_path": prereg.get("s39", {}).get("path"),
            "rules_sha256": prereg.get("rules", {}).get("sha256"), "rules_path": prereg.get("rules", {}).get("path"),
            "code": git_state()}  # fmt: skip


RULES = {
    "source": "docs/12 section 1.3: R-P3-3, R-P3-4 (as written and as amended, D-51), R-P3-6; reference forms "
              "tests/unit/test_p3_rules.py",
    "design_realizations": list(DESIGN_REALIZATIONS), "g4_realizations": list(G4_REALIZATIONS),
    "design_span_s": DESIGN_SPAN_S, "design_window_s": DESIGN_WINDOW_S, "n_boot": BOOT_N, "seed": SEED,
    "assumption_max_share": ASSUMPTION_MAX_SHARE, "ni_margin_nats": NI_MARGIN, "d_tau_max_excluded": D_TAU_MAX_EXCLUDED,
    "deployable": list(DEPLOYABLE), "baselines": {"models": list(BASELINES), "model_labels": dict(MODEL_LABELS)},
    "classes": dict(CLASS_FAMILIES),
    "structured": list(STRUCTURED), "controls": dict(CONTROL_FAMILIES), "readings": READINGS,
}  # fmt: skip


def analyse_run(
    out: er.E4Run | er.FailedGates,
    *,
    configs: Sequence[IWConfig] = GRID,
    design_realizations: Collection[int] = DESIGN_REALIZATIONS,
    g4_realizations: Collection[int] = G4_REALIZATIONS,
    design_span_s: float = DESIGN_SPAN_S,
    n_boot: int = BOOT_N,
    seed: int = SEED,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """s40's payload for a loaded run (module docstring); a failed-gate record is not scored."""
    prov = provenance(out)
    if isinstance(out, er.FailedGates):
        return {"label": LABEL, "verdict": "not scored: " + ", ".join(out.failed), "gates": dict(out.gates),
                "provenance": prov}  # fmt: skip
    if out.started["confirmatory"]:  # s40's s39 must be the one the run pre-registered
        out.check_pinned("s39", REPO / e4.S39_RESULT)
        prov["s39_checked"] = True
    c_i, b1 = em.fit_b1_constant(out)
    design, selection = design_study(out, configs=configs, realizations=design_realizations, span_s=design_span_s,
                                     n_boot=n_boot, seed=seed, progress=progress)  # fmt: skip
    chosen = em.config_from_json(selection["chosen"])
    g = g4(out, chosen, realizations=g4_realizations, c_i=c_i, n_boot=n_boot, seed=seed, progress=progress)
    return {"label": out.label, "verdict": "scored", **er.deviation_record(out), "provenance": prov, "rules": RULES,
            "b1": b1, "design": design,
            "selection": selection, "g4": g}  # fmt: skip


def analyse(run_dir: Path, *, allow_dev: bool = False, **kw: Any) -> dict[str, Any]:
    """s40 on the run at run_dir (a development run only with allow_dev, which only tests pass)."""
    return analyse_run(er.load_run(Path(run_dir), allow_dev=allow_dev), **kw)


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(
        prog="python -m review.s40_e4_cal", description="s40, E4-cal's design study and G4 under both rules"
    )
    ap.add_argument("--run-dir", type=Path, default=None, help="E4-cal's run (default: results/E4/<its run id>)")
    args = ap.parse_args(None if argv is None else list(argv))
    run_dir = args.run_dir or results_root() / er.CAL_EXPERIMENT / er.e4_cal_run_id()
    out = er.load_run(run_dir)
    if isinstance(out, er.E4Run):
        dirty = git_state()["dirty"]
        if dirty:
            raise RuntimeError(f"s40 scores E4-cal only from a commit: uncommitted changes to {dirty}")
    return _common.save(STUDY, analyse_run(out, progress=lambda s: print(s, flush=True)))


if __name__ == "__main__":
    main()
