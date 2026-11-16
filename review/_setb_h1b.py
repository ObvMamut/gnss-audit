"""H1b on set B's matched units: `h1b` gives its triple (rule_holds, falsified, p) for `_setb_decide.decide_family`.

The statistic is s43's set A arm: c(0.95), covered over scored epochs, pooled over a class's truth-kept mode A cells of
its families in its block, every realization, scored by `s43.score_arm` with B1, B2, B3 and B3c on whole windows of the
frozen IW's W. Its interval is `_setb_stats.interval` on the crossed bootstrap (B = 2 000, seed 20261104, blocks from
the model's own 0.95 indicator); below K = 2 it is not computed.

The noise arm needs B1, B2 and B3c each to pass the TOST (90 % interval strictly inside (0.92, 0.98)). In the structured
arm (the swept CW, pulsed noise and pulsed CW, each its own class) a model holds if its 95 % upper end is below 0.90 and
falsifies if it passes the TOST, a class if all its models do, the arm if every assessed class does. H1b holds if both
arms do and is falsified if the structured arm is, at their maximum p. A structured unit (a cell and scored ghost; for
the pulsed CW a realization, scored ghost and IW window) is matched if its design value lies within the noise range
widened by 1 dB. Only matched rows decide (unmatched pulsed CW windows leave their series before tau_int is read); a
class is assessed if the frozen manifest holds it and a truth-kept cell of it has a matched unit, never by an outcome.
Beside: B3, the chirp, CW and slow classes, the 0.1 Hz control, unmatched units, the pulsed CW's reported C/N0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnssaudit.eval.bootstrap import Crossed, block_windows
from gnssaudit.eval.ghost_scoring import COVERAGE_LEVELS, WindowStats, grid_records, window_of
from gnssaudit.experiments import e4
from review import _e4_models as em
from review import _e4_run as er
from review import s43_e4_beside as s43
from review._setb_decide import Component, every_assessed, every_needed
from review._setb_design import MATCH_DB, DesignCN0, matched
from review._setb_frozen import SETB_CLASSES, SETB_CONTROLS, Frozen
from review._setb_stats import (
    BAND_LEVEL,
    BOUND_LEVEL,
    N_BOOT,
    SEED,
    empty_replicates,
    interval,
    k_of,
    k_with_data,
    p_band,
    p_below,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

LABEL = e4.LABEL  # on every result
H1B_MODELS = ("B1", "B2", "B3c")  # both arms
H1B_BESIDE = ("B3",)  # reported beside, as the receiver deployed
SCORED = tuple(m for m in em.MODELS if m in (*H1B_MODELS, *H1B_BESIDE))  # scored together: B1, B2, B3, B3c
NOISE = "noise"
STRUCTURED_ARM = ("swept_cw", "pulsed_noise", "pulsed_cw")  # each its own class
ARM_BESIDE = ("chirp", "cw", "slow")  # reported beside; they count neither for nor against H1b
CONTROL_BESIDE = ("slow_cw_0p1",)  # s43's second control, reported beside as on set A
PULSED = ("pulsed_noise", "pulsed_cw")  # scored on decided cells only
PER_WINDOW = ("pulsed_cw",)  # matched per realization, ghost and window
NOMINAL = 0.95
I95 = COVERAGE_LEVELS.index(NOMINAL)
BAND = (0.92, 0.98)  # 0.95 +- 0.03: the noise arm's TOST, and the structured arm's falsification
BELOW = 0.90  # the structured arm: each model's 95 % upper end of c(0.95) below 0.90
CLASS_TABLE = {**SETB_CLASSES, **SETB_CONTROLS}

RULE = ("docs/15 section 2.3 and section 2.9's row: supported if both arms hold on matched units (noise: each of B1, B2 "
        "and B3c with its 90 % interval of c(0.95) inside (0.92, 0.98); the swept CW, the pulsed noise and the pulsed "
        "CW, each its own class: each model's 95 % upper end below 0.90); falsified if, in every assessed class of the "
        "structured arm, every model passes the +-0.03 TOST; otherwise inconclusive")  # fmt: skip
DOCS15 = {
    "B3": "docs/15 section 2.3, Models: B3 is reported beside, as the receiver deployed",
    "arm_beside": "docs/15 section 2.3, Structured arm: the chirp, the CW and the slow class are reported beside and "
                  "count neither for nor against H1b",
    "control": "docs/15 section 2.3 names it in neither arm; s43 reports it beside on set A (s40.CONTROL_FAMILIES)",
    "unmatched": "docs/15 section 2.3, Matched (C/N0)_eff: unmatched units are reported beside and decide nothing",
    "reported_cn0": "docs/15 section 4.3, the pulsed CW's level on the code line: GNSS-SDR's reported C/N0 is reported "
                    "beside it and matches nothing",
    "clipped": "docs/15 section 4.3, the scoring rule: a clipped twin's cell is not decided (Task R2 folds the clip "
               "into truth_kept); its clip is reported beside",
    "k": "docs/15 section 4.5 items 45 and 46: K counts the realizations holding a row that carries data; the "
         "design's count and the realizations without data are reported beside each interval",
    "empty": "docs/15 section 4.5 item 50: a replicate whose weights give no scored epoch any weight is 0/0, left out "
             "of the interval and counted beside it (left_out), with item 5's reading as it stood (item5_p, p = 1)",
    "not_kept": "docs/15 section 4.3, the scoring rule: a cell not decided is reported with its lost truth and C-1, "
                "never scored",
    "pulsed_cells": "docs/15 section 7.4, the disclosure of 9 Nov 2026 (the manifest's pulsed.reading): the "
                    "cell-level reading is kept beside the ruled one; a decided cell's c(0.95) at its nominal level "
                    "is reported",
}  # fmt: skip
UNDECIDED = "undecided: no decided cell (docs/15 section 4.3, the scoring rule)"
TRUTH_LOST = "truth lost in every cell (R-P3-2)"
TRUTH_LOST_CELL = "truth lost (R-P3-2)"  # a cell not kept, no unit clipped
CLIPPED = "clipped (Task R2; docs/15 section 4.3, the scoring rule)"  # a cell not kept, a unit clipped
NO_CELL = "no cell in the run"
NO_MATCH = (
    "no matched unit: not assessed, as an undecided family (docs/15 section 2.3; section 4.5 item 29, which "
    "names this outcome for the pulsed CW)"
)


# ------------------------------------------------------------------------------------------------ K
def k_counts(design: Crossed, carries: BoolArray) -> tuple[int, dict[str, Any]]:
    """K, set B's shared count (`_setb_stats.k_with_data`: the realizations holding a row that carries data; H1b's
    design is one stratum per class), and its counts beside it, deciding nothing: the design's count (`k_of`) and the
    realizations without data, listed and sorted. k_with_data gives their number; the list is checked against it."""
    k, n_without = k_with_data(design, carries)
    real = np.asarray(design.realization)
    with_data = {int(r) for r in np.unique(real[carries])}
    without = sorted(int(r) for r in np.unique(real) if int(r) not in with_data)
    if len(without) != n_without:
        raise RuntimeError(f"{len(without)} realizations without data listed, k_with_data counts {n_without}")
    return k, {"decides": "nothing", "docs15": DOCS15["k"], "k_design": k_of(design),
               "realizations_without_data": without}  # fmt: skip


def k_reading(rows: WindowStats) -> tuple[int, dict[str, Any]]:
    """The rows' K (the realizations holding a scored epoch, n > 0) and its counts (`k_counts`). K counts
    realizations, so the block length does not enter it."""
    return k_counts(rows.design(1), rows.n > 0)


def few_k(k: int) -> str:
    """Why a reading with fewer than two realizations carrying data is not computed."""
    return (f"fewer than two realizations carry data (K = {k}): no interval is formed, p = 1 (docs/15 section 4.5 "
            "item 46, with items 5 and 45)")  # fmt: skip


# ------------------------------------------------------------------------------------------------ the readings
def coverage_replicates(
    rows: WindowStats, model: str, block: int
) -> tuple[float, FloatArray, int, NDArray[np.bool_]]:  # fmt: skip
    """c(0.95) of `model` over the rows (their covered epochs over their scored epochs, s43's pooled form), its
    N_BOOT replicates (the same ratio under em.replicate_weights at set B's SEED, blocks of `block` windows, drawn on
    every row of the design), K, the realizations whose rows carry a scored epoch (`_setb_stats.k_with_data`), and the
    empty replicates (no weight on a scored epoch, so 0/0), read from the same weights before the ratio is formed."""
    mi = rows.models.index(model)
    num, den = rows.covered[mi, :, I95].astype(np.float64), rows.n.astype(np.float64)
    design = rows.design(block)
    w = em.replicate_weights(design, N_BOOT, SEED).astype(np.float64)
    empty = empty_replicates(design, rows.n > 0, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (w @ num) / (w @ den)
    k, _ = k_with_data(design, rows.n > 0)
    return float(rows.coverage(model)[I95]), np.asarray(reps, dtype=np.float64), k, empty


def _inside(lo: float, hi: float) -> bool:
    """The interval strictly inside BAND; False with an end not finite."""
    return bool(math.isfinite(lo) and math.isfinite(hi) and BAND[0] < lo and hi < BAND[1])


def model_reading(rows: WindowStats | None, cov: Mapping[str, FloatArray], channel: IntArray, model: str,
                  missing: Mapping[str, str]) -> dict[str, Any]:  # fmt: skip
    """One model's c(0.95) on the rows (module docstring): its 90 % and 95 % intervals at K, the realizations carrying
    data, the TOST against (0.92, 0.98) with p_band, and the bound against 0.90 with p_below; not computed (with the
    reason) where it cannot be read. K's counts are reported beside it (`k_counts`)."""
    if rows is None or model not in rows.models:
        return {"computed": False, "reason": missing.get(model, f"{model} has no valid prediction on the rows")}
    k, counts = k_reading(rows)
    # Below K = 2 _setb_stats.interval forms no interval either (NaN ends, p = 1). This keeps the reading's own form,
    # "not computed" with its reason and no interval, and at K = 0 no tau_int can be read from an empty series.
    if k < 2:
        return {"computed": False, "reason": few_k(k), "k": k, "k_counts": counts}
    if not channel.size:
        return {"computed": False, "reason": "no scored epoch on the rows", "k": k, "k_counts": counts}
    tau = s43.median_tau(cov[model], channel)
    length = block_windows(tau, rows.window_s)
    theta, reps, k, empty = coverage_replicates(rows, model, length)
    iv90, iv95 = interval(theta, reps, k, BAND_LEVEL, empty), interval(theta, reps, k, BOUND_LEVEL, empty)
    return {"computed": True, "c95": theta, "rows": rows.rows, "epochs": int(rows.n.sum()), "k": k,
            "k_counts": counts, "tau_int_s": tau, "block_windows": length, "n_boot": N_BOOT, "seed": SEED,
            "empty": {"decides": "nothing", "docs15": DOCS15["empty"], "left_out": iv95.left_out,
                      "item5_p": iv95.item5_p},
            "interval_90": asdict(iv90), "interval_95": asdict(iv95), "tost": _inside(iv90.lo, iv90.hi),
            "p_band": p_band(iv90, *BAND),
            "below_090": bool(math.isfinite(iv95.hi) and iv95.hi < BELOW), "p_below": p_below(iv95, BELOW)}  # fmt: skip


# ------------------------------------------------------------------------------------------------ a class's rows
@dataclass(frozen=True, eq=False)
class ClassRows:
    """A class as H1b scores it: its mode A cells, the truth-kept ones scored (`arm`, s43.score_arm with SCORED), and
    each scored row's (cell, realization, ghost channel, window). `reason` says why nothing is scored."""

    name: str
    cells: tuple[er.Cell, ...]
    kept: tuple[er.Cell, ...]
    reason: str | None
    arm: s43.Arm | None
    keys: tuple[tuple[str, int, int, int], ...]
    why: Mapping[str, str]  # each cell not kept: its reason (`not_kept_reason`)


def class_cells(run: er.E4Run, frozen: Frozen, name: str) -> tuple[list[er.Cell], str | None]:
    """The run's mode A cells of a class or control as the frozen manifest holds it, and the reason when it holds
    none: removed before the freeze, or no cell in the run."""
    if name in frozen.absent:
        return [], str(frozen.absent[name])
    if name not in frozen.families:
        raise ValueError(
            f"{name!r} is neither a class nor a control of the frozen manifest, nor removed before the freeze"
        )
    block, _ = CLASS_TABLE[name]
    families = set(frozen.families[name])
    out = []
    for _, cell in sorted(run.cells.items()):
        fams = {run.units[n].family for n in cell.units}
        if len(fams) != 1:
            raise ValueError(f"cell {cell.key}: units of families {sorted(map(str, fams))}")
        if cell.block == block and cell.mode == "A" and fams <= families:
            out.append(cell)
    return out, None if out else NO_CELL


def _row_keys(run: er.E4Run, arm: s43.Arm) -> tuple[tuple[str, int, int, int], ...]:
    """Each row's (cell, realization, ghost channel, window): the ghost by its PRN among its unit's scored ghosts."""
    rows = arm.stats
    if rows is None:
        return ()
    units = {(run.units[n].cell_key, run.units[n].realization): run.units[n] for n in arm.cs.units}
    out = []
    for cell, r, prn, j in zip(arm.cell_of_row.tolist(), rows.realization.tolist(), rows.prn.tolist(),
                               rows.window.tolist(), strict=True):  # fmt: skip
        u = units[(str(cell), int(r))]
        chans = [ch for ch in u.scored_ghost_ch if u.channels[ch].prn == int(prn)]
        if len(chans) != 1:
            raise ValueError(f"{u.name}: PRN {prn} is not one scored ghost ({chans})")
        out.append((str(cell), int(r), chans[0], int(j)))
    return tuple(out)


def not_kept_reason(clips: Mapping[str, Mapping[str, Any]]) -> str:
    """Why a cell is not truth-kept: its units' clips (unit.json's clip, its count of int16 values clipped, I and Q
    counted apart, and the first clipped output sample), by unit, when any unit carries one; otherwise its truth
    lost."""
    if not clips:
        return TRUTH_LOST_CELL
    return f"{CLIPPED}: " + "; ".join(f"{n}, {c['count']} int16 values clipped, the first at output sample "
                                       f"{c['first_sample']}" for n, c in sorted(clips.items()))  # fmt: skip


def _clips(run: er.E4Run, cell: er.Cell) -> dict[str, Mapping[str, Any]]:
    """The cell's units whose unit.json records a clip, read from the record alone (a clipped twin keeps no
    series)."""
    return {n: run.units[n].record["clip"] for n in cell.units if run.units[n].record.get("clip") is not None}


def score_class(run: er.E4Run, frozen: Frozen, name: str, c_i: float) -> ClassRows:
    """The class's truth-kept cells scored for H1b (module docstring). Each cell not kept carries its reason, the
    clip named when a unit carries one; a class with no kept cell gives them in its own reason. A kept cell with a
    clipped unit is refused."""
    cells, reason = class_cells(run, frozen, name)
    kept = tuple(c for c in cells if c.truth_kept)
    for c in kept:
        if clips := _clips(run, c):
            raise ValueError(
                f"cell {c.key} is truth-kept, yet {', '.join(sorted(clips))} records a clip: the summary disagrees "
                "with its units (the runner folds a clip into truth_kept)"
            )
    why = {c.key: not_kept_reason(_clips(run, c)) for c in cells if not c.truth_kept}
    if reason is None and not kept:
        head = UNDECIDED if name in PULSED else TRUTH_LOST
        reason = f"{head}: " + "; ".join(f"{k}: {v}" for k, v in why.items())
    if reason is not None:
        return ClassRows(name, tuple(cells), kept, reason, None, (), why)
    realizations = sorted({r for c in kept for r in c.realizations})
    arm = s43.score_arm(run, name, frozen.iw, [c.key for c in kept], realizations=realizations, c_i=c_i,
                        models=SCORED)  # fmt: skip
    return ClassRows(name, tuple(cells), kept, None, arm, _row_keys(run, arm), why)


def _subset(cr: ClassRows, mask: BoolArray) -> tuple[WindowStats | None, dict[str, FloatArray], IntArray]:
    """The class's rows that `mask` selects, with each model's per-epoch 0.95 indicator and channel on them."""
    arm = cr.arm
    if arm is None or arm.stats is None:
        return None, {}, np.zeros(0, dtype=np.int64)
    keep = mask[arm.row]
    cov = {m: arm.series(m, "cov")[keep] for m in arm.stats.models}
    return arm.stats.take(mask), cov, arm.channel[keep]


def readings(cr: ClassRows, mask: BoolArray, models: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Each model's reading on the class's rows that `mask` selects."""
    rows, cov, channel = _subset(cr, mask)
    missing = cr.arm.cs.missing if cr.arm is not None else {}
    return {m: model_reading(rows, cov, channel, m, missing) for m in models}


# ------------------------------------------------------------------------------------------------ matching
def design_units(run: er.E4Run, cr: ClassRows, design: DesignCN0) -> dict[tuple[Any, ...], float]:
    """Every structured unit of the class's truth-kept cells and its design value (module docstring): (cell, ghost
    channel), or for the pulsed CW (cell, realization, ghost channel, window start s), each of IW's windows
    (`em.targets`) looked up in the design by its start (`window_values`), so that no list position can shift a
    match. Refused if the design lacks one."""
    out: dict[tuple[Any, ...], float] = {}
    by_start = window_values(design) if cr.name in PER_WINDOW else {}
    for cell in cr.kept:
        if cr.name in PER_WINDOW:
            for n in cell.units:
                u = run.units[n]
                for ch in u.scored_ghost_ch:
                    for start in em.targets(u, design.window_s).tolist():
                        key = (cell.key, u.realization, ch, float(start))
                        out[key] = _value(by_start, key)
        else:
            for ch in cell.scored_ghost_ch:
                out[(cell.key, ch)] = _value(design.by_cell, (cell.key, ch))
    return out


def _value(table: Mapping[Any, float], key: tuple[Any, ...]) -> float:
    if key not in table:
        raise ValueError(f"the design holds no (C/N0)_eff for {key}: it is not this run's design")
    return float(table[key])


def window_values(design: DesignCN0) -> dict[tuple[str, int, int, float], float]:
    """The pulsed CW's design values by (cell, realization, ghost channel, window start s): DesignCN0.pulsed_cw read
    through its pulsed_cw_start_s (keyed alike), so that IW's windows are keyed by their start and a window's place in
    the design's list shifts no match. Refused if a window has no start, or two windows of one unit-ghost share one."""
    out: dict[tuple[str, int, int, float], float] = {}
    for key, value in design.pulsed_cw.items():
        if key not in design.pulsed_cw_start_s:
            raise ValueError(f"the design's pulsed CW window {key} has no start (DesignCN0.pulsed_cw_start_s)")
        cell, r, ch, _ = key
        k = (str(cell), int(r), int(ch), float(design.pulsed_cw_start_s[key]))
        if k in out:
            raise ValueError(f"the design holds two windows of {k[:3]} starting at {k[3]:g} s")
        out[k] = float(value)
    return out


def _starts(run: er.E4Run, cr: ClassRows, window_s: float) -> dict[tuple[str, int], list[float]]:
    """Each truth-kept unit's IW window starts, by (cell, realization)."""
    return {(cell.key, run.units[n].realization): em.targets(run.units[n], window_s).tolist()
            for cell in cr.kept for n in cell.units}  # fmt: skip


def _unit_of_row(cr: ClassRows, key: tuple[str, int, int, int], starts: Mapping[tuple[str, int], list[float]]
                 ) -> tuple[Any, ...]:  # fmt: skip
    """The structured unit a row belongs to: (cell, ghost), or (cell, realization, ghost, its window's start)."""
    cell, r, ch, j = key
    if cr.name not in PER_WINDOW:
        return cell, ch
    s = starts[(cell, r)]
    if not 0 <= j < len(s):
        raise ValueError(f"{cell}, realization {r}: a scored row in window {j}, outside IW's {len(s)} windows")
    return cell, r, ch, float(s[j])


def _unit_record(cr: ClassRows, key: tuple[Any, ...], value: float,
                 starts: Mapping[tuple[str, int], list[float]]) -> dict[str, Any]:  # fmt: skip
    if cr.name in PER_WINDOW:
        cell, r, ch, start = key
        return {"cell": cell, "realization": r, "ghost_ch": ch, "window": starts[(cell, r)].index(start),
                "window_start_s": start, "design_cn0_eff_db_hz": value}  # fmt: skip
    cell, ch = key
    return {"cell": cell, "ghost_ch": ch, "design_cn0_eff_db_hz": value}


# ------------------------------------------------------------------------------------------------ the arms
def _component(name: str, rd: Mapping[str, Any], *, noise: bool) -> Component:
    """A model's component: the noise arm's TOST, or the structured arm's bound (holds) and TOST (falsifies); p = 1,
    holding and falsifying nothing, where the model is not computed."""
    if not rd["computed"]:
        return Component(name, 1.0, False, False)
    if noise:
        return Component(name, rd["p_band"], rd["tost"], False)
    return Component(name, rd["p_below"], rd["below_090"], rd["tost"])


def class_component(name: str, models: Sequence[Component] | None) -> Component:
    """A structured class as one component: its models are needed whatever happens (every_needed, "every": it holds
    if each model's bound holds, falsifies if each passes the TOST, at their maximum p; a model passed as not assessed
    is refused). None: the class is not assessed, holding None at p = 1."""
    if models is None:
        return Component(name, 1.0, None, False)
    holds, falsified, p = every_needed(models, "every")
    return Component(name, p, holds, falsified)


def noise_arm(models: Sequence[Component] | None) -> Component:
    """The noise arm, one component H1b needs: its models read by every_needed (each must pass its TOST, at their
    maximum p); it never falsifies. None (no truth-kept noise cell, or the class removed before the freeze): it does
    not hold, at p = 1."""
    if models is None:
        return Component("noise arm", 1.0, False, False)
    holds, _, p = every_needed(models, "every")
    return Component("noise arm", p, holds, False)


def structured_arm(classes: Sequence[Component]) -> Component:
    """The structured arm over its classes (every_assessed, "every"): a class not assessed is left out; it holds if
    every assessed class holds and is falsified if every assessed class falsifies; with none assessed it neither holds
    nor falsifies, at p = 1."""
    holds, falsified, p = every_assessed(classes, "every")
    return Component("structured arm", p, holds, falsified)


def h1b_triple(noise: Component, structured: Component) -> tuple[bool, bool, float]:
    """H1b's (rule_holds, falsified, p) over its two arms, both needed (every_needed, which refuses either passed as
    not assessed): the rule needs both, p is their maximum, and the falsification is the structured arm's alone."""
    holds, _, p = every_needed([noise, structured], "every")
    return holds, structured.falsifies, p


def _c(c: Component) -> dict[str, Any]:
    return {"name": c.name, "p": c.p, "holds": c.holds, "falsifies": c.falsifies}


def _cells_record(cr: ClassRows) -> dict[str, Any]:
    """The class's cells: those kept, those not kept with their lost truth and C-1 beside (deciding nothing) and their
    reasons, and the scored units."""
    lost = {c.key: {"lost_ghost_s_max": dict(c.lost_ghost_s_max),
                    "c1_rms_max_cyc": None if c.c1_rms_max_cyc is None else dict(c.c1_rms_max_cyc)}
            for c in cr.cells if not c.truth_kept}  # fmt: skip
    return {"label": LABEL, "cells": [c.key for c in cr.kept],
            "cells_not_kept": [c.key for c in cr.cells if not c.truth_kept],
            "not_kept_truth": {"decides": "nothing", "docs15": DOCS15["not_kept"], "cells": lost},
            "not_kept_reasons": dict(cr.why), "units": list(cr.arm.cs.units) if cr.arm is not None else []}  # fmt: skip


def _noise_arm(cr: ClassRows) -> tuple[Component, dict[str, Any], dict[str, Any] | None]:
    """The noise arm (module docstring): its component, its record and B3's reading beside."""
    rec = _cells_record(cr)
    if cr.reason is not None:
        return noise_arm(None), {**rec, "assessed": False, "reason": cr.reason, "components": []}, None
    every = np.ones(cr.arm.stats.rows if cr.arm is not None and cr.arm.stats is not None else 0, dtype=bool)
    rd = readings(cr, every, SCORED)
    comps = [_component(f"{NOISE}/{m}", rd[m], noise=True) for m in H1B_MODELS]
    arm = noise_arm(comps)
    out = {**rec, "assessed": True, "reason": None, "models": {m: rd[m] for m in H1B_MODELS},
           "components": [_c(c) for c in comps]}  # fmt: skip
    return arm, out, rd["B3"]


def _structured_class(
    run: er.E4Run, cr: ClassRows, design: DesignCN0
) -> tuple[Component, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """One class of the structured arm: its component (`class_component` over its models), its record, B3's reading
    beside and its unmatched units' reading beside (None where it has none). A class not assessed holds no model
    component."""
    rec = _cells_record(cr)

    def not_assessed(reason: str, extra: Mapping[str, Any]) -> tuple[Component, dict[str, Any], None, None]:
        cc = class_component(cr.name, None)
        return cc, {**rec, **extra, "assessed": False, "reason": reason, "component": _c(cc), "components": []}, \
            None, None  # fmt: skip

    if cr.reason is not None:
        return not_assessed(cr.reason, {"unmatched_units": []})
    values = design_units(run, cr, design)
    starts = _starts(run, cr, design.window_s)
    ok = {k: matched(v, design.noise_range) for k, v in values.items()}
    unmatched = [_unit_record(cr, k, v, starts) for k, v in values.items() if not ok[k]]
    if not any(ok.values()):
        return not_assessed(NO_MATCH, {"unmatched_units": unmatched})
    mask = np.array([ok[_unit_of_row(cr, k, starts)] for k in cr.keys], dtype=bool)
    rd = readings(cr, mask, SCORED)
    comps = [_component(f"{cr.name}/{m}", rd[m], noise=False) for m in H1B_MODELS]
    cc = class_component(cr.name, comps)
    scored = int(cr.arm.stats.n.sum()) if cr.arm is not None and cr.arm.stats is not None else 0
    out = {**rec, "assessed": True, "reason": None, "matched_units": sum(ok.values()), "unmatched_units": unmatched,
           "epochs_scored_all_units": scored, "models": {m: rd[m] for m in H1B_MODELS}, "component": _c(cc),
           "components": [_c(c) for c in comps]}  # fmt: skip
    beside_unmatched = None
    if unmatched:
        beside_unmatched = {"label": LABEL, "decides": "nothing", "docs15": DOCS15["unmatched"],
                            "units": unmatched, "models": readings(cr, ~mask, SCORED)}  # fmt: skip
    return cc, out, rd["B3"], beside_unmatched


def _beside_class(cr: ClassRows, ref: str) -> dict[str, Any]:
    """A class or control reported beside: every model on every truth-kept cell's rows, unmatched (module
    docstring)."""
    base = {**_cells_record(cr), "decides": "nothing", "docs15": ref}
    if cr.reason is not None:
        return {**base, "computed": False, "reason": cr.reason}
    every = np.ones(cr.arm.stats.rows if cr.arm is not None and cr.arm.stats is not None else 0, dtype=bool)
    return {**base, "computed": True, "reason": None, "models": readings(cr, every, SCORED)}


NO_CELL_ROWS = "no scored row of this cell"


def _pulsed_cw_cells(cr: ClassRows) -> dict[str, Any]:
    """The pulsed CW read cell by cell, beside the ruled reading (the manifest's pulsed.reading): each decided
    (truth-kept) cell under its nominal level's name, every model's c(0.95) on all the cell's rows, matched or not. A
    cell not decided has no reading and is named. It decides nothing."""
    cells: dict[str, Any] = {}
    for c in cr.kept:
        mask = np.array([k[0] == c.key for k in cr.keys], dtype=bool)
        # a reading beside never stops the scorer: a cell without a scored row is "not computed", not an empty design
        models = readings(cr, mask, SCORED) if mask.any() else {m: {"computed": False, "reason": NO_CELL_ROWS}
                                                                for m in SCORED}  # fmt: skip
        cells[c.key] = {"cell": c.cell, "models": models}
    return {"label": LABEL, "decides": "nothing", "docs15": DOCS15["pulsed_cells"], "cells": cells,
            "cells_not_decided": [c.key for c in cr.cells if not c.truth_kept]}  # fmt: skip


def _clipped(run: er.E4Run, crs: Sequence[ClassRows]) -> list[dict[str, Any]]:
    """Every unit of the classes' cells whose unit.json records a clip (`clip`: its count and first sample),
    with its cell's truth: read from the unit's record alone, never its series, which a clipped twin does not keep."""
    out = []
    for cr in crs:
        for cell in cr.cells:
            for n, clip in _clips(run, cell).items():
                out.append({"cell": cell.key, "unit": n, "realization": run.units[n].realization,
                            "truth_kept": cell.truth_kept, "count": clip["count"],
                            "first_sample": clip["first_sample"]})  # fmt: skip
    return out


def _reported_cn0(run: er.E4Run, cr: ClassRows, design: DesignCN0) -> list[dict[str, Any]]:
    """Per pulsed CW window of the truth-kept cells: its design value, whether it matched, and GNSS-SDR's reported
    C/N0 over the window's 20 ms grid records (None where the channel was not kept or holds no finite value)."""
    out = []
    by_start = window_values(design)
    for cell in cr.kept:
        for n in cell.units:
            u = run.units[n]
            n_w = len(em.targets(u, design.window_s))
            for ch in u.scored_ghost_ch:
                means: list[float | None] = [None] * n_w
                flags = u.channels.get(ch)
                if flags is not None and flags.present:
                    tab = run.iw_series(u, ch)
                    t = np.asarray(tab.column("t_rx_s").to_numpy(zero_copy_only=False), dtype=np.float64)
                    c = np.asarray(tab.column("cn0_dbhz").to_numpy(zero_copy_only=False), dtype=np.float64)
                    j = window_of(t, u.first_target_s, design.window_s)
                    on = grid_records(t) & np.isfinite(c)
                    for jj in range(n_w):
                        sel = on & (j == jj)
                        means[jj] = float(c[sel].mean()) if sel.any() else None
                for jj, start in enumerate(em.targets(u, design.window_s).tolist()):
                    v = _value(by_start, (cell.key, u.realization, ch, float(start)))
                    out.append({"cell": cell.key, "realization": u.realization, "ghost_ch": ch, "window": jj,
                                "window_start_s": float(start), "design_cn0_eff_db_hz": v,
                                "matched": matched(v, design.noise_range), "reported_cn0_db_hz": means[jj]})  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------ H1b
def h1b(run: er.E4Run, frozen: Frozen, design_cn0: DesignCN0) -> dict[str, Any]:
    """H1b on set B (module docstring): {"label", "rule_holds", "falsified", "p", "components", "beside", "setup"}."""
    cfg = frozen.iw
    if design_cn0.window_s != cfg.window_s:
        raise ValueError(f"the design values are at window W = {design_cn0.window_s:g} s, IW's frozen W is "
                         f"{cfg.window_s:g} s: the pulsed CW's units are IW's windows")  # fmt: skip
    c_i, b1 = em.fit_b1_constant(run)
    scored = {n: score_class(run, frozen, n, c_i) for n in (NOISE, *STRUCTURED_ARM, *ARM_BESIDE, *CONTROL_BESIDE)}

    noise, noise_rec, b3_noise = _noise_arm(scored[NOISE])
    b3: dict[str, Any] = {} if b3_noise is None else {NOISE: b3_noise}
    classes: list[Component] = []
    s_recs: dict[str, Any] = {}
    unmatched: dict[str, Any] = {}
    for cls in STRUCTURED_ARM:
        cc, rec, b3_cls, um = _structured_class(run, scored[cls], design_cn0)
        classes.append(cc)
        s_recs[cls] = rec
        if b3_cls is not None:
            b3[cls] = b3_cls
        if um is not None:
            unmatched[cls] = um
    structured = structured_arm(classes)
    rule_holds, falsified, p = h1b_triple(noise, structured)
    arms = [noise, structured]

    beside = {
        "label": LABEL, "decides": "nothing",
        "B3": {"label": LABEL, "decides": "nothing", "docs15": DOCS15["B3"], "classes": b3},
        "classes": {**{n: _beside_class(scored[n], DOCS15["arm_beside"]) for n in ARM_BESIDE},
                    **{n: _beside_class(scored[n], DOCS15["control"]) for n in CONTROL_BESIDE}},
        "unmatched": unmatched,
        "pulsed_cw_reported_cn0": {"label": LABEL, "decides": "nothing", "docs15": DOCS15["reported_cn0"],
                                   "windows": _reported_cn0(run, scored["pulsed_cw"], design_cn0)},
        "pulsed_cw_cells": _pulsed_cw_cells(scored["pulsed_cw"]),
        "clipped": {"label": LABEL, "decides": "nothing", "docs15": DOCS15["clipped"],
                    "units": _clipped(run, list(scored.values()))},
    }  # fmt: skip
    return {
        "label": LABEL,
        "rule": RULE,
        "rule_holds": rule_holds,
        "falsified": falsified,
        "p": p,
        "components": {"arms": [_c(a) for a in arms], "noise": noise_rec, "structured": s_recs},
        "beside": beside,
        "setup": {"label": LABEL, "models": list(H1B_MODELS), "beside_models": list(H1B_BESIDE),
                  "window_s": cfg.window_s, "configuration": em.config_key(cfg), "b1": b1, "n_boot": N_BOOT,
                  "seed": SEED, "noise_range_db_hz": list(design_cn0.noise_range), "match_db": MATCH_DB,
                  "band": list(BAND), "below": BELOW},
    }  # fmt: skip
