"""H3's classes, H3.1 (calibration by the predictive's shape) and H3.4 (sharpness) on set B.

The classes (`assessed`): noise, CW, swept CW, slow (2 Hz CW and slow envelope), pulsed noise and pulsed CW, each on the
run's mode A cells of its families in the frozen manifest holding the assumption rule: truth kept, and at most 5 % of
IW's windows on its scored ghosts flagged ASSUMPTION or BITWIPE or without sigma-hat. Intervals are _setb_stats.interval
on the crossed bootstrap (B = 2 000, seed 20261104) at their own block lengths, none below K = 2 (p = 1).

H3.1 (`h31`) scores IW per family on its class's passing cells, realizations 1-21, G4's epochs. TOST_FAMILIES are
calibrated when c(0.95)'s 90 % interval lies strictly inside (0.93, 0.97); the CW and the swept CW when the 90 %
intervals of the Jensen-corrected bias of log(sigma-hat^2 / sigma^2_oracle) and of the EIV slope lie in BIAS_BAND and
[0.8, 1.25], the oracle recomputed per replicate; the 2 Hz CW, one cell on one ghost, on its bias alone. Supported if
every assessed family is calibrated, falsified if a strict majority lie wholly outside at 95 %; the periodic families
are exploratory unless set B's K check passes. H3.4 (`h34`), mean sigma-hat_IW over mean sigma_B3 on the clean twins
1-5, is supported when its 95 % upper end is below 1.5 and falsified when its lower end is above it. Beside: P10's
coverage, the pulsed CW, the controls, circularity, the K = 11 reading if E4-cal's K check did not pass.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from gnssaudit.eval import oracle_cal
from gnssaudit.eval.bootstrap import Crossed, block_windows
from gnssaudit.eval.ghost_scoring import COVERAGE_LEVELS, WindowStats, window_of
from gnssaudit.eval.scores import two_sided_quantile
from gnssaudit.experiments import e4
from gnssaudit.uq import baselines as bl
from gnssaudit.uq import circularity as circ
from gnssaudit.uq.iw import IWConfig
from review import _e4_models as em
from review import _e4_run as er
from review import _setb_decide as dc
from review import _setb_frozen as fz
from review import _setb_h1b as h1b
from review import _setb_h3_score as h3s
from review import _setb_oracle as orc
from review import _setb_stats as bst
from review import s40_e4_cal as s40
from review import s41_e5_cal as s41
from review import s43_e4_beside as s43
from review._e4_models import _floats
from review._setb_h1b import _clips as clips_of
from review.s40_e4_cal import _units
from review.s40_e4_cal import mode_a_cells as set_b_cells  # set B's classes, with the frozen manifest's families
from review.s43_e4_beside import _f

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
ArrayLikeInt = NDArray[np.integer[Any]]

LABEL = e4.LABEL  # on every result
H3_CLASSES = ("noise", "cw", "swept_cw", "slow", "pulsed_noise", "pulsed_cw")
STRUCTURED = ("cw", "swept_cw", "slow", "pulsed_cw")
TOST_FAMILIES = ("noise", "slow_envelope", "pulsed_noise")  # H3.1: c(0.95) by TOST within +-0.02
PERIODIC = ("cw", "swept_cw", "slow_cw_2")  # H3.1: calibrated in variance against the oracle
BIAS_ONLY = ("slow_cw_2",)  # read on its bias alone, its slope beside
H31_FAMILIES = (*TOST_FAMILIES, *PERIODIC)  # the pulsed CW is not assessed (reported beside)
CONTROLS = tuple(fz.SETB_CONTROLS)  # the chirp and the 0.1 Hz cell, reported beside
FAMILY_CLASS = {f: c for c, (_, fams) in {**fz.SETB_CLASSES, **fz.SETB_CONTROLS}.items() for f in fams}
REALIZATIONS = range(1, 22)  # set B: every realization of a K = 21 cell is scored, and the oracle takes all 21
CLEAN_REALIZATIONS = range(1, 6)  # H3.4: the clean twins of 1-5
K11_REALIZATIONS = s43.K11_REALIZATIONS  # beside when E4-cal's K check did not pass: the oracle of 11-21
TOST_BAND = (0.93, 0.97)  # open: c(0.95)'s 90 % interval strictly inside 0.95 +- 0.02
BIAS_BAND_PRINTED = (-0.157, 0.203)  # the band's printed digits, reported beside
# open: the Gaussian image of +-0.02 in coverage, 2 ln(z(0.965) / z(0.975)) and 2 ln(z(0.985) / z(0.975)), computed
# from the definition, which decides: (-0.157088, +0.203685)


def coverage_image(c: float) -> float:
    """log(sigma-hat^2 / sigma^2) at which a Gaussian predictive's 95 % interval covers c: 2 ln(z((1 + c) / 2) /
    z(0.975)) (scipy.stats.norm.ppf)."""
    return 2.0 * math.log(float(norm.ppf((1.0 + c) / 2.0)) / float(norm.ppf(0.975)))


BIAS_BAND: tuple[float, float] = (coverage_image(0.93), coverage_image(0.97))
EIV_BAND = (0.8, 1.25)  # closed: H6's reliability band
SHARPNESS_MAX = s43.SHARPNESS_MAX  # H3.4: 1.5
N_BOOT = bst.N_BOOT  # 2 000
SEED = bst.SEED  # 20261104, set B's root
NOMINAL = 0.95
I95 = COVERAGE_LEVELS.index(NOMINAL)
CHUNK = 256  # replicates per block in the replicate statistics (memory: a few CHUNK x rows arrays)
CIRCULARITY_ALPHA = s41.ALPHA  # the circularity reading: false_phase_rate at alpha = 0.05

REF_CLASSES = "docs/15 section 2.5, H3 Classes (R-P3-4's assumption rule)"
REF_H31 = "docs/15 section 2.5, H3.1"
REF_P10 = "docs/15 section 2.5, H3.1: P10's coverage is reported beside in every family"
REF_PULSED_CW = "docs/15 section 2.5, H3.1: the pulsed CW is not assessed; its coverage and bias are reported beside"
REF_CONTROLS = "docs/15 section 2.5, H3 Classes: the chirp and the 0.1 Hz cell are reported beside"
REF_CIRCULARITY = ("docs/15 section 4.5 item 44: beside H3's classes, the chirp and the 0.1 Hz cell, the share of 2 s "
                   "windows s41's false_phase_rate reads as phase at alpha = 0.05, Lambda's null fitted on set B's "
                   "clean twins 1-5 of the main layout (R-P3-7); the coherence half is not computed")  # fmt: skip
REF_SLOPE_BESIDE = (
    "docs/15 section 4.5 item 43: the 2 Hz CW is read on its bias alone; its EIV slope is reported beside"
)
REF_EXPLORATORY = ("docs/15 section 4.5 items 17 and 24 (section 12, D15): set B's K check not passing makes H3's "
                   "oracle endpoints exploratory: computed and reported, not assessed")  # fmt: skip
REF_K = ("docs/15 section 4.5 items 45 and 46: K counts the realizations holding a row of the statistic that carries "
         "data, a stratum without data left out of the smallest count; the realizations and strata without data are "
         "counted beside, and below K = 2 no interval is formed (p = 1)")  # fmt: skip
REF_HALL = "docs/15 section 4.4: the Hall interval and its guard, reported beside the interval that decides"
REF_DROPPED = "docs/15 section 4.5 item 25: replicates that dropped a window without an oracle"
REF_REDRAWS = "docs/15 section 4.5 item 5: degenerate realization draws repeated"
REF_EMPTY = (
    "docs/15 section 4.5 item 50: replicates whose weights give no row carrying data any weight (0/0) are "
    "left out of the interval (left_out), with item 5's reading as it stood beside (item5_p, p = 1)"
)
REF_JENSEN = "docs/15 section 2.5, H3.1 (stated 9 Nov 2026, Minor 13): the Jensen correction's nu"
REF_K11 = "docs/15 section 12, the K check on set B (D15): E4-cal's check not passing adds the K = 11 reading beside"
REF_H34 = "docs/15 section 2.5, H3.4"
REF_BIAS_PRINTED = "docs/15 section 4.5 item 31: section 2.5's printed band, beside; the definition decides"
JENSEN_NOTE = ("the Jensen correction uses the noise term's nu, which is too small for tones (docs/14, P4 step 6): the "
               "mis-sizing is at most about 0.04 (-0.005 at nu = 190.6 against -0.041 at nu = 24.5), against a band "
               "0.36 wide, and it decides nothing by itself")  # fmt: skip

READINGS = {
    "assessed": "a class is assessed when one of its cells holds R-P3-4's assumption rule (truth kept, at most 5 % of "
                "its IW windows on its scored ghosts flagged ASSUMPTION or BITWIPE, no sigma-hat counting as flagged), "
                "on realizations 1-21 at the frozen configuration; a family of a class is assessed when one of its own "
                "cells holds, and it is scored on those cells",
    "no_iw": "a family whose class condition holds but where IW has no scored epoch is assessed and fails its "
             "comparison (p = 1, section 4.5 item 5), never left out in IW's favour",
    "epochs": "IW's c(0.95), sigma-hat^2 and nu are read on G4's epochs: those common to every model present "
              "(s40.class_score), as s43 reads TOST beside G4 on E4-cal",
    "variance_rows": "the variance arm reads the (cell, scored ghost, window) rows with an epoch scored and a finite, "
                     "positive sigma-hat^2, nu and oracle (s43's valid rows); its bootstrap design is over every row "
                     "of the family, so its realization labels and window axis are the family's",
    "oracle_realizations": "the oracle per (cell, scored ghost) takes the cell's realizations among those scored "
                           "(1-21, s43's fix round 2), from the ghosts' own-track truth (s43.unit_truths); a truth of "
                           "a realization with no scored row would have no count in the draw, and is left out of "
                           "theta-hat's oracle too, and reported",
    "block_length": "each statistic's L is block_windows(median tau_int, W) of its own per-epoch series: IW's (or "
                    "P10's) 0.95 covered indicator for a coverage; for the bias and the slope, one L from log "
                    "sigma-hat^2 - log sigma^2_oracle broadcast to the row's epochs, constant over a window, so L is "
                    "about 3 by construction (s43's PHI_L_READING); for H3.4, s_IW - theta-hat s_B3 per epoch",
    "design": "a family pools its cells on their shared realization labels (one block, one stratum: K = 21 at set B's "
              "design); H3.4 pools the two layouts' clean twins on their shared labels (block clean, K = 5)",
    "k_check": "the K check is the D15 branch (_setb_frozen.k_branch), not the plan's bool, so that its reason is "
               "reported: set B's own check not passing labels the periodic families exploratory (computed, not "
               "assessed); E4-cal's not passing adds the K = 11 reading beside, the oracle of realizations 11-21 "
               "against every scored row, point values",
    "bands": "TOST's band is open (strictly inside 0.95 +- 0.02), the bias band open, the EIV band closed, as docs/15 "
             "writes them; an interval wholly outside an open band may touch its edge, one wholly outside a closed "
             "band may not",
    "bias_band_edge": "section 4.5 item 31: the bias band is computed from its definition, (-0.157088, +0.203685) "
                      "(scipy.stats.norm.ppf), and section 2.5's printed (-0.157, +0.203), whose upper edge "
                      "truncates +0.2037, is reported beside",
    "p10": "P10's covered indicator on IW's scored epochs: |e| at most the window's p10_q95_cyc (uq.iw's quantile "
           "half-width), broadcast to the epochs as IW's sigma is (uq.baselines.IWModel); a NaN quantile counts as "
           "not covered",
    "circularity": "section 4.5 item 44's reading: per (cell, scored ghost) on every cell of the class (or control) in "
                   "the run, whatever its truth or R-P3-4's rule, as s41 reads E4-cal's additive cells; pooled over "
                   "the cells the class is read on, its passing cells (a control: its truth-kept cells, as H3.1 scores "
                   "it); Lambda on the ghost windows from onset + 2 s, read without the coherence set "
                   "(s41.UnitReader(u, coherence=False)), whose ghost Lambda equals the coherent read's; the null on "
                   "every ghost of the clean twins, as s41.analyse fits it",
    "clip_record": "E4's runner keeps no truth for a pulsed cell with a clipped twin (Task R2), so the cell reads "
                   "undecided; its reason names each clipped unit, its count and first clipped sample, from unit.json's "
                   "clip, which set B's loader (Task 7) carries in E4Unit.record, in _setb_h1b's words "
                   "(not_kept_reason), so that H1b and H3 name a clip alike; the circularity reading beside leaves a "
                   "clipped unit out (no receiver output, so no Lambda) and lists it with its clip; any other unit "
                   "without a ghost series still stops the reading, as s41 does (G-warmup-lock)",
    "k": "section 4.5 items 45 and 46: K is _setb_stats.k_of on the design restricted to the statistic's rows "
         "carrying data (a scored epoch: coverage, P10 and H3.4; a window with sigma-hat and an oracle: the variance "
         "arm), the design's strata kept, so a stratum without data leaves the smallest count and is counted beside "
         "with the realizations without data; below K = 2 no interval is formed: its ends undefined, p = 1, neither "
         "support nor falsification, reported with its counts (item 23 applies only at K >= 2)",
    "p10_accessor": "P10's window quantile is broadcast to the epochs by uq.baselines._window_values, IWModel's own "
                    "broadcast: uq.baselines has no public accessor for a window column, and this module does not "
                    "edit src/",
}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the classes
def family_of(run: er.E4Run, key: str) -> str:
    (fam,) = {run.units[n].family for n in run.cells[key].units}
    return str(fam)


NOT_KEPT_PULSED = "its truth is not kept (R-P3-2 as E4's runner applies it; docs/15 section 4.3)"
NO_LAMBDA_CLIPPED = "clipped (Task R2): no receiver output, so no Lambda"


def cell_record(
    run: er.E4Run,
    cell: er.Cell,
    cfg: IWConfig,
    realizations: Collection[int],
    windows_of: Callable[[er.E4Unit], s40.UnitWindows],
    *,
    pulsed: bool = False,
) -> dict[str, Any]:
    """One cell judged by the assumption rule at cfg (s40.assess's record); a pulsed cell whose truth is not kept is
    undecided."""
    units = _units(run, cell, realizations)
    rec: dict[str, Any] = {"truth_kept": cell.truth_kept, "units": [u.name for u in units]}
    if not cell.truth_kept:
        clips = clips_of(run, cell)
        if pulsed:
            why = h1b.not_kept_reason(clips) if clips else NOT_KEPT_PULSED
            reason = f"undecided: {why}, never scored"
        else:
            reason = h1b.not_kept_reason(clips) if clips else "truth lost (R-P3-2)"
        rec.update(passes=False, reason=reason)
        if clips:
            rec["clips"] = {n: dict(c) for n, c in sorted(clips.items())}
    elif not units:
        rec.update(passes=False, reason=f"no unit in realizations {sorted(realizations)}")
    else:
        total = flagged = no_sigma = 0
        for u in units:
            uw = windows_of(u)
            t, f, m = s40.count_windows(uw.windows, ghosts=uw.ghosts, missing=uw.missing,
                                        n_targets=len(em.targets(u, cfg.window_s)))  # fmt: skip
            total, flagged, no_sigma = total + t, flagged + f, no_sigma + m
        share = flagged / total if total else float("nan")
        ok = s40.cell_passes(True, flagged, total)
        rec.update(windows=total, flagged=flagged, without_sigma=no_sigma, share=share, passes=ok,
                   reason=None if ok else f"{share:.2%} of its IW windows on its scored ghosts flagged "
                                          f"(ASSUMPTION, BITWIPE or no sigma-hat), above 5 %")  # fmt: skip
    return rec


def assessed(
    run: er.E4Run,
    frozen: fz.Frozen,
    *,
    realizations: Collection[int] = REALIZATIONS,
    windows_of: Callable[[er.E4Unit], s40.UnitWindows] | None = None,
    cache: MutableMapping[str, s40.UnitWindows] | None = None,
) -> dict[str, dict[str, Any]]:
    """Each of H3_CLASSES assessed at the frozen configuration (module docstring), as s40.assess's record: "assessed",
    "passing" (the cell keys), "reason" (None when assessed), "cells" (each cell's record) and "configuration".
    `windows_of` gives a unit's IW windows (default: computed at frozen.iw); each is computed once, into `cache` when
    one is given, which h31 reuses through its `windows`."""
    cfg = frozen.iw
    key = em.config_key(cfg)
    store: MutableMapping[str, s40.UnitWindows] = {} if cache is None else cache

    def windows(u: er.E4Unit) -> s40.UnitWindows:
        if u.name not in store:
            store[u.name] = windows_of(u) if windows_of is not None else s40.unit_windows_at(run, u, cfg)
        return store[u.name]

    def record(ok: bool, reason: str | None, passing: Sequence[str] = (),
               cells: Mapping[str, dict[str, Any]] | None = None) -> dict[str, Any]:  # fmt: skip
        return {"assessed": ok, "passing": list(passing), "reason": reason, "cells": dict(cells or {}),
                "configuration": key}  # fmt: skip

    out: dict[str, dict[str, Any]] = {}
    for name in H3_CLASSES:
        if name not in frozen.families:
            out[name] = record(False, frozen.absent.get(name, fz.D25_REASON))
            continue
        block, _ = fz.SETB_CLASSES[name]
        cells = set_b_cells(run, block, frozen.families[name])
        if not cells:
            out[name] = record(False, "no cell of the class in the run")
            continue
        rows = {c.key: cell_record(run, c, cfg, realizations, windows, pulsed=block == "pulsed") for c in cells}
        passing = [k for k, r in rows.items() if r["passes"]]
        why = "; ".join(f"{k}: {r['reason']}" for k, r in rows.items())
        if passing:
            reason = None
        elif block == "pulsed" and not any(c.truth_kept for c in cells):
            reason = f"undecided (docs/15 section 4.3): no cell of the family is decided: {why}"
        else:
            reason = f"no cell holds: {why}"
        out[name] = record(bool(passing), reason, passing, rows)
    return out


def family_cells(run: er.E4Run, rec: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """A class record's passing cells by family, in the record's order."""
    out: dict[str, list[str]] = {}
    for k in rec["passing"]:
        out.setdefault(family_of(run, k), []).append(str(k))
    return {f: tuple(v) for f, v in out.items()}


def check_assessment(run: er.E4Run, frozen: fz.Frozen, assessed: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The assessment checked as s40.assess's records, one per H3 class (module docstring): refused if a record is of
    another form, its flag disagrees with its passing cells, it is not assessed without a reason, it was made at
    another configuration, a passing cell is not the class's own in the run, or the frozen manifest removed the class
    and cells pass."""
    if not isinstance(assessed, Mapping):
        raise TypeError(
            f"the assessment is a mapping of H3 class to s40.assess's record, not {type(assessed).__name__}"
        )
    key = em.config_key(frozen.iw)
    out: dict[str, Mapping[str, Any]] = {}
    for name in H3_CLASSES:
        if name not in assessed:
            raise ValueError(f"{name}: no record of the class in the assessment (s40.assess's form, one per H3 class)")
        rec = assessed[name]
        if not isinstance(rec, Mapping) or not {"assessed", "passing", "reason"} <= set(rec):
            raise TypeError(f"{name}: an assessment is s40.assess's record ('assessed', 'passing', 'reason'), not "
                            f"{rec!r}")  # fmt: skip
        flag, passing, reason = rec["assessed"], rec["passing"], rec["reason"]
        if not isinstance(flag, bool):
            raise ValueError(f"{name}: 'assessed' is {flag!r}, not a bool")
        if (
            isinstance(passing, str)
            or not isinstance(passing, Sequence)
            or not all(isinstance(k, str) for k in passing)
        ):
            raise ValueError(f"{name}: 'passing' is {passing!r}, not a list of cell keys")
        if flag != bool(passing):
            raise ValueError(f"{name}: 'assessed' is {flag} with the passing cells {list(passing)}")
        if not flag and not (isinstance(reason, str) and reason):
            raise ValueError(f"{name}: not assessed, with no reason ({reason!r})")
        if "configuration" in rec and rec["configuration"] != key:
            raise ValueError(f"{name}: assessed at configuration {rec['configuration']!r}, not the frozen {key!r}")
        if name not in frozen.families:
            if passing:
                raise ValueError(f"{name}: the frozen manifest removed the class before the freeze, yet cells "
                                 f"{list(passing)} pass")  # fmt: skip
        else:
            own = {c.key for c in set_b_cells(run, fz.SETB_CLASSES[name][0], frozen.families[name])}
            stray = sorted(k for k in passing if k not in own)
            if stray:
                raise ValueError(f"{stray} is not a cell of the {name} class in the run ({sorted(own)})")
        out[name] = rec
    return out


# ------------------------------------------------------------------------------------------------ scoring a family
@dataclass(frozen=True, eq=False)
class FamilyScore:
    """A family's (or control's) cells scored as G4 scores IW (s40.class_score), with the per-epoch series read here:
    each row's cell, and on the common epochs IW's 0.95 covered indicator and P10's, each epoch's (unit, ghost)
    channel (ClassScore.channel) and its row; P10's covered count per row."""

    name: str
    cfg: IWConfig
    cs: s40.ClassScore
    cell_of_row: NDArray[np.str_]
    iw_cov: FloatArray
    p10_cov: FloatArray
    p10_row: FloatArray
    channel: IntArray
    row: IntArray

    @property
    def stats(self) -> WindowStats | None:
        return self.cs.stats

    @property
    def has_iw(self) -> bool:
        return self.cs.stats is not None and "IW" in self.cs.stats.models and bool(self.channel.size)


def score_family(
    run: er.E4Run,
    name: str,
    cfg: IWConfig,
    cells: Sequence[str],
    *,
    realizations: Collection[int],
    c_i: float,
    windows: Mapping[str, s40.UnitWindows] | None = None,
    progress: Callable[[str], None] | None = None,
) -> FamilyScore:
    """The cells' units on the realizations scored as s40.score_class scores them (s43.score_arm's loop: every model,
    each unit's whole windows of W from onset + 2 s, B1 at c_i), with IW's and P10's per-epoch covered indicators.
    `windows` reuses the units' IW windows (the assessment computed them)."""
    items: list[tuple[em.UnitInputs, Mapping[str, pa.Table]]] = []
    item_cells: list[str] = []
    item_windows: list[pa.Table] = []
    for key in cells:
        for u in _units(run, run.cells[key], realizations):
            t = time.perf_counter()
            inputs = em.unit_inputs(run, u, span=(cfg.window_s, len(em.targets(u, cfg.window_s))))
            if not inputs.ghosts:
                continue  # no scored ghost kept: counted as flagged by the assessment
            uw = windows.get(u.name) if windows is not None else None
            w = uw.windows if uw is not None and uw.windows is not None else em.iw_windows(inputs, cfg)
            preds = em.predict(inputs, windows=w, c_i=c_i)
            items.append((replace(inputs, tables={}, series={}, full_truth={}), preds))
            item_cells.append(key)
            item_windows.append(w)
            if progress:
                progress(f"H3 {name} {u.name}: {time.perf_counter() - t:.1f} s")
    cs = s40.class_score(name, cfg, list(cells), items)
    present = cs.stats.models if cs.stats is not None else ()
    iw_cov: list[FloatArray] = []
    p10_cov: list[FloatArray] = []
    cell_rows: list[NDArray[np.str_]] = []
    parts: list[WindowStats] = []
    chan: list[IntArray] = []
    rows: list[IntArray] = []
    offset = 0
    for (inp, p), key, w in zip(items if present else [], item_cells, item_windows, strict=False):
        sc = em.score(inp, {m: p[m] for m in present}, window_s=cfg.window_s)
        st = sc.stats
        parts.append(st)
        cell_rows.append(np.full(st.rows, key))
        local = {(int(pr), int(j)): i for i, (pr, j) in enumerate(zip(st.prn.tolist(), st.window.tolist(),
                                                                      strict=True))}  # fmt: skip
        q95 = bl._window_values(inp.obs, w, ("p10_q95_cyc",))[0]["p10_q95_cyc"]  # IW's broadcast of its windows
        for g in inp.ghosts:
            sel = sc.ok & (inp.channel == g)
            if not sel.any():
                continue
            prn = inp.prn_of[g]
            js = window_of(inp.t[sel], inp.t0_s, cfg.window_s)
            rows.append(offset + np.array([local[(prn, int(j))] for j in js], dtype=np.int64))
            e = inp.e_cyc[sel]
            if "IW" in present:
                s, nu = _floats(p["IW"], "scale_cyc")[sel], _floats(p["IW"], "nu")[sel]
                iw_cov.append((np.abs(e) <= two_sided_quantile(NOMINAL, nu) * s).astype(np.float64))
                with np.errstate(invalid="ignore"):
                    p10_cov.append((np.abs(e) <= q95[sel]).astype(np.float64))  # NaN: not covered, and counted
            chan.append(np.full(int(sel.sum()), len(chan), dtype=np.int64))
        offset += st.rows
    channel = np.concatenate(chan) if chan else np.zeros(0, dtype=np.int64)
    row = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    iw = np.concatenate(iw_cov) if iw_cov else np.zeros(0)
    p10 = np.concatenate(p10_cov) if p10_cov else np.zeros(0)
    n_rows = cs.stats.rows if cs.stats is not None else 0
    p10_row = np.bincount(row, weights=p10, minlength=n_rows) if p10.size else np.zeros(n_rows)
    if cs.stats is not None:  # the decomposition is s40's scoring, row for row and epoch for epoch
        joined = em.stack(parts)
        same = np.array_equal(joined.n, cs.stats.n) and np.array_equal(joined.sum_log_score, cs.stats.sum_log_score)
        same &= np.array_equal(channel, cs.channel) and np.array_equal(np.bincount(row, minlength=n_rows), cs.stats.n)
        if "IW" in present:
            same &= np.array_equal(np.bincount(row, weights=iw, minlength=n_rows),
                                   cs.stats.covered[cs.stats.models.index("IW"), :, I95])  # fmt: skip
        if not same:
            raise RuntimeError(f"{name}: the per-epoch series are not s40.class_score's scoring")
    return FamilyScore(name=name, cfg=cfg, cs=cs, cell_of_row=np.concatenate(cell_rows) if cell_rows else
                       np.zeros(0, str), iw_cov=iw, p10_cov=p10, p10_row=p10_row, channel=channel, row=row)  # fmt: skip


# ------------------------------------------------------------------------------------------------ the bootstrap
@dataclass(frozen=True, eq=False)
class Draws:
    """n_boot crossed replicates of a design: realization counts (aligned to np.unique(design.realization)), window
    multipliers (from min(window)) and the number of repeated degenerate draws."""

    design: Crossed
    counts: IntArray  # (B, realizations)
    mult: IntArray  # (B, windows)
    redraws: int
    seed: int

    @property
    def n_boot(self) -> int:
        return int(self.counts.shape[0])

    def weights(self, lo: int = 0, hi: int | None = None) -> IntArray:
        """The row weights of replicates lo to hi: counts[r_idx] * mult[window - min(window)]."""
        _, r_idx = np.unique(np.asarray(self.design.realization), return_inverse=True)
        win = np.asarray(self.design.window)
        return self.counts[lo:hi][:, r_idx] * self.mult[lo:hi][:, win - int(win.min())]

    def empty(self, carries: BoolArray) -> NDArray[np.bool_]:
        """Each replicate's emptiness: no weight on a row carrying data (`carries`, k_carrying's mask), so a statistic
        of one ratio or weighted moment over the rows is 0/0 on it."""
        return bst.empty_of_factors(self.design, carries, self.counts, self.mult)


def draws(design: Crossed, n_boot: int, seed: int, *, variance: bool) -> Draws:
    """The crossed bootstrap's replicates from one stream at `seed` (_setb_stats.crossed_factors). `variance` flags
    every stratum as needing a variance across realizations (the oracle per replicate): a draw of one distinct
    realization is repeated from the same stream and counted. Unflagged, the weights are em.replicate_weights's."""
    rng = np.random.default_rng(seed)
    strata = np.zeros(1, dtype=np.int64) if design.stratum is None else np.unique(np.asarray(design.stratum))
    flagged = frozenset(int(s) for s in strata) if variance else frozenset()
    counts, mult = [], []
    redraws = 0
    for _ in range(n_boot):
        c, m, r = bst.crossed_factors(design, rng, variance_strata=flagged)
        counts.append(c)
        mult.append(m)
        redraws += r
    return Draws(design, np.array(counts, dtype=np.int64), np.array(mult, dtype=np.int64), redraws, seed)


def k_carrying(design: Crossed, carries: ArrayLike) -> tuple[int, int, int]:
    """(K, realizations without data, strata without data): K is _setb_stats.k_of on the design restricted to the
    rows that carry data, the design's strata kept (per stratum, then the smallest over the strata), so a stratum none
    of whose realizations carries data leaves the smallest count by itself and is counted beside; K is 0 with no such
    row. The realizations without data are the design's distinct realizations that hold no such row."""
    real = np.asarray(design.realization)
    rows = np.asarray(carries)
    if rows.dtype != np.bool_ or rows.shape != real.shape:
        raise ValueError(f"carries must be a boolean mask over the design's {real.size} rows")
    strata = np.zeros(real.size, dtype=np.int64) if design.stratum is None else np.asarray(design.stratum)
    total = int(np.unique(real).size)
    empty = int(np.unique(strata).size - np.unique(strata[rows]).size)
    if not rows.any():
        return 0, total, empty
    sub = Crossed(realization=real[rows], window=np.asarray(design.window)[rows], block_windows=design.block_windows,
                  stratum=None if design.stratum is None else strata[rows])  # fmt: skip
    return bst.k_of(sub), total - int(np.unique(real[rows]).size), empty


def interval(
    theta: float, reps: FloatArray, k: int, level: float, empty: NDArray[np.bool_] | None = None
) -> bst.Interval:  # fmt: skip
    """_setb_stats.interval at K (k_carrying's), the replicates flagged `empty` left out. Below K = 2 there is no
    t_{K-1}, so no interval is formed: every end NaN, p = 1, neither support nor falsification, no no-spread case, and
    its K recorded."""
    if k >= 2:
        return bst.interval(theta, reps, k, level, empty)
    return replace(bst.interval(math.nan, reps, 2, level, empty), k=int(k))


def block_length(series: FloatArray, channel: IntArray, window_s: float) -> tuple[float | None, int]:
    """(median tau_int over the channels of a per-epoch series, L = block_windows(tau, W)); (None, 1) without one."""
    if not channel.size:
        return None, 1
    tau = s43.median_tau(series, channel)
    return tau, block_windows(tau, window_s)


def ratio_reps(d: Draws, num: FloatArray, den: FloatArray) -> FloatArray:
    """(w @ num) / (w @ den) per replicate, NaN where the denominator is 0."""
    out = np.empty(d.n_boot)
    for lo in range(0, d.n_boot, CHUNK):
        w = d.weights(lo, lo + CHUNK).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[lo : lo + CHUNK] = (w @ num) / (w @ den)
    return out


# ------------------------------------------------------------------------------------------------ readings
class Reading(NamedTuple):
    """A comparison's reading: its rule holds (support), it lies wholly outside (falsification), and its p."""

    holds: bool
    wholly_outside: bool
    p: float


def _level(iv: bst.Interval, level: float, name: str) -> None:
    if iv.level != level:
        raise ValueError(f"{name} reads the {level * 100:g} % interval, got level {iv.level}")


def band_reading(iv90: bst.Interval, iv95: bst.Interval, band: tuple[float, float], *, closed: bool) -> Reading:
    """A band rule: holds when the 90 % interval lies inside the band (strictly for an open band), p = p_band on it;
    wholly outside when the 95 % interval holds no point of the band. A non-finite interval reads (False, False, 1)."""
    _level(iv90, bst.BAND_LEVEL, "the band's rule")
    _level(iv95, bst.BOUND_LEVEL, "wholly outside")
    a, b = band
    if closed:
        holds = a <= iv90.lo and iv90.hi <= b
        outside = iv95.hi < a or iv95.lo > b
    else:
        holds = a < iv90.lo and iv90.hi < b
        outside = iv95.hi <= a or iv95.lo >= b
    return Reading(bool(holds), bool(outside), bst.p_band(iv90, a, b))


def periodic_reading(
    bias90: bst.Interval, bias95: bst.Interval, eiv90: bst.Interval, eiv95: bst.Interval
) -> Reading:  # fmt: skip
    """A periodic family (module docstring): both 90 % intervals inside their bands, p the larger band p; wholly
    outside when either 95 % interval misses its band."""
    b = band_reading(bias90, bias95, BIAS_BAND, closed=False)
    e = band_reading(eiv90, eiv95, EIV_BAND, closed=True)
    return Reading(b.holds and e.holds, b.wholly_outside or e.wholly_outside, max(b.p, e.p))


def family_reading(
    family: str, bias90: bst.Interval, bias95: bst.Interval, eiv90: bst.Interval, eiv95: bst.Interval
) -> Reading:  # fmt: skip
    """The periodic family's reading: the 2 Hz CW (BIAS_ONLY) on its bias's intervals alone, its slope beside; the CW
    and the swept CW by periodic_reading."""
    if family in BIAS_ONLY:
        return band_reading(bias90, bias95, BIAS_BAND, closed=False)
    return periodic_reading(bias90, bias95, eiv90, eiv95)


def h34_reading(iv95: bst.Interval) -> Reading:
    """H3.4 on its 95 % interval: supported when the upper end is below 1.5, falsified when the lower end is above."""
    p = bst.p_below(iv95, SHARPNESS_MAX)
    return Reading(bool(iv95.hi < SHARPNESS_MAX), bool(iv95.lo > SHARPNESS_MAX), p)


def _reading(r: Reading | None) -> dict[str, Any] | None:
    return None if r is None else {"holds": r.holds, "wholly_outside": r.wholly_outside, "p": r.p}


def iv_record(iv: bst.Interval) -> dict[str, Any]:
    """An interval with the Hall correction and its guard beside."""
    return {"level": iv.level, "k": iv.k, "lo": _f(iv.lo), "hi": _f(iv.hi), "se_t": _f(iv.se_t),
            "replicates_nonfinite": iv.nonfinite, "no_spread": iv.no_spread,
            "empty": {"decides": "nothing", "ref": REF_EMPTY, "left_out": iv.left_out, "item5_p": iv.item5_p},
            "hall": {"decides": "nothing", "ref": REF_HALL, "gamma": _f(iv.gamma), "guard_fired": iv.guard,
                     "gamma_warning": iv.gamma_warning, "t_calibrated": [_f(iv.t_lo), _f(iv.t_hi)],
                     "hall_corrected": [_f(iv.hall_lo), _f(iv.hall_hi)]}}  # fmt: skip


def _ends(iv: bst.Interval) -> list[float | None]:
    return [_f(iv.lo), _f(iv.hi)]


def _boot_meta(d: Draws, tau: float | None, length: int, k: int, without: int, strata: int) -> dict[str, Any]:
    return {"n_boot": d.n_boot, "seed": d.seed, "k": k, "realizations_without_data": without,
            "strata_without_data": strata, "k_ref": REF_K, "tau_int_s": _f(tau), "block_windows": length}  # fmt: skip


# ------------------------------------------------------------------------------------------------ coverage
def coverage_record(
    fs: FamilyScore, *, n_boot: int, seed: int, band: tuple[float, float] | None = TOST_BAND
) -> dict[str, Any]:  # fmt: skip
    """IW's c(0.95) on the family's epochs and its 90 % and 95 % intervals (L from IW's per-epoch covered
    indicator); with `band`, TOST's reading."""
    st = fs.stats
    if st is None or not fs.has_iw:
        return {"computed": False, "reason": "IW has no scored epoch in the family"}
    num = st.covered[st.models.index("IW"), :, I95].astype(np.float64)
    den = st.n.astype(np.float64)
    theta = float(num.sum() / den.sum())
    tau, length = block_length(fs.iw_cov, fs.channel, st.window_s)
    d = draws(st.design(length), n_boot, seed, variance=False)
    k, without, strata = k_carrying(d.design, st.n > 0)
    empty = d.empty(st.n > 0)
    reps = ratio_reps(d, num, den)
    iv90, iv95 = interval(theta, reps, k, 0.90, empty), interval(theta, reps, k, 0.95, empty)
    out = {"computed": True, "c95": theta, "epochs": int(st.n.sum()), **_boot_meta(d, tau, length, k, without, strata),
           "interval_90": _ends(iv90), "interval_95": _ends(iv95),
           "intervals": {"90": iv_record(iv90), "95": iv_record(iv95)}}  # fmt: skip
    if band is not None:
        r = band_reading(iv90, iv95, band, closed=False)
        out.update(band=list(band), p=r.p, reading=_reading(r))
    return out


def p10_record(fs: FamilyScore, *, n_boot: int, seed: int) -> dict[str, Any]:
    """P10's c(0.95) on IW's scored epochs (READINGS["p10"]) and its 95 % interval, beside."""
    base = {"label": LABEL, "decides": "nothing", "ref": REF_P10}
    st = fs.stats
    if st is None or not fs.has_iw:
        return {**base, "computed": False, "reason": "IW has no scored epoch in the family"}
    den = st.n.astype(np.float64)
    theta = float(fs.p10_row.sum() / den.sum())
    tau, length = block_length(fs.p10_cov, fs.channel, st.window_s)
    d = draws(st.design(length), n_boot, seed, variance=False)
    k, without, strata = k_carrying(d.design, st.n > 0)
    iv95 = interval(theta, ratio_reps(d, fs.p10_row, den), k, 0.95, d.empty(st.n > 0))
    return {**base, "computed": True, "c95": theta, "epochs": int(st.n.sum()),
            **_boot_meta(d, tau, length, k, without, strata),
            "interval_95": _ends(iv95), "interval": iv_record(iv95)}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the variance arm
@dataclass(frozen=True, eq=False)
class OracleGroup:
    """One (cell, scored ghost)'s rows in the variance statistic: `rows` index the statistic's rows, `window` each
    row's index into `hat` (the window oracle at unit counts, (W,)) and `reps` (its replicates, (B, W))."""

    rows: IntArray
    window: IntArray
    hat: FloatArray
    reps: FloatArray


def bias_slope(x: FloatArray, nu: FloatArray, y: FloatArray, w: ArrayLikeInt) -> tuple[FloatArray, FloatArray]:
    """Per replicate b, eval.oracle_cal's oracle_bias and eiv_slope of x = log sigma-hat^2 against y[b] = log
    sigma^2_oracle with frequency weights w[b], over the rows where y[b] is finite and w[b] > 0 (np.cov's fweights,
    ddof 1; the means removed before the products). NaN slope where the noise accounts for all of var(x) or fewer
    than two weighted rows; NaN bias without a row."""
    x = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    ww = np.asarray(w)
    if yy.ndim != 2 or ww.shape != yy.shape or x.shape != (yy.shape[1],) or np.shape(nu) != x.shape:
        raise ValueError("x and nu are (n,), y and w (B, n)")
    jensen, noise = oracle_cal.log_chi2_moments(nu)
    m = np.isfinite(yy) & (ww > 0) & np.isfinite(x)[None, :] & np.isfinite(jensen)[None, :]
    wf = np.where(m, ww, 0).astype(np.float64)
    x0 = np.where(np.isfinite(x), x, 0.0)[None, :]
    y0 = np.where(m, yy, 0.0)
    tot = wf.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        bias = (wf * (x0 - y0)).sum(axis=1) / tot - (wf * np.where(m, jensen, 0.0)).sum(axis=1) / tot
        dx = x0 - ((wf * x0).sum(axis=1) / tot)[:, None]
        dy = y0 - ((wf * y0).sum(axis=1) / tot)[:, None]
        sxx = (wf * dx * dx).sum(axis=1) / (tot - 1.0)
        sxy = (wf * dx * dy).sum(axis=1) / (tot - 1.0)
        den = sxx - (wf * np.where(m, noise, 0.0)).sum(axis=1) / tot
        slope = np.where((tot > 1.0) & (den > 0.0), sxy / den, np.nan)
    return np.where(tot > 0.0, bias, np.nan), slope


def variance_replicates(
    x: FloatArray, nu: FloatArray, groups: Sequence[OracleGroup], w: ArrayLikeInt, *, chunk: int = CHUNK
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Each replicate's bias and slope over the groups' rows whose replicate oracle is finite (a window without an
    oracle is dropped from that replicate only), with `w` the replicates' row weights (B, rows of x), and per replicate
    the number of windows dropped (orc.dropped_windows over the windows the rows use)."""
    cols = np.concatenate([g.rows for g in groups]) if groups else np.zeros(0, dtype=np.int64)
    if np.unique(cols).size != cols.size:
        raise ValueError("a row belongs to two oracle groups")
    ww = np.asarray(w)
    n_boot = ww.shape[0]
    bias, slope = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
    dropped = np.zeros(n_boot, dtype=np.int64)
    for g in groups:
        if g.reps.shape != (n_boot, g.hat.size):
            raise ValueError(f"an oracle group's replicates are {g.reps.shape}, not ({n_boot}, {g.hat.size})")
        used = np.unique(g.window)
        dropped += orc.dropped_windows(g.reps[:, used], g.hat[used])
    if not cols.size:
        return bias, slope, dropped
    xs, ns = np.asarray(x, dtype=np.float64)[cols], np.asarray(nu, dtype=np.float64)[cols]
    for lo in range(0, n_boot, chunk):
        hi = min(lo + chunk, n_boot)
        y = np.empty((hi - lo, cols.size))
        at = 0
        for g in groups:
            with np.errstate(invalid="ignore", divide="ignore"):
                y[:, at : at + g.rows.size] = np.log(g.reps[lo:hi][:, g.window])
            at += g.rows.size
        bias[lo:hi], slope[lo:hi] = bias_slope(xs, ns, y, ww[lo:hi][:, cols])
    return bias, slope, dropped


@dataclass(frozen=True, eq=False)
class Replicated:
    """A statistic on the full data, its replicates and, where given, the empty (0/0) ones."""

    theta: float
    reps: FloatArray
    empty: NDArray[np.bool_] | None = None

    def interval(self, k: int, level: float) -> bst.Interval:
        return interval(self.theta, self.reps, k, level, self.empty)


@dataclass(frozen=True, eq=False)
class _Piece:
    key: str
    prn: int
    mask: BoolArray
    e: FloatArray
    t: FloatArray
    channel: orc.Channel
    realizations: tuple[int, ...]
    left_out: tuple[int, ...]
    hat: FloatArray
    inverse: IntArray


@dataclass(frozen=True, eq=False)
class VarianceArm:
    """The variance arm of one family (module docstring): the valid rows, theta-hat's oracle per row, the bias and
    the EIV slope with their replicates, the draws and their design, L, the windows dropped per replicate, each
    (cell, ghost)'s oracle realizations, and K over the realizations holding a valid row with the counts of the
    realizations and strata without one."""

    valid: BoolArray
    oracle: FloatArray
    bias: Replicated
    slope: Replicated
    draws: Draws
    design: Crossed
    tau: float | None
    block: int
    dropped: IntArray
    pieces: Mapping[str, Mapping[str, Any]]
    k: int
    without: int
    strata_without: int


def _pieces(
    run: er.E4Run, fs: FamilyScore, st: WindowStats, realizations: Collection[int], labels: Collection[int]
) -> list[_Piece]:  # fmt: skip
    """Per (cell, scored ghost) with scored rows: the ghost's error matrix over the cell's realizations (those with a
    label in the design) and its window oracle at unit counts."""
    out = []
    for key in fs.cs.cells:
        cell = run.cells[key]
        units = _units(run, cell, realizations)
        for g in cell.scored_ghost_ch:
            truths, reals = s43.unit_truths(run, units, [g])
            if not truths:
                continue
            keep = [i for i, r in enumerate(reals) if r in labels]
            left = tuple(int(r) for r in reals if r not in labels)
            if not keep:
                continue
            e, t, ch = orc.error_matrix([truths[i] for i in keep], units[0].channels[g].prn)
            mask = (fs.cell_of_row == key) & (st.prn == ch[1])
            if not mask.any():
                continue
            _, hat, inv = orc.oracle_per_window(orc.weighted_var(e, np.ones(len(keep), dtype=np.int64)), t, st,
                                                mask, channel=ch)  # fmt: skip
            out.append(_Piece(key, ch[1], mask, e, t, ch, tuple(int(reals[i]) for i in keep), left, hat, inv))
    return out


def variance_arm(
    run: er.E4Run, fs: FamilyScore, *, realizations: Collection[int], n_boot: int, seed: int
) -> VarianceArm | None:  # fmt: skip
    """The bias and the EIV slope of IW's sigma-hat^2 against the oracle, the oracle recomputed in every replicate
    (module docstring); None when IW has no scored epoch."""
    st = fs.stats
    if st is None or not fs.has_iw:
        return None
    s2, nu = st.per_row("scale2", "IW"), st.per_row("nu", "IW")
    design0 = st.design(1)
    labels = {int(r) for r in np.unique(design0.realization)}
    pieces = _pieces(run, fs, st, realizations, labels)
    orc_hat = np.full(st.rows, np.nan)
    for pc in pieces:
        orc_hat[pc.mask] = pc.hat[pc.inverse]
    with np.errstate(invalid="ignore"):
        valid = (st.n > 0) & np.isfinite(s2) & (s2 > 0) & np.isfinite(nu) & np.isfinite(orc_hat) & (orc_hat > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.log(s2)
        if valid.any():
            bias_hat = oracle_cal.oracle_bias(s2[valid], orc_hat[valid], nu[valid])
            slope_hat = oracle_cal.eiv_slope(s2[valid], orc_hat[valid], nu[valid])
        else:
            bias_hat = slope_hat = float("nan")
    eps = valid[fs.row]
    with np.errstate(invalid="ignore", divide="ignore"):
        series = (x - np.log(orc_hat))[fs.row][eps]
    tau, length = block_length(series, fs.channel[eps], st.window_s)
    design = st.design(length)
    d = draws(design, n_boot, seed, variance=True)
    groups = []
    for pc in pieces:
        counts = orc.counts_of_truths(d.counts, design.realization, pc.realizations)
        _, reps, _ = orc.oracle_per_window(orc.weighted_var(pc.e, counts), pc.t, st, pc.mask, channel=pc.channel)
        r = np.flatnonzero(pc.mask)
        ok = valid[r]
        groups.append(OracleGroup(rows=r[ok], window=pc.inverse[ok], hat=pc.hat, reps=reps))
    w = d.weights()
    b_reps, s_reps, dropped = variance_replicates(x, nu, groups, w)
    info = {f"{pc.key} prn {pc.prn}": {"realizations": list(pc.realizations), "left_out": list(pc.left_out),
                                         "windows": int(pc.hat.size), "rows": int(valid[pc.mask].sum())}
            for pc in pieces}  # fmt: skip
    k, without, strata = k_carrying(design, valid)
    empty = d.empty(valid)  # no valid row weighed: the weighted moments are 0/0
    return VarianceArm(valid=valid, oracle=orc_hat, bias=Replicated(float(bias_hat), b_reps, empty),
                       slope=Replicated(float(slope_hat), s_reps, empty), draws=d, design=design, tau=tau, block=length,
                       dropped=dropped, pieces=info, k=k, without=without, strata_without=strata)  # fmt: skip


def _printed(rep: Replicated, k: int) -> dict[str, Any]:
    """The bias read against the band's printed digits, beside."""
    iv90, iv95 = rep.interval(k, 0.90), rep.interval(k, 0.95)
    r = band_reading(iv90, iv95, BIAS_BAND_PRINTED, closed=False)
    return {
        "decides": "nothing",
        "ref": REF_BIAS_PRINTED,
        "band": list(BIAS_BAND_PRINTED),
        "inside_90": r.holds,
        "wholly_outside_95": r.wholly_outside,
        "p": r.p,
    }


def _estimate(rep: Replicated, k: int, band: tuple[float, float], closed: bool, *, printed: bool = False,
              beside: str | None = None) -> dict[str, Any]:  # fmt: skip
    """One estimate's intervals and band reading; `printed` adds the printed band beside, `beside` (a reference)
    marks the whole estimate as reported beside, deciding nothing."""
    iv90, iv95 = rep.interval(k, 0.90), rep.interval(k, 0.95)
    r = band_reading(iv90, iv95, band, closed=closed)
    extra: dict[str, Any] = {"band_printed": _printed(rep, k)} if printed else {}
    if beside is not None:
        extra.update(decides="nothing", ref=beside)
    return {**extra, "theta": _f(rep.theta), "band": list(band), "band_closed": closed, "interval_90": _ends(iv90),
            "interval_95": _ends(iv95), "p": r.p, "inside_90": r.holds, "wholly_outside_95": r.wholly_outside,
            "intervals": {"90": iv_record(iv90), "95": iv_record(iv95)}}  # fmt: skip


def variance_record(run: er.E4Run, fs: FamilyScore, *, realizations: Collection[int], n_boot: int,
                    seed: int) -> dict[str, Any]:  # fmt: skip
    """A periodic family's reading (module docstring), with the dropped windows, the redraws and the Jensen nu note
    beside."""
    va = variance_arm(run, fs, realizations=realizations, n_boot=n_boot, seed=seed)
    if va is None:
        return {"computed": False, "reason": "IW has no scored epoch in the family", "reading": None}
    k = va.k
    i90, i95 = (va.bias.interval(k, lv) for lv in (0.90, 0.95))
    e90, e95 = (va.slope.interval(k, lv) for lv in (0.90, 0.95))
    r = family_reading(fs.name, i90, i95, e90, e95)
    assert fs.stats is not None  # variance_arm returned an arm
    nus = fs.stats.per_row("nu", "IW")[va.valid]
    slope_beside = REF_SLOPE_BESIDE if fs.name in BIAS_ONLY else None
    return {"computed": True, "rows": int(va.valid.size), "valid_rows": int(va.valid.sum()),
            "rows_dropped": int((~va.valid).sum()),
            **_boot_meta(va.draws, va.tau, va.block, va.k, va.without, va.strata_without),
            "bias": _estimate(va.bias, k, BIAS_BAND, False, printed=True),
            "eiv_slope": _estimate(va.slope, k, EIV_BAND, True, beside=slope_beside),
            "p": r.p, "reading": _reading(r), "redraws": va.draws.redraws,
            "redraws_ref": REF_REDRAWS,
            "dropped_windows": {"decides": "nothing", "ref": REF_DROPPED,
                                "replicates_with_a_drop": int((va.dropped > 0).sum()),
                                "largest": int(va.dropped.max()) if va.dropped.size else 0},
            "oracle": dict(va.pieces),
            "jensen_nu": {"decides": "nothing", "ref": REF_JENSEN, "note": JENSEN_NOTE,
                          "nu_median": _f(np.median(nus)) if nus.size else None}}  # fmt: skip


def k11_reading(run: er.E4Run, fs: FamilyScore, *, realizations: Collection[int]) -> dict[str, Any]:
    """The K = 11 reading beside (READINGS["k_check"]): the bias and the slope of every valid row against the oracle
    of the cells' realizations in `realizations`, point values."""
    base = {"label": LABEL, "k_label": s43.K11_LABEL, "decides": "nothing", "ref": REF_K11,
            "realizations": sorted(int(r) for r in realizations)}  # fmt: skip
    st = fs.stats
    if st is None or not fs.has_iw:
        return {**base, "computed": False, "reason": "IW has no scored epoch in the family"}
    s2, nu = st.per_row("scale2", "IW"), st.per_row("nu", "IW")
    pieces = _pieces(run, fs, st, realizations, set(realizations))
    orc11 = np.full(st.rows, np.nan)
    for pc in pieces:
        orc11[pc.mask] = pc.hat[pc.inverse]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (st.n > 0) & np.isfinite(s2) & (s2 > 0) & np.isfinite(nu) & np.isfinite(orc11) & (orc11 > 0)
        bias = oracle_cal.oracle_bias(s2[v], orc11[v], nu[v]) if v.any() else float("nan")
        slope = oracle_cal.eiv_slope(s2[v], orc11[v], nu[v]) if v.any() else float("nan")
    return {**base, "computed": True, "rows": int(v.sum()), "bias": _f(bias), "eiv_slope": _f(slope),
            "oracle_realizations": sorted({r for pc in pieces for r in pc.realizations})}  # fmt: skip


# ------------------------------------------------------------------------------------------------ H3.1
def _require_branch(k_check_b: object) -> fz.KBranch:
    if not isinstance(k_check_b, fz.KBranch):
        raise TypeError(f"the K check is _setb_frozen.k_branch's KBranch (its reason is reported), not "
                        f"{type(k_check_b).__name__}")  # fmt: skip
    return k_check_b


def decide_h31(families: Mapping[str, Mapping[str, Any]], kb: fz.KBranch) -> dict[str, Any]:
    """H3.1's decision over the family records (module docstring): each a Component, not assessed (holds None) when
    the family is not, or when it is periodic and set B's K check did not pass (exploratory, also when the record
    already says so); every_assessed over them, falsified by a strict majority."""
    kb = _require_branch(kb)
    comps: list[dc.Component] = []
    rows: list[dict[str, Any]] = []
    for name, rec in families.items():
        exploratory = bool(rec.get("exploratory")) or (bool(rec["assessed"]) and rec["arm"] == "variance"
                                                       and kb.oracle_exploratory)  # fmt: skip
        if exploratory:
            c, status = dc.Component(name, 1.0, None, False), f"exploratory: {kb.reason}"
        elif not rec["assessed"]:
            c, status = dc.Component(name, 1.0, None, False), f"not assessed: {rec['reason']}"
        else:
            r = rec["reading"]
            c, status = dc.Component(name, float(r["p"]), bool(r["holds"]), bool(r["wholly_outside"])), "assessed"
        comps.append(c)
        rows.append({"name": name, "arm": rec["arm"], "p": c.p, "holds": c.holds, "falsifies": c.falsifies,
                     "status": status, "exploratory": exploratory})  # fmt: skip
    triple = dc.every_assessed(comps, "majority")
    return {"components": rows, "triple": triple,
            "k_check": {"oracle_exploratory": kb.oracle_exploratory, "k11_beside": kb.k11_beside,
                        "exploratory": list(kb.exploratory), "reason": kb.reason}}  # fmt: skip


def _block_of(name: str) -> str:
    return {**fz.SETB_CLASSES, **fz.SETB_CONTROLS}[name][0]


def _family_reason(run: er.E4Run, f: str, rec: Mapping[str, Any], frozen: fz.Frozen) -> str | None:
    """Why a family is not scored (READINGS["assessed"]), or None: removed before the freeze, its class not assessed,
    or none of its own cells holding."""
    if f in frozen.absent_families:
        return frozen.absent_families[f]
    if not rec["assessed"]:
        return str(rec["reason"])
    if family_cells(run, rec).get(f):
        return None
    in_run = [c.key for c in set_b_cells(run, _block_of(FAMILY_CLASS[f]), [f])]
    if not in_run:
        return "no cell of the family in the run"
    cells = rec.get("cells") or {}
    why = [f"{k}: {cells[k]['reason']}" for k in in_run if isinstance(cells.get(k), Mapping) and "reason" in cells[k]]
    return "no cell of the family holds: " + "; ".join(why or in_run)


def _beside_pulsed_cw(run: er.E4Run, frozen: fz.Frozen, rec: Mapping[str, Any], *, c_i: float, n_boot: int,
                      seed: int, realizations: Collection[int], windows: Mapping[str, s40.UnitWindows] | None,
                      progress: Callable[[str], None] | None) -> dict[str, Any]:  # fmt: skip
    base = {"label": LABEL, "decides": "nothing", "ref": REF_PULSED_CW, "cells": list(rec["passing"])}
    why = _family_reason(run, "pulsed_cw", rec, frozen)
    if why is not None:
        return {**base, "computed": False, "reason": why}
    fs = score_family(run, "pulsed_cw", frozen.iw, list(family_cells(run, rec)["pulsed_cw"]), realizations=realizations,
                      c_i=c_i, windows=windows, progress=progress)  # fmt: skip
    cov = coverage_record(fs, n_boot=n_boot, seed=seed, band=None)
    va = variance_arm(run, fs, realizations=realizations, n_boot=n_boot, seed=seed)
    bias: dict[str, Any] = {"computed": False, "reason": "IW has no scored epoch in the family"}
    if va is not None:
        iv95 = va.bias.interval(va.k, 0.95)
        bias = {"computed": True, "theta": _f(va.bias.theta), "interval_95": _ends(iv95), "band": list(BIAS_BAND),
                "band_printed": list(BIAS_BAND_PRINTED), "k": va.k, "realizations_without_data": va.without,
                "strata_without_data": va.strata_without, "k_ref": REF_K, "interval": iv_record(iv95),
                "redraws": va.draws.redraws,
                "dropped_windows": {"decides": "nothing", "ref": REF_DROPPED,
                                    "replicates_with_a_drop": int((va.dropped > 0).sum()),
                                    "largest": int(va.dropped.max()) if va.dropped.size else 0}}  # fmt: skip
    return {**base, "computed": fs.has_iw, "coverage": cov, "bias": bias, "p10": p10_record(fs, n_boot=n_boot,
                                                                                               seed=seed)}  # fmt: skip


def _beside_controls(run: er.E4Run, frozen: fz.Frozen, *, c_i: float, n_boot: int, seed: int,
                     realizations: Collection[int], windows: Mapping[str, s40.UnitWindows] | None,
                     progress: Callable[[str], None] | None) -> dict[str, Any]:  # fmt: skip
    """The chirp and the 0.1 Hz cell on their truth-kept cells (s43's g4_arms scope), with the 5 % assessment shown
    and, for the 0.1 Hz cell, P5's coverage forecast (cited)."""
    cfg = frozen.iw
    out: dict[str, Any] = {}
    for n in CONTROLS:
        base = {"label": LABEL, "decides": "nothing", "ref": REF_CONTROLS}
        if n not in frozen.families:
            out[n] = {**base, "computed": False, "reason": frozen.absent.get(n, fz.D25_REASON)}
            continue
        cells = set_b_cells(run, fz.SETB_CONTROLS[n][0], frozen.families[n])
        kept = [c.key for c in cells if c.truth_kept]
        if not cells or not kept:
            out[n] = {**base, "computed": False, "reason": "no cell of the control in the run" if not cells else
                      "truth lost in every cell (R-P3-2)"}  # fmt: skip
            continue
        cache: dict[str, s40.UnitWindows] = dict(windows or {})

        def unit_windows(u: er.E4Unit, cache: dict[str, s40.UnitWindows] = cache) -> s40.UnitWindows:
            if u.name not in cache:
                cache[u.name] = s40.unit_windows_at(run, u, cfg)
            return cache[u.name]

        assessment = {c.key: cell_record(run, c, cfg, realizations, unit_windows) for c in cells}
        fs = score_family(run, n, cfg, kept, realizations=realizations, c_i=c_i, windows=cache, progress=progress)
        rec = {**base, "computed": fs.has_iw, "cells": kept, "assessment": assessment,
               "coverage": coverage_record(fs, n_boot=n_boot, seed=seed, band=None),
               "p10": p10_record(fs, n_boot=n_boot, seed=seed)}  # fmt: skip
        if n == "slow_cw_0p1":
            rec["p5_coverage_forecast"] = s43.p5_forecast(cfg.window_s)
        out[n] = rec
    return out


# ------------------------------------------------------------------------------------------------ circularity
LambdaReader = Callable[[er.E4Unit, bool], s41.UnitWindows]  # s41.UnitReader's call: (unit, coherence) -> windows


def phase_share(lam: ArrayLike, null: circ.NullCalibration, *, alpha: float = CIRCULARITY_ALPHA) -> dict[str, Any]:
    """Over the finite windows of `lam`: their number, the share s41.false_phase_rate reads as phase, and the mean."""
    x = np.asarray(lam, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n_windows": 0, "rate": None, "lambda_mean": None}
    return {"n_windows": int(x.size), "rate": s41.false_phase_rate(x, null, alpha=alpha),
            "lambda_mean": float(np.mean(x))}  # fmt: skip


def circularity_group(
    lams: Mapping[str, Mapping[int, FloatArray]],
    pooled: Sequence[str],
    null: circ.NullCalibration,
    *,
    alpha: float = CIRCULARITY_ALPHA,
) -> dict[str, Any]:
    """The circularity reading of one class: per cell and scored ghost (str(channel)), phase_share of its Lambda;
    pooled, phase_share over every window of the `pooled` cells' ghosts."""
    per = {cell: {str(ch): phase_share(v, null, alpha=alpha) for ch, v in g.items()} for cell, g in lams.items()}
    parts = [np.asarray(v, dtype=np.float64).ravel() for cell in pooled for v in lams[cell].values()]
    joined = np.concatenate(parts) if parts else np.zeros(0)
    return {"cells": per, "pooled": {"cells": list(pooled), **phase_share(joined, null, alpha=alpha)}}


def lambda_null(run: er.E4Run, read: LambdaReader) -> tuple[circ.NullCalibration | None, dict[str, Any]]:
    """Lambda's null as s41.analyse fits it: NullCalibration.fit on the finite ghost windows of the clean twins of
    realizations 1-5 in the main layout; (None, why) without such a twin."""
    cleans = run.select(block="clean", layout=s41.NULL_LAYOUT, realizations=s41.NULL_REALIZATIONS)
    if not cleans:
        return None, {"computed": False, "reason": "no clean twin of realizations 1-5 in the main layout: no null "
                                                   "(R-P3-7)"}  # fmt: skip
    x = np.concatenate([read(u, False).lam[ch] for u in cleans for ch in u.ghost_ch])
    null = circ.NullCalibration.fit(x[np.isfinite(x)])
    return null, {"computed": True, "units": [u.name for u in cleans], "mean": null.mean, "var": null.var,
                  "sd": math.sqrt(null.var), "n_windows": null.n_windows,
                  "fit": "uq.circularity.NullCalibration.fit (R-P3-7, as s41 fits it): the ghost windows of set B's "
                         "clean twins 1-5 in the main layout"}  # fmt: skip


def _lambda_of(run: er.E4Run, cell: er.Cell, read: LambdaReader,
               realizations: Collection[int]) -> tuple[dict[int, FloatArray], dict[str, Mapping[str, Any]]]:  # fmt: skip
    """A cell's Lambda per scored ghost over its units on the realizations, in realization order, and beside it the
    units left out because unit.json records a clip (no receiver output, so no Lambda), by name with the clip. Any
    other unit without a ghost series raises, as s41 does (READINGS["clip_record"])."""
    units = _units(run, cell, realizations)
    clipped = {u.name: u.record["clip"] for u in units if u.record.get("clip") is not None}
    kept = [u for u in units if u.name not in clipped]
    lams = {int(ch): np.concatenate([read(u, False).lam[ch] for u in kept]) if kept else np.zeros(0)
            for ch in cell.scored_ghost_ch}  # fmt: skip
    return lams, clipped


def circularity_beside(
    run: er.E4Run,
    frozen: fz.Frozen,
    assessed: Mapping[str, Any],
    *,
    realizations: Collection[int] = REALIZATIONS,
    reader: LambdaReader | None = None,
) -> dict[str, Any]:
    """The circularity verdict (READINGS["circularity"]): beside each H3 class and the two controls, the share of
    2 s windows read as phase, per (cell, scored ghost) and pooled; deciding nothing. `reader` reads a unit's Lambda
    (default: a new s41.UnitReader of the run)."""
    recs = check_assessment(run, frozen, assessed)
    read: LambdaReader = reader if reader is not None else s41.UnitReader(run)
    base = {"label": LABEL, "decides": "nothing", "ref": REF_CIRCULARITY, "alpha": CIRCULARITY_ALPHA,
            "statistic": "s41.false_phase_rate: the share of 2 s windows whose calibrated Lambda is above the "
                         "two-sided alpha critical value, whatever the coherence",
            "coherence": "not computed for H3's classes (section 4.5 item 44); H4 on the e5 block keeps the full "
                         "verdict (section 2.6)", "readings": READINGS["circularity"]}  # fmt: skip
    null, null_rec = lambda_null(run, read)
    if null is None:
        return {**base, "computed": False, "reason": null_rec["reason"]}

    def group(cells: Sequence[er.Cell], pooled: Sequence[str], pooled_over: str) -> dict[str, Any]:
        read_of = {c.key: _lambda_of(run, c, read, realizations) for c in cells}
        g = circularity_group({k: lams for k, (lams, _) in read_of.items()}, pooled, null)
        per: dict[str, Any] = {}
        for c in cells:
            per[c.key] = {"truth_kept": c.truth_kept, "pooled": c.key in pooled, "ghosts": g["cells"][c.key]}
            if clipped := read_of[c.key][1]:
                per[c.key]["units_without_output"] = {n: dict(v) for n, v in sorted(clipped.items())}
                per[c.key]["without_output"] = NO_LAMBDA_CLIPPED
        return {"computed": True, "pooled_over": pooled_over, "cells": per, "pooled": g["pooled"]}

    classes: dict[str, Any] = {}
    for name in H3_CLASSES:
        if name not in frozen.families:
            classes[name] = {"computed": False, "reason": frozen.absent.get(name, fz.D25_REASON)}
            continue
        cells = set_b_cells(run, fz.SETB_CLASSES[name][0], frozen.families[name])
        if not cells:
            classes[name] = {"computed": False, "reason": "no cell of the class in the run"}
            continue
        classes[name] = group(cells, list(recs[name]["passing"]), "the class's passing cells (R-P3-4's rule)")
    controls: dict[str, Any] = {}
    for name in CONTROLS:
        if name not in frozen.families:
            controls[name] = {"computed": False, "reason": frozen.absent.get(name, fz.D25_REASON)}
            continue
        cells = set_b_cells(run, fz.SETB_CONTROLS[name][0], frozen.families[name])
        if not cells:
            controls[name] = {"computed": False, "reason": "no cell of the control in the run"}
            continue
        controls[name] = group(cells, [c.key for c in cells if c.truth_kept], "the control's truth-kept cells")
    return {**base, "computed": True, "null": null_rec, "classes": classes, "controls": controls}


# ------------------------------------------------------------------------------------------------ H3.1
def h31(
    run: er.E4Run,
    frozen: fz.Frozen,
    assessed: Mapping[str, Any],
    k_check_b: fz.KBranch,
    *,
    c_i: float | None = None,
    b1_fit: Mapping[str, Any] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    realizations: Collection[int] = REALIZATIONS,
    k11_realizations: Collection[int] = K11_REALIZATIONS,
    windows: Mapping[str, s40.UnitWindows] | None = None,
    reader: LambdaReader | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """H3.1 on set B (module docstring): each family's reading, the decision (a triple, never None), and what is
    reported beside. `assessed` is `assessed`'s s40.assess records (check_assessment, before any unit is scored);
    `k_check_b` the K branch (_setb_frozen.k_branch of E4-cal's and set B's K checks); `c_i` B1's constant (fitted
    when None) and `b1_fit` its fit's record when given, beside (a non-finite one leaves B1 out of the models
    present); `windows` the units' IW windows at frozen.iw that the assessment computed (its `cache`), reused;
    `reader` reads Lambda for the circularity verdict."""
    kb = _require_branch(k_check_b)
    recs = check_assessment(run, frozen, assessed)
    cfg = frozen.iw
    if c_i is None:
        c_i, fit = em.fit_b1_constant(run)
    else:
        fit = {"source": "given", **(b1_fit or {})}
    families: dict[str, dict[str, Any]] = {}
    for f in H31_FAMILIES:
        rec_c = recs[FAMILY_CLASS[f]]
        arm = "tost" if f in TOST_FAMILIES else "variance"
        base = {"label": LABEL, "family": f, "class": FAMILY_CLASS[f], "arm": arm, "ref": REF_H31}
        why = _family_reason(run, f, rec_c, frozen)
        if why is not None:
            families[f] = {**base, "assessed": False, "computed": False, "reason": why, "reading": None}
            continue
        cells = list(family_cells(run, rec_c)[f])
        fs = score_family(run, f, cfg, cells, realizations=realizations, c_i=c_i, windows=windows,
                          progress=progress)  # fmt: skip
        if arm == "tost":
            rec = coverage_record(fs, n_boot=n_boot, seed=seed, band=TOST_BAND)
        else:
            rec = variance_record(run, fs, realizations=realizations, n_boot=n_boot, seed=seed)
            if kb.k11_beside:
                rec["k11"] = k11_reading(run, fs, realizations=k11_realizations)
        if not rec["computed"]:  # READINGS["no_iw"]: assessed, and failing its comparison
            rec["reading"] = _reading(Reading(False, False, 1.0))
            rec["p"] = 1.0
        families[f] = {**base, "assessed": True, "reason": None, "cells": cells, **rec,
                       "p10": p10_record(fs, n_boot=n_boot, seed=seed)}  # fmt: skip
    dec = decide_h31(families, kb)
    for c in dec["components"]:
        fam = families[c["name"]]
        fam["status"] = c["status"]
        if c["exploratory"]:  # computed and reported, not assessed
            fam.update(assessed=False, reason=c["status"],
                       exploratory={"decides": "nothing", "ref": REF_EXPLORATORY, "reason": kb.reason})  # fmt: skip
    rule, falsified, p = dec["triple"]
    pulsed = _beside_pulsed_cw(run, frozen, recs["pulsed_cw"], c_i=c_i, n_boot=n_boot, seed=seed,
                               realizations=realizations, windows=windows, progress=progress)  # fmt: skip
    controls = _beside_controls(run, frozen, c_i=c_i, n_boot=n_boot, seed=seed, realizations=realizations,
                                windows=windows, progress=progress)  # fmt: skip
    return {"label": LABEL, "decides": "H3.1, a needed component of H3 (docs/15 sections 2.5 and 2.9)",
            "rule": "supported if calibrated in every assessed family; falsified if in a strict majority of them the "
                    "95 % interval lies wholly outside its band; otherwise inconclusive (the 2 Hz CW on its bias "
                    "alone: section 4.5 item 43)",
            "configuration": em.config_key(cfg), "c_i_m2hz": _f(c_i), "b1": h3s.b1_record(c_i, fit),
            "n_boot": n_boot, "seed": seed,
            "realizations": sorted(int(r) for r in realizations),
            "classes": {n: {"assessed": r["assessed"], "reason": r["reason"], "passing": list(r["passing"]),
                            "cells": dict(r.get("cells") or {}), "ref": REF_CLASSES} for n, r in recs.items()},
            "families": families, "components": dec["components"], "k_check": dec["k_check"],
            "triple": (rule, falsified, p), "rule_holds": rule, "falsified": falsified, "p": p,
            "beside": {"pulsed_cw": pulsed, "controls": controls,
                       "circularity": circularity_beside(run, frozen, recs, realizations=realizations,
                                                         reader=reader)},
            "readings": READINGS}  # fmt: skip


def component(name: str, rec: Mapping[str, Any]) -> dc.Component:
    """H3.1's or H3.4's record as a needed component of H3, which _setb_decide.every_needed reads: holds is always a
    bool, never None (not tested: False at p = 1)."""
    rule, falsified, p = rec["triple"]
    return dc.Component(name, p, bool(rule), bool(falsified))


# ------------------------------------------------------------------------------------------------ H3.4
@dataclass(frozen=True, eq=False)
class Sharpness:
    """H3.4's ratio and its replicates on the clean twins, with K over the realizations holding a scored epoch and
    the counts of the realizations and strata without one."""

    theta: float
    reps: FloatArray
    draws: Draws
    tau: float | None
    block: int
    units: tuple[str, ...]
    by_layout: Mapping[str, Mapping[str, Any]]
    k: int
    without: int
    strata_without: int
    empty: NDArray[np.bool_]


def sharpness_arm(
    run: er.E4Run, cfg: IWConfig, *, realizations: Collection[int], n_boot: int, seed: int
) -> tuple[WindowStats | None, Sharpness | None]:  # fmt: skip
    """The clean twins of the realizations, both layouts, IW and B3 scored together (s43.clean_sharpness's loop), and
    the ratio of mean sigmas with its crossed replicates, block length L from the ratio's per-epoch linearisation
    s_IW - theta-hat s_B3; (None, None) without a clean twin with a scored ghost."""
    parts: dict[str, list[WindowStats]] = {}
    units: list[str] = []
    ser: list[tuple[FloatArray, FloatArray]] = []
    for u in run.select(block="clean", realizations=realizations):
        inputs = em.unit_inputs(run, u, span=(cfg.window_s, len(em.targets(u, cfg.window_s))))
        if not inputs.ghosts:
            continue
        preds = em.predict(inputs, windows=em.iw_windows(inputs, cfg), models=("IW", "B3"))
        sc = em.score(inputs, preds, window_s=cfg.window_s)
        parts.setdefault(u.layout, []).append(sc.stats)
        units.append(u.name)
        for g in inputs.ghosts:
            sel = sc.ok & (inputs.channel == g)
            if sel.any():
                ser.append((_floats(preds["IW"], "scale_cyc")[sel], _floats(preds["B3"], "scale_cyc")[sel]))
    if not units:
        return None, None
    st = em.stack([p for v in parts.values() for p in v])
    theta = st.mean("scale", "IW") / st.mean("scale", "B3")
    series = np.concatenate([a - theta * b for a, b in ser]) if ser else np.zeros(0)
    channel = np.concatenate([np.full(a.size, i, dtype=np.int64) for i, (a, _) in enumerate(ser)]) if ser else \
        np.zeros(0, dtype=np.int64)  # fmt: skip
    tau, length = block_length(series, channel, cfg.window_s)
    d = draws(st.design(length), n_boot, seed, variance=False)
    reps = ratio_reps(d, st.sum_scale[st.models.index("IW")], st.sum_scale[st.models.index("B3")])

    def ratio(ps: Sequence[WindowStats]) -> dict[str, Any]:
        s = em.stack(ps)
        return {"ratio": _f(s.mean("scale", "IW") / s.mean("scale", "B3")), "epochs": int(s.n.sum())}

    k, without, strata = k_carrying(d.design, st.n > 0)
    return st, Sharpness(float(theta), reps, d, tau, length, tuple(sorted(units)),
                         {n: ratio(v) for n, v in sorted(parts.items())}, k, without, strata,
                         d.empty(st.n > 0))  # fmt: skip


def sharpness_record(st: WindowStats, arm: Sharpness) -> dict[str, Any]:
    iv95 = interval(arm.theta, arm.reps, arm.k, 0.95, arm.empty)
    r = h34_reading(iv95)
    return {"computed": True, "theta": arm.theta, "units": list(arm.units), "epochs": int(st.n.sum()),
            "mean_scale_iw_cyc": _f(st.mean("scale", "IW")), "mean_scale_b3_cyc": _f(st.mean("scale", "B3")),
            **_boot_meta(arm.draws, arm.tau, arm.block, arm.k, arm.without, arm.strata_without),
            "interval_95": _ends(iv95), "interval": iv_record(iv95),
            "p": r.p, "reading": _reading(r), "triple": (r.holds, r.wholly_outside, r.p),
            "by_layout": {"decides": "nothing", "ref": REF_H34, **arm.by_layout}}  # fmt: skip


def h34(
    run: er.E4Run,
    frozen: fz.Frozen,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    realizations: Collection[int] = CLEAN_REALIZATIONS,
) -> dict[str, Any]:
    """H3.4 on set B (module docstring): a triple, never None; without a clean twin, (False, False, 1) and why."""
    cfg = frozen.iw
    base = {"label": LABEL, "decides": "H3.4, a needed component of H3 (docs/15 sections 2.5 and 2.9)",
            "rule": "mean sigma-hat_IW over mean sigma_B3 on the clean twins: supported if the 95 % upper end is "
                    "below 1.5, falsified if the lower end is above 1.5", "ref": REF_H34,
            "max_ratio": SHARPNESS_MAX, "realizations": sorted(int(r) for r in realizations),
            "configuration": em.config_key(cfg), "n_boot": n_boot, "seed": seed, "readings": READINGS}  # fmt: skip
    st, arm = sharpness_arm(run, cfg, realizations=realizations, n_boot=n_boot, seed=seed)
    if st is None or arm is None:
        return {**base, "computed": False, "reason": "no clean twin with a scored ghost: H3.4 is not tested",
                "triple": (False, False, 1.0), "rule_holds": False, "falsified": False, "p": 1.0}  # fmt: skip
    rec = sharpness_record(st, arm)
    rule, falsified, p = rec["triple"]
    return {**base, **rec, "rule_holds": rule, "falsified": falsified, "p": p}
