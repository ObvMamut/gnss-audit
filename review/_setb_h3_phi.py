"""H3.3 on set B: phi / phi_pred with the oracle's error propagated, exploratory unless set B's K check passes.

Supported if phi / phi_pred's 90 % interval lies inside [0.9, 1.1] in every assessed support class (noise, swept CW,
pulsed noise) and no assessed class is falsified; falsified if a 95 % interval lies wholly outside it in any assessed
class; otherwise inconclusive. CW and the 2 Hz CW can only falsify (set B's design cannot support them); the slow
envelope and the pulsed CW report phi only. Each class is one H3 family, on its cells holding the assumption rule; over
its (cell, scored ghost, window) rows on G4's epochs, s43's `phi_pooled` form is

    phi / phi_pred = sum(sigma-hat^2 - sigma-hat^2_clean) / sum(phi_pred (sigma^2_oracle - sigma^2_oracle,clean))

The oracle is per (cell, ghost, window) over the cell's realizations, the clean reference window-matched over the clean
twins 1-5 (s43.clean_reference); phi_pred is s43.phi_pred_rule's, P5's white form for the pulsed noise. The interval
resamples rows, oracle and clean reference in one crossed design of two strata (JAMMED, CLEAN); each replicate
recomputes both oracles and the reference and takes the ratio over the rows whose inputs are all finite. Below K = 2
(`k_of_data`) p = 1. The K = 11 reading is beside if E4-cal's K check did not pass.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gnssaudit.eval.bootstrap import Crossed, block_windows
from gnssaudit.eval.ghost_scoring import WindowStats, window_of
from gnssaudit.experiments import e4
from gnssaudit.uq.iw import IWConfig
from review import _e4_models as em
from review import _e4_run as er
from review import _setb_decide as dc
from review import _setb_oracle as so
from review import _setb_stats as bs
from review import s43_e4_beside as s43
from review._e4_models import _floats
from review._setb_frozen import D25_REASON, SETB_CLASSES, Frozen, KBranch
from review._setb_h3_score import b1_record

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

LABEL = e4.LABEL  # on every record
SEED, N_BOOT = bs.SEED, bs.N_BOOT  # set B's root seed and B
PHI_CLASSES = ("noise", "cw", "swept_cw", "slow_cw_2", "pulsed_noise")  # with intervals
SUPPORT_CLASSES = ("noise", "swept_cw", "pulsed_noise")  # support, falsification and p
FALSIFY_ONLY = ("cw", "slow_cw_2")  # assessed for falsification only
PHI_ONLY = ("slow_envelope", "pulsed_cw")  # phi only, beside
H3_CLASS_OF = {fam: cls for cls, (_, fams) in SETB_CLASSES.items() for fam in fams}  # each H3.3 class is one family
BAND = (0.9, 1.1)
WHITE_PULSED = ("pulsed_noise",)  # P5's white form; s43.phi_pred_rule names no pulsed spectrum
CLEAN_REALIZATIONS = tuple(s43.CLEAN_REALIZATIONS)  # the clean twins 1-5
K11_REALIZATIONS = tuple(s43.K11_REALIZATIONS)  # the K = 11 reading: the oracle of 11-21
JAMMED, CLEAN = 0, 1  # the joint design's strata
CLEAN_LABEL = 1000  # clean twin r's realization label in the design: CLEAN_LABEL + r (set B's labels are 1-51)
G4_MODELS = tuple(em.MODELS)  # G4's epochs: those common to the models present
IW_ONLY = ("IW",)  # IW's own epochs, beside
CHUNK = 128  # replicates per block of the per-row arrays
DECIDES_PHI_ONLY = "nothing: the slow envelope and the pulsed CW report phi only (docs/15 section 2.5, H3.3)"
DECIDES_EXPLORATORY = ("nothing: exploratory, set B's K check did not pass (docs/15 section 12; section 4.5, items 17 "
                       "and 24)")  # fmt: skip
DECIDES_K11 = "nothing: the K = 11 reading, reported beside on set B under D15 (E4-cal's K check did not pass)"
REF_IW_EPOCHS = "docs/15 section 4.5, item 34: H3.3's rows are on G4's epochs; IW's own epochs are beside"
RULE = ("H3.3: phi / phi_pred's 90 % interval inside [0.9, 1.1], the oracle's error propagated, in every assessed "
        "class of noise, swept CW and the pulsed noise, and no assessed class falsified; falsified if a 95 % interval "
        "lies wholly outside [0.9, 1.1] in any assessed class, CW and the 2 Hz CW included (assessed for falsification "
        "only, docs/15 section 4.5 item 36); otherwise inconclusive")  # fmt: skip
SOURCE = ("docs/15 section 2.5 (H3.3, made exact 9 Nov 2026), section 2.9, section 4.4 (K = 5), section 7.1, section "
          "4.5 items 5, 7, 17, 18, 23, 24, 25, 33, 34, 36, 45 and 46")  # fmt: skip
ROLE_SUPPORT = "support: its 90 % interval decides support, its 95 % one falsification (docs/15 section 4.5, item 36)"
ROLE_FALSIFY_ONLY = ("falsification only: its 95 % interval wholly outside [0.9, 1.1] falsifies H3.3; it supplies "
                     "neither support nor a p (docs/15 section 4.5, item 36)")  # fmt: skip
REF_INSIDE = "docs/15 section 4.5, item 36: CW and the 2 Hz CW are assessed for falsification only"
REF_K_DATA = ("docs/15 section 4.5, items 45 and 46: K counts the realizations that carry data, over the strata that "
              "hold any; the draw is unchanged")  # fmt: skip
REF_EMPTY = ("docs/15 section 4.5, item 50: a replicate with no weight on either stratum's rows carrying data is 0/0, "
             "left out of the interval (left_out), with item 5's reading as it stood beside (item5_p, p = 1)")  # fmt: skip
READINGS = {
    "rows": "IW's rows on G4's epochs (docs/15 section 4.5, item 34): every model scored by s43.score_arm, B1 at the "
            "constant fitted on set B's clean twins 1-5 (item 18), so the epochs are those common to the models "
            "present, as s43 reads E4-cal (s43.READINGS['epochs']) and set B's H3.1 reads sigma-hat^2; a window with "
            "no common epoch drops out. IW's own epochs (s43.score_arm with IW alone) are reported beside and decide "
            "nothing (`iw_epochs`).",
    "realizations": "every realization of the class's cells, for IW's rows and the oracle alike (set B's K = 21, docs/15 "
                    "section 4.4; set A's 11-21 for IW were G4's split from R-P3-3's design study, which set B does "
                    "not have). Judgment.",
    "clean_labels": "the clean twins enter the design as realizations CLEAN_LABEL + r, their own stratum (section 4.5, "
                    "item 7), drawn independently of the jammed realization r.",
    "k": "K is review._setb_stats.k_with_data on the design and its rows carrying data (docs/15 section 4.5, items "
         "45 and 46): a jammed realization counts if it holds one of theta-hat's rows (a window with sigma-hat and an "
         "oracle), so a realization the oracle reads that holds no row is drawn but not counted; a twin counts if it "
         "has sigma-hat at one of those rows. The controller's ruling of 10 Nov 2026 under D-52: a realization only "
         "the oracle reads (no sigma-hat window) is not counted in H3.3's K, since item 45 counts 'a window with "
         "sigma-hat and an oracle'.",
    "clean_rows": "the clean stratum's design rows are each twin at each window the jammed rows hold, so the window "
                  "axis, and its multipliers, are the jammed rows'.",
    "pulsed_noise_phi_pred": "P5's white form at the ghost's bits by s43's layout rule (every ghost with bits on the main "
                             "layout): s43's own white phi_pred, as for the noise cells.",
    "block_length": "L = block_windows(tau, W), tau the median over the class's (unit, ghost) channels of tau_int of the "
                    "per-epoch numerator (s43.PHI_L_READING: a window's value broadcast to its epochs, so L is about "
                    "3 by construction).",
    "slow_label": "the 2 Hz CW and the slow envelope carry s43.K_LABELS['slow'] beside, as s43 labels the slow class's "
                  "cells; it decides nothing here, since docs/15 H3.3 decides the 2 Hz CW.",
}  # fmt: skip


# ------------------------------------------------------------------------------------------------ phi_pred
def phi_pred_rule(run: er.E4Run, cell: er.Cell, ghost_ch: int, window_s: float) -> dict[str, Any]:
    """phi_pred for one ghost of a cell: s43.phi_pred_rule's, and for the pulsed noise P5's white form at the ghost's
    bits, by s43's layout rule. Any other kind s43 names no spectrum for is refused, as s43 refuses."""
    u = run.units[cell.units[0]]
    kind = None if u.family is None else e4.family_kind(run.spec, u.family)
    if kind not in WHITE_PULSED:
        return s43.phi_pred_rule(run, cell, ghost_ch, window_s)
    index = u.ghost_ch.index(ghost_ch)
    bits = not (u.layout == "dataless" or (u.layout == "slow" and index == 0))
    return {"kind": kind, "psd": "white", "beat_hz": None, "bits": bits, "prn": int(u.channels[ghost_ch].prn),
            "phi_pred": s43._phi_pred("white", 0.0, window_s, bits)}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the classes
def _class_cells_in_run(run: er.E4Run, cls: str) -> set[str]:
    """The run's mode A cells of an H3 class (SETB_CLASSES), by key."""
    block, fams = SETB_CLASSES[cls]
    return {k for k, c in run.cells.items()
            if c.block == block and c.mode == "A" and run.units[c.units[0]].family in fams}  # fmt: skip


def _check_record(run: er.E4Run, cls: str, rec: Any, removed: bool) -> None:
    if not isinstance(rec, Mapping) or not {"assessed", "passing", "reason"} <= set(rec):
        raise ValueError(
            f"{cls}: the assessment's record is not s40.assess's form (assessed, passing, reason): {rec!r}"
        )
    flag, passing, reason = rec["assessed"], rec["passing"], rec["reason"]
    if not isinstance(flag, bool):
        raise ValueError(f"{cls}: 'assessed' is {flag!r}, not a bool")
    if isinstance(passing, str) or not isinstance(passing, Sequence) or not all(isinstance(k, str) for k in passing):
        raise ValueError(f"{cls}: 'passing' is {passing!r}, not a list of cell keys")
    if flag != bool(passing):
        raise ValueError(f"{cls}: 'assessed' is {flag} with the passing cells {list(passing)}")
    if not flag and not (isinstance(reason, str) and reason):
        raise ValueError(f"{cls}: not assessed, with no reason ({reason!r})")
    own = _class_cells_in_run(run, cls)
    stray = sorted(k for k in passing if k not in own)
    if stray:
        raise ValueError(f"{stray} is not a cell of the {cls} class in the run ({sorted(own)})")
    if removed and passing:
        raise ValueError(f"{cls}: the frozen manifest removed it before the freeze, yet cells {list(passing)} pass")


def class_cells(
    run: er.E4Run, frozen: Frozen, assessed: Mapping[str, Mapping[str, Any]]
) -> dict[str, tuple[tuple[str, ...], str | None]]:  # fmt: skip
    """Per H3.3 class (PHI_CLASSES, then PHI_ONLY): its cells, the passing cells of its family, and why it has none
    (None when it has some). The assessment, s40.assess's record per H3 class, is checked against the run first: a
    class missing, a cell not of its class, a flag that disagrees with its cells, or cells in a removed class."""
    if not isinstance(assessed, Mapping):
        raise ValueError(f"the assessment is a mapping of H3 class to s40.assess's record, not {type(assessed)}")
    unknown = sorted(set(assessed) - set(SETB_CLASSES))
    if unknown:
        raise ValueError(f"the assessment holds {unknown}, which are not set B's H3 classes {sorted(SETB_CLASSES)}")
    missing = [c for c in frozen.classes if c not in assessed]
    if missing:
        raise ValueError(f"the assessment holds no record of {missing}, classes of the frozen manifest")
    for cls, rec in assessed.items():
        _check_record(run, cls, rec, removed=cls in frozen.absent)
    out: dict[str, tuple[tuple[str, ...], str | None]] = {}
    for name in (*PHI_CLASSES, *PHI_ONLY):
        cls = H3_CLASS_OF[name]
        if cls in frozen.absent or name in frozen.absent_families:
            out[name] = ((), D25_REASON)
            continue
        rec = assessed[cls]
        cells = tuple(sorted(k for k in rec["passing"] if run.units[run.cells[k].units[0]].family == name))
        if cells:
            out[name] = (cells, None)
        elif not rec["assessed"]:
            out[name] = ((), str(rec["reason"]))
        else:
            out[name] = ((), f"no cell of {name} holds R-P3-4's assumption rule (the {cls} class's passing cells: "
                             f"{sorted(rec['passing'])})")  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------ the rows
@dataclass(frozen=True, eq=False)
class Oracle:
    """One oracle's inputs: a (cell, ghost)'s jammed truths, or a ghost's clean twins' (review._setb_oracle's
    error_matrix: e, t, channel), the rows it serves, and each truth's design label, with the truths themselves."""

    rows: BoolArray
    e: FloatArray
    t: FloatArray
    channel: so.Channel
    labels: IntArray
    truths: tuple[pa.Table, ...]


@dataclass(frozen=True, eq=False)
class PhiRows:
    """One class's rows and everything its statistic reads (module docstring). `base`: the rows whose sigma-hat^2, nu
    and phi_pred are finite and that hold a scored epoch; `labels`: every design label (the jammed truths' and rows'
    realizations, the twins' CLEAN_LABEL + r), sorted, which a draw's counts are aligned to; `w0`, `n_windows`: the
    window axis a draw's multipliers are aligned to; `twin_s2`: each clean twin's sigma-hat^2 at each row's channel and
    window (NaN where it has none); `key`: each row's (cell, ghost, window) unit; `epoch_row`, `epoch_channel`: each
    scored epoch's row and (unit, ghost) channel (s43.Arm's row and channel)."""

    name: str
    cells: tuple[str, ...]
    layout: str
    realizations: tuple[int, ...]
    stats: WindowStats
    cell_of_row: NDArray[np.str_]
    key: IntArray
    s2: FloatArray
    nu: FloatArray
    pred: FloatArray
    base: BoolArray
    jammed: tuple[Oracle, ...]
    clean: tuple[Oracle, ...]
    twin_s2: FloatArray
    twin_labels: IntArray
    labels: IntArray
    w0: int
    n_windows: int
    epoch_row: IntArray
    epoch_channel: IntArray
    clean_units: tuple[str, ...]
    clean_realizations: tuple[int, ...]
    rules: Mapping[str, Mapping[str, Mapping[str, Any]]]

    def restrict(self, mask: BoolArray) -> PhiRows:
        """The rows `mask` selects (theta-hat's rows, for the design): every oracle that still serves a row, the window
        axis, and the labels of what is left: the rows' realizations, every realization whose truth those oracles read
        (held by a row or not: `design_of` draws it), and the twins'."""
        m = np.asarray(mask)
        if m.dtype != np.bool_ or m.shape != (self.stats.rows,):
            raise ValueError(f"mask must be a boolean mask over the {self.stats.rows} rows")
        if not m.any():
            raise ValueError(f"{self.name}: no row selected")
        st = self.stats.take(m)
        jam = tuple(replace(o, rows=o.rows[m]) for o in self.jammed if o.rows[m].any())
        cln = tuple(replace(o, rows=o.rows[m]) for o in self.clean if o.rows[m].any())
        held = np.concatenate([st.realization, *(o.labels for o in jam), self.twin_labels])
        labels = np.unique(held).astype(np.int64)
        renumber = np.cumsum(m) - 1
        kept = m[self.epoch_row]
        w0 = int(st.window.min())
        return replace(self, stats=st, cell_of_row=self.cell_of_row[m], key=self.key[m], s2=self.s2[m], nu=self.nu[m],
                       pred=self.pred[m], base=self.base[m], jammed=jam, clean=cln, twin_s2=self.twin_s2[:, m],
                       labels=labels, w0=w0, n_windows=int(st.window.max()) - w0 + 1,
                       epoch_row=renumber[self.epoch_row[kept]].astype(np.int64),
                       epoch_channel=self.epoch_channel[kept])  # fmt: skip


def _prns(truths: Sequence[pa.Table]) -> set[int]:
    """The PRNs any of the truths holds a record of (error_matrix refuses any other)."""
    return {int(p) for tr in truths for p in np.unique(tr.column("prn").to_numpy(zero_copy_only=False)).tolist()}


def _twin_windows(run: er.E4Run, u: er.E4Unit, cfg: IWConfig) -> dict[tuple[str, int, str, int], float]:
    """One clean twin's IW sigma-hat^2 per (sys, prn, signal, window), finite only, as s43.clean_reference reads each
    twin before it averages them."""
    inputs = em.unit_inputs(run, u)
    if not inputs.ghosts:
        return {}
    tab = em.iw_windows(inputs, cfg)
    j = window_of(_floats(tab, "t_start_s"), u.first_target_s, cfg.window_s)
    out: dict[tuple[str, int, str, int], float] = {}
    keys = zip(tab.column("sys").to_pylist(), tab.column("prn").to_pylist(), tab.column("signal").to_pylist(),
               j.tolist(), _floats(tab, "scale_cyc"), strict=True)  # fmt: skip
    for sy, prn, sg, k, s in keys:
        if np.isfinite(s):
            key = (str(sy), int(prn), str(sg), int(k))
            if key in out:
                raise RuntimeError(f"{u.name}: two IW windows at {key}")
            out[key] = float(s) ** 2
    return out


@dataclass(frozen=True, eq=False)
class CleanSide:
    """One layout's clean reference on the twins of `realizations`: s43.clean_reference's, each of its twins' IW
    sigma-hat^2 per (sys, prn, signal, window) (`_twin_windows`, in ref.units' order), and the truths of its oracle
    with their realizations (clean_reference's own unit_truths call)."""

    layout: str
    realizations: tuple[int, ...]
    ref: s43.CleanRef
    twin_windows: tuple[Mapping[tuple[str, int, str, int], float], ...]
    truths: tuple[pa.Table, ...]
    truth_realizations: tuple[int, ...]


def clean_side(run: er.E4Run, cfg: IWConfig, layout: str, realizations: Collection[int]) -> CleanSide | str:
    """A layout's clean side (CleanSide); a str is why there is none."""
    ref = s43.clean_reference(run, layout, cfg, realizations)
    if not ref.units:
        return f"no clean twin of layout {layout} with a scored ghost in realizations {sorted(realizations)}"
    twins = run.select(block="clean", layout=layout, realizations=realizations)
    ghosts = sorted({g for u in twins for g in u.scored_ghost_ch})
    ctruths, creals = s43.unit_truths(run, twins, ghosts)  # clean_reference's own call: the truths of its oracle
    twin_reals = tuple(run.units[n].realization for n in ref.units)
    if tuple(creals) != tuple(ref.realizations) or sorted(twin_reals) != sorted(creals):
        raise er.RunRefused(f"layout {layout}: the clean twins with a scored ghost {list(twin_reals)} are not those "
                            f"with truth {list(creals)}")  # fmt: skip
    return CleanSide(layout=layout, realizations=tuple(sorted(int(r) for r in realizations)), ref=ref,
                     twin_windows=tuple(_twin_windows(run, run.units[n], cfg) for n in ref.units),
                     truths=tuple(ctruths), truth_realizations=tuple(int(r) for r in creals))  # fmt: skip


def phi_rows(
    run: er.E4Run,
    cfg: IWConfig,
    name: str,
    cells: Collection[str],
    *,
    c_i: float,
    with_pred: bool = True,
    clean_realizations: Collection[int] = CLEAN_REALIZATIONS,
    models: Sequence[str] = G4_MODELS,
    cleans: dict[tuple[str, tuple[int, ...]], CleanSide | str] | None = None,
) -> PhiRows | str:
    """A class's rows on its cells (module docstring); a str is why it cannot be computed: among others, no model
    present, or no epoch common to the models present. The rows are on the epochs common to `models` (G4's by default;
    IW_ONLY for IW's own, beside), B1 at `c_i`. With with_pred False, phi_pred is 1 on every row (phi alone). `cleans`
    caches the clean side per (layout, twins' realizations) across calls."""
    keys = tuple(sorted(cells))
    if not keys:
        raise ValueError(f"{name}: no cell")
    layouts = sorted({run.cells[k].layout for k in keys})
    if len(layouts) != 1:
        raise er.RunRefused(f"{name}: cells on layouts {layouts}; a class reads one layout's clean twins")
    layout = layouts[0]
    reals = tuple(sorted({int(r) for k in keys for r in run.cells[k].realizations}))
    if max(reals) >= CLEAN_LABEL:
        raise ValueError(f"{name}: realization labels from {CLEAN_LABEL} on are the clean twins' (CLEAN_LABEL)")
    arm = s43.score_arm(run, name, cfg, list(keys), realizations=reals, c_i=c_i, models=models)
    st = arm.stats
    if st is None:
        return (f"{name}: no model is present ({list(models)}, B1 at C_i {c_i}): none has a valid prediction on the "
                f"scored epochs of cells {list(keys)}")  # fmt: skip
    if not arm.channel.size:
        return (f"{name}: no epoch common to the models present ({list(st.models)}, B1 at C_i {c_i}) on cells "
                f"{list(keys)}: G4's epochs are empty (docs/15 section 4.5, item 34)")  # fmt: skip
    if "IW" not in st.models:
        return "IW has no scored epoch in the class"
    ckey = (layout, tuple(sorted(int(r) for r in clean_realizations)))
    cache = {} if cleans is None else cleans
    if ckey not in cache:
        cache[ckey] = clean_side(run, cfg, layout, clean_realizations)
    side = cache[ckey]
    if isinstance(side, str):
        return side
    ref, ctruths, creals = side.ref, side.truths, side.truth_realizations
    for k in keys:
        if run.units[run.cells[k].units[0]].first_target_s != ref.t0_s:
            raise er.RunRefused(f"{k}: its clean twins' onset + 2 s is not its own")
    twin_reals = tuple(run.units[n].realization for n in ref.units)

    row_keys = [(str(a), int(b), str(c), int(d)) for a, b, c, d in
                zip(st.sys.tolist(), st.prn.tolist(), st.signal.tolist(), st.window.tolist(), strict=True)]  # fmt: skip
    twin_s2 = np.full((len(ref.units), st.rows), np.nan)
    for i, vals in enumerate(side.twin_windows):
        twin_s2[i] = [vals.get(k, np.nan) for k in row_keys]
    fin = np.isfinite(twin_s2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(fin, twin_s2, 0.0).sum(axis=0) / fin.sum(axis=0)
    hat = np.array([ref.s2.get(k, np.nan) for k in row_keys])
    if not np.allclose(mean, hat, rtol=1e-12, atol=0.0, equal_nan=True):
        raise RuntimeError(f"{name}: the clean twins' sigma-hat^2 at unit counts are not s43.clean_reference's")

    jammed: list[Oracle] = []
    rules: dict[str, dict[str, dict[str, Any]]] = {}
    pred = np.ones(st.rows) if not with_pred else np.full(st.rows, np.nan)
    for k in keys:
        cell = run.cells[k]
        mask = arm.cell_of_row == k
        units = sorted((run.units[n] for n in cell.units if run.units[n].realization in reals),
                       key=lambda u: u.realization)  # fmt: skip
        truths, treals = s43.unit_truths(run, units, cell.scored_ghost_ch)
        if truths:  # a ghost no truth holds has no oracle: its rows are dropped, as s43's NaN oracle drops them
            for prn in sorted({int(p) for p in st.prn[mask].tolist()} & _prns(truths)):
                e, t, ch = so.error_matrix(truths, prn)
                jammed.append(Oracle(mask & (st.prn == prn), e, t, ch, np.asarray(treals, dtype=np.int64),
                                     tuple(truths)))  # fmt: skip
        if with_pred:
            r = {str(x["prn"]): x for x in (phi_pred_rule(run, cell, g, cfg.window_s) for g in cell.scored_ghost_ch)}
            rules[k] = r
            pred[mask] = [r[str(int(p))]["phi_pred"] for p in st.prn[mask]]
    clean: list[Oracle] = []
    clean_labels = CLEAN_LABEL + np.asarray(creals, dtype=np.int64)
    for prn in sorted({int(p) for p in st.prn.tolist()} & _prns(ctruths)):
        e, t, ch = so.error_matrix(ctruths, prn)
        clean.append(Oracle(st.prn == prn, e, t, ch, clean_labels, tuple(ctruths)))

    s2, nu = st.per_row("scale2", "IW"), st.per_row("nu", "IW")
    with np.errstate(invalid="ignore"):
        base = (st.n > 0) & np.isfinite(s2) & np.isfinite(nu) & np.isfinite(pred)
    ids: dict[tuple[str, int, int], int] = {}
    key = np.array([ids.setdefault((str(c), int(p), int(w)), len(ids)) for c, p, w in
                    zip(arm.cell_of_row.tolist(), st.prn.tolist(), st.window.tolist(), strict=True)], dtype=np.int64)  # fmt: skip
    labels = np.unique(np.concatenate([st.realization, *(o.labels for o in jammed), clean_labels])).astype(np.int64)
    w0 = int(st.window.min())
    return PhiRows(name=name, cells=keys, layout=layout, realizations=reals, stats=st, cell_of_row=arm.cell_of_row,
                   key=key, s2=s2, nu=nu, pred=pred, base=base, jammed=tuple(jammed), clean=tuple(clean),
                   twin_s2=twin_s2, twin_labels=CLEAN_LABEL + np.asarray(twin_reals, dtype=np.int64), labels=labels,
                   w0=w0, n_windows=int(st.window.max()) - w0 + 1, epoch_row=arm.row.astype(np.int64),
                   epoch_channel=arm.channel.astype(np.int64), clean_units=tuple(ref.units),
                   clean_realizations=tuple(ref.realizations), rules=rules)  # fmt: skip


# ------------------------------------------------------------------------------------------------ the draw
def design_of(rows: PhiRows, block: int) -> Crossed:
    """The joint crossed design: the rows' realizations in stratum JAMMED, with every realization whose truth an
    oracle reads and which holds no row at each of the rows' windows (a design row with no statistic row: the oracle
    reads it, so the draw draws it), each clean twin at each of the rows' windows in stratum CLEAN, blocks of `block`
    windows. The rows must be theta-hat's (`restrict`), so that the design's labels are the rows' labels."""
    st = rows.stats
    wins = np.unique(st.window)
    alone = np.setdiff1d(rows.labels[rows.labels < CLEAN_LABEL], st.realization)
    alone_real, twin_real = np.repeat(alone, wins.size), np.repeat(rows.twin_labels, wins.size)
    design = Crossed(realization=np.concatenate([st.realization, alone_real, twin_real]).astype(np.int64),
                     window=np.concatenate([st.window, np.tile(wins, alone.size),
                                            np.tile(wins, rows.twin_labels.size)]).astype(np.int64),
                     block_windows=int(block),
                     stratum=np.concatenate([np.full(st.rows + alone_real.size, JAMMED),
                                             np.full(twin_real.size, CLEAN)]).astype(np.int64))  # fmt: skip
    if not np.array_equal(np.unique(design.realization), rows.labels):
        raise ValueError(f"{rows.name}: the design's realizations are not the rows' labels (restrict the rows first)")
    return design


def carries_data(rows: PhiRows, design: Crossed) -> BoolArray:
    """Each design row's flag, whether it carries data: a jammed row where one of theta-hat's rows is (a window with
    sigma-hat and an oracle), a twin's at a window where it has sigma-hat at one of those rows. `rows` are theta-hat's
    (`restrict`) and `design` is design_of's on them, so every one of the rows carries data."""
    st = rows.stats
    win = np.asarray(design.window, dtype=np.int64)
    w0 = int(min(win.min(), st.window.min()))
    span = int(max(win.max(), st.window.max())) - w0 + 1
    twin, row = np.nonzero(np.isfinite(rows.twin_s2))
    held = np.concatenate([st.realization.astype(np.int64) * span + (st.window - w0),
                           rows.twin_labels[twin].astype(np.int64) * span + (st.window[row] - w0)])  # fmt: skip
    return np.isin(np.asarray(design.realization, dtype=np.int64) * span + (win - w0), held)


def k_of_data(rows: PhiRows, design: Crossed) -> tuple[int, dict[str, Any]]:
    """K: review._setb_stats.k_with_data on `design` and its rows that carry data (`carries_data`): the smallest count
    of realizations with data over the strata that hold any, so that a stratum none of whose realizations carries data
    drops out; 0 where no row carries data. Beside it: the design's realizations without data per stratum, their number
    (k_with_data's), the strata without data and the full design's K. The draw is the full design's: a realization
    without data is still drawn and weighs none of the replicate's rows (a jammed one the oracle reads still weighs its
    truth there: READINGS["k"])."""
    data = carries_data(rows, design)
    stratum = np.asarray(design.stratum)
    real = np.asarray(design.realization)
    k, n = bs.k_with_data(design, data)
    empty = [name for s, name in ((JAMMED, "jammed"), (CLEAN, "clean"))
             if (stratum == s).any() and not (stratum[data] == s).any()]  # fmt: skip
    gone = np.setdiff1d(real, real[data])
    jam, cln = gone[gone < CLEAN_LABEL], gone[gone >= CLEAN_LABEL] - CLEAN_LABEL
    return k, {"jammed": [int(x) for x in jam], "clean": [int(x) for x in cln], "n": n,
               "strata_without_data": empty, "k_drawn": bs.k_of(design), "ref": REF_K_DATA}  # fmt: skip


@dataclass(frozen=True, eq=False)
class Draws:
    """B replicates of the joint design: realization counts (B, labels), window multipliers (B, windows) and the
    number of repeated realization draws per replicate."""

    counts: IntArray
    mult: IntArray
    redraws: IntArray


def draws(design: Crossed, n_boot: int, seed: int) -> Draws:
    """review._setb_stats.crossed_factors, n_boot times from one stream seeded `seed`, both strata flagged as needing
    a variance across realizations (the oracle per replicate; the clean reference)."""
    rng = np.random.default_rng(seed)
    out = [bs.crossed_factors(design, rng, variance_strata={JAMMED, CLEAN}) for _ in range(n_boot)]
    return Draws(counts=np.stack([o[0] for o in out]).astype(np.int64),
                 mult=np.stack([o[1] for o in out]).astype(np.int64),
                 redraws=np.array([o[2] for o in out], dtype=np.int64))  # fmt: skip


# ------------------------------------------------------------------------------------------------ the statistic
@dataclass(frozen=True, eq=False)
class Evaluation:
    """The statistic per draw: theta (num / den), and per draw the (cell, ghost, window) units of `base` that it
    dropped, and the windows the jammed and the clean oracles lost (dropped_windows, summed)."""

    theta: FloatArray
    num: FloatArray
    den: FloatArray
    dropped: IntArray
    dropped_oracle: IntArray
    dropped_clean: IntArray


@dataclass(frozen=True, eq=False)
class _Prepared:
    counts: IntArray  # (B, L): the rows' weights
    mult: IntArray  # (B, J)
    ref_counts: IntArray  # (B or 1, L): the clean reference's
    jammed: tuple[tuple[BoolArray, FloatArray, IntArray, FloatArray], ...]  # (rows, per-window (B, W), inverse, hat)
    clean: tuple[tuple[BoolArray, FloatArray, IntArray, FloatArray], ...]


def _per_window(rows: PhiRows, oracles: Sequence[Oracle], counts: IntArray, b: int) -> tuple[Any, ...]:
    ones = np.ones((1, rows.labels.size), dtype=np.int64)
    out = []
    for o in oracles:
        got = []
        for c in (counts, ones):
            var = so.weighted_var(o.e, so.counts_of_truths(c, rows.labels, o.labels.tolist()))
            _, w, inv = so.oracle_per_window(var, o.t, rows.stats, o.rows, channel=o.channel)
            got.append((w, inv))
        (w, inv), (hat, _) = got
        out.append((o.rows, np.broadcast_to(w, (b, w.shape[1])), inv, hat[0]))
    return tuple(out)


def _prepare(
    rows: PhiRows, counts: IntArray, mult: IntArray, oracle_counts: IntArray | None, fixed: bool
) -> _Prepared:  # fmt: skip
    c = np.atleast_2d(np.asarray(counts)).astype(np.int64)
    m = np.atleast_2d(np.asarray(mult)).astype(np.int64)
    if c.shape[1] != rows.labels.size or m.shape[1] != rows.n_windows or c.shape[0] != m.shape[0]:
        raise ValueError(f"{rows.name}: counts must be (B, {rows.labels.size}) and mult (B, {rows.n_windows}), got "
                         f"{c.shape} and {m.shape}")  # fmt: skip
    b = c.shape[0]
    ones = np.ones((1, rows.labels.size), dtype=np.int64)
    ref = ones if fixed else c
    jam = ref if oracle_counts is None else np.atleast_2d(np.asarray(oracle_counts)).astype(np.int64)
    return _Prepared(counts=c, mult=m, ref_counts=ref, jammed=_per_window(rows, rows.jammed, jam, b),
                     clean=_per_window(rows, rows.clean, ref, b))  # fmt: skip


def _chunk(rows: PhiRows, p: _Prepared, sl: slice) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, BoolArray]:
    """The draws `sl`: each row's weight, clean sigma-hat^2, oracle and clean oracle, and whether every input is
    finite (theta-hat's estimator on that draw)."""
    st = rows.stats
    c, m = p.counts[sl], p.mult[sl]
    cb = c.shape[0]
    w = (c[:, np.searchsorted(rows.labels, st.realization)] * m[:, st.window - rows.w0]).astype(np.float64)
    out = []
    for parts in (p.jammed, p.clean):
        x = np.full((cb, st.rows), np.nan)
        for sel, per_window, inv, _ in parts:
            x[:, sel] = per_window[sl][:, inv]
        out.append(x)
    orc, orcc = out
    ref = p.ref_counts[sl] if p.ref_counts.shape[0] > 1 else np.broadcast_to(p.ref_counts, (cb, p.ref_counts.shape[1]))
    d = ref[:, np.searchsorted(rows.labels, rows.twin_labels)].astype(np.float64)
    fin = np.isfinite(rows.twin_s2)
    with np.errstate(invalid="ignore", divide="ignore"):
        s2c = (d @ np.where(fin, rows.twin_s2, 0.0)) / (d @ fin.astype(np.float64))
        valid = rows.base & np.isfinite(orc) & np.isfinite(orcc) & np.isfinite(s2c)
    return w, s2c, orc, orcc, valid


def evaluate(
    rows: PhiRows,
    counts: IntArray,
    mult: IntArray,
    *,
    oracle_counts: IntArray | None = None,
    fixed: bool = False,
    chunk: int = CHUNK,
) -> Evaluation:
    """The statistic on each draw (counts (B, labels), mult (B, windows); module docstring). With `oracle_counts`
    ((1, labels) or (B, labels)) the jammed oracle takes those counts in place of the draw's (the K = 11 reading); with
    `fixed` the oracle and the clean reference are held at unit counts and only the rows are resampled, s43's
    interval's reading (for comparison only)."""
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, not {chunk}")
    p = _prepare(rows, counts, mult, oracle_counts, fixed)
    b = p.counts.shape[0]
    order = np.argsort(rows.key, kind="stable")
    sk = rows.key[order]
    starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]]) if sk.size else np.zeros(0, dtype=np.int64)
    num, den = np.empty(b), np.empty(b)
    dropped = np.zeros(b, dtype=np.int64)
    for lo in range(0, b, chunk):
        sl = slice(lo, min(lo + chunk, b))
        w, s2c, orc, orcc, valid = _chunk(rows, p, sl)
        with np.errstate(invalid="ignore"):
            num[sl] = np.where(valid, w * (rows.s2 - s2c), 0.0).sum(axis=1)
            den[sl] = np.where(valid, w * rows.pred * (orc - orcc), 0.0).sum(axis=1)
        lost = rows.base & ~valid
        if starts.size:
            dropped[sl] = np.logical_or.reduceat(lost[:, order], starts, axis=1).sum(axis=1)

    def oracle_drops(parts: tuple[tuple[BoolArray, FloatArray, IntArray, FloatArray], ...]) -> IntArray:
        total = np.zeros(b, dtype=np.int64)
        for _, per_window, _, hat in parts:
            total += so.dropped_windows(per_window, hat)
        return total

    with np.errstate(invalid="ignore", divide="ignore"):
        theta = num / den
    return Evaluation(theta=theta, num=num, den=den, dropped=dropped, dropped_oracle=oracle_drops(p.jammed),
                      dropped_clean=oracle_drops(p.clean))  # fmt: skip


def _f(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def point(
    rows: PhiRows, *, with_pred: bool = True, oracle_counts: IntArray | None = None
) -> tuple[dict[str, Any], BoolArray, FloatArray]:  # fmt: skip
    """theta-hat at unit counts (s43's _phi_block on its valid rows): the record (rows, rows dropped, their scored
    epochs, the sums, phi and, with_pred, phi_pred and phi / phi_pred), the valid rows and each row's clean
    sigma-hat^2."""
    ones = np.ones((1, rows.labels.size), dtype=np.int64)
    p = _prepare(rows, ones, np.ones((1, rows.n_windows), dtype=np.int64), oracle_counts, False)
    _, s2c, orc, orcc, valid = (a[0] for a in _chunk(rows, p, slice(0, 1)))
    n = int(valid.sum())
    rec: dict[str, Any] = {"rows": n, "rows_dropped": int(rows.stats.rows - n),
                           "epochs": int(rows.stats.n[valid].sum())}  # fmt: skip
    if n == 0:
        keys = ("sum_num", "sum_den", "phi") + (("sum_den_pred", "phi_pred", "phi_over_phi_pred") if with_pred else ())
        return {**rec, **dict.fromkeys(keys)}, valid, s2c
    den = orc[valid] - orcc[valid]
    rec["sum_num"] = float(np.sum(rows.s2[valid] - s2c[valid]))
    rec["sum_den"] = float(np.sum(den))
    with np.errstate(invalid="ignore", divide="ignore"):
        rec["phi"] = _f(rec["sum_num"] / rec["sum_den"])
        if with_pred:
            rec["sum_den_pred"] = float(np.sum(rows.pred[valid] * den))
            rec["phi_pred"] = _f(rec["sum_den_pred"] / rec["sum_den"])
            rec["phi_over_phi_pred"] = _f(rec["sum_num"] / rec["sum_den_pred"])
    return rec, valid, s2c


# ------------------------------------------------------------------------------------------------ the interval
def intervals(
    theta: float, reps: FloatArray, k: int, empty: BoolArray | None = None
) -> tuple[bs.Interval, bs.Interval]:  # fmt: skip
    """The 90 % interval (the band's) and the 95 % one (the falsification's), _setb_stats.interval's, on the same
    replicates, the empty (0/0) ones left out of both."""
    return bs.interval(theta, reps, k, bs.BAND_LEVEL, empty), bs.interval(theta, reps, k, bs.BOUND_LEVEL, empty)


def decide(iv90: bs.Interval, iv95: bs.Interval) -> tuple[float, bool, bool]:
    """A decided class: (p, holds, falsifies). It holds when its 90 % interval lies inside BAND, p the band's p on that
    interval; it falsifies when its 95 % interval lies wholly outside. Non-finite: (1, False, False)."""
    lo, hi = BAND
    p = bs.p_band(iv90, lo, hi)
    holds = math.isfinite(iv90.lo) and math.isfinite(iv90.hi) and lo <= iv90.lo and iv90.hi <= hi
    falsifies = iv95.hi < lo or iv95.lo > hi
    return float(p), bool(holds), bool(falsifies)


def triple(components: Sequence[dc.Component]) -> dc.Triple:
    """H3.3 over its classes' components, named by class: every_assessed, falsified by "any", over the support classes
    gives the rule, a falsification and p; over the falsify-only classes it gives their falsification alone. Supported
    only if the support classes' rule holds and nothing is falsified; p is the support classes' alone. With no support
    class assessed: (False, False, 1.0), or (False, True, 1.0) if a class falsifies."""
    stray = sorted({c.name for c in components} - set(PHI_CLASSES))
    if stray:
        raise ValueError(f"{stray} are not H3.3's classes {list(PHI_CLASSES)}")
    rule, falsified, p = dc.every_assessed([c for c in components if c.name in SUPPORT_CLASSES], "any")
    _, falsified_only, _ = dc.every_assessed([c for c in components if c.name in FALSIFY_ONLY], "any")
    falsified = falsified or falsified_only
    return rule and not falsified, falsified, p


def component(out: Mapping[str, Any]) -> dc.Component:
    """H3.3 as one of H3's four properties, from `h33`'s record, for review._setb_decide.every_needed at H3's level:
    never None (not tested, or no class assessed: holds False at p = 1)."""
    return dc.Component("H3.3", out["p"], out["rule_holds"], out["falsified"])


def _iv(iv: bs.Interval) -> dict[str, Any]:
    s_star = 0.0 if iv.no_spread else iv.se_t / math.sqrt(iv.k / (iv.k - 1))
    return {"level": iv.level, "k": iv.k, "theta": iv.theta, "lo": iv.lo, "hi": iv.hi, "deciding": "t-calibrated (the "
            "guard)" if iv.guard else "Hall's", "t_lo": iv.t_lo, "t_hi": iv.t_hi, "hall_lo": iv.hall_lo,
            "hall_hi": iv.hall_hi, "gamma": iv.gamma, "guard": iv.guard, "se_t": iv.se_t, "s_star": s_star,
            "no_spread": iv.no_spread, "gamma_warning": iv.gamma_warning, "nonfinite": iv.nonfinite,
            "left_out": iv.left_out, "item5_p": iv.item5_p, "left_out_ref": REF_EMPTY}  # fmt: skip


def _drops(x: IntArray) -> dict[str, int]:
    return {"replicates_dropping": int((x > 0).sum()), "max_dropped": int(x.max()) if x.size else 0}


def reading(
    run: er.E4Run,
    cfg: IWConfig,
    name: str,
    cells: Collection[str],
    *,
    with_pred: bool,
    c_i: float,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    clean_realizations: Collection[int] = CLEAN_REALIZATIONS,
    k11_realizations: Collection[int] | None = None,
    cleans: dict[tuple[str, tuple[int, ...]], CleanSide | str] | None = None,
) -> tuple[dict[str, Any], bs.Interval | None, bs.Interval | None]:
    """One class on its cells: theta-hat on G4's epochs, its replicates and both intervals (no decision), and beside
    it the same point on IW's own epochs; with k11_realizations, the K = 11 reading beside. The intervals are None where
    theta-hat cannot be computed."""
    rec: dict[str, Any] = {"label": LABEL, "class": name, "h3_class": H3_CLASS_OF[name], "assessed": True,
                           "cells": sorted(cells)}  # fmt: skip
    cache = {} if cleans is None else cleans
    kw: dict[str, Any] = {"c_i": c_i, "with_pred": with_pred, "clean_realizations": clean_realizations, "cleans": cache}
    rows = phi_rows(run, cfg, name, cells, **kw)
    if isinstance(rows, str):
        return {**rec, "computed": False, "reason": rows}, None, None
    hat, valid, s2c = point(rows, with_pred=with_pred)
    rec.update(computed=True, layout=rows.layout, realizations=list(rows.realizations), models=list(rows.stats.models),
               clean={"twins": list(rows.clean_units), "realizations": list(rows.clean_realizations)})  # fmt: skip
    if with_pred:
        rec["phi_pred_rules"] = {k: dict(v) for k, v in rows.rules.items()}
    rec.update(hat)
    own = phi_rows(run, cfg, name, cells, models=IW_ONLY, **kw)
    rec["iw_epochs"] = {"label": LABEL, "decides": "nothing", "ref": REF_IW_EPOCHS,
                        **({"computed": False, "reason": own} if isinstance(own, str) else
                           {"computed": True, **point(own, with_pred=with_pred)[0]})}  # fmt: skip
    if k11_realizations is not None:
        k11 = sorted({int(r) for r in k11_realizations} & {int(x) for o in rows.jammed for x in o.labels})
        oc = (np.isin(rows.labels, k11) & (rows.labels < CLEAN_LABEL)).astype(np.int64)[None, :]
        rec["k11"] = {"label": s43.K11_LABEL, "decides": DECIDES_K11, "oracle_realizations": k11,
                      **point(rows, with_pred=with_pred, oracle_counts=oc)[0]}  # fmt: skip
    theta = rec["phi_over_phi_pred"] if with_pred else rec["phi"]
    if theta is None:
        rec["reason"] = "theta-hat is not finite: no row with every input finite, or a zero denominator"
        return rec, None, None
    num_row = np.where(valid, rows.s2 - s2c, np.nan)
    eps = valid[rows.epoch_row]
    tau = s43.median_tau(num_row[rows.epoch_row][eps], rows.epoch_channel[eps])
    length = block_windows(tau, rows.stats.window_s)
    r = rows.restrict(valid)
    design = design_of(r, length)
    k, without = k_of_data(r, design)
    rec["design"] = {"k": k, "without_data": without,
                     "strata": {"jammed": sorted(int(x) for x in r.labels if x < CLEAN_LABEL),
                                "clean": sorted(int(x) - CLEAN_LABEL for x in r.twin_labels)},
                     "block_windows": length, "tau_int_s": tau, "n_boot": n_boot, "seed": seed,
                     "variance_strata": ["jammed", "clean"]}  # fmt: skip
    # Below K = 2 no interval: p = 1, neither support nor falsification (h33 reads None so). The record holds None
    # and the reason, not the shared interval's undefined ends, since _iv divides by K - 1.
    if k < 2:
        rec["reason"] = (
            f"K = {k}: fewer than two realizations carry data, so no interval is formed: its ends are undefined, "
            "p = 1, and it neither supports nor falsifies (docs/15 section 4.5, item 46)"
        )
        rec["interval_90"] = rec["interval_95"] = None
        return rec, None, None
    d = draws(design, n_boot, seed)
    ev = evaluate(r, d.counts, d.mult)
    empty = bs.empty_of_factors(design, carries_data(r, design), d.counts, d.mult, each_stratum=True)
    iv90, iv95 = intervals(theta, ev.theta, k, empty)
    rec["design"].update(redraws=int(d.redraws.sum()), replicates_redrawn=int((d.redraws > 0).sum()))
    rec["dropped"] = {"windows": _drops(ev.dropped), "oracle": _drops(ev.dropped_oracle),
                      "clean_oracle": _drops(ev.dropped_clean)}  # fmt: skip
    rec["interval_90"], rec["interval_95"] = _iv(iv90), _iv(iv95)
    return rec, iv90, iv95


# ------------------------------------------------------------------------------------------------ H3.3
def h33(
    run: er.E4Run,
    frozen: Frozen,
    assessed: Mapping[str, Mapping[str, Any]],
    k_branch: KBranch,
    *,
    c_i: float | None = None,
    b1_fit: Mapping[str, Any] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    clean_realizations: Collection[int] = CLEAN_REALIZATIONS,
    k11_realizations: Collection[int] = K11_REALIZATIONS,
) -> dict[str, Any]:
    """H3.3 on set B's run (module docstring): per class its reading and, when set B's K check passed, its decision;
    H3.3's (rule_holds, falsified, p) and its component. Every input is checked before any file of the run is read:
    `assessed` is s40.assess's record per H3 class (`class_cells`), `k_branch` a KBranch (set B's "not computed" told
    apart from "fail", with its reason). `c_i` is B1's constant, fitted on the run's clean twins 1-5 when None, and
    `b1_fit` its fit's record when given; a non-finite one leaves B1 out of the models present and H3.3 decides."""
    if run.spec.get("config_set") != "B":
        raise er.RunRefused(f"run {run.run_id}: configuration set {run.spec.get('config_set')!r}, not set B's")
    if not isinstance(frozen, Frozen):
        raise TypeError(f"frozen must be review._setb_frozen.Frozen (read_frozen), not {type(frozen).__name__}")
    if not isinstance(k_branch, KBranch):
        raise TypeError(f"k_branch must be review._setb_frozen.KBranch (k_branch), not {type(k_branch).__name__}")
    tested = "H3.3" not in k_branch.exploratory
    if tested == k_branch.oracle_exploratory:
        raise ValueError(f"the K branch is inconsistent: oracle_exploratory {k_branch.oracle_exploratory} with "
                         f"exploratory {k_branch.exploratory}")  # fmt: skip
    cells = class_cells(run, frozen, assessed)
    cfg = frozen.iw
    if c_i is None:
        c_i, fit = em.fit_b1_constant(run)
        fit = {**fit, "source": "fitted on the run's clean twins 1-5 (docs/15 section 4.5, item 18)"}
    else:
        fit = {"source": "given", **(b1_fit or {})}
    b1 = b1_record(c_i, fit)  # a non-finite C_i leaves B1 out of the models present, and H3.3 decides
    k11 = tuple(k11_realizations) if k_branch.k11_beside else None
    kw: dict[str, Any] = {"c_i": c_i, "n_boot": n_boot, "seed": seed, "clean_realizations": clean_realizations,
                          "k11_realizations": k11, "cleans": {}}  # fmt: skip
    classes: dict[str, dict[str, Any]] = {}
    comps: list[dc.Component] = []
    for name in PHI_CLASSES:
        keys, why = cells[name]
        only = name in FALSIFY_ONLY
        role = ROLE_FALSIFY_ONLY if only else ROLE_SUPPORT
        if not keys:
            rec: dict[str, Any] = {"label": LABEL, "class": name, "h3_class": H3_CLASS_OF[name], "role": role,
                                   "assessed": False, "reason": why}  # fmt: skip
            if tested:
                rec.update(p=1.0, holds=None, falsifies=False)
                comps.append(dc.Component(name, 1.0, None, False))
            classes[name] = rec
            continue
        rec, iv90, iv95 = reading(run, cfg, name, keys, with_pred=True, **kw)
        rec["role"] = role
        rec["k_labels"] = [s43.K_LABELS["slow"]] if name in s43.SLOW_FAMILIES else []
        if tested:
            p, holds, falsifies = decide(iv90, iv95) if iv90 is not None and iv95 is not None else (1.0, False, False)
            if only:  # its falsification decides; its inside reading is beside, with no support or p
                rec.update(falsifies=falsifies, inside={"label": LABEL, "holds": holds, "p": p, "decides": "nothing",
                                                        "ref": REF_INSIDE})  # fmt: skip
                comps.append(dc.Component(name, 1.0, False, falsifies))
            else:
                rec.update(p=p, holds=holds, falsifies=falsifies)
                comps.append(dc.Component(name, p, holds, falsifies))
        else:
            rec.update(decides=DECIDES_EXPLORATORY, exploratory=k_branch.reason)
        classes[name] = rec
    phi_only: dict[str, dict[str, Any]] = {}
    for name in PHI_ONLY:
        keys, why = cells[name]
        if not keys:
            phi_only[name] = {"label": LABEL, "class": name, "h3_class": H3_CLASS_OF[name], "assessed": False,
                              "reason": why, "decides": DECIDES_PHI_ONLY}  # fmt: skip
            continue
        rec, _, _ = reading(run, cfg, name, keys, with_pred=False, **kw)
        rec["k_labels"] = [s43.K_LABELS["slow"]] if name in s43.SLOW_FAMILIES else []
        rec["decides"] = DECIDES_PHI_ONLY if tested else f"{DECIDES_PHI_ONLY}; {DECIDES_EXPLORATORY}"
        phi_only[name] = rec
    rule_holds, falsified, p = triple(comps) if tested else (False, False, 1.0)
    return {"label": LABEL, "hypothesis": "H3.3", "rule": RULE, "source": SOURCE, "configuration": em.config_key(cfg),
            "b1": b1,
            "tested": tested, "k_check": {"reason": k_branch.reason, "oracle_exploratory": k_branch.oracle_exploratory,
                                          "k11_beside": k_branch.k11_beside,
                                          "exploratory": list(k_branch.exploratory)},
            "not_tested": None if tested else ("set B's K check did not pass: H3.3 is exploratory, not tested, and H3 "
                                               f"cannot be supported (docs/15 section 4.5, items 17 and 24): "
                                               f"{k_branch.reason}"),
            "rule_holds": rule_holds, "falsified": falsified, "p": p,
            "component": {"name": "H3.3", "p": p, "holds": rule_holds, "falsifies": falsified},
            "classes": classes, "phi_only": phi_only, "bootstrap": {"n_boot": n_boot, "seed": seed},
            "readings": READINGS}  # fmt: skip
