"""H3.2 on set B: IW's log score against the deployable baselines, per H3 class.

The bound (`bound_of`), on the 95 % upper end of LS(IW) - LS(Bk): below 0.02 nats, IW is non-inferior in a noise-like
class (noise, pulsed noise); below 0, superior in a structured class (CW, swept CW, slow, pulsed CW). LS is -log f, so a
negative difference favours IW. Bk runs over the deployable baselines B1, B2 (90 degrees), B3, B3c and B5; B6 is beside,
since it reads ghost truth and would falsify H3.2 almost by construction. A class holds if all five comparisons do
(_setb_decide.every_needed). H3.2 is supported if every assessed class holds (every_assessed), and only if the noise
class and a structured class are assessed; falsified, whatever is assessed, if IW is significantly worse than a
deployable baseline in any assessed class (the 95 % lower end above the class's bound); otherwise inconclusive.

Each class is scored as s40 scores G4 (s43.score_arm): its passing cells, every realization, every model, on the epochs
common to the models present (B6 included, the epochs it removes beside). theta-hat is the pooled mean of LS(IW) -
LS(Bk); its interval is _setb_stats.interval at 0.95 on the crossed bootstrap (B = 2 000, seed 20261104) at each
comparison's block length, one weight matrix per length so a class's comparisons stay paired; below K = 2 it is None and
p = 1. Beside: CRPS, "worse within the margin", the controls, and intervals whose guard fired or with no spread.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnssaudit.eval.bootstrap import block_windows
from gnssaudit.eval.ghost_scoring import WindowStats
from gnssaudit.experiments import e4
from gnssaudit.uq.iw import IWConfig
from review import _e4_models as em
from review import _e4_run as er
from review import s40_e4_cal as s40
from review import s43_e4_beside as s43
from review._setb_decide import Component, every_assessed, every_needed
from review._setb_frozen import SETB_CLASSES, SETB_CONTROLS, Frozen
from review._setb_stats import BOUND_LEVEL, N_BOOT, SEED, empty_replicates, interval, k_with_data, p_below

FloatArray = NDArray[np.float64]

LABEL = e4.LABEL  # on every result
H3_CLASSES = tuple(SETB_CLASSES)  # noise, cw, swept_cw, slow, pulsed_noise, pulsed_cw
NOISE_LIKE = ("noise", "pulsed_noise")
STRUCTURED = ("cw", "swept_cw", "slow", "pulsed_cw")
DEPLOYABLE = s40.DEPLOYABLE  # B1, B2 (90 degrees), B3, B3c, B5
BESIDE_MODELS = tuple(m for m in s40.BASELINES if m not in DEPLOYABLE)  # B6, idealised
NI_MARGIN = s40.NI_MARGIN  # 0.02 nats, the noise-like classes' margin
SUPERIOR = 0.0  # the structured classes' bound
H32 = "docs/15 section 2.5, H3.2"
REFS = {
    "rule": f"{H32} (supported in every assessed class against every deployable baseline: the Judgment of 9 Nov 2026, "
            "M6)",
    "falsified": f"{H32}, C-1 (amended 9 Nov 2026): the 95 % lower end above 0.02 nats in the noise and the pulsed "
                 "noise, above 0 in the structured classes; N-6: it stands whatever is assessed",
    "support": f"{H32}, I-2 (amended 9 Nov 2026, N-6): supported only if the noise class and at least one structured "
               "class are assessed",
    "b6": f"{H32}: against each of B1, B2 (90 degrees), B3, B3c and B5, with B6 beside",
    "crps": f"{H32}, Minor 9: the log score decides; CRPS is reported beside and decides nothing",
    "crps_undefined": "the owner's decision of 10 Nov 2026, item 1 (em.CRPS_RULE), read for set B's CRPS beside",
    "worse": f"{H32}, C-1: in the noise or the pulsed noise, a lower end above 0 but not above 0.02 is reported beside "
             "as 'worse within the margin' and decides nothing",
    "controls": "docs/15 section 2.5, the classes: the chirp and the 0.1 Hz cell are reported beside",
    "interval": "docs/15 section 4.4 (the guard, the Hall interval beside it) and section 4.5 item 23 (s* = 0)",
    "b1": "docs/15 section 4.5 items 18 and 51: B1's constant, fitted on set B's clean twins 1-5; where it is not "
          "finite, B1 has no valid prediction or variance and leaves the models and H5a's weightings present (s40's "
          "rule), and nothing stops",
    "empty": "docs/15 section 4.5 item 50: a replicate whose weights give no row carrying the quantity's data any "
             "weight is 0/0, left out of the interval (left_out), with item 5's reading as it stood (item5_p, p = 1)",
    "k": "docs/15 section 4.4 and section 4.5 item 45: K counts the realizations holding a scored epoch; the design's "
         "realizations without one are counted beside",
    "k_one": "docs/15 section 4.5 item 46: below K = 2 no interval is formed; p = 1, neither holding nor falsifying, "
             "the counts reported",
    "b6_epochs": f"{H32} (B6 beside) and R-P3-4's common epochs, as G4's: B6's validity selects the deciding epochs; "
                 "those it removes (the class scored without B6, less H3.2's scored epochs) are counted beside",
}  # fmt: skip
if set(NOISE_LIKE) & set(STRUCTURED) or set(NOISE_LIKE) | set(STRUCTURED) != set(H3_CLASSES):
    raise RuntimeError(f"the noise-like and structured classes do not partition {H3_CLASSES}")


def bound_of(name: str) -> float:
    """The bound a class's 95 % upper end of LS(IW) - LS(Bk) must lie below: 0.02 nats noise-like, 0 structured."""
    if name in NOISE_LIKE:
        return NI_MARGIN
    if name in STRUCTURED:
        return SUPERIOR
    raise ValueError(f"{name!r} is not an H3 class {H3_CLASSES}")


def _kind(name: str) -> str:
    return "noise-like" if name in NOISE_LIKE else "structured"


# ------------------------------------------------------------------------------------------------ the replicates
@dataclass(frozen=True, eq=False)
class Paired:
    """One paired comparison (module docstring): theta-hat, its B replicates, K (the realizations holding a scored
    epoch), the block length the replicates were drawn on with the tau_int_s it came from, the design's realizations
    without a scored epoch (beside, deciding nothing), and the empty replicates (no weight on a row carrying the
    quantity's data, so 0/0), left out of the interval. K may be below 2 (one realization with data), where no
    interval is formed; H3.2 then reads p = 1."""

    theta: float
    reps: FloatArray
    k: int
    tau_int_s: float
    block_windows: int
    without_data: int
    empty: NDArray[np.bool_]


# (block length, id of the class score's stats) -> (those stats, their replicate weight matrix). Holding the stats
# keeps the id from being reused while the cache lives, so one cache may serve several class scores.
Weights = dict[tuple[int, int], tuple[WindowStats, FloatArray]]
QUANTITIES = ("log_score", "crps")
NO_CRPS = ("no scored epoch has a defined CRPS: every one has a Student-t predictive with nu <= 1 in some model "
           "(em.CRPS_RULE), so the CRPS comparison is not read")  # fmt: skip


def missing_reason(cs: s40.ClassScore, a: str, b: str) -> str | None:
    """Why the pair (a, b) cannot be read on the class score (it then fails for IW, s40's rule), or None. A missing
    model's reason is the class score's own (`cs.missing`), which names the model in a slot of s44.pair_score."""
    gone = [m for m in (a, b) if m in cs.missing]
    if gone or cs.stats is None:
        said = [f"{m}: {cs.missing[m]}" for m in gone] or ["every model: no valid prediction on the class's epochs"]
        return f"{'; '.join(said)}; the comparison fails for IW"
    absent = [m for m in (a, b) if m not in cs.stats.models or m not in cs.ls]
    if absent:
        return f"{' and '.join(absent)}: not scored in the class; the comparison fails for IW"
    if not cs.channel.size:
        return "no epoch common to the models present; the comparison fails for IW"
    return None


def _weights(st: WindowStats, length: int, cache: Weights) -> FloatArray:
    """The replicate weights of the class score's rows at block length `length`, drawn once per (L, class score)."""
    key = (length, id(st))
    if key not in cache:
        cache[key] = (st, em.replicate_weights(st.design(length), N_BOOT, SEED).astype(np.float64))
    return cache[key][1]


B1_ABSENT = ("C_i is not finite, so B1 has no valid prediction anywhere and leaves the models present (s40's rule): "
             "the epochs are those common to the remaining models, B1's comparison in H3.2 fails for IW, and H3.3 "
             "decides on them (docs/15 section 4.5 item 51)")  # fmt: skip


def b1_record(c_i: float, fit: Mapping[str, Any], absent: str = B1_ABSENT) -> dict[str, Any]:
    """B1's constant as H3.1, H3.2, H3.3, C4 and H5a report it: the fit's record (`em.fit_b1_constant`'s, or the
    caller's `source`), the constant (None where it is not finite), whether it is finite, and, where it is not, B1's
    absence as the reading states it (`absent`; H3's B1_ABSENT by default)."""
    finite = math.isfinite(c_i)
    return {**fit, "c_i_m2hz": float(c_i) if finite else None, "finite": finite,
            "b1_absent": None if finite else absent, "docs15": REFS["b1"]}  # fmt: skip


def _k_with_data(st: WindowStats, length: int, records: NDArray[np.int64] | None = None) -> tuple[int, int]:
    """(K, the realizations without data), review._setb_stats.k_with_data's on the class score's design, a row
    carrying data where it holds a scored epoch, or for the CRPS a record whose CRPS is defined (`records`, st.n_crps;
    em.CRPS_RULE) (K = 0 when no row does)."""
    return k_with_data(st.design(length), np.asarray(st.n if records is None else records) > 0)


def _paired(cs: s40.ClassScore, a: str, b: str, quantity: str, series: Mapping[str, FloatArray],
            cache: Weights) -> Paired:  # fmt: skip
    """quantity(a) - quantity(b) ("log_score" or "crps") on the class score (module docstring), `series` each model's
    per-epoch values, which set the block length. The CRPS runs over the records where every model's is defined
    (em.CRPS_RULE): its sums over n_crps, its block length on the epochs where its series is finite, its K on the rows
    holding such a record."""
    st = cs.stats
    assert st is not None
    sa, sb, channel = series[a], series[b], cs.channel
    if quantity == "log_score":
        sums, den = st.sum_log_score, st.n
    else:
        sums, den = st.sum_crps, st.n_crps
        keep = np.isfinite(sa) & np.isfinite(sb)
        sa, sb, channel = sa[keep], sb[keep], channel[keep]
    num = sums[st.models.index(a)] - sums[st.models.index(b)]
    tau = s40._median_tau(sa, sb, channel)
    length = block_windows(tau, cs.cfg.window_s)
    w = _weights(st, length, cache)
    empty = empty_replicates(st.design(length), den > 0, w)  # 0/0 replicates, read before the ratio
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (w @ num) / (w @ den.astype(np.float64))
    k, without = _k_with_data(st, length, den)
    return Paired(st.paired(quantity, a, b), reps, k, tau, length, without, empty)


def paired(
    cs: s40.ClassScore,
    model: str,
    baseline: str,
    quantity: str = "log_score",
    cache: Weights | None = None,
    *,
    crps: Mapping[str, FloatArray] | None = None,
) -> Paired:
    """quantity(model) - quantity(baseline) on any two models of the class score (C4 puts its discriminator-only
    estimator in B1's slot): the log score from `cs.ls`, or the CRPS with `crps` each model's per-epoch CRPS on the
    class score's epochs, NaN where any model's is undefined (em.CRPS_RULE). Refused (ValueError) for a pair
    `missing_reason` names, an unknown quantity, a per-epoch series missing or not on those epochs, and a CRPS whose
    finite epochs are not the n_crps records or are none (NO_CRPS)."""
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}, got {quantity!r}")
    reason = missing_reason(cs, model, baseline)
    if reason is not None:
        raise ValueError(f"{cs.name}: {quantity}({model}) - {quantity}({baseline}): {reason}")
    if quantity == "crps" and crps is None:
        raise ValueError(f"{cs.name}: the CRPS form needs each model's per-epoch CRPS (crps=)")
    if quantity == "log_score" and crps is not None:
        raise ValueError(f"{cs.name}: crps= is read only with quantity='crps'")
    series = cs.ls if crps is None else crps
    for m in (model, baseline):
        if m not in series or np.shape(series[m]) != cs.channel.shape:
            raise ValueError(f"{cs.name}: {m}'s per-epoch {quantity} is not on the class score's {cs.channel.size} "
                             f"epochs")  # fmt: skip
    if quantity == "crps":
        assert cs.stats is not None  # missing_reason passed
        defined = int((np.isfinite(series[model]) & np.isfinite(series[baseline])).sum())
        if defined != int(cs.stats.n_crps.sum()):
            raise ValueError(f"{cs.name}: the per-epoch CRPS is defined on {defined} epochs, not the class score's "
                             f"{int(cs.stats.n_crps.sum())} n_crps records (em.CRPS_RULE)")  # fmt: skip
        if not defined:
            raise ValueError(f"{cs.name}: {NO_CRPS}")
    return _paired(cs, model, baseline, quantity, series, {} if cache is None else cache)


def pair_replicates(
    cs: s40.ClassScore, a: str, b: str, *, cache: Weights | None = None
) -> tuple[float, FloatArray, int]:
    """(theta-hat, its B = 2 000 replicates, K) of LS(a) - LS(b) on the class score, from `paired`."""
    pr = paired(cs, a, b, "log_score", cache)
    return pr.theta, pr.reps, pr.k


# ------------------------------------------------------------------------------------------------ the readings
def _comparison(arm: s43.Arm, b: str, quantity: str, bound: float | None, cache: Weights) -> dict[str, Any]:
    """quantity(IW) - quantity(b) on the class's epochs, with its 95 % interval; read against `bound` (its p, whether
    it holds, whether it falsifies) unless None."""
    q = {"log_score": "LS", "crps": "CRPS"}[quantity]
    rec: dict[str, Any] = {"statistic": f"{q}(IW) - {q}({b})", "level": BOUND_LEVEL, "n_boot": N_BOOT, "seed": SEED}
    if b in s40.MODEL_LABELS:
        rec["label"] = s40.MODEL_LABELS[b]  # B6 is labelled "idealised" wherever it appears
    if bound is not None:
        rec["bound"] = bound
    reason = missing_reason(arm.cs, "IW", b)
    if reason is not None:
        rec.update(theta=None, interval=None, reason=reason)
        if bound is not None:
            rec.update(p=1.0, holds=False, falsifies=False)
        return rec
    crps = None
    if quantity == "crps":  # em.CRPS_RULE: the records it runs over, and those left out, beside
        st = arm.cs.stats
        assert st is not None  # missing_reason passed
        rec.update(epochs=int(st.n_crps.sum()), epochs_crps_undefined=int((st.n - st.n_crps).sum()))
        if not rec["epochs"]:
            rec.update(theta=None, interval=None, reason=NO_CRPS)
            return rec
        crps = {m: arm.series(m, "crps") for m in ("IW", b)}
    pr = paired(arm.cs, "IW", b, quantity, cache, crps=crps)
    beside = {"decides": "nothing", "docs15": REFS["k"], "realizations_without_data": pr.without_data}
    rec.update(theta=pr.theta, k=pr.k, tau_int_s=pr.tau_int_s, block_windows=pr.block_windows, beside=beside)
    if pr.k < 2:  # the record holds None, not interval()'s NaN ends, as H3.3 and C4 record that case
        rec.update(interval=None, reason=f"K = {pr.k}: the scored epochs lie in {pr.k} realization(s), "
                                         f"{pr.without_data} of the design's realizations without data "
                                         f"({REFS['k_one']})")  # fmt: skip
        if bound is not None:
            rec.update(p=1.0, holds=False, falsifies=False)
        return rec
    iv = interval(pr.theta, pr.reps, pr.k, BOUND_LEVEL, pr.empty)
    rec["interval"] = asdict(iv)
    beside["empty"] = {"docs15": REFS["empty"], "left_out": iv.left_out, "item5_p": iv.item5_p}
    if bound is not None:
        rec.update(p=p_below(iv, bound), holds=bool(iv.hi < bound), falsifies=bool(iv.lo > bound))
    return rec


def read_class(arm: s43.Arm, name: str) -> dict[str, Any]:
    """An assessed class read by H3.2's rule (module docstring): its five deciding comparisons, whether it holds (all
    five), whether it falsifies (any), its p (the maximum), read by every_needed, and B6 and CRPS beside."""
    bound = bound_of(name)
    cache: Weights = {}
    comps: dict[str, dict[str, Any]] = {}
    for b in DEPLOYABLE:
        rec = _comparison(arm, b, "log_score", bound, cache)
        if name in NOISE_LIKE:
            lo = None if rec["interval"] is None else rec["interval"]["lo"]
            rec["worse_within_the_margin"] = bool(lo is not None and 0.0 < lo <= NI_MARGIN)
        comps[b] = rec
    parts = [Component(f"{name}: IW against {b}", r["p"], r["holds"], r["falsifies"]) for b, r in comps.items()]
    holds, falsifies, p = every_needed(parts, "any")  # all five needed: one not assessed is refused, never dropped
    b6 = {m: {**_comparison(arm, m, "log_score", bound, cache), "decides": "nothing"} for m in BESIDE_MODELS}
    crps = {b: {**_comparison(arm, b, "crps", None, cache), "decides": "nothing"} for b in s40.BASELINES}
    cs = arm.cs
    return {"label": LABEL, "kind": _kind(name), "bound": bound, "cells": list(cs.cells), "units": list(cs.units),
            "comparisons": comps, "holds": holds, "falsifies": falsifies, "p": p, "b6": b6, "crps": crps}  # fmt: skip


def read_control(arm: s43.Arm) -> dict[str, Any]:
    """A control (the chirp, the 0.1 Hz cell) beside: LS(IW) - LS(Bk) against every baseline, with no rule."""
    cache: Weights = {}
    return {"label": LABEL, "decides": "nothing", "cells": list(arm.cs.cells), "units": list(arm.cs.units),
            "comparisons": {b: _comparison(arm, b, "log_score", None, cache) for b in s40.BASELINES}}  # fmt: skip


def _flagged(classes: Mapping[str, Mapping[str, Any]], b6: Mapping[str, Mapping[str, Any]],
             crps: Mapping[str, Mapping[str, Mapping[str, Any]]],
             controls: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:  # fmt: skip
    """Every interval whose guard fired, every one whose replicates have no spread, and those with empty ones."""
    guard: list[str] = []
    flat: list[str] = []
    gone: list[str] = []

    def see(where: str, rec: Mapping[str, Any]) -> None:
        iv = rec.get("interval")
        if iv is None:
            return
        if iv["guard"]:
            guard.append(f"{where}: {rec['statistic']}")
        if iv["no_spread"]:
            flat.append(f"{where}: {rec['statistic']}")
        if iv["left_out"]:
            gone.append(f"{where}: {rec['statistic']}: {iv['left_out']} empty replicates left out")

    for c, rec in classes.items():
        if rec["assessed"]:
            for r in (*rec["comparisons"].values(), b6[c], *crps[c].values()):
                see(c, r)
    for c, rec in controls.items():
        for r in rec["comparisons"].values():
            see(c, r)
    return {"decides": "nothing", "docs15": REFS["interval"], "guard_fired": guard, "no_spread": flat,
            "empty_left_out": {"docs15": REFS["empty"], "intervals": gone}}  # fmt: skip


def reading(
    arms: Mapping[str, s43.Arm],
    not_assessed: Mapping[str, str],
    *,
    controls: Mapping[str, s43.Arm] | None = None,
    controls_absent: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """H3.2 from the assessed classes' scores (`arms`) and every other H3 class's reason for not being assessed
    (module docstring): (rule_holds, falsified, p), each class's reading, its component, and the readings beside."""
    named = set(arms) | set(not_assessed)
    unknown = sorted(named - set(H3_CLASSES))
    if unknown:
        raise ValueError(f"{unknown}: not an H3 class {H3_CLASSES}")
    both, neither = sorted(set(arms) & set(not_assessed)), [c for c in H3_CLASSES if c not in named]
    if both:
        raise ValueError(f"{both}: both scored and not assessed")
    if neither:
        raise ValueError(f"{neither}: neither scored nor not assessed with a reason")
    classes: dict[str, dict[str, Any]] = {}
    b6: dict[str, dict[str, Any]] = {}
    crps: dict[str, dict[str, Any]] = {}
    parts: list[Component] = []
    for c in H3_CLASSES:
        if c in arms:
            rec = read_class(arms[c], c)
            b6[c], crps[c] = rec.pop("b6")["B6"], rec.pop("crps")
            classes[c] = {"assessed": True, **rec}
            parts.append(Component(c, rec["p"], rec["holds"], rec["falsifies"]))
        else:
            classes[c] = {"assessed": False, "reason": str(not_assessed[c]), "kind": _kind(c), "bound": bound_of(c)}
    every, falsified, p = every_assessed(parts, "any")
    structured = [c for c in STRUCTURED if c in arms]
    met = "noise" in arms and bool(structured)
    ctl = {n: read_control(a) for n, a in (controls or {}).items()}
    worse = {c: [b for b, r in rec["comparisons"].items() if r.get("worse_within_the_margin")]
             for c, rec in classes.items() if rec["assessed"] and c in NOISE_LIKE}  # fmt: skip
    beside = {
        "decides": "nothing",
        "b6": {"decides": "nothing", "docs15": REFS["b6"], "label": s40.MODEL_LABELS["B6"], "classes": b6},
        "crps": {"decides": "nothing", "docs15": REFS["crps"], "classes": crps, "undefined_rule": em.CRPS_RULE,
                 "crps_undefined": {c: em.crps_undefined(a.stats, cell=a.cell_of_row.tolist())
                                    if a.stats is not None else [] for c, a in arms.items()},
                 "undefined_docs15": REFS["crps_undefined"]},
        "worse_within_the_margin": {"decides": "nothing", "docs15": REFS["worse"],
                                    "classes": {c: v for c, v in worse.items() if v}},
        "controls": {"decides": "nothing", "docs15": REFS["controls"], "controls": ctl,
                     "absent": dict(controls_absent or {})},
        "intervals": _flagged(classes, b6, crps, ctl),
    }  # fmt: skip
    return {
        "label": LABEL, "hypothesis": "H3.2", "model_labels": dict(s40.MODEL_LABELS), "rule": REFS["rule"],
        "falsification": REFS["falsified"],
        "rule_holds": bool(every and met), "falsified": bool(falsified), "p": float(p), "every_assessed_holds": every,
        "support_condition": {"noise_assessed": "noise" in arms, "structured_assessed": structured, "met": met,
                              "docs15": REFS["support"]},
        "components": {c.name: {"p": c.p, "holds": c.holds, "falsifies": c.falsifies} for c in parts},
        "classes": classes, "beside": beside,
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------ on the run
RECORD_KEYS = ("assessed", "passing", "reason")  # s40.assess's record, shared by the set B scorers (extra keys allowed)


def _check_record(run: er.E4Run, c: str, rec: Any, removed: str | None) -> list[str]:
    """One class's assessment checked (`cells_of`): its passing cells, [] when not assessed. `removed` is the
    class's reason when the frozen manifest removed it."""
    if not isinstance(rec, Mapping) or not set(RECORD_KEYS) <= set(rec):
        raise TypeError(f"{c}: an assessment is s40.assess's record {RECORD_KEYS} (extra keys allowed), got {rec!r}")
    flag, passing, reason = rec["assessed"], rec["passing"], rec["reason"]
    if not isinstance(flag, bool):
        raise TypeError(f"{c}: 'assessed' is {flag!r}, not a bool")
    if isinstance(passing, str) or not isinstance(passing, Sequence) or not all(isinstance(k, str) for k in passing):
        raise TypeError(f"{c}: 'passing' is {passing!r}, not a list of cell keys")
    if not flag:
        if passing:
            raise ValueError(f"{c}: not assessed, yet the cells {list(passing)} pass")
        if not (isinstance(reason, str) and reason):
            raise ValueError(f"{c}: not assessed, with no reason ({reason!r})")
        return []
    if removed is not None:
        raise ValueError(f"{c}: assessed, but removed before the freeze ({removed})")
    if not passing:
        raise ValueError(f"{c}: assessed with no passing cell")
    twice = sorted({k for k in passing if list(passing).count(k) > 1})
    if twice:
        raise ValueError(f"{c}: the passing cells {twice} are listed more than once")
    block, families = SETB_CLASSES[c]
    for key in passing:
        cell = run.cells.get(key)
        fams = set() if cell is None else {run.units[n].family for n in cell.units}
        if cell is None or cell.block != block or cell.mode != "A" or not fams or not fams <= set(families):
            raise ValueError(f"{c}: {key} is not a cell of the class (block {block}, families {families}, mode A)")
        if not cell.truth_kept:
            raise ValueError(f"{c}: {key} passes, but its truth is not kept")
    return list(passing)


def cells_of(
    run: er.E4Run, frozen: Frozen, assessed: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Each assessed class's passing cells and every other class's reason, checked before any unit is scored.
    `assessed` maps each frozen class to s40.assess's record ("assessed", "passing", "reason"; extra keys allowed).
    Refused: a run that is not set B's, a `frozen` that is not a Frozen, a name that is not an H3 class, a frozen class
    with no assessment, a control neither frozen nor removed, a record not of that form, not assessed with passing cells
    or no reason, assessed with no passing cell, a passing cell listed twice, not the class's own or whose truth is not
    kept, and a removed class called assessed."""
    if run.spec.get("config_set") != "B":
        raise er.RunRefused(f"run {run.run_id}: configuration set {run.spec.get('config_set')!r}, not set B's")
    if not isinstance(frozen, Frozen):
        raise TypeError(f"frozen must be review._setb_frozen.Frozen (read_frozen), not {type(frozen).__name__}")
    if not isinstance(assessed, Mapping):
        raise TypeError(f"assessed maps each H3 class to s40.assess's record, got {type(assessed).__name__}")
    unknown = sorted(str(c) for c in assessed if c not in H3_CLASSES)
    if unknown:
        raise ValueError(f"{unknown}: not an H3 class {H3_CLASSES}")
    for n in SETB_CONTROLS:
        if n not in frozen.absent and n not in frozen.controls:
            raise ValueError(f"{n}: neither a frozen control nor removed before the freeze")
    cells: dict[str, list[str]] = {}
    reasons: dict[str, str] = {}
    for c in H3_CLASSES:
        rec = assessed.get(c)
        if c in frozen.absent:
            if rec is not None:
                _check_record(run, c, rec, frozen.absent[c])
            reasons[c] = frozen.absent[c]
            continue
        if c not in frozen.classes:
            raise ValueError(f"{c}: neither a frozen class nor removed before the freeze")
        if rec is None:
            raise ValueError(f"{c}: a frozen class with no assessment")
        passing = _check_record(run, c, rec, None)
        if passing:
            cells[c] = passing
        else:
            reasons[c] = str(rec["reason"])
    return cells, reasons


def _controls(run: er.E4Run, frozen: Frozen) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Each control's truth-kept cells (as s40.g4 scores its controls), and every other control's reason; the
    controls are checked against the freeze by `cells_of`."""
    kept: dict[str, list[str]] = {}
    absent: dict[str, str] = {}
    for n in SETB_CONTROLS:
        if n in frozen.absent:
            absent[n] = frozen.absent[n]
            continue
        found = s40.class_cells(run, n)
        keys = [c.key for c in found if c.truth_kept]
        if not found:
            absent[n] = "no cell in the run"
        elif not keys:
            absent[n] = "truth lost in every cell (R-P3-2)"
        else:
            kept[n] = keys
    return kept, absent


def _realizations(run: er.E4Run, cells: Sequence[str]) -> list[int]:
    return sorted({run.units[n].realization for k in cells for n in run.cells[k].units})


def _score(run: er.E4Run, name: str, cfg: IWConfig, cells: Sequence[str], c_i: float,
           windows: Mapping[str, s40.UnitWindows] | None, progress: Callable[[str], None] | None,
           models: Sequence[str] = em.MODELS) -> s43.Arm:  # fmt: skip
    return s43.score_arm(run, name, cfg, cells, realizations=_realizations(run, cells), c_i=c_i, windows=windows,
                         models=models, progress=progress)  # fmt: skip


def _b6_epochs(run: er.E4Run, arm: s43.Arm, cells: Sequence[str], c_i: float,
               windows: Mapping[str, s40.UnitWindows] | None,
               progress: Callable[[str], None] | None) -> dict[str, Any]:  # fmt: skip
    """The epochs B6 removes from a class's deciding comparisons (module docstring): the class scored again on the
    models present less B6, its scored epochs less H3.2's. Beside, deciding nothing."""
    st = arm.cs.stats
    scored = 0 if st is None else int(st.n.sum())
    rec: dict[str, Any] = {"decides": "nothing", "docs15": REFS["b6_epochs"], "scored_epochs": scored}
    if st is None or "B6" not in st.models:
        return {**rec, "without_b6": scored, "removed": 0, "reason": "B6 is not among the models present"}
    alt = _score(run, arm.name, arm.cfg, cells, c_i, windows, progress, models=[m for m in st.models if m != "B6"])
    without = 0 if alt.cs.stats is None else int(alt.cs.stats.n.sum())
    if without < scored:
        raise RuntimeError(f"{arm.name}: {without} epochs scored without B6, fewer than the {scored} with it")
    return {**rec, "without_b6": without, "removed": without - scored}


def h32(
    run: er.E4Run,
    frozen: Frozen,
    assessed: Mapping[str, Mapping[str, Any]],
    *,
    c_i: float | None = None,
    b1_fit: Mapping[str, Any] | None = None,
    windows: Mapping[str, s40.UnitWindows] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """H3.2 on set B's run (module docstring). `c_i` is B1's constant (fitted on the run's clean twins 1-5 when None),
    `b1_fit` the fit's record when it is given (s45's); a non-finite one leaves B1 out of the models present.
    `windows` reuses the units' IW windows at frozen.iw (the assessment's; without them each scoring computes its own,
    the class's scoring without B6 included)."""
    cells, reasons = cells_of(run, frozen, assessed)
    kept, absent = _controls(run, frozen)
    if c_i is None:
        c_i, fit = em.fit_b1_constant(run)
    else:
        fit = {"source": "given", **(b1_fit or {})}
    b1 = b1_record(c_i, fit)
    cfg = frozen.iw
    arms = {c: _score(run, c, cfg, cs, c_i, windows, progress) for c, cs in cells.items()}
    controls = {n: _score(run, n, cfg, keys, c_i, windows, progress) for n, keys in kept.items()}
    out = reading(arms, reasons, controls=controls, controls_absent=absent)
    out["beside"]["b6"]["epochs_removed"] = {c: _b6_epochs(run, arms[c], cells[c], c_i, windows, progress)
                                             for c in arms}  # fmt: skip
    for c in arms:
        out["classes"][c]["realizations"] = _realizations(run, cells[c])
    for n in controls:
        out["beside"]["controls"]["controls"][n]["realizations"] = _realizations(run, controls[n].cs.cells)
    return {**out, "configuration": em.config_json(cfg), "b1": b1, "n_boot": N_BOOT, "seed": SEED,
            "level": BOUND_LEVEL}  # fmt: skip
