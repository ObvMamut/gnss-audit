"""C4 on set B: IW against the discriminator-only estimator, and what C4 may say. Nothing here opens a file.

**The comparison** (`reading`, `c4`): each assessed structured class (CW, swept CW, slow, pulsed CW) is scored by s44's
unit loop on its passing cells, every realization, at the frozen IW configuration with B1 at set B's constant, on H3.2's
epochs where disc_only is valid (`pair_on`). IW is superior when the 95 % upper end of LS(IW) - LS(disc_only) is below
0, H3.2's rule, on _setb_h3_score.paired's crossed bootstrap (B = 2 000, seed 20261104) and _setb_stats.interval. The
comparison is secondary, outside the Holm family, and never falsifies: each class's p (`p_below` at 0, unadjusted)
decides C4's wording only; a non-finite replicate, a missing prediction or K below 2 gives p = 1. Over the classes,
`superior_in_every_assessed` is _setb_decide.every_assessed's rule, False with none assessed. CRPS is beside.

**The wording** (`wording`, after review._setb_h3_score.h32 and `c4`): H3.2 supported and IW superior in every assessed
structured class, "the witness is needed"; H3.2 supported otherwise, "loop-aware estimation"; otherwise "no gain
attributed", each class's comparison a finding at its unadjusted p. H3.2 and C4 must assess the same structured classes.
The text carries C4's framing from G4 (a pass: as written; a fail: an identifiability finding with the blind cell's
phi / phi_pred), both G4 verdicts, the margin's coverage-equivalent, Lambda where E5-cal kept it, and C4's scope.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, NoReturn

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, stats

from gnssaudit.eval import scores
from gnssaudit.eval.ghost_scoring import window_of
from gnssaudit.experiments import e4
from gnssaudit.uq.iw import IWConfig
from review import _e4_models as em
from review import _e4_run as er
from review import _setb_frozen as fz
from review import _setb_h3_score as h3s
from review import s40_e4_cal as s40
from review import s44_e4_attribution as s44
from review._setb_decide import Component, every_assessed
from review._setb_stats import BOUND_LEVEL, N_BOOT, SEED, Interval, interval, p_below

FloatArray = NDArray[np.float64]

LABEL = e4.LABEL  # on every result
STRUCTURED = h3s.STRUCTURED  # the CW, the swept CW, the slow class and the pulsed CW
SUPERIOR = h3s.SUPERIOR  # 0: H3.2's superiority bound
DISC = s44.DISC  # "disc_only"
SLOT = s44.SLOT  # "B1": the slot disc_only takes in s44.pair_score's ClassScore
DECIDES = "C4's wording only"
FAMILY = "outside Holm"
NEEDED = "the witness is needed"
LOOP_AWARE = "loop-aware estimation"
NO_GAIN = "no gain attributed"
# What `wording` reads of H3.2's record (review._setb_h3_score.h32): which hypothesis it is; its rule_holds (which
# already includes H3.2's support condition) and falsified; and support_condition's structured_assessed, H3.2's
# structured classes assessed, which must be C4's.
H32_KEYS = ("hypothesis", "rule_holds", "falsified", "support_condition")
SCOPE = "additive, digitally injected interference without phase dynamics; one receiver, one front end, one recording"
SCOPE_DETAIL = "GNSS-SDR v0.0.22, mode A, FGI JT2023"
G4_K = len(s40.G4_REALIZATIONS)  # K = 11, G4's realizations 11-21
C4 = "docs/15 section 2.5, C4's scope and the comparison that attributes it"
REFS = {
    "comparison": f"{C4}, On set B: IW against the discriminator-only estimator in each assessed structured class, by "
                  "H3.2's superiority rule (the 95 % upper end of LS(IW) - LS(disc_only) below 0), on H3.2's epochs",
    "wording": f"{C4}, What C4 may say: 'the witness is needed' only if IW is superior to the discriminator-only "
               "estimator in every assessed structured class; otherwise 'loop-aware estimation', the witness's part "
               "not shown (completed by section 4.5 item 37)",
    "item37": "docs/15 section 4.5 item 37, C4 attributes a gain only where H3.2 shows one: both attributions need "
              "H3.2 supported by its own rule; without it C4 attributes no gain, reports IW against the "
              "discriminator-only estimator in each class as a finding with its unadjusted p, and states that a gain "
              "over the deployable baselines is not shown; corrected 10 Nov 2026: with no structured class assessed, "
              "H3.2 cannot be supported, so C4 attributes no gain",
    "nothing_assessed": "docs/15 section 4.5 item 37, corrected 10 Nov 2026: with no structured class assessed, H3.2 "
                        "cannot be supported (section 2.5, What must be assessed), so C4 attributes no gain; section "
                        "2.9's N-7 reading for that case is superseded on set B",
    "h32_epochs_lost": f"{C4}, On set B: on H3.2's epochs (the controller's ruling of 9 Nov 2026 on the review of set "
                       "B's Task 14, m-3: s40's class-score epochs of IW and the baselines, with disc_only valid); "
                       "H3.2's scored epochs where disc_only has no valid prediction",
    "windows": "docs/15 section 2.5, C4's scope, the discriminator-only estimator: s44's Welch segment counts of the "
               "class's disc_only windows (s44.segment_counts)",
    "disc_only_better": f"{C4} (C4 has no falsification) and section 4.5 item 37 (the comparison reported as a "
                        "finding): the 95 % lower end of LS(IW) - LS(disc_only) above 0",
    "realizations_without_data": "docs/15 section 4.4 and section 4.5 item 45: K counts the realizations holding a "
                                 "scored epoch (Task 12's draw, review._setb_h3_score.paired); the design's "
                                 "realizations without one are counted beside",
    "k_below_2": "docs/15 section 4.5 item 46: where K is below 2 no interval is formed; its ends are undefined, p = 1, "
                 "and it neither supports nor falsifies (IW is not superior); reported with its counts",
    "family": "docs/15 section 7.1, Outside the family: a pre-specified secondary comparison; its p is reported "
              "unadjusted and decides C4's wording only",
    "scope": f"{C4}, Scope",
    "constants": "docs/15 section 11 and section 2.5: s44's DISC_CONSTANTS at the frozen W (s40's "
                 "selection.chosen.window_s), recorded in s44's JSON under its top-level disc_only",
    "crps": "docs/15 section 2.5, H3.2, Minor 9: CRPS is reported beside for C4's comparison and decides nothing",
    "nonfinite": "docs/15 section 2.5 and section 4.5 item 5: a non-finite replicate or point gives p = 1",
    "empty": "docs/15 section 4.5 item 50: a replicate whose weights give no scored epoch any weight is 0/0, left out "
             "of the interval (its left_out), with item 5's reading as it stood (its item5_p, p = 1)",
    "framing": "docs/15 section 2.5, C4's framing (D24): a pass freezes C4 as written; a fail reframes it as an "
               "identifiability finding citing P5 and P7, with the blind cell's measured phi / phi_pred",
    "g4": "docs/15 section 5, How G4 is reported: both verdicts in one sentence; the deciding rule stated as chosen "
          "after a forecast showed it would pass; every non-inferiority verdict quotes its margin's "
          "coverage-equivalent",
    "g4_beside": "docs/15 section 5, How G4 is reported, Beside every verdict: the one-sided level at K = 11, s44's "
                 "t_calibration, and s44's disc_only and iw_noise_only under classes.<class>",
    "thresholds": "docs/15 section 5, What G4 changes here: C4's framing; no threshold of section 2",
    "lambda": "D17 (docs/15 section 12; R-P3-7): if Lambda is dropped, C4's method claims exclude it",
    "interval": "docs/15 section 4.4 (the guard, the Hall interval beside it) and section 4.5 item 23 (s* = 0)",
}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the frozen inputs
def _refuse(msg: str) -> NoReturn:
    raise fz.FrozenRefused(msg)


def _plain(x: Any) -> Any:
    """A pinned JSON value as plain dicts and lists (frozen.pinned holds read-only mappings)."""
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    return x


def _s44(frozen: fz.Frozen) -> Mapping[str, Any]:
    doc = frozen.pinned.get("s44")
    if not isinstance(doc, Mapping):
        _refuse("frozen.pinned holds no s44 JSON: C4 reads disc_only's constants and G4's beside readings from it")
    return doc


def check_frozen(frozen: fz.Frozen) -> None:
    """The G4 and Lambda entries C4 reads, held to their own verdicts (review._setb_frozen's FRAMING, CITATION and
    g4_sentence; c4_keeps_lambda the negation of lambda_dropped): FrozenRefused otherwise."""
    am, orig, dropped = frozen.g4_pass, frozen.g4_original_pass, frozen.lambda_dropped
    if not all(isinstance(v, bool) for v in (am, orig, dropped, frozen.c4_keeps_lambda)):
        _refuse(f"G4's verdicts ({am!r}, {orig!r}) and Lambda's entries ({dropped!r}, {frozen.c4_keeps_lambda!r}) are "
                "bools")  # fmt: skip
    if frozen.c4_framing != fz.FRAMING[am] or frozen.c4_citation != fz.CITATION[am]:
        _refuse(f"C4's framing {frozen.c4_framing!r} and citation {frozen.c4_citation!r} are not G4's "
                f"{'pass' if am else 'fail'}'s")  # fmt: skip
    if frozen.g4_sentence != fz.g4_sentence(am, orig):
        _refuse(f"g4_sentence {frozen.g4_sentence!r} is not both verdicts' sentence")
    if frozen.c4_keeps_lambda is dropped:
        _refuse(f"c4_keeps_lambda {frozen.c4_keeps_lambda} with lambda_dropped {dropped}: one is the other's negation")


def disc_record(frozen: fz.Frozen) -> dict[str, Any]:
    """disc_only's constants at the frozen W (s44.disc_constants; ValueError off s40's design grid), held to the pinned
    s44 JSON's top-level disc_only (FrozenRefused otherwise)."""
    w = frozen.iw.window_s
    m, kc = s44.disc_constants(w)
    pinned = _s44(frozen).get("disc_only")
    got = None if not isinstance(pinned, Mapping) else tuple(pinned.get(k) for k in ("window_s", "nperseg", "k_c"))
    if got != (w, m, kc):
        _refuse(f"the pinned s44 JSON's disc_only records (window_s, nperseg, k_c) = {got}, not {(w, m, kc)}, s44's "
                f"DISC_CONSTANTS at the frozen W")  # fmt: skip
    return {"key": DISC, "name": s44.DISC_LABEL, "window_s": w, "nperseg": m, "noverlap": m // 2, "k_c": kc,
            "f_c_hz": s44.disc_cutoff_hz(m, kc), "source": "review.s44_e4_attribution.DISC_CONSTANTS",
            "decides": "nothing", "docs15": REFS["constants"]}  # fmt: skip


def margin_equivalent(margin: float = s40.NI_MARGIN) -> dict[str, Any]:
    """G4's non-inferiority margin's coverage-equivalent: the r < 1 at which a N(0, r^2) predictive loses `margin`
    nats against N(0, 1) on N(0, 1) errors, ln r + (1 / r^2 - 1) / 2 = margin, and its 95 % interval's coverage
    2 Phi(z_0.975 r) - 1."""
    loss = optimize.root_scalar(lambda x: math.log(x) + (1.0 / x**2 - 1.0) / 2.0 - margin, bracket=(0.5, 0.999),
                                method="brentq", xtol=1e-15)  # fmt: skip
    r = float(loss.root)
    cover = float(2.0 * stats.norm.cdf(stats.norm.ppf(0.975) * r) - 1.0)
    return {"margin_nats": margin, "r": r, "coverage_95": cover,
            "sentence": f"G4's non-inferiority margin of {margin:g} nats admits a Gaussian predictive too narrow by "
                        f"r = {r:.3f}, whose 95 % interval covers {cover:.3f} of the errors in a white-noise class "
                        "(docs/12 section 1.3)."}  # fmt: skip


def _blind(frozen: fz.Frozen) -> str:
    b = frozen.blind_cell
    x = b.get("phi_over_phi_pred")
    return (f"phi / phi_pred = {x:.3g}" if b.get("computed") and x is not None
            else f"not computed: {b.get('absent') or 'no value'}")  # fmt: skip


def framing(frozen: fz.Frozen) -> dict[str, Any]:
    """C4's framing from G4 (module docstring), with what is reported beside every citation of G4."""
    doc = _s44(frozen)
    t_cal, classes = doc.get("t_calibration"), doc.get("classes")
    if not (isinstance(t_cal, Mapping) and isinstance(classes, Mapping)):
        _refuse("the pinned s44 JSON holds no t_calibration or classes")
    quoted: dict[str, Any] = {}
    for c, rec in classes.items():
        if not (isinstance(rec, Mapping) and DISC in rec and "iw_noise_only" in rec):
            _refuse(f"the pinned s44 JSON's classes.{c} holds no disc_only or iw_noise_only")
        quoted[str(c)] = {DISC: _plain(rec[DISC]), "iw_noise_only": _plain(rec["iw_noise_only"])}
    passed = frozen.g4_pass
    return {
        "decides": DECIDES, "framing": frozen.c4_framing, "g4_passes": passed, "g4_original_passes": frozen.g4_original_pass,
        "g4": frozen.g4_sentence, "citation": frozen.c4_citation,
        "blind_cell": None if passed else _plain(frozen.blind_cell), "margin": margin_equivalent(),
        "thresholds": "unchanged: G4 changes C4's framing only, no threshold of section 2 (the classes, the bound 0 "
                      "and the reading of this comparison are the same in either framing)",
        "beside_g4": {"decides": "nothing", "docs15": REFS["g4_beside"], "stated_level": 0.025, "k": G4_K,
                      "one_sided_level": s44.percentile_level(G4_K),
                      "reading": "the percentile intervals' one-sided level where realization variance dominates "
                                 "(s44.percentile_level)",
                      "t_calibration": _plain(t_cal), "classes": quoted},
        "docs15": {"framing": REFS["framing"], "g4": REFS["g4"], "thresholds": REFS["thresholds"]},
    }  # fmt: skip


def lambda_record(frozen: fz.Frozen) -> dict[str, Any]:
    """Whether C4's text keeps Lambda, from E5-cal's drop rule."""
    return {"decides": DECIDES, "dropped": frozen.lambda_dropped, "in_c4": frozen.c4_keeps_lambda,
            "reason": frozen.lambda_reason, "e5_mean": frozen.e5_mean, "docs15": REFS["lambda"],
            "statement": ("C4's method claims exclude E5-cal's dropped statistic" if frozen.lambda_dropped
                          else "C4's method claims keep Lambda")}  # fmt: skip


# ------------------------------------------------------------------------------------------------ one class
@dataclass(frozen=True, eq=False)
class PairScore:
    """A structured class's IW against disc_only on H3.2's epochs: s44.pair_score's ClassScore (IW in IW's slot,
    disc_only in B1's; its CRPS fields on the records where both models' CRPS is defined, em.CRPS_RULE), each
    model's per-epoch CRPS on its epochs (keys IW and B1, aligned with cs.channel, NaN where either's is undefined;
    empty without stats), H3.2's scored epochs the pair does not hold (disc_only invalid), and s44's Welch segment counts of
    the class's disc_only windows."""

    cs: s40.ClassScore
    crps: Mapping[str, FloatArray]
    h32_epochs_lost: int
    windows: Mapping[str, Any]


def _check_pair(pr: PairScore, name: str) -> None:
    cs = pr.cs
    if cs.name != name:
        raise ValueError(f"{name}: the pair score is {cs.name!r}'s, not this class's s44.pair_score")
    if cs.stats is not None and (cs.stats.models != ("IW", SLOT) or set(cs.ls) != {"IW", SLOT}):
        raise ValueError(f"{name}: models {cs.stats.models} are not s44.pair_score's form (IW in IW's slot, disc_only "
                         f"in {SLOT}'s)")  # fmt: skip
    if cs.stats is not None and pr.crps and (set(pr.crps) != {"IW", SLOT} or any(
            np.asarray(v).shape != cs.channel.shape for v in pr.crps.values())):  # fmt: skip
        raise ValueError(f"{name}: the CRPS series are not the pair's epochs ({cs.channel.size})")


def _interval(draw: h3s.Paired) -> Interval | None:
    """The 95 % interval on the paired draw, or None below K = 2, where none is formed: the record then holds interval
    None, disc_only_better None and `_finding`'s "not read" text, as H3.2 and H3.3 record the case (p and superior are
    the same either way). The draw's empty replicates (Paired.empty) are left out, and counted on the Interval."""
    return None if draw.k < 2 else interval(draw.theta, draw.reps, draw.k, BOUND_LEVEL, draw.empty)


def _k_below_2(draw: h3s.Paired) -> str:
    return (f"K = {draw.k}: the scored epochs lie in {draw.k} realization(s), {draw.without_data} of the design's "
            "realizations without data, and no interval is formed below K = 2 (docs/15 section 4.5 item 46)")  # fmt: skip


def compare(pr: PairScore, name: str) -> dict[str, Any]:
    """One assessed structured class: LS(IW) - LS(disc_only) with its 95 % interval, its p at 0 (unadjusted) and
    whether IW is superior; beside, deciding nothing, H3.2's epochs lost, s44's segment counts, whether disc_only is
    significantly better, and CRPS."""
    _check_pair(pr, name)
    cs = pr.cs
    beside: dict[str, Any] = {
        "decides": "nothing", "h32_epochs_lost": int(pr.h32_epochs_lost), "windows": _plain(pr.windows),
        "disc_only_better": None, "realizations_without_data": None,
        "docs15": {k: REFS[k] for k in ("h32_epochs_lost", "windows", "disc_only_better", "realizations_without_data")},
    }  # fmt: skip
    rec: dict[str, Any] = {
        "assessed": True, "statistic": "LS(IW) - LS(disc_only)", "bound": SUPERIOR, "level": BOUND_LEVEL,
        "n_boot": N_BOOT, "seed": SEED, "cells": list(cs.cells), "units": list(cs.units), "beside": beside,
    }  # fmt: skip
    reason = h3s.missing_reason(cs, "IW", SLOT)
    if reason is not None:
        rec.update(theta=None, k=None, interval=None, p=1.0, superior=False, crps=None,
                   reason=f"{reason} ({SLOT}'s slot holds disc_only)",
                   missing={m: cs.missing[m] for m in ("IW", SLOT) if m in cs.missing})  # fmt: skip
        return rec
    cache: h3s.Weights = {}
    ls = h3s.paired(cs, "IW", SLOT, "log_score", cache)  # pair_replicates' draw, with its K, tau and L
    beside["realizations_without_data"] = ls.without_data
    rec.update(theta=ls.theta, k=ls.k, tau_int_s=ls.tau_int_s, block_windows=ls.block_windows)
    iv = _interval(ls)
    if iv is None:
        rec.update(interval=None, p=1.0, superior=False, reason=_k_below_2(ls))
    else:
        rec.update(interval=asdict(iv), p=p_below(iv, SUPERIOR), superior=bool(iv.hi < SUPERIOR))
        beside["disc_only_better"] = bool(iv.lo > SUPERIOR)
    crps: dict[str, Any] | None = None
    if pr.crps:
        assert cs.stats is not None  # missing_reason passed
        crps = {"decides": "nothing", "docs15": REFS["crps"], "statistic": "CRPS(IW) - CRPS(disc_only)",
                "undefined_rule": em.CRPS_RULE, "epochs": int(cs.stats.n_crps.sum()),
                "epochs_crps_undefined": int((cs.stats.n - cs.stats.n_crps).sum()),
                "crps_undefined": {m: int(cs.stats.crps_undefined[i].sum()) for i, m in
                                   ((0, "IW"), (1, "disc_only"))}}  # fmt: skip
        if not crps["epochs"]:
            crps.update(theta=None, interval=None, reason=h3s.NO_CRPS)
        else:
            c = h3s.paired(cs, "IW", SLOT, "crps", cache, crps=pr.crps)
            civ = _interval(c)
            crps.update(theta=c.theta, k=c.k, tau_int_s=c.tau_int_s, block_windows=c.block_windows,
                        realizations_without_data=c.without_data, interval=None if civ is None else asdict(civ))  # fmt: skip
            if civ is None:
                crps["reason"] = _k_below_2(c)
    rec["crps"] = crps
    return rec


# ------------------------------------------------------------------------------------------------ the reading
def _flagged(comparisons: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Every interval whose guard fired, every one whose replicates have no spread, and every one with empty
    replicates left out."""
    guard: list[str] = []
    flat: list[str] = []
    gone: list[str] = []
    for c, rec in comparisons.items():
        for r in (rec, rec.get("crps")) if rec["assessed"] else ():
            if not (isinstance(r, Mapping) and isinstance(r.get("interval"), Mapping)):
                continue
            if r["interval"]["guard"]:
                guard.append(f"{c}: {r['statistic']}")
            if r["interval"]["no_spread"]:
                flat.append(f"{c}: {r['statistic']}")
            if r["interval"]["left_out"]:
                gone.append(f"{c}: {r['statistic']}: {r['interval']['left_out']} empty replicates left out")
    return {"decides": "nothing", "docs15": REFS["interval"], "guard_fired": guard, "no_spread": flat,
            "empty_left_out": {"docs15": REFS["empty"], "intervals": gone}}  # fmt: skip


def reading(pairs: Mapping[str, PairScore], not_assessed: Mapping[str, str], frozen: fz.Frozen) -> dict[str, Any]:
    """C4's comparison from the assessed structured classes' pair scores and every other structured class's reason
    for not being assessed (module docstring): per class and over them, with its p, and no attribution (`wording`'s,
    which reads H3.2)."""
    check_frozen(frozen)
    disc = disc_record(frozen)
    named = set(pairs) | set(not_assessed)
    unknown = sorted(str(c) for c in named if c not in STRUCTURED)
    if unknown:
        raise ValueError(f"{unknown}: not a structured class {STRUCTURED} (C4 compares the structured classes only)")
    both = sorted(set(pairs) & set(not_assessed))
    if both:
        raise ValueError(f"{both}: both scored and not assessed")
    neither = [c for c in STRUCTURED if c not in named]
    if neither:
        raise ValueError(f"{neither}: neither scored nor not assessed with a reason")
    removed = sorted(c for c in pairs if c in frozen.absent)
    if removed:
        raise ValueError(f"{removed}: scored, but removed before the freeze")
    comparisons: dict[str, dict[str, Any]] = {}
    parts: list[Component] = []
    for c in STRUCTURED:
        if c in pairs:
            rec = compare(pairs[c], c)
            parts.append(Component(c, rec["p"], rec["superior"], False))  # C4 has no falsification
        else:
            rec = {"assessed": False, "reason": str(not_assessed[c])}
        comparisons[c] = rec
    every, _, p = every_assessed(parts, "any")
    return {
        "label": LABEL, "comparison": REFS["comparison"], "decides": DECIDES, "family": FAMILY, "adjustment": "none",
        "p": float(p), "superior_in_every_assessed": bool(every), "assessed": [c.name for c in parts],
        "comparisons": comparisons, "disc_only": disc,
        "beside": {"decides": "nothing", "docs15": REFS["interval"], "intervals": _flagged(comparisons)},
        "docs15": REFS,
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------ the wording
def _h32_outcome(h32: Mapping[str, Any]) -> str:
    """H3.2's overall outcome from its record (H32_KEYS): supported (its rule holds), falsified, or inconclusive."""
    if not isinstance(h32, Mapping):
        raise TypeError(f"h32 is H3.2's record as review._setb_h3_score.h32 returns it, got {type(h32).__name__}")
    absent = [k for k in H32_KEYS if k not in h32]
    if absent:
        raise ValueError(f"H3.2's record holds no {absent} (H32_KEYS: {H32_KEYS})")
    if h32["hypothesis"] != "H3.2":
        raise ValueError(f"the record is {h32['hypothesis']!r}'s, not H3.2's")
    rule, falsified = h32["rule_holds"], h32["falsified"]
    if not (isinstance(rule, bool) and isinstance(falsified, bool)):
        raise TypeError(f"H3.2's rule_holds and falsified are bools, got {rule!r} and {falsified!r}")
    if rule and falsified:
        raise ValueError("H3.2's rule holds and it is falsified, both: H3.2's rules exclude it (review._setb_decide)")
    return "supported" if rule else "falsified" if falsified else "inconclusive"


def _h32_structured(h32: Mapping[str, Any]) -> list[str]:
    """H3.2's structured classes assessed, its record's support_condition.structured_assessed (a list of names)."""
    sc = h32["support_condition"]
    got = sc.get("structured_assessed") if isinstance(sc, Mapping) else None
    if not (isinstance(got, list) and all(isinstance(c, str) for c in got)):
        raise TypeError(f"H3.2's support_condition.structured_assessed is a list of class names, got {got!r}")
    return list(got)


def _check_comparison(comparison: Mapping[str, Any]) -> None:
    """C4's comparison as `reading` returns it, consistent with its own per-class records."""
    if not isinstance(comparison, Mapping) or comparison.get("label") != LABEL:
        raise ValueError(f"not C4's comparison: no label {LABEL!r}")
    for key in ("superior_in_every_assessed", "assessed", "comparisons"):
        if key not in comparison:
            raise ValueError(f"C4's comparison holds no {key!r}")
    assessed, comps = list(comparison["assessed"]), comparison["comparisons"]
    every = bool(assessed) and all(comps[c]["superior"] for c in assessed)
    if comparison["superior_in_every_assessed"] is not every:
        raise ValueError(f"superior_in_every_assessed {comparison['superior_in_every_assessed']!r} contradicts the "
                         f"comparisons of {assessed}")  # fmt: skip


def _finding(name: str, rec: Mapping[str, Any]) -> str:
    """One class's comparison as a finding, its p unadjusted."""
    iv = rec["interval"]
    if iv is None:
        return f"{name}, not read ({rec['reason']}), p = 1"
    out = (f"{name}, LS(IW) - LS(disc_only) = {rec['theta']:+.3g} with 95 % interval [{iv['lo']:+.3g}, "
           f"{iv['hi']:+.3g}], p = {rec['p']:.3g}")  # fmt: skip
    if rec["superior"]:
        out += ", IW superior"
    if rec["beside"]["disc_only_better"]:
        out += ", the discriminator-only estimator better (its 95 % lower end above 0, deciding nothing)"
    return out


def _text(frozen: fz.Frozen, says: str, comparison: Mapping[str, Any], outcome: str) -> str:
    """C4's text: its framing, its scope, what it says, Lambda where kept, G4's sentence and the margin's."""
    if frozen.g4_pass:
        head = "C4, as written,"
    else:
        head = ("C4, reframed as an identifiability finding citing P5 and P7 as docs/14 states them at the freeze, "
                f"with the blind cell's measured phi / phi_pred ({_blind(frozen)}),")  # fmt: skip
    assessed, comps = list(comparison["assessed"]), comparison["comparisons"]
    if says == NEEDED:
        claim = (f"{NEEDED}, as H3.2 shows a gain over the deployable baselines and IW is superior to the "
                 f"discriminator-only estimator in every assessed structured class ({', '.join(assessed)})")  # fmt: skip
    elif not assessed:
        claim = ("no gain is attributed, as no structured class is assessed: H3.2 cannot be supported then (docs/15 "
                 "section 2.5, What must be assessed), so a gain over the deployable baselines is not shown (section "
                 "4.5 item 37, as corrected 10 Nov 2026)")  # fmt: skip
    elif says == LOOP_AWARE:
        short = [c for c in assessed if not comps[c]["superior"]]
        claim = (f"the gain H3.2 shows over the deployable baselines is attributed to {LOOP_AWARE}, and the witness's "
                 f"part is not shown, as IW is not shown superior to the discriminator-only estimator in "
                 f"{', '.join(short)}")  # fmt: skip
    else:
        claim = (f"no gain is attributed, as a gain over the deployable baselines is not shown (H3.2 {outcome}); IW "
                 "against the discriminator-only estimator in each assessed structured class is reported as a "
                 f"finding, its p unadjusted: {'; '.join(_finding(c, comps[c]) for c in assessed)}")  # fmt: skip
    lam = " Its method claims keep the circularity statistic Lambda (D17)." if frozen.c4_keeps_lambda else ""
    return f"{head} for {SCOPE} ({SCOPE_DETAIL}): {claim}.{lam} {frozen.g4_sentence} {margin_equivalent()['sentence']}"


def wording(comparison: Mapping[str, Any], frozen: fz.Frozen, h32: Mapping[str, Any]) -> dict[str, Any]:
    """What C4 says (module docstring) from `reading`'s or `c4`'s comparison, the frozen G4 and Lambda entries, and
    H3.2's record as review._setb_h3_score.h32 returns it, of which it reads H32_KEYS only. ValueError when the record
    is not H3.2's, its rule holds while it is falsified, or its assessed structured classes are not C4's. Returns `says`
    (NEEDED, LOOP_AWARE or NO_GAIN), `witness` ("needed" or "not shown"), `text`, and what was read of H3.2."""
    check_frozen(frozen)
    _check_comparison(comparison)
    outcome = _h32_outcome(h32)
    structured = _h32_structured(h32)
    assessed = list(comparison["assessed"])
    if structured != assessed:
        raise ValueError(f"H3.2 assessed the structured classes {structured}, C4 compared {assessed}: every assessed "
                         "structured class is one set for both, so the two records disagree")  # fmt: skip
    if not assessed:
        if outcome == "supported":
            raise ValueError("H3.2 supported with no structured class assessed for C4: H3.2's support needs a "
                             "structured class assessed, and C4's are H3.2's; the two records disagree")  # fmt: skip
        says = NO_GAIN  # with no structured class assessed, H3.2 cannot be supported
    elif outcome != "supported":
        says = NO_GAIN
    else:
        says = NEEDED if comparison["superior_in_every_assessed"] else LOOP_AWARE
    return {
        "label": LABEL, "decides": DECIDES, "says": says, "witness": "needed" if says == NEEDED else "not shown",
        "h32": {"outcome": outcome, "docs15": REFS["item37"],
                "read": {**{k: h32[k] for k in H32_KEYS if k != "support_condition"}, "structured_assessed": structured}},
        "scope": SCOPE, "scope_detail": SCOPE_DETAIL, "text": _text(frozen, says, comparison, outcome),
        "framing": framing(frozen), "lambda": lambda_record(frozen),
        "docs15": {"wording": REFS["wording"], "item37": REFS["item37"], "nothing_assessed": REFS["nothing_assessed"],
                   "scope": REFS["scope"]},
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------ on the run
def _crps_series(
    at: s44.Attribution, keep: Sequence[NDArray[np.bool_]], cs: s40.ClassScore
) -> tuple[dict[str, FloatArray], s40.ClassScore]:
    """IW's and disc_only's per-epoch CRPS on the epochs s40.class_score scored for disc_only's slot (`pair_on`'s
    epochs, `keep` per unit), in its order, NaN where either's CRPS is undefined (em.CRPS_RULE); each model's
    per-epoch log score on them is checked against the pair score's. With them, the pair score: s44.pair_score joins
    each slot's CRPS sums, and each slot's runs over its own records where every model's CRPS is defined, so where the
    two slots' records differ the pair's CRPS sums, n_crps and crps_undefined are rebuilt from the per-epoch CRPS on
    the records where both models' are defined. Its log score, epochs and rows are s44.pair_score's, unchanged
    (checked)."""
    slot = at.slots[DISC]
    if cs.stats is None or slot.stats is None:
        return {}, cs
    present = slot.stats.models
    crps: dict[str, list[FloatArray]] = {"IW": [], SLOT: []}
    undefined: dict[str, list[NDArray[np.bool_]]] = {"IW": [], SLOT: []}
    ls: dict[str, list[FloatArray]] = {"IW": [], SLOT: []}
    rows: list[NDArray[np.int64]] = []
    offset = 0
    for it, (_, preds) in zip(at.items, s44._slot_items(at.items, DISC, keep), strict=True):
        sc = em.score(it.inputs, {m: preds[m] for m in present}, window_s=at.cfg.window_s)
        inp = it.inputs
        local = {(int(p), int(j)): i for i, (p, j) in enumerate(zip(sc.stats.prn.tolist(), sc.stats.window.tolist(),
                                                                    strict=True))}  # fmt: skip
        for g in inp.ghosts:
            sel = sc.ok & (inp.channel == g)
            if not sel.any():
                continue
            rows.append(offset + np.array([local[(inp.prn_of[g], int(j))] for j in window_of(inp.t[sel], inp.t0_s,
                                                                                               at.cfg.window_s)],
                                          dtype=np.int64))  # fmt: skip
            e = inp.e_cyc[sel]
            sn = {m: (em._floats(pred, "scale_cyc")[sel], em._floats(pred, "nu")[sel])
                  for m, pred in (("IW", it.preds["IW"]), (SLOT, it.preds[DISC]))}  # fmt: skip
            dc = np.logical_and.reduce([scores.crps_defined(nu) for _, nu in sn.values()])  # em.CRPS_RULE
            for m, (s, nu) in sn.items():
                x = np.full(e.size, np.nan)
                x[dc] = scores.crps(e[dc], s[dc], nu[dc])
                crps[m].append(x)
                undefined[m].append(~scores.crps_defined(nu))
            ls["IW"].append(scores.log_score(e, em._floats(it.preds["IW"], "scale_cyc")[sel],
                                             em._floats(it.preds["IW"], "nu")[sel]))  # fmt: skip
            ls[SLOT].append(sc.ls["IW"][sel])
        offset += sc.stats.rows
    out = {m: np.concatenate(x) if x else np.zeros(0) for m, x in crps.items()}
    got = {m: np.concatenate(x) if x else np.zeros(0) for m, x in ls.items()}
    if not (np.array_equal(got[SLOT], cs.ls[SLOT]) and got["IW"].shape == cs.ls["IW"].shape
            and np.allclose(got["IW"], cs.ls["IW"], rtol=1e-12, atol=0.0)):  # fmt: skip
        raise RuntimeError(f"{at.name}: the CRPS series are not on the pair score's epochs")
    st = cs.stats
    row = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    if offset != st.rows or not np.array_equal(np.bincount(row, minlength=st.rows), st.n):
        raise RuntimeError(f"{at.name}: the CRPS series' rows are not the pair score's")
    both = np.isfinite(out["IW"]) & np.isfinite(out[SLOT])
    n_crps = np.bincount(row[both], minlength=st.rows).astype(np.int64)
    if np.array_equal(n_crps, st.n_crps) and np.array_equal(st.n_crps, st.n):
        return out, cs  # every record's CRPS defined in both slots: s44.pair_score's sums are the pair's
    sums = np.stack([np.bincount(row[both], weights=out[m][both], minlength=st.rows) for m in ("IW", SLOT)])
    gone = np.stack([np.bincount(row[np.concatenate(undefined[m]) if undefined[m] else np.zeros(0, dtype=bool)],
                                 minlength=st.rows) for m in ("IW", SLOT)]).astype(np.int64)  # fmt: skip
    return out, replace(cs, stats=replace(st, sum_crps=sums, n_crps=n_crps, crps_undefined=gone))


def pair_of(
    run: er.E4Run,
    name: str,
    cfg: IWConfig,
    cells: Sequence[str],
    *,
    realizations: Collection[int],
    c_i: float,
    windows: Mapping[str, s40.UnitWindows] | None = None,
    progress: Callable[[str], None] | None = None,
) -> PairScore:
    """A structured class's IW against disc_only (module docstring): s44.unit_items on its cells and realizations at
    cfg, then `pair_on`."""
    items = s44.unit_items(run, cfg, cells, realizations=realizations, c_i=c_i, windows=windows, progress=progress)
    return pair_on(name, cfg, cells, items)


def pair_on(name: str, cfg: IWConfig, cells: Sequence[str], items: Sequence[s44.UnitItem]) -> PairScore:
    """IW against disc_only on H3.2's epochs, from s44's unit items (module docstring): H3.2's class score
    (s40.class_score with IW and every baseline), then IW and disc_only each in IW's slot, valid only where both are,
    the baselines unchanged, and s44.pair_score(at, "IW", "disc_only") on those two slots (s44's Attribution with no
    IWn slot: C4 does not use IWn). H3.2's scored epochs the pair does not hold are counted, and the per-epoch CRPS is
    kept beside."""
    h32 = s40.class_score(name, cfg, cells, s44._slot_items(items, "IW", None))
    valid = [(em.valid(it.preds["IW"]), em.valid(it.preds[DISC])) for it in items]
    keep = [iw & disc for iw, disc in valid]
    moved = any(bool((iw & ~k).any()) for (iw, _), k in zip(valid, keep, strict=True))
    slots = {"IW": s40.class_score(name, cfg, cells, s44._slot_items(items, "IW", keep)) if moved else h32,
             DISC: s40.class_score(name, cfg, cells, s44._slot_items(items, DISC, keep))}  # fmt: skip
    if not s44._same_rows(slots["IW"], slots[DISC]):
        raise RuntimeError(f"{name}: disc_only in IW's slot is not scored on the epochs IW is")
    # H3.2's scored epochs the pair does not hold: none of them when IW or disc_only is missing from its slot (the
    # slot's class score then holds the baselines' epochs alone, and s44.pair_score reads the pair as missing)
    read = all(c.stats is not None and "IW" in c.stats.models for c in slots.values())
    lost = int(h32.channel.size - (slots[DISC].channel.size if read else 0))
    rows = [it.rows for it in items]
    at = s44.Attribution(name=name, cfg=cfg, items=tuple(items), g4=h32, slots=slots, epochs_lost=lost,
                         unit_of_row=np.repeat(np.array([it.unit.name for it in items], dtype=str), rows),
                         cell_of_row=np.repeat(np.array([it.cell for it in items], dtype=str), rows))  # fmt: skip
    crps, cs = _crps_series(at, keep, s44.pair_score(at, "IW", DISC))
    return PairScore(cs=cs, crps=crps, h32_epochs_lost=lost, windows=s44.segment_counts(at.items))


def c4(
    run: er.E4Run,
    frozen: fz.Frozen,
    assessed: Mapping[str, Mapping[str, Any]],
    *,
    c_i: float | None = None,
    b1_fit: Mapping[str, Any] | None = None,
    windows: Mapping[str, s40.UnitWindows] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """C4's comparison on set B's run (module docstring). `c_i` is B1's constant (fitted on the run's clean twins 1-5
    when None, as H3.2's; not fitted when no structured class is assessed) and `b1_fit` its fit's record when given,
    reported beside with B1's absence where the constant is not finite; `windows` reuses the units' IW windows at
    frozen.iw (the assessment's)."""
    check_frozen(frozen)
    disc_record(frozen)  # refused before any unit is scored
    cells, reasons = h3s.cells_of(run, frozen, assessed)
    scored = [c for c in STRUCTURED if c in cells]
    if c_i is not None:
        b1: dict[str, Any] = h3s.b1_record(c_i, {"source": "given", **(b1_fit or {})})
    elif scored:
        c_i, fit = em.fit_b1_constant(run)
        b1 = h3s.b1_record(c_i, fit)
    else:
        b1 = {"c_i_m2hz": None, "source": "not fitted: no structured class assessed"}
    pairs = {c: pair_of(run, c, frozen.iw, cells[c], realizations=h3s._realizations(run, cells[c]),
                        c_i=float("nan") if c_i is None else c_i, windows=windows, progress=progress)
             for c in scored}  # fmt: skip
    out = reading(pairs, {c: reasons[c] for c in STRUCTURED if c not in pairs}, frozen)
    for c in pairs:
        out["comparisons"][c]["realizations"] = h3s._realizations(run, cells[c])
    return {**out, "configuration": em.config_json(frozen.iw), "b1": b1, "n_boot": N_BOOT, "seed": SEED,
            "level": BOUND_LEVEL}  # fmt: skip
