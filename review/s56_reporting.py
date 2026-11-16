"""s56, the reporting computations for set B's negative and inconclusive results, E1 arm a's audit and P6′ against
a zero predictor: computed after scoring from the committed records; decides nothing.

Negative and inconclusive results are reported with the n_eff achieved and the smallest effect the data could have
detected (sensitivity, not post hoc power). s56 computes those numbers, and two other reporting computations,
from four committed files and nothing else:

- set B's scoring record, `review/results/s45_setb_score.json` (read as committed: s56 neither imports nor runs s45);
- P6′'s predictions for E3, `review/results/s48_e3_design_inputs.json`;
- E3's scored ridge maps, `review/results/s50_e3.json`;
- E1 arm a's result, `results-private/E1a/b7a0a7f6d31a/result.json` (copied byte for byte from the run). It is
  private: it derives from UGE Jammertest 2024 (GPL-3.0-or-later), results-private/ is not published, and this
  study's JSON, which is public, keeps only E1a's headline scalars.

Each is read through `_read`, which opens these four paths and no other, and is checked against its pinned SHA-256:
s45's as s53 records it, s48's as E3's pre-registration pins it (s50's meta), s50's as s54 records it, and E1a's as
the run wrote it. In the public tree the E1a file is absent and the study refuses to run.

What it computes:
1. For each deciding comparison of H1b, H3.1 to H3.4 and H4, as set B's pre-registration states them:
   theta, SE_t, K and the deciding interval as s45 recorded them; n_eff = c (1 - c) / SE_t^2 where the statistic is
   a coverage c; and, for each part of the rule (support, falsification), the smallest effect detectable at power 0.8,
   MDE = (t_{K-1}(1 - alpha_1) + t_{K-1}(0.80)) SE_t, alpha_1 = (1 - level) / 2 the rule's one-sided level (0.025 for
   an end of a 95 % interval, 0.05 for an end of a 90 % TOST interval), beside the interval's half-width. SE_t is set
   B's bootstrap SE, sqrt(K / (K - 1)) s* (review/_setb_stats.py), and the quantiles are scipy.special.stdtrit, as
   there. MDE is taken at the observed SE_t; where the rule bounds a coverage below, the SE at the bound's coverage
   with the same n_eff is given beside. Each reading s45 recorded (holds, falsifies)
   is recomputed from its interval and must agree, so a misread key refuses instead of reporting.
2. H5a: the fault-pair count, and that the missed-detection clause has no data.
3. E1 arm a: c(0.95), its 95 % interval and n_eff, with the audit-or-case-study rule applied by
   name to the interval's half-width at the observed coverage ("audited" only if at most 0.03), beside the run's own
   label (gnssaudit.eval.dependence.audit_label: Wilson's half-width at the tau_int n_eff).
4. P6′ against a zero predictor (log10 r = 0) on the 20 ghost-cells the paper retains (section 4.6 and appendix
   A.6.5: the 1 MHz swept CW at 0.1 and 2 ms is left out on both ghosts). It first reproduces the paper's maximum
   difference of 0.261, and refuses otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scipy import special

from gnssaudit.provenance import git_describe
from review import _common
from review.s40_e4_cal import git_state

STUDY = "s56_reporting"
LABEL = "computed after scoring from the committed records; decides nothing"
CODE_PATHS = ("review/s56_reporting.py",)
REPO = Path(__file__).resolve().parents[1]

S45_JSON = "review/results/s45_setb_score.json"
S48_JSON = "review/results/s48_e3_design_inputs.json"
S50_JSON = "review/results/s50_e3.json"
E1A_RESULT = "results-private/E1a/b7a0a7f6d31a/result.json"  # private: UGE 2024's licence
PINNED = {
    S45_JSON: "6f10cbacc9ab518d653e2812062ce6fa28a048547047539444b34ce2d868647c",  # s53's record of s45
    S48_JSON: "4e6be8acf21c91eab31b50a8945172cff29299b7f2846366d6b776a7241e12b6",  # s50 meta: E3's pre-registered s48
    S50_JSON: "4183fd11d9f263cc53f7277986a0d42ce2eff14665d18290c84e709dc128814b",  # s54 meta: sources_sha256
    E1A_RESULT: "f9a723ca779135d16f4164e9d944486f9d7fbc5823dc461cfc42064faca55f07",  # the run's result.json
}
INPUTS = tuple(PINNED)

POWER = 0.80
AUDIT_HALF_WIDTH = 0.03  # the audit rule for C1: the interval's half-width at the observed coverage

# P6′ against E3 (paper section 4.6, appendix A.6.5): the baseline, the cells left out and the maximum quoted
P6_BASELINE = "bn15-t1@70"
P6_EXCLUDED = ("swept_cw-1M-0p1ms@70", "swept_cw-1M-2ms@70")
P6_PAPER_MAX = 0.261
P6_PAPER_MAX_AT = ("swept_cw-10M-0p1ms@70", 0)

FORMS = {
    "below": "holds when the interval's upper end lies below the bound; power 0.8 when the true value is at most "
    "power_08_at = bound - MDE",
    "above": "holds when the interval's lower end lies above the bound (at the bound, where the rule says 'at least'); "
    "power 0.8 when the true value is at least power_08_at = bound + MDE",
    "inside": "holds when the interval lies inside the band (TOST); each one-sided test has power 0.8 when the true "
    "value lies in power_08_at = [lower + MDE, upper - MDE] (null when the band is narrower than 2 MDE). Where both "
    "edges bind, the joint power is lower: docs/5 section 4.2's planning form at deviation 0 uses t(0.90)",
    "outside": "holds when the interval lies wholly outside the band; power 0.8 when the true value lies below "
    "power_08_at[0] = lower - MDE or above power_08_at[1] = upper + MDE",
    "point_below": "holds when the point lies below the line (no interval); the point falls below it with probability "
    "0.8 when the true value is at most power_08_at = line - t_{K-1}(0.80) SE_t, so MDE = t_{K-1}(0.80) SE_t",
}


class ReadingRefused(RuntimeError):
    """s56 does not report: an input is not the committed record it pins, or a reading does not match the record."""


# ---- the formulas


def n_eff(c: float, se_t: float) -> float | None:
    """c (1 - c) / SE_t^2, the effective sample size a coverage c and its SE imply; None when SE_t is 0 (every
    replicate equal), where it is not defined."""
    if not 0.0 <= c <= 1.0:
        raise ValueError(f"a coverage lies in [0, 1], got {c}")
    if not math.isfinite(se_t) or se_t < 0.0:
        raise ValueError(f"SE_t must be finite and at least 0, got {se_t}")
    return None if se_t == 0.0 else c * (1.0 - c) / se_t**2


def quantiles(k: int, alpha_1: float, power: float = POWER) -> tuple[float, float]:
    """(t_{K-1}(1 - alpha_1), t_{K-1}(power)), by scipy.special.stdtrit as review/_setb_stats.py reads Student's t."""
    if k < 2:
        raise ValueError(f"K must be at least 2 for t_{{K-1}}, got {k}")
    if not 0.0 < alpha_1 < 0.5 or not 0.5 <= power < 1.0:
        raise ValueError(f"alpha_1 must lie in (0, 0.5) and power in [0.5, 1), got {alpha_1} and {power}")
    return float(special.stdtrit(k - 1, 1.0 - alpha_1)), float(special.stdtrit(k - 1, power))


def mde(se_t: float, k: int, alpha_1: float, power: float = POWER) -> float:
    """(t_{K-1}(1 - alpha_1) + t_{K-1}(power)) SE_t: the smallest distance beyond a one-sided bound that a level
    alpha_1 test detects with the given power."""
    q, t = quantiles(k, alpha_1, power)
    return (q + t) * se_t


# ---- reading the inputs


def _read(repo: Path, rel: str) -> bytes:
    """The bytes of one of INPUTS, under repo; any other path is refused before anything is opened."""
    if rel not in INPUTS:
        raise ReadingRefused(f"{rel} is not one of s56's inputs {list(INPUTS)}")
    path = (repo / rel).resolve()
    if not path.is_relative_to(repo.resolve()):
        raise ReadingRefused(f"{rel} resolves outside the repository: {path}")
    if not path.is_file():
        raise ReadingRefused(f"{rel} is absent (results-private/ is not in the public tree)")
    return path.read_bytes()


def check_pinned(rel: str, data: bytes) -> str:
    """The SHA-256 of an input's bytes, which must equal its pin."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != PINNED[rel]:
        raise ReadingRefused(f"{rel} has SHA-256 {digest}, not the committed record's {PINNED[rel]}")
    return digest


def read_inputs(repo: Path = REPO) -> tuple[dict[str, Any], dict[str, str]]:
    """Each input parsed, and its SHA-256, after checking it against its pin."""
    docs: dict[str, Any] = {}
    digests: dict[str, str] = {}
    for rel in INPUTS:
        data = _read(repo, rel)
        digests[rel] = check_pinned(rel, data)
        docs[rel] = json.loads(data)
    return docs, digests


def _f(x: Any, where: str) -> float:
    """A finite float from the record (s45 writes non-finite values as strings: those are refused here)."""
    if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
        raise ReadingRefused(f"{where}: expected a finite number, got {x!r}")
    return float(x)


# ---- one part of a rule


def part(
    form: str, *, level: float, theta: float, se_t: float, k: int, interval: tuple[float, float] | None,
    limit: float | tuple[float, float], closed: bool, recorded: bool, where: str,
) -> dict[str, Any]:  # fmt: skip
    """One part of a rule (support or falsification): its form, level, alpha_1, the quantiles, the deciding interval
    and its half-width, MDE and where the test has power 0.8, and the reading, recomputed and checked against s45's."""
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}")
    t_power = float(special.stdtrit(k - 1, POWER))
    degenerate = se_t == 0.0
    if form == "point_below":
        if not isinstance(limit, float):
            raise ValueError("a point rule has one line")
        alpha_1 = q = half = None
        m = None if degenerate else t_power * se_t
        holds = theta < limit
        at: float | list[float] | None = None if m is None else limit - m
    else:
        if interval is None:
            raise ValueError(f"{form} needs an interval")
        lo, hi = interval
        alpha_1 = round((1.0 - level) / 2.0, 12)  # 0.025 or 0.05, without the float residue of 1 - level
        q = quantiles(k, alpha_1)[0]
        half = (hi - lo) / 2.0
        m = None if degenerate else (q + t_power) * se_t
        if form in ("below", "above"):
            if not isinstance(limit, float):
                raise ValueError(f"{form} has one bound")
            if form == "below":
                holds = hi < limit
                at = None if m is None else limit - m
            else:
                holds = lo >= limit if closed else lo > limit
                at = None if m is None else limit + m
        else:
            if not isinstance(limit, tuple):
                raise ValueError(f"{form} has a band")
            a, b = limit
            if form == "inside":
                holds = (a <= lo and hi <= b) if closed else (a < lo and hi < b)
                at = None if m is None or a + m > b - m else [a + m, b - m]
            else:
                holds = (hi < a or lo > b) if closed else (hi <= a or lo >= b)
                at = None if m is None else [a - m, b + m]
    if holds != recorded:
        raise ReadingRefused(f"{where}: the {form} reading recomputed from the interval is {holds}, s45 recorded "
                             f"{recorded}")  # fmt: skip
    return {"form": form, "level": level if form != "point_below" else None, "alpha_1": alpha_1,
            "limit": list(limit) if isinstance(limit, tuple) else limit, "closed": closed,
            "interval": None if interval is None else list(interval), "half_width": half,
            "t_1_minus_alpha_1": q, "t_power": t_power, "mde": m, "power_08_at": at, "holds": holds}  # fmt: skip


def _comparison(
    hypothesis: str, *, statistic: str, source: str, theta: float, se_t: float, k: int, coverage: bool,
    predicted: str, parts: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:  # fmt: skip
    out: dict[str, Any] = {"hypothesis": hypothesis, "statistic": statistic, "source": f"{S45_JSON}: {source}",
                           "theta": theta, "se_t": se_t, "k": k}  # fmt: skip
    if coverage:
        out["n_eff"] = n_eff(theta, se_t)
    out["predicted"] = predicted
    out["parts"] = dict(parts)
    if se_t == 0.0:
        out["degenerate"] = ("SE_t = 0: every replicate equal (docs/15 section 4.5 item 23); n_eff and MDE are not "
                             "defined")  # fmt: skip
    return out


def _iv(d: Mapping[str, Any], where: str) -> tuple[float, float, float, int]:
    """(lo, hi, SE_t, K) of one recorded interval."""
    return _f(d["lo"], where), _f(d["hi"], where), _f(d["se_t"], where), int(d["k"])


# ---- set B's comparisons


H1B_NOISE_BAND = (0.92, 0.98)  # each model's 90 % interval of c(0.95) inside (0.92, 0.98)
H1B_STRUCTURED_BOUND = 0.90  # each model's 95 % upper end below 0.90
H1B_MODELS = ("B1", "B2", "B3c")


def h1b(record: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """H1b: the noise arm's TOST and the structured arm's bound, per class and model; the structured arm's
    falsification is the same TOST."""
    comp = record["hypotheses"]["H1b"]["components"]
    out: dict[str, dict[str, Any]] = {}
    arms = [("noise", "noise", comp["noise"])] + [("structured", c, comp["structured"][c])
                                                   for c in ("swept_cw", "pulsed_noise", "pulsed_cw")]  # fmt: skip
    for arm, cls, block in arms:
        for model in H1B_MODELS:
            m = block["models"][model]
            src = (f"hypotheses.H1b.components.noise.models.{model}" if arm == "noise"
                   else f"hypotheses.H1b.components.structured.{cls}.models.{model}")  # fmt: skip
            i90, i95 = m["interval_90"], m["interval_95"]
            theta = _f(m["c95"], src)
            lo90, hi90, se_t, k = _iv(i90, src)
            lo95, hi95, se95, k95 = _iv(i95, src)
            if (se95, k95) != (se_t, k) or _f(i90["theta"], src) != theta:
                raise ReadingRefused(f"{src}: the 90 % and 95 % intervals do not share theta, SE_t and K")
            tost = part("inside", level=0.90, theta=theta, se_t=se_t, k=k, interval=(lo90, hi90),
                        limit=H1B_NOISE_BAND, closed=False, recorded=bool(m["tost"]), where=src)  # fmt: skip
            if arm == "noise":
                parts = {"support": tost}
                predicted = "calibrated: c(0.95) within +-0.03 of 0.95 (TOST at the 90 % interval)"
            else:
                bound = part("below", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo95, hi95),
                             limit=H1B_STRUCTURED_BOUND, closed=False, recorded=bool(m["below_090"]), where=src)  # fmt: skip
                ne = n_eff(theta, se_t)
                if ne is not None:
                    c0 = H1B_STRUCTURED_BOUND
                    se0 = math.sqrt(c0 * (1.0 - c0) / ne)
                    bound["beside_at_bound"] = {
                        "decides": "nothing", "coverage": c0, "se": se0, "mde": mde(se0, k, 0.025),
                        "reads": "SE at a true c(0.95) of 0.90 with the same n_eff, sqrt(c0 (1 - c0) / n_eff) "
                        "(docs/5 section 4.2's SE form): an assumption, since n_eff can change with the coverage",
                    }  # fmt: skip
                parts = {"support": bound, "falsification": tost}
                predicted = ("overconfident: c(0.95) < 0.90, a coverage deficit of at least 0.05 below nominal 0.95 "
                             "(the 95 % upper end below 0.90)")  # fmt: skip
            out[f"H1b/noise/{model}" if arm == "noise" else f"H1b/structured/{cls}/{model}"] = _comparison(
                "H1b", statistic="c(0.95)", source=src, theta=theta, se_t=se_t, k=k, coverage=True,
                predicted=predicted, parts=parts)  # fmt: skip
    return out


H3_TOST_FAMILIES = ("noise", "slow_envelope", "pulsed_noise")
H3_VARIANCE_FAMILIES = {"cw": ("bias", "eiv_slope"), "swept_cw": ("bias", "eiv_slope"), "slow_cw_2": ("bias",)}
H3_PHI_BAND = (0.9, 1.1)
H3_PHI_SUPPORT = ("noise", "swept_cw", "pulsed_noise")  # cw and slow_cw_2 falsify only
H3_SHARPNESS = 1.5


def h3(record: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """H3.1 to H3.4: each deciding comparison."""
    h = record["hypotheses"]["H3"]
    out: dict[str, dict[str, Any]] = {}
    fams = h["H3.1"]["families"]
    for fam in H3_TOST_FAMILIES:
        f = fams[fam]
        src = f"hypotheses.H3.H3.1.families.{fam}"
        theta = _f(f["c95"], src)
        lo90, hi90, se_t, k = _iv(f["intervals"]["90"], src)
        lo95, hi95, se95, k95 = _iv(f["intervals"]["95"], src)
        if (se95, k95) != (se_t, k):
            raise ReadingRefused(f"{src}: the 90 % and 95 % intervals do not share SE_t and K")
        band = (_f(f["band"][0], src), _f(f["band"][1], src))
        parts = {
            "support": part("inside", level=0.90, theta=theta, se_t=se_t, k=k, interval=(lo90, hi90), limit=band,
                            closed=False, recorded=bool(f["reading"]["holds"]), where=src),
            "falsification": part("outside", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo95, hi95),
                                  limit=band, closed=False, recorded=bool(f["reading"]["wholly_outside"]), where=src),
        }  # fmt: skip
        out[f"H3.1/{fam}"] = _comparison(
            "H3.1", statistic="IW's c(0.95)", source=src, theta=theta, se_t=se_t, k=k, coverage=True,
            predicted="calibrated: c(0.95) within +-0.02 of 0.95 (TOST at the 90 % interval)", parts=parts)  # fmt: skip
    for fam, stats in H3_VARIANCE_FAMILIES.items():
        for stat in stats:
            s = fams[fam][stat]
            src = f"hypotheses.H3.H3.1.families.{fam}.{stat}"
            theta = _f(s["theta"], src)
            lo90, hi90, se_t, k = _iv(s["intervals"]["90"], src)
            lo95, hi95, se95, k95 = _iv(s["intervals"]["95"], src)
            if (se95, k95) != (se_t, k):
                raise ReadingRefused(f"{src}: the 90 % and 95 % intervals do not share SE_t and K")
            band = (_f(s["band"][0], src), _f(s["band"][1], src))
            closed = bool(s["band_closed"])
            parts = {
                "support": part("inside", level=0.90, theta=theta, se_t=se_t, k=k, interval=(lo90, hi90),
                                limit=band, closed=closed, recorded=bool(s["inside_90"]), where=src),
                "falsification": part("outside", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo95, hi95),
                                      limit=band, closed=closed, recorded=bool(s["wholly_outside_95"]), where=src),
            }  # fmt: skip
            predicted = ("calibrated in variance: the Jensen-corrected bias of log(sigma-hat^2 / sigma^2_oracle) inside "
                         "(-0.157, +0.203)" if stat == "bias" else
                         "calibrated in variance: the EIV slope inside [0.8, 1.25]")  # fmt: skip
            out[f"H3.1/{fam}/{stat}"] = _comparison(
                "H3.1", statistic=stat, source=src, theta=theta, se_t=se_t, k=k, coverage=False,
                predicted=predicted, parts=parts)  # fmt: skip
    for cls, c in h["H3.2"]["classes"].items():
        bound = _f(c["bound"], f"hypotheses.H3.H3.2.classes.{cls}.bound")
        for model, cm in c["comparisons"].items():
            src = f"hypotheses.H3.H3.2.classes.{cls}.comparisons.{model}"
            iv = cm["interval"]
            theta = _f(iv["theta"], src)
            lo, hi, se_t, k = _iv(iv, src)
            parts = {
                "support": part("below", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo, hi), limit=bound,
                                closed=False, recorded=bool(cm["holds"]), where=src),
                "falsification": part("above", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo, hi),
                                      limit=bound, closed=False, recorded=bool(cm["falsifies"]), where=src),
            }  # fmt: skip
            predicted = (f"non-inferior: LS(IW) - LS({model}) below {bound:g} nats (95 % upper end)" if bound > 0.0
                         else f"superior: LS(IW) - LS({model}) below 0 (95 % upper end)")  # fmt: skip
            out[f"H3.2/{cls}/{model}"] = _comparison(
                "H3.2", statistic=str(cm["statistic"]), source=src, theta=theta, se_t=se_t, k=k, coverage=False,
                predicted=predicted, parts=parts)  # fmt: skip
    for cls, c in h["H3.3"]["classes"].items():
        src = f"hypotheses.H3.H3.3.classes.{cls}"
        i90, i95 = c["interval_90"], c["interval_95"]
        theta = _f(i95["theta"], src)
        lo95, hi95, se_t, k = _iv(i95, src)
        parts = {}
        if cls in H3_PHI_SUPPORT:
            lo90, hi90, se90, k90 = _iv(i90, src)
            if (se90, k90) != (se_t, k):
                raise ReadingRefused(f"{src}: the 90 % and 95 % intervals do not share SE_t and K")
            parts["support"] = part("inside", level=0.90, theta=theta, se_t=se_t, k=k, interval=(lo90, hi90),
                                    limit=H3_PHI_BAND, closed=True, recorded=bool(c["holds"]), where=src)  # fmt: skip
        parts["falsification"] = part("outside", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo95, hi95),
                                      limit=H3_PHI_BAND, closed=True, recorded=bool(c["falsifies"]), where=src)  # fmt: skip
        out[f"H3.3/{cls}"] = _comparison(
            "H3.3", statistic="phi / phi_pred", source=src, theta=theta, se_t=se_t, k=k, coverage=False,
            predicted="phi / phi_pred inside [0.9, 1.1] (P5's prediction, 1)", parts=parts)  # fmt: skip
    s = h["H3.4"]
    src = "hypotheses.H3.H3.4"
    theta = _f(s["theta"], src)
    lo, hi, se_t, k = _iv(s["interval"], src)
    parts = {
        "support": part("below", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo, hi), limit=H3_SHARPNESS,
                        closed=False, recorded=bool(s["rule_holds"]), where=src),
        "falsification": part("above", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo, hi), limit=H3_SHARPNESS,
                              closed=False, recorded=bool(s["falsified"]), where=src),
    }  # fmt: skip
    out["H3.4"] = _comparison(
        "H3.4", statistic="mean sigma-hat_IW / mean sigma_B3 on the clean twins", source=src, theta=theta, se_t=se_t,
        k=k, coverage=False, predicted="sharp: the ratio below 1.5 (95 % upper end)", parts=parts)  # fmt: skip
    return out


H4_SUPPORT = 0.9
H4_FALSIFY = 0.75


def h4(record: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """H4: supported if the 95 % lower end of the mean window AUC is at least 0.9, falsified if
    the point is below 0.75."""
    h = record["hypotheses"]["H4"]
    src = "hypotheses.H4.interval"
    iv = h["interval"]
    theta = _f(iv["theta"], src)
    lo, hi, se_t, k = _iv(iv, src)
    parts = {
        "support": part("above", level=0.95, theta=theta, se_t=se_t, k=k, interval=(lo, hi), limit=H4_SUPPORT,
                        closed=True, recorded=bool(h["rule_holds"]), where=src),
        "falsification": part("point_below", level=0.95, theta=theta, se_t=se_t, k=k, interval=None,
                              limit=H4_FALSIFY, closed=False, recorded=bool(h["falsified"]), where=src),
    }  # fmt: skip
    return {"H4": _comparison("H4", statistic="the mean window AUC of the four pairs", source=src, theta=theta,
                              se_t=se_t, k=k, coverage=False,
                              predicted="AUC at least 0.9 (95 % lower end); falsified below 0.75 (the point)",
                              parts=parts)}  # fmt: skip


def h1b_by_class(comparisons: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The structured arm per class: the ranges of n_eff and of the support MDE over the models with spread."""
    out: dict[str, dict[str, Any]] = {}
    for cls in ("swept_cw", "pulsed_noise", "pulsed_cw"):
        rows = {m: comparisons[f"H1b/structured/{cls}/{m}"] for m in H1B_MODELS}
        live = {m: r for m, r in rows.items() if r["n_eff"] is not None}
        ne = [r["n_eff"] for r in live.values()]
        md = [r["parts"]["support"]["mde"] for r in live.values()]
        md0 = [r["parts"]["support"]["beside_at_bound"]["mde"] for r in live.values()]
        out[cls] = {"models_with_spread": list(live), "no_spread": [m for m in rows if m not in live],
                    "n_eff": [min(ne), max(ne)], "mde_support": [min(md), max(md)],
                    "mde_support_at_bound": [min(md0), max(md0)], "predicted_deficit": 0.05}  # fmt: skip
    return out


# ---- H5a


def h5a(record: Mapping[str, Any]) -> dict[str, Any]:
    """The fault-pair count and the missed-detection clause's data."""
    h = record["hypotheses"]["H5a"]
    pairs = h["pairs"]
    md = {m: {"n_fault": int(c["md"]["n_fault"]), "defined": bool(c["md"]["defined"]), "p": c["md"]["p"],
              "reading": c["md"]["reading"], "equal_md": bool(c["equal_md"])}
          for m, c in h["comparators"].items()}  # fmt: skip
    faults = int(pairs["faults"])
    if faults != 0 or any(v["n_fault"] or v["defined"] for v in md.values()):
        raise ReadingRefused("H5a's record holds fault pairs: the statement below does not apply")
    return {"source": f"{S45_JSON}: hypotheses.H5a.pairs and hypotheses.H5a.comparators.<Bk>.md",
            "pairs": {k: pairs[k] for k in ("scored", "fault_free", "faults", "slip", "increment_only")},
            "fault_pairs": faults, "comparators": md,
            "statement": (f"Set B's {pairs['scored']} scored epoch pairs hold {faults} fault pairs (no slip), so "
                          "H5a's missed-detection clause has no data: IW's and each C/N0 comparator's "
                          "missed-detection rates are 0/0, undefined (docs/15 section 4.5 item 5, p = 1), and the "
                          "condition that IW's rate exceed C/N0's by at most 0.02 (95 % upper end) is never read. "
                          "No sensitivity can be given for it.")}  # fmt: skip


# ---- E1 arm a


# The public JSON keeps E1a's headline scalars only, as the paper quotes them (section 6.6): the derived tables stay in
# results-private/ (UGE 2024's licence). The headline, then the three rows named beside it.
E1A_HEADLINE = ("B4-censored-at-bound", "all", "all")  # the pooled jammed c(0.95): 0.828, [0.784, 0.864]
E1A_ROWS = {
    "B4-uncensored-only/all/all": ("B4-uncensored-only", "all", "all"),  # B4's other reading
    "B4-censored-at-bound/clean/all": ("B4-censored-at-bound", "clean", "all"),  # the clean intervals (0.814)
    "B1/[13,23) dBm/all": ("B1", "[13,23) dBm", "all"),  # the class the paper calls audited (0.852)
}
E1A_FIELDS = ("c95", "ci95", "half_width", "n_eff", "n_eff_implied_by_interval", "label_by_interval",
              "label_in_result")  # fmt: skip


def _e1a_row(r: Mapping[str, Any]) -> dict[str, Any]:
    """One coverage row's headline scalars (E1A_FIELDS): n_eff is result.json's, or the interval's where absent."""
    where = f"{E1A_RESULT}: coverage[{r['model']}, {r['class']}, {r['band']}]"
    c = _f(r["c0.95"], where)
    lo, hi = (_f(x, where) for x in r["ci95_c0.95"])
    half = (hi - lo) / 2.0
    z = float(special.ndtri(0.975))
    implied = None if half == 0.0 else c * (1.0 - c) / (half / z) ** 2
    ne = r.get("n_eff")
    return {"c95": c, "ci95": [lo, hi], "half_width": half, "n_eff": implied if ne is None else _f(ne, where),
            "n_eff_implied_by_interval": implied,
            "label_by_interval": "audited" if half <= AUDIT_HALF_WIDTH else "case study",
            "label_in_result": r["label"]}  # fmt: skip


def e1a(result: Mapping[str, Any]) -> dict[str, Any]:
    """E1 arm a's c(0.95), interval and n_eff, with the audit-or-case-study rule applied by name: the headline,
    the three rows named beside it, and how many of the run's rows change label under the rule (no per-row table)."""
    if result.get("experiment") != "E1a":
        raise ReadingRefused(f"{E1A_RESULT} is not E1a's result")
    by_key = {(r["model"], r["class"], r["band"]): r for r in result["coverage"]}
    every = [_e1a_row(r) for r in result["coverage"]]
    changed = sum(r["label_by_interval"] != r["label_in_result"] for r in every)
    return {"label": "exploratory: analysed at G2 before the pre-registration (docs/15 section 2.1); context only",
            "source": E1A_RESULT, "run_id": "b7a0a7f6d31a",
            "rule": ("docs/5 section 4.2, audit or case study (rule for C1, F17): a class is audited only when the "
                     "95 % interval of c(0.95), at the observed coverage, is no wider than +-0.03; here read on the "
                     "interval the run reports (ci95_c0.95, its bootstrap), half-width (hi - lo) / 2"),
            "label_in_result_reads": ("gnssaudit.eval.dependence.audit_label: Wilson's half-width at the observed "
                                      "coverage and the tau_int n_eff, at most 0.03"),
            "n_eff_reads": "result.json's n_eff (tau_int-based); the interval's implied value only where it is absent",
            "n_eff_implied_reads": "c (1 - c) / (half_width / z_0.975)^2, the n_eff the interval's width implies",
            "headline": _e1a_row(by_key[E1A_HEADLINE]),
            "rows": {name: _e1a_row(by_key[key]) for name, key in E1A_ROWS.items()},
            "label_changes": {"count": changed, "total": len(every)}}  # fmt: skip


# ---- P6′ against a zero predictor


def cell_label(cell: Mapping[str, Any]) -> str:
    """E3's cell name for one of s48's structured cells: family, span and period, at 70 dB-Hz (experiments/E3.yaml's
    families, e.g. swept_cw-1M-0p1ms@70, chirp-20M-50us@70)."""
    span = f"{round(cell['span_hz'] / 1e6, 6):g}M"
    p = float(cell["period_s"])
    period = f"{round(p * 1e3, 6):g}ms".replace(".", "p") if p >= 1e-4 else f"{round(p * 1e6, 6):g}us"
    return f"{cell['family']}-{span}-{period}@70"


def _err_at(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    vals = [r[key] for r in rows]
    i = max(range(len(vals)), key=vals.__getitem__)
    return {"mean_abs_error": sum(vals) / len(vals), "max_abs_error": vals[i],
            "at": {"cell": rows[i]["cell"], "ghost": rows[i]["ghost"]}}  # fmt: skip


def p6_prime(s48: Mapping[str, Any], s50: Mapping[str, Any]) -> dict[str, Any]:
    """P6′'s log10 r at the baseline against E3's, and against log10 r = 0, on the retained ghost-cells."""
    method = s48["method"]
    if f"{method['baseline']}@{method['place_level_db_hz']:g}" != P6_BASELINE:
        raise ReadingRefused(f"s48's baseline is not {P6_BASELINE}")
    per_ghost = s50["per_ghost"]
    if [int(g["ghost"]) for g in per_ghost] != [0, 1] or len(method["ghosts"]) != 2:
        raise ReadingRefused("s48 and s50 do not both hold ghosts 0 and 1, in that order")
    structured = [c for c in s48["cells"] if c["family"] != "noise"]
    labels = [cell_label(c) for c in structured]
    s50_cells = {k for k in per_ghost[0]["cells"] if not k.startswith("noise-")}
    same_cells = set(per_ghost[1]["cells"]) == set(per_ghost[0]["cells"])
    if len(set(labels)) != len(labels) or set(labels) != s50_cells or not same_cells:
        raise ReadingRefused(f"s48's structured cells {sorted(labels)} are not s50's {sorted(s50_cells)}")
    rows, excluded = [], []
    for c, lab in zip(structured, labels, strict=True):
        for g in (0, 1):
            pred = _f(c["per_ghost_log10_r"][P6_BASELINE][g], f"{S48_JSON}: {lab}, ghost {g}")
            obs = _f(per_ghost[g]["cells"][lab], f"{S50_JSON}: per_ghost[{g}].cells[{lab}]")
            row = {"cell": lab, "ghost": g, "predicted": pred, "read": obs, "abs_error_p6": abs(obs - pred),
                   "abs_error_zero": abs(obs)}  # fmt: skip
            (excluded if lab in P6_EXCLUDED else rows).append(row)
    p6 = _err_at(rows, "abs_error_p6")
    if round(p6["max_abs_error"], 3) != P6_PAPER_MAX or (p6["at"]["cell"], p6["at"]["ghost"]) != P6_PAPER_MAX_AT:
        raise ReadingRefused(f"the maximum difference is {p6['max_abs_error']:.4f} at {p6['at']}, not the paper's "
                             f"{P6_PAPER_MAX} at {P6_PAPER_MAX_AT}")  # fmt: skip
    zero = _err_at(rows, "abs_error_zero")
    closer = [r for r in rows if r["abs_error_zero"] < r["abs_error_p6"]]
    ties = sum(r["abs_error_zero"] == r["abs_error_p6"] for r in rows)
    diffs = [r["read"] - r["predicted"] for r in excluded]
    return {"label": [*s50["labels"], "an exploratory reading of H9 after scoring (docs/10 section 2.4b, D-62 ruling "
                      "3); decides nothing"],
            "sources": {"predicted": f"{S48_JSON}: cells[*].per_ghost_log10_r[\"{P6_BASELINE}\"]",
                        "read": f"{S50_JSON}: per_ghost[g].cells"},
            "ghost_cells": len(rows) + len(excluded), "retained": len(rows),
            "excluded": {"cells": list(P6_EXCLUDED), "why": "paper section 4.6 and appendix A.6.5: jammer capture "
                         "and errors beyond P6′'s 1 rad (exploratory, after scoring)",
                         "read_minus_predicted": [min(diffs), max(diffs)], "rows": excluded},
            "check": {"paper_max_abs_difference": P6_PAPER_MAX, "at": {"cell": P6_PAPER_MAX_AT[0],
                      "ghost": P6_PAPER_MAX_AT[1]}, "reproduced": p6["max_abs_error"]},
            "p6_prime": p6, "zero": zero,
            "zero_closer": {"count": len(closer), "of": len(rows), "ties": ties,
                            "cells": [{"cell": r["cell"], "ghost": r["ghost"]} for r in closer]},
            "rows": rows}  # fmt: skip


# ---- the study


def compute(docs: Mapping[str, Any]) -> dict[str, Any]:
    """The payload, from the four parsed inputs."""
    return {**compute_without_e1a(docs), "e1a": e1a(docs[E1A_RESULT])}


def compute_without_e1a(docs: Mapping[str, Any]) -> dict[str, Any]:
    """Everything but E1a's part, from the three public inputs (s45, s48, s50): what the public tree can check."""
    record = docs[S45_JSON]
    comparisons = {**h1b(record), **h3(record), **h4(record)}
    return {"label": LABEL, "decides": "nothing",
            "labels": {"set_b": record["label"], "e1a": "exploratory (docs/15 section 2.1)",
                       "e3": docs[S50_JSON]["labels"]},
            "ref": ("docs/5 section 8, 'Negative results': reported with the n_eff achieved and the smallest effect "
                    "the data could have detected (sensitivity, not post hoc power)"),
            "definitions": {"power": POWER,
                            "n_eff": "c (1 - c) / SE_t^2, where the statistic is a coverage c",
                            "mde": "(t_{K-1}(1 - alpha_1) + t_{K-1}(0.80)) SE_t, at the observed SE_t",
                            "alpha_1": "(1 - level) / 2: 0.025 for an end of a 95 % interval, 0.05 for an end of a "
                                       "90 % TOST interval",
                            "se_t": "set B's bootstrap SE, sqrt(K / (K - 1)) s* (review/_setb_stats.py), as s45 "
                                    "recorded it",
                            "half_width": "(hi - lo) / 2 of the deciding interval (Hall's or t-calibrated, as s45 "
                                          "recorded it)",
                            "forms": FORMS},
            "comparisons": comparisons, "h1b_structured_by_class": h1b_by_class(comparisons),
            "h5a": h5a(record), "p6_prime": p6_prime(docs[S48_JSON], docs[S50_JSON])}  # fmt: skip


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(prog="python -m review.s56_reporting", description="s56, reporting")
    parser.add_argument("--allow-uncommitted", action="store_true",
                        help="write the result although the code or an input is not committed; meta records it")  # fmt: skip
    args = parser.parse_args(argv)
    code, inputs_git = git_state(CODE_PATHS), git_state(INPUTS)["dirty"]
    uncommitted = bool(code["dirty"] or inputs_git)
    if uncommitted and not args.allow_uncommitted:
        raise ReadingRefused(f"uncommitted changes under s56's code or inputs: {code['dirty'] + inputs_git}")
    docs, digests = read_inputs(REPO)
    payload = compute(docs)
    meta = {"provenance": {"git_describe": git_describe(REPO), "code": code, "inputs": digests,
                           "inputs_uncommitted": inputs_git, "uncommitted": uncommitted}}  # fmt: skip
    return _common.save(STUDY, payload, meta)


if __name__ == "__main__":
    main()
