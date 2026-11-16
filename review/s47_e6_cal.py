"""s47: E6 on the calibration split, and a mechanics rehearsal of set B's scorer.

**E6-cal** (`e6_cal`) is set B's own H5a code, `review._setb_h5a.h5a`, unchanged, on E4-cal's run, read through
`review._e4_run.load_run` (which refuses set B, segment B and the pulsed families; set B's loader is never called), with
the frozen configuration (after `_setb_guard.require_frozen`) and segment A's sky (`segment_a_sky`; segment B's
admission spec is not read). It reads every realization, and beside it realizations 11 to 21 (BESIDE), outside IW's
selection, the clean twins kept in both. On the calibration split it is exploratory and decides nothing.
**The mechanics rehearsal** (`mechanics`) runs the other parts of `s45_setb_score.score` once on the same run (H3.1,
H3.3 and H3 also on the K check's other branch) and writes a defect log only (`run_steps`): per part, whether it
completed, its exception, wall time and output shape. No statistic, p-value or outcome is written, printed or returned:
set B's rules on set A's data would be an in-sample forecast of set B. H5a is not rehearsed, nor set B's pin: the K
check's bars are s46's committed JSON. Set B's K check, H3.2 and H3.3 refuse a run that is not set B's, as written: the
log lists them under `refused`, apart from `defects`, and no guard is worked around.
`main` writes review/results/s47_e6_cal.json, or s47_setb_mechanics.json with `--mechanics`; both refuse uncommitted
changes under the scorer's paths or this file.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from gnssaudit.experiments import e4
from gnssaudit.io.rinex import gps_seconds, read_rinex_nav
from gnssaudit.paths import data_root, results_root
from review import _common
from review import _e4_run as er
from review import _setb_frozen as fz
from review import _setb_guard as guard
from review import _setb_h5a as h5
from review import s40_e4_cal as s40
from review import s45_setb_score as s45
from review import s46_setb_k_check_null as s46

STUDY = "s47_e6_cal"
STUDY_MECHANICS = "s47_setb_mechanics"
LABEL = e4.LABEL
REPO = Path(__file__).resolve().parents[1]
RULES = "docs/12 section 1.4: R-P4-0, R-P4-10, R-P4-11 and R-P4-12"
SKY_SPEC = "experiments/admit-fgi-jt2023-JT23_4.1.5-sky.yaml"  # segment A's sky: nav file and day
BESIDE = range(11, 22)  # realizations outside IW's selection (the design study read 1 to 10)
CODE_PATHS = ("review/s47_e6_cal.py", *s45.SCORER_PATHS)
STAND_IN = "pass"  # the K check's reading the branch falls back to where the K check did not complete


# ------------------------------------------------------------------------------------------------ the run
def load(run_dir: Path, *, allow_dev: bool = False) -> er.E4Run | er.FailedGates:
    """E4-cal's run through its own loader, which refuses held-out material."""
    return er.load_run(Path(run_dir), allow_dev=allow_dev)


def restrict(run: er.E4Run, realizations: Collection[int]) -> er.E4Run:
    """The run with its clean twins and only the jammed units of the named realizations. The cells and their truth
    verdicts are the run's, unchanged."""
    units = {n: u for n, u in run.units.items() if u.is_clean or u.realization in realizations}
    if not any(not u.is_clean for u in units.values()):
        raise er.RunRefused(f"realizations {sorted(realizations)} leave no jammed unit of run {run.run_id}")
    index = {k: n for k, n in run.index.items() if n in units}
    return dataclasses.replace(run, units=units, index=index)


# ------------------------------------------------------------------------------------------------ the sky
def segment_a_nav() -> tuple[str, float]:
    """The broadcast navigation file (relative to the data root) and the GPS second at 0 h of the day, from segment
    A's admission spec. Nothing under the data root is opened here."""
    spec = yaml.safe_load((REPO / SKY_SPEC).read_text())
    y, m, d = (int(x) for x in str(spec["sky"]["day"]).split("-"))
    return str(spec["sky"]["nav"]), gps_seconds(y, m, d, 0, 0, 0.0)


def segment_a_sky() -> h5.Broadcast:
    """Segment A's sky for H5a's full reading, built as `h5.Broadcast.segment_b` builds segment B's."""
    nav, day = segment_a_nav()
    try:
        eph, skipped = read_rinex_nav(data_root() / nav)
    except OSError as e:
        raise h5.GeometryRefused(f"segment A's broadcast orbits cannot be read ({nav}): {e}") from e
    return h5.Broadcast(eph, day, {"nav": nav, "day_start_gps_s": day, "skipped": dict(skipped), "source": SKY_SPEC})


# ------------------------------------------------------------------------------------------------ E6-cal
def e6_cal(run: er.E4Run, frozen: fz.Frozen, sky: h5.Sky, *, beside: Collection[int] = BESIDE) -> dict[str, Any]:
    """`h5a` on every realization, and on `beside`'s only."""
    return {
        "label": LABEL, "split": "calibration", "decides": "nothing (docs/15 section 7.3: everything on the "
                                                           "calibration split is exploratory)",
        "rules": RULES, "deviation": None if run.deviation is None else dict(run.deviation),
        "all": h5.h5a(run, frozen, sky=sky),
        "beside": {"realizations": sorted(beside), "why": "outside IW's selection (R-P3-3)",
                   "h5a": h5.h5a(restrict(run, beside), frozen, sky=sky)},
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------ the defect log
@dataclass(frozen=True)
class Step:
    """One part of the rehearsal: its name, the parts whose output it reads, the call (on the outputs so far, by
    name) and the shape its output is reduced to."""

    name: str
    needs: tuple[str, ...]
    call: Callable[[dict[str, Any]], Any]
    shape: Callable[[Any], dict[str, Any]]


def _triple_ok(out: Mapping[str, Any]) -> bool | None:
    """Whether a record's (rule_holds, falsified, p) is well formed; None where it carries no triple."""
    if not all(k in out for k in ("rule_holds", "falsified", "p")):
        return None
    rule, falsified, p = out["rule_holds"], out["falsified"], out["p"]
    if not (isinstance(rule, bool) and isinstance(falsified, bool)) or (rule and falsified):
        return False
    return isinstance(p, float) and math.isfinite(p) and 0.0 <= p <= 1.0


def _serialises(out: Any) -> bool:
    try:
        json.dumps(_common._jsonable(out), allow_nan=False)  # pyright: ignore[reportPrivateUsage]
    except TypeError, ValueError:
        return False
    return True


def record_shape(out: Any) -> dict[str, Any]:
    """A record's shape and nothing of its content: its keys, its triple's form, and whether the writer takes it."""
    rec = out if isinstance(out, Mapping) else {}
    return {"keys": sorted(str(k) for k in rec), "triple_ok": _triple_ok(rec), "serialises": _serialises(out)}


def run_steps(steps: Sequence[Step]) -> dict[str, dict[str, Any]]:
    """Each step in order, on the outputs of those before it. A step whose need did not complete is not run. The log
    holds, per step: completed, seconds, the exception's type and message, why it was not run, and the shape."""
    ctx: dict[str, Any] = {}
    log: dict[str, dict[str, Any]] = {}
    for s in steps:
        entry: dict[str, Any] = {"completed": False, "seconds": 0.0, "exception": None, "not_run": None, "shape": None}
        missing = [n for n in s.needs if n not in ctx]
        if missing:
            entry["not_run"] = f"needs {missing[0]}"
        else:
            t0 = time.perf_counter()
            try:
                out = s.call(ctx)
            except Exception as e:  # the rehearsal's purpose: any defect is recorded, and the other parts go on
                entry["exception"] = {"type": type(e).__name__, "message": str(e),
                                      "refusal": isinstance(e, er.RunRefused)}  # fmt: skip
            else:
                ctx[s.name] = out
                entry["completed"], entry["shape"] = True, s.shape(out)
            entry["seconds"] = time.perf_counter() - t0
        log[s.name] = entry
    return log


def refusals(log: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The steps that raised a `RunRefused`: a guard of the scorer refusing this run, as written (module docstring).
    Each message is in the log, to be read: a refusal for another reason than the run's configuration set is news."""
    return [name for name, e in log.items() if e["exception"] is not None and e["exception"]["refusal"]]


def defects(log: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The steps that raised anything but a refusal, or whose output is malformed or cannot be written. A step not
    run is the consequence of another's exception and is not listed."""
    out: list[str] = []
    for name, e in log.items():
        shape = e["shape"] or {}
        raised = e["exception"] is not None and not e["exception"]["refusal"]
        if raised or shape.get("triple_ok") is False or shape.get("serialises") is False:
            out.append(name)
    return out


# ------------------------------------------------------------------------------------------------ the scorer's parts
def s46_bars(repo: Path) -> dict[str, Any]:
    """s46's null as committed under `repo`, at segment B's layout (`s46.check_bars`), with the entry
    `s46.setb_k_check` records. Set B's pin is not rehearsed (module docstring)."""
    path = repo / s45.S46_REL
    raw = path.read_bytes()
    out = json.loads(raw)
    s46.check_bars(out)
    return {**out, "pinned": {"path": s45.S46_REL, "sha256": s40._sha256(path)}}  # pyright: ignore[reportPrivateUsage]


def _pair_shape(out: Any) -> dict[str, Any]:
    return record_shape(out[1] if isinstance(out, tuple) else out)


def _branch_shape(out: Any) -> dict[str, Any]:
    kb, stand_in = out
    return {"keys": sorted(dataclasses.asdict(kb)), "triple_ok": None, "serialises": True, "stand_in": stand_in}


def _other(kb: fz.KBranch, cal: str) -> fz.KBranch:
    """The K check's other branch: the oracle endpoints tested where `kb` leaves them exploratory, and the reverse."""
    if kb.oracle_exploratory:
        return fz.k_branch(cal, "pass")
    return fz.k_branch(cal, "fail")


def scorer_steps(run: er.E4Run, frozen: fz.Frozen, repo: Path) -> list[Step]:
    """`s45.score`'s parts, each called as s45 calls it, less H5a (module docstring)."""
    windows: dict[str, Any] = {}  # each unit's IW windows, computed once by the assessment, as in s45.score
    win_s = frozen.iw.window_s
    cal = frozen.k_check_cal

    def k_check(ctx: dict[str, Any]) -> Any:
        rec = s46.setb_k_check(run, s46_bars(repo), window_s=win_s)
        return rec, s45.k_branch_of(cal, rec)

    def branch(ctx: dict[str, Any]) -> Any:
        if "K check" in ctx:
            return ctx["K check"][1], False
        return fz.k_branch(cal, STAND_IN), True

    def b1(ctx: dict[str, Any]) -> Any:
        return s45.em.fit_b1_constant(run)

    def h31(kb: fz.KBranch, ctx: dict[str, Any]) -> Any:
        c_i, fit = ctx["B1"]
        return s45.h3m.h31(run, frozen, ctx["assessment"], kb, c_i=c_i, b1_fit=fit, windows=windows)

    def h33(kb: fz.KBranch, ctx: dict[str, Any]) -> Any:
        c_i, fit = ctx["B1"]
        return s45.phi.h33(run, frozen, ctx["assessment"], kb, c_i=c_i, b1_fit=fit)

    def h32(ctx: dict[str, Any]) -> Any:
        c_i, fit = ctx["B1"]
        return s45.h3s.h32(run, frozen, ctx["assessment"], c_i=c_i, b1_fit=fit, windows=windows)

    def h3(kb: fz.KBranch, ctx: dict[str, Any], first: str, third: str) -> Any:
        parts = {"H3.1": ctx[first], "H3.2": ctx["H3.2"], "H3.3": ctx[third], "H3.4": ctx["H3.4"]}
        return s45.h3_decision(parts, kb)

    def c4(ctx: dict[str, Any]) -> Any:
        c_i, fit = ctx["B1"]
        return s45.c4_reading(run, frozen, ctx["assessment"], c_i=c_i, b1_fit=fit, windows=windows, h32=ctx["H3.2"])

    def holm(ctx: dict[str, Any]) -> Any:
        flags = s45._flags  # pyright: ignore[reportPrivateUsage]
        decisions = s45._decisions  # pyright: ignore[reportPrivateUsage]
        raw = {"H1b": flags(ctx["H1b"]), "H3": ctx["H3"]["triple"], "H4": flags(ctx["H4"]), "H5a": s45.NOT_ASSESSED}
        record, _ = s45.decide(raw, None)
        return {"decisions": decisions(record), "holm": s45.holm_record(record)}

    def kb_of(ctx: dict[str, Any]) -> fz.KBranch:
        return ctx["branch"][0]

    other = " (other branch)"
    return [
        Step("B1", (), b1, _pair_shape),
        Step("K check", (), k_check, lambda out: record_shape(out[0])),
        Step("branch", (), branch, _branch_shape),
        Step("assessment", (), lambda ctx: s45.h3m.assessed(run, frozen, cache=windows), record_shape),
        Step("H1b", (), lambda ctx: s45.h1bm.h1b(run, frozen, s45.design.design_cn0(run, win_s)), record_shape),
        Step("H3.1", ("branch", "B1", "assessment"), lambda ctx: h31(kb_of(ctx), ctx), record_shape),
        Step("H3.2", ("B1", "assessment"), h32, record_shape),
        Step("H3.3", ("branch", "B1", "assessment"), lambda ctx: h33(kb_of(ctx), ctx), record_shape),
        Step("H3.4", (), lambda ctx: s45.h3m.h34(run, frozen), record_shape),
        Step("H3", ("branch", "H3.1", "H3.2", "H3.3", "H3.4"), lambda ctx: h3(kb_of(ctx), ctx, "H3.1", "H3.3"),
             record_shape),
        Step("H4", (), lambda ctx: s45.h4m.h4(run, frozen), record_shape),
        Step("C4", ("B1", "assessment", "H3.2"), c4, record_shape),
        Step("Holm", ("H1b", "H3", "H4"), holm, record_shape),
        Step("H3.1" + other, ("branch", "B1", "assessment"), lambda ctx: h31(_other(kb_of(ctx), cal), ctx), record_shape),
        Step("H3.3" + other, ("branch", "B1", "assessment"), lambda ctx: h33(_other(kb_of(ctx), cal), ctx), record_shape),
        Step("H3" + other, ("branch", "H3.1" + other, "H3.2", "H3.3" + other, "H3.4"),
             lambda ctx: h3(_other(kb_of(ctx), cal), ctx, "H3.1" + other, "H3.3" + other), record_shape),
    ]  # fmt: skip


def mechanics(run: er.E4Run, frozen: fz.Frozen, repo: Path) -> dict[str, Any]:
    """The rehearsal's record: the defect log of the scorer's parts on `run`, and the names of the parts with a defect."""
    log = run_steps(scorer_steps(run, frozen, repo))
    return {"label": LABEL, "split": "calibration", "rules": RULES,
            "decides": "nothing; a mechanics check, never analysed (docs/15 section 7.3, development data)",
            "not_rehearsed": {"H5a": "E6-cal reads it in full (R-P4-10)",
                              "the s46 pin": "E4-cal's started.json records no s46 (set B's own step)"},
            "steps": log, "defects": defects(log), "refused": refusals(log),
            "not_run": {n: e["not_run"] for n, e in log.items() if e["not_run"] is not None}}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the study
def _not_scored(fg: er.FailedGates) -> dict[str, Any]:
    return {"label": LABEL, "split": "calibration", "rules": RULES, "verdict": "not scored: a gate of the run failed",
            "gates": dict(fg.gates)}  # fmt: skip


def _provenance(out: er.E4Run | er.FailedGates, freeze: guard.Freeze, frozen: fz.Frozen) -> dict[str, Any]:
    code = s40.git_state(CODE_PATHS)
    if code["dirty"]:
        raise er.RunRefused(f"uncommitted changes under the analysis code's paths: {code['dirty']}")
    return {**s40.provenance(out), "code": code, "freeze": dataclasses.asdict(freeze),
            "iw": s45.em.config_json(frozen.iw), "iw_source": frozen.iw_source}  # fmt: skip


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s47_e6_cal", description="s47, E6 on the calibration split")
    ap.add_argument("--mechanics", action="store_true", help="the mechanics rehearsal of set B's scorer")
    ap.add_argument("--run-dir", type=Path, default=None, help="E4-cal's run (default: results/E4/<its run id>)")
    args = ap.parse_args(argv)
    freeze = guard.require_frozen(REPO)
    frozen = fz.read_frozen(freeze, REPO)
    run_dir = args.run_dir or results_root() / er.CAL_EXPERIMENT / er.e4_cal_run_id()
    out = load(run_dir)
    if f"{out.experiment}/{out.run_id}" != freeze.e4_cal_run_id:
        raise er.RunRefused(f"{run_dir} is not the run registry/d20.yaml names, {freeze.e4_cal_run_id}")
    meta = {"provenance": _provenance(out, freeze, frozen)}
    if isinstance(out, er.FailedGates):
        return _common.save(STUDY_MECHANICS if args.mechanics else STUDY, _not_scored(out), meta)
    if args.mechanics:
        return _common.save(STUDY_MECHANICS, mechanics(out, frozen, REPO), meta)
    return _common.save(STUDY, e6_cal(out, frozen, segment_a_sky()), meta)


if __name__ == "__main__":
    main()
