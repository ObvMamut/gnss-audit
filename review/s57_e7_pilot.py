"""s57, E7-dev's pilot reading (R-P7-9 and R-P7-1's sizing rule): development data. It decides one thing, whether
E7 runs (R-P7-9's stop rule), and sizes E7 by R-P7-1's rule; everything else is read beside and sets no threshold.
It never asks E7's questions (C1 to C4) of the pilot.

What it reads: E7-dev's run through `review._e7_run.load_e7_pilot` only (E7's own run refused; held-out material
refused unread; every unit's hashes verified), each unit's unit.json as the runner writes it (`experiments.e7.run_unit`:
`wall_s`, `bytes`, `injection.inject_s`, `second_receiver`), and the receives through s58's readings (`s58.rows_of`,
`s58.pocket_rows`). It refuses a run started before either rule it applies was committed: R-P7-9 (RULE_MARKER) and the
amendment that leaves the receives on the lock point out of both of C2's shares (AMENDMENT_MARKER, R-P7-2 and R-P7-4),
each the first commit adding its text to the development notes (`git log -S`, s49's `rule_commit`), strictly before
started_utc; and uncommitted code under its paths. It writes review/results/s57_e7_pilot.json only.

1. The stop rule (R-P7-9): `s58.mechanics_check` on the baseline's captured receives with a 1 ms lock grid, the share
   whose carrier ends within 0.5 Hz of its shifted lock point, with n. E7 stops (and D-68 is revisited) iff n >= 5 and
   the share is below 0.8.
2. The sizing (R-P7-1, SIZING_RULE): the median unit wall time x E7's units / the pilot's `pipelines`, in hours, at full
   K (E7_CELLS x E7_K, 165 units) and after each cut of CUTS in turn; E7 runs at the first step within 12 h, or "does
   not fit after all cuts". Measured beside it: the units' wall time (median, quartiles, max), bytes, injection time
   and the second receiver's wall time, successes and failures with their text.
3. Beside (development data, setting no threshold): capture counts by block, family, level and configuration
   (`s58.grouped`); the shift block at the baseline by family, with each ghost's delta and its captures; the receives on
   the lock point (`s58.on_lock_point`); s58's readings C5 to C10 (`s58.beside`); and every receive without truth, with
   the runner's reason (unit.json) or s58's.

Run: `uv run python -m review.s57_e7_pilot --run-dir <results>/E7-dev/<run id>` on a clean tree.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gnssaudit.experiments import e4
from gnssaudit.paths import results_root
from review import _common
from review import s58_e7 as s58
from review._e7_run import E7Run, load_e7_pilot
from review.s40_e4_cal import git_state
from review.s49_e3_pilot import PilotRefused, require_before, rule_commit

Row = dict[str, Any]

STUDY = "s57_e7_pilot"
REPO = Path(__file__).resolve().parents[1]
CODE_PATHS = ("review/s57_e7_pilot.py", "review/s58_e7.py", "review/_e7_run.py", "review/s54_e3_capture.py",
              "review/_e3_run.py", "review/_e4_run.py", "review/s49_e3_pilot.py")  # fmt: skip
RULE_MARKER = "**R-P7-9, E7-dev, the pilot.**"  # the rule's first line in the development notes
AMENDMENT_MARKER = "Both shares leave out the receives on the lock point (R-P7-2)"  # the amendment's line
RULES = {"R-P7-9": RULE_MARKER, "R-P7-2 amendment": AMENDMENT_MARKER}

# E7 at full K: cells per block x realizations per cell; the clean block is its five twins
E7_CELLS = {"shift": 12, "level": 3, "geometry": 1, "fast": 2, "clean": 1}
E7_K = {"shift": 10, "level": 5, "geometry": 15, "fast": 5, "clean": 5}
CUTS = (("shift", 8), ("level", 3), ("fast", 3))  # the cuts in order, each kept by the next
HOURS_MAX = 12.0
FULL_K, NO_FIT = "full K", "does not fit after all cuts"
SIZING_RULE = ("if E7-dev's median unit time × E7's units / pipelines exceeds 12 h, the shift block's K falls to 8, "
               "then the level block's to 3, then the fast block's to 3. No block is dropped, and no cell is cut for "
               "any other reason.")  # fmt: skip

DEV_LABEL = "development data (E7-dev): decides nothing but whether E7 runs (R-P7-9's stop rule) and E7's size (R-P7-1)"
LABELS = (e4.LABEL, DEV_LABEL, s58.BESIDE)
LABEL = "s57, E7-dev's pilot reading: the stop rule, the sizing, and readings beside"


# --------------------------------------------------------------------------------------- the rules
def rule_commits(repo: Path) -> dict[str, dict[str, str] | None]:
    """Each rule's first commit adding its marker to the development notes, with its committer time (s49's helper)."""
    return {name: rule_commit(repo, marker) for name, marker in RULES.items()}


def require_rules(rules: Mapping[str, Mapping[str, str] | None], started_utc: str) -> None:
    """Every rule committed strictly before the run's started_utc (s49's `require_before`), the stop rule first."""
    for name, marker in RULES.items():
        require_before(rules[name], started_utc, marker)


# --------------------------------------------------------------------------------------- 1. the stop rule
def stop_rule(rows: Sequence[Row]) -> dict[str, Any]:
    """The stop rule on the rows (`s58.mechanics_check`: the baseline, its rule n >= 5 and share < 0.8)."""
    m = s58.mechanics_check(rows)
    reading = ("E7 stops and D-68 is revisited" if m["stop"] else
               "the stop rule does not stop E7" + ("" if m["n"] >= m["rule"]["min_n"] else
                                                   f" (fewer than {m['rule']['min_n']} captured)"))  # fmt: skip
    return {"rule": "R-P7-9", "n": m["n"], "within": m["within"], "share": m["share"], "stops": m["stop"],
            "reading": reading, "unshifted": m["unshifted"], "thresholds": m["rule"]}  # fmt: skip


# --------------------------------------------------------------------------------------- 2. the sizing
def units_at(k: Mapping[str, int]) -> int:
    return sum(E7_CELLS[b] * int(k[b]) for b in E7_CELLS)


def _spread(xs: Sequence[float]) -> dict[str, Any]:
    v = np.asarray(xs, dtype=np.float64)
    q1, med, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
    return {"n": int(v.size), "median": med, "q1": q1, "q3": q3, "max": float(v.max())}


def sizing(wall_s: Sequence[float], pipelines: int, *, hours_max: float = HOURS_MAX) -> dict[str, Any]:
    """The sizing rule (SIZING_RULE) on the pilot's unit wall times (s): E7's hours at full K and after each cut
    in turn, and the first step within hours_max (not exceeding it), or NO_FIT."""
    if not wall_s:
        raise ValueError("no unit wall time: the pilot sizes nothing")
    spread = _spread(wall_s)
    k = dict(E7_K)
    plan = [(FULL_K, dict(k))]
    for block, kk in CUTS:
        k[block] = kk
        plan.append((f"{block} K = {kk}", dict(k)))
    steps = []
    for name, kk in plan:
        units = units_at(kk)
        hours = spread["median"] * units / int(pipelines) / 3600.0
        steps.append({"step": name, "k": kk, "units": units, "hours": hours, "fits": hours <= hours_max})
    chosen = next((s for s in steps if s["fits"]), None)
    return {"rule": SIZING_RULE, "pipelines": int(pipelines), "hours_max": hours_max, "unit_wall_s": spread,
            "steps": steps, "full_k_hours": steps[0]["hours"], "chosen": NO_FIT if chosen is None else chosen["step"],
            "chosen_k": None if chosen is None else chosen["k"],
            "chosen_units": None if chosen is None else chosen["units"]}  # fmt: skip


def unit_records(run: E7Run) -> dict[str, dict[str, Any]]:
    """Each unit's unit.json (its hash verified by the loader), as the runner wrote it."""
    return {u: json.loads((run.run_dir / "units" / u / "unit.json").read_text()) for u in sorted(run.units)}


def _med_max(xs: Sequence[float]) -> dict[str, float | None]:
    return {"median": float(np.median(xs)) if xs else None, "max": max(xs) if xs else None}


def measurements(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The units' wall time, bytes and injection time, their twins' waits for room on /dev/shm (`e7.hold_shm`, which
    the wall time includes), and the second receiver's records (`e7.second_receive`): how many ran, succeeded and
    failed, each failure's text, any channel a successful run lost (`outputs.error`), and its wall time."""
    walls = [float(r["wall_s"]) for r in records.values()]
    sizes = [int(r["bytes"]) for r in records.values()]
    injects = [
        float(r["injection"]["inject_s"]) for r in records.values() if r["injection"].get("inject_s") is not None
    ]
    waits = [float(r["shm_wait_s"]) for r in records.values() if r.get("shm_wait_s") is not None]
    second = {u: r["second_receiver"] for u, r in records.items() if r.get("second_receiver") is not None}
    ok = {u: s for u, s in second.items() if s["ok"]}
    return {"unit_wall_s": _spread(walls),
            "unit_bytes": {"median": float(np.median(sizes)), "max": max(sizes), "total": sum(sizes)},
            "inject_s": _med_max(injects),
            "shm_wait_s": {**_med_max(waits), "units_waiting": sum(w > 0 for w in waits)},
            "second_receiver": {"units": len(records), "records": len(second), "ok": len(ok),
                                "failed": len(second) - len(ok),
                                "errors": {u: s["error"] for u, s in second.items() if not s["ok"]},
                                "channel_errors": {u: s["outputs"]["error"] for u, s in ok.items()
                                                   if (s.get("outputs") or {}).get("error")},
                                "wall_s": _med_max([float(s["wall_s"]) for s in second.values()])}}  # fmt: skip


# --------------------------------------------------------------------------------------- 3. beside
def shift_by_delta(rows: Sequence[Row], run: E7Run) -> dict[str, Any]:
    """The shift block at the baseline, by family: its centre f_hz, each ghost's delta and its captures."""
    sel = [r for r in rows if r["block"] == s58.SHIFT and r["config"] == s58.BASELINE]
    out = {}
    for fam in sorted({str(r["family"]) for r in sel}):
        rs = [r for r in sel if r["family"] == fam]
        ghosts = sorted({int(r["ghost"]) for r in rs})
        delta = [next(r["delta_hz"] for r in rs if r["ghost"] == g) for g in ghosts]
        out[fam] = {"f_hz": float(run.families[fam].get("f_hz", 0.0)), "delta_hz": delta,
                    "ghosts": [{"ghost": g, "delta_hz": d, **s58.counts([r for r in rs if r["ghost"] == g])}
                               for g, d in zip(ghosts, delta, strict=True)]}  # fmt: skip
    return out


def missing_truth(run: E7Run, rows: Sequence[Row], prows: Sequence[Row]) -> dict[str, Any]:
    """Every receive s58 could not read on truth: the runner's reason for a GNSS-SDR receive (unit.json's truth record)
    or s58's for the second receiver's."""
    out = []
    for r in rows:
        if s58._evaluated(r):
            continue
        rec = (run.receive(r["unit"], r["config"]).get("truth") or {}).get(str(r["channel"])) or {}
        reason = rec.get("reason") or ("truth computed, no valid record" if r["truth"]["computed"] else
                                       "not computed; no reason recorded")  # fmt: skip
        out.append({"receiver": "GNSS-SDR", "unit": r["unit"], "config": r["config"], "ghost": r["ghost"],
                    "reason": reason})  # fmt: skip
    out += [{"receiver": "Pocket SDR", "unit": r["unit"], "config": None, "ghost": r["ghost"],
             "reason": r["truth"].get("reason")} for r in prows if not s58._evaluated(r)]  # fmt: skip
    return {"n": len(out), "by_receiver_config": dict(Counter(f"{x['receiver']}/{x['config']}" for x in out)),
            "receives": out}  # fmt: skip


def _threshold(key: str) -> float:
    """s58's value for key (the on-lock-point reading uses s58's own)."""
    v = s58.THRESHOLDS[key]
    if v is None:
        raise PilotRefused(f"s58's threshold {key} is unset")
    return float(v)


def pilot(run: E7Run, *, log: Callable[[str], None] = print) -> dict[str, Any]:
    """The pilot's reading (module docstring) of an E7-dev run loaded by `load_e7_pilot`."""
    if run.experiment != s58.DEV_SET:
        raise PilotRefused(f"s57 reads E7-dev only, not {run.experiment}")
    log("1. lock points")
    locks = s58.lock_table(run)
    log("2. receives")
    rows = s58.rows_of(run, locks, log)
    prows = s58.pocket_rows(run, locks)
    records = unit_records(run)
    return {
        "label": LABEL, "labels": list(LABELS), "experiment": run.experiment,
        "decides": "whether E7 runs (R-P7-9's stop rule) and E7's size (R-P7-1); nothing else",
        "stop_rule": stop_rule(rows),
        "sizing": sizing([float(r["wall_s"]) for r in records.values()], int(run.spec["pipelines"])),
        "measurements": measurements(records),
        "lock_points": locks,
        "beside": {"label": s58.BESIDE,
                   "captures": s58.grouped(rows, lambda r: f"{r['block']}/{r['family']}/{r['level']}/{r['config']}"),
                   "shift_by_delta": shift_by_delta(rows, run),
                   "on_lock_point": s58.on_lock_point(rows, on_lock_hz=_threshold("on_lock_hz"),
                                                      min_end_chips=_threshold("c2_min_end_chips")),
                   "readings": s58.beside(rows, prows, run), "missing_truth": missing_truth(run, rows, prows)},
        "rows": rows, "pocket_rows": prows,
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s57_e7_pilot", description="s57, E7-dev's pilot (R-P7-9)")
    ap.add_argument("--run-dir", type=Path, required=True, help="the pilot's run: <results>/E7-dev/<run id>")
    args = ap.parse_args(argv)
    run = load_e7_pilot(args.run_dir)
    started = str(run.started["started_utc"])
    rules = rule_commits(REPO)
    require_rules(rules, started)
    code = git_state(CODE_PATHS)
    if code["dirty"]:
        raise PilotRefused(f"uncommitted changes under s57's paths: {code['dirty']}")
    meta = {"provenance": {"run_dir": str(args.run_dir), "run_id": run.run_id, "experiment": run.experiment,
                           "describe": run.describe, "started_utc": started, "results_root": str(results_root()),
                           "rules": rules, "code": code, "labels": list(LABELS)}}  # fmt: skip
    return _common.save(STUDY, pilot(run), meta)


if __name__ == "__main__":
    main()
