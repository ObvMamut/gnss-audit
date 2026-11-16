"""s52, M3's lock check on development data, written before the check's started.json and before any E3 unit.

The check is an E3-dev run of the M3 cells s51 chose: the CW families its result names (`spec["m3"]`, on- and
off-line, each family's kind and f_hz exactly s51's), every one at one level, received at least at the baseline
configuration (bn15-t1, alpha 0.002), where E3 reads M3. The level is s51's choice, or a lower level of s51's LEVELS
as a fallback. It reads each unit's unit.json, and each ghost's channel number from one unit's `prn` column
(`review._e3_run._ghosts`), and nothing else: per cell, lock (the receive met the lock policy) and each ghost's truth
kept (computed, at most 1.0 s lost after onset plus settle), at the baseline. Like s49, it never opens a run through
the loader (no analysis in review/ loads development data), and it never computes r: its summary holds no key or
value named r, log10_r or ridge (`review.s49_e3_pilot.no_ratio`).

The verdict: "keeps" when every M3 cell keeps lock and ghost 0's truth at the baseline in every unit; "fails"
otherwise, with the failing cells, and the fallback then applies. Ghost 1 is reported beside: M3 is read on ghost 0
only. It refuses a run that is not E3-dev or is confirmatory, held-out material (`review.s49_e3_pilot._read`), a run
that started before the rule's commit (RULE_MARKER), M3 families that are not s51's, and cells at more than one level
or at a level that is neither s51's choice nor below it on s51's LEVELS.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from review import _common
from review import s49_e3_pilot as s49
from review._e3_run import TRUTH_LOST_MAX_S, _ghosts
from review.s40_e4_cal import git_state

STUDY = "s52_m3_lock"
CODE_PATHS = ("review/s52_m3_lock.py", "review/s49_e3_pilot.py", "review/_e3_run.py")
RULE_MARKER = "**R-P4-8, M3's cells and their lock check**"
S51 = Path(__file__).resolve().parent / "results" / "s51_m3_design.json"
BASELINE = "bn15-t1-a0.002"


def check_families(spec: Mapping[str, Any], design: Mapping[str, Any]) -> list[str]:
    """The run's M3 families are s51's, kind and f_hz exactly: the names `spec["m3"]` lists."""
    m3 = spec.get("m3")
    if not isinstance(m3, Mapping) or set(m3) != {"on", "off"}:
        raise s49.PilotRefused(f"the spec's m3 is {m3!r}, not s51's on- and off-line families")
    names = [*m3["on"], *m3["off"]]
    want = {n: f for n, f in design["families"].items()}
    if sorted(names) != sorted(want) or any(dict(spec["families"].get(n, {})) != want[n] for n in names):
        raise s49.PilotRefused("the run's M3 families are not s51's (names, kind and f_hz)")
    if sorted(m3["on"]) != sorted(n for n in want if n.startswith("m3-on-")):
        raise s49.PilotRefused("the spec's on-line families are not s51's on-line ones")
    return names


def check_level(levels: set[float], design: Mapping[str, Any]) -> float:
    """One level: s51's choice, or a lower level of s51's LEVELS (the fallback)."""
    chosen = design["choice"]["level_db_hz"]
    allowed = {float(lv) for lv in design["rule"]["levels_db_hz"] if chosen is not None and lv <= chosen}
    if len(levels) != 1 or not levels <= allowed:
        raise s49.PilotRefused(f"M3's cells are at {sorted(levels)}, not one of s51's levels at or below its choice "
                               f"{chosen}")  # fmt: skip
    return next(iter(levels))


def _kept(r: Mapping[str, Any], ch: int) -> bool:
    """Truth kept for one receive and ghost channel, from unit.json (as `review._e3_run.E3Run.kept`)."""
    truth, lost = r["truth"].get(str(ch)), r["lost_ghost_s"].get(str(ch))
    return bool(r["lock_ok"]) and truth is not None and bool(truth["computed"]) and lost is not None and (
        float(lost) <= TRUTH_LOST_MAX_S)  # fmt: skip


def lock_check(run_dir: Path, design: Mapping[str, Any] | None = None, rule: Mapping[str, str] | None = None) -> dict:
    manifest, started, spec = s49._read(run_dir)  # E3-dev, never confirmatory, nothing held out
    s49.require_before(rule, started["started_utc"], RULE_MARKER)
    design_: Mapping[str, Any] = json.loads(S51.read_text()) if design is None else design
    names = check_families(spec, design_)
    summary = manifest["summary"]
    if BASELINE not in summary["receivers"]:
        raise s49.PilotRefused(f"the check does not receive at the baseline {BASELINE}")
    (g0, _), (g1, _) = _ghosts(run_dir, summary)  # (channel, PRN), ghost 0 first
    cells: dict[tuple[str, float], list[Mapping[str, Any]]] = {}
    for name in summary["units"]:
        rec = json.loads((run_dir / "units" / name / "unit.json").read_text())
        if rec["unit"]["family"] in names:
            cells.setdefault((rec["unit"]["family"], float(rec["unit"]["level"])), []).append(rec["receives"][BASELINE])
    if sorted({c[0] for c in cells}) != sorted(names):
        raise s49.PilotRefused("the check does not hold every M3 family")
    level = check_level({c[1] for c in cells}, design_)
    per: dict[str, Any] = {}
    for (fam, _), recs in sorted(cells.items()):
        per[fam] = {"units": len(recs), "lock": all(bool(r["lock_ok"]) for r in recs),
                    "ghost0_kept": all(_kept(r, g0) for r in recs), "ghost1_kept": all(_kept(r, g1) for r in recs)}  # fmt: skip
    failing = sorted(f for f, v in per.items() if not (v["lock"] and v["ghost0_kept"]))
    out = {"level_db_hz": level, "baseline": BASELINE, "cells": per, "failing": failing,
           "verdict": "fails" if failing else "keeps", "rule": dict(rule or {}), "run_id": run_dir.name,
           "describe": str(started["git_describe"]), "started_utc": started["started_utc"]}  # fmt: skip
    s49.no_ratio(out)
    return out


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s52_m3_lock", description="s52, M3's lock check")
    ap.add_argument("--run-dir", type=Path, required=True, help="the check's run: <results>/E3-dev/<run id>")
    args = ap.parse_args(argv)
    code = git_state(CODE_PATHS)
    if code["dirty"]:
        raise RuntimeError(f"uncommitted changes under s52's paths: {code['dirty']}")
    result = lock_check(args.run_dir, rule=s49.rule_commit(marker=RULE_MARKER))
    return _common.save(STUDY, {"label": "development data: lock and truth only, never r (R-P4-8)", **result},
                        {"provenance": {"run_dir": str(args.run_dir), "code": code}})  # fmt: skip


if __name__ == "__main__":
    main()
