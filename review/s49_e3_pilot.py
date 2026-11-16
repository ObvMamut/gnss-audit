"""s49, the E3-dev pilot's reading: per receiver configuration and jammer level, whether every pilot unit kept lock
and both ghosts' truth; E3's level by the pilot's rule (`level_rule`); wall time, bytes per receive and whether the
C/N0 smoother's alpha leaves a loop cell's tracks identical.

It reads each unit's unit.json and, for the alpha check, the reduced prompts. It never computes r, an error variance,
any statistic of a truth file's e_cyc, or a ridge: the pilot is development data, checked for its mechanics only, and
its summary is refused if any key or value is named `r`, `log10_r` or `ridge`. The rule must have been committed
before the pilot started (`require_before`).

Run: `uv run python -m review.s49_e3_pilot --run-dir <results>/E3-dev/<run id>` on a clean tree.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from gnssaudit.experiments import e3, e4
from review import _common
from review._e4_run import _held_out
from review.s40_e4_cal import git_state

STUDY = "s49_e3_pilot"
REPO = Path(__file__).resolve().parents[1]
CODE_PATHS = ("review/s49_e3_pilot.py",)
LEVELS = (70.0, 65.0, 60.0)  # the candidate levels, highest first
TRUTH_LOST_MAX_S = 1.0  # E2 run 3's bar for ghost truth kept
RULE_MARKER = "**R-P4-4, the pilot and E3's jammer level**"  # its first line in e4.RULES_DOC: a git log -S key
FORBIDDEN = frozenset({"r", "log10_r", "ridge"})


class PilotRefused(RuntimeError):
    """The run is not an E3-dev pilot s49 may read, or the rule it applies was not committed before it."""


def no_ratio(obj: Any, path: str = "") -> None:
    """Refuse a summary holding a key or a string value named r, log10_r or ridge."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in FORBIDDEN:
                raise ValueError(f"{path}/{k}: the pilot never computes r or a ridge")
            no_ratio(v, f"{path}/{k}")
    elif isinstance(obj, list | tuple):
        for i, v in enumerate(obj):
            no_ratio(v, f"{path}/{i}")
    elif isinstance(obj, str) and obj in FORBIDDEN:
        raise ValueError(f"{path}: the pilot never computes r or a ridge")


def level_rule(ok: Mapping[str, Mapping[float, bool]], levels: Sequence[float] = LEVELS) -> dict[str, Any]:
    """The highest level at which every configuration kept lock and truth; failing that, every configuration
    that fails at the lowest level is dropped and the rule applied again; with none left, H2 is not assessed."""
    kept, dropped, low = list(ok), {}, min(levels)
    while kept:
        for lv in sorted(levels, reverse=True):
            if all(ok[c][lv] for c in kept):
                return {"level_db_hz": lv, "configurations": kept, "dropped": dropped, "h2": "assessed"}
        for c in [c for c in kept if not ok[c][low]]:  # never empty: had all kept passed at `low`, it was chosen
            dropped[c] = f"loses lock or ghost truth at {low:g} dB-Hz, the lowest level (R-P4-4)"
            kept.remove(c)
    return {"level_db_hz": None, "configurations": [], "dropped": dropped, "h2": "not assessed"}


def require_before(rule: Mapping[str, str] | None, started_utc: str, marker: str = RULE_MARKER) -> None:
    """Refuse unless the rule the marker names was committed strictly before the run's started_utc."""
    name = marker.strip("*").split(",")[0]
    if rule is None:
        raise PilotRefused(f"no commit of docs/12 holds {marker!r}: {name} is not written")
    if not datetime.fromisoformat(rule["committed_utc"]) < datetime.fromisoformat(started_utc):
        raise PilotRefused(f"{name} ({rule['commit'][:12]}, {rule['committed_utc']}) was not committed before the "
                           f"run started ({started_utc})")  # fmt: skip


def rule_commit(repo: Path = REPO, marker: str = RULE_MARKER) -> dict[str, str] | None:
    """The first commit whose rules document (e4.RULES_DOC) adds the marker (`git log -S`), with its committer time."""
    out = subprocess.run(["git", "log", "--reverse", "--format=%H %cI", "-S", marker, "--", e4.RULES_DOC],
                         cwd=repo, capture_output=True, text=True, timeout=60, check=True).stdout.split()  # fmt: skip
    return {"commit": out[0], "committed_utc": out[1]} if out else None


def _read(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    started = json.loads((run_dir / "started.json").read_text())
    spec = manifest["spec"]
    _held_out(spec)  # set B, segment B's recording, pulsed families: refused
    if spec.get("id") != e3.DEV_SET or spec.get("config_set") != e3.DEV_SET:
        raise PilotRefused(f"{run_dir}: {spec.get('id')!r} is not the E3-dev pilot")
    if spec.get("confirmatory") is not False or started.get("confirmatory"):
        raise PilotRefused(f"{run_dir}: the pilot is development data, never a confirmatory run")
    return manifest, started, spec


def _receive_ok(r: Mapping[str, Any]) -> tuple[bool, bool]:
    truth = r["truth"]
    lost = r["lost_ghost_s"]
    kept = bool(truth) and all(t["computed"] for t in truth.values()) and all(
        v is not None and float(v) <= TRUTH_LOST_MAX_S for v in lost.values())  # fmt: skip
    return bool(r["lock_ok"]), kept


def _same_prompts(a: Path, b: Path, files: Sequence[str]) -> bool:
    cols = ["prompt_i", "prompt_q"]
    for f in files:
        if not pq.read_table(a / f, columns=cols).equals(pq.read_table(b / f, columns=cols)):
            return False
    return True


def pilot(run_dir: Path) -> dict[str, Any]:
    manifest, _, _ = _read(run_dir)
    summary = manifest["summary"]
    configs = list(summary["receivers"])
    anchor = e3.config_name(*e3.ANCHOR)
    six = [c for c in configs if c != anchor]
    lock = {c: {f"{lv:g}": {"ok": True, "failed_units": []} for lv in LEVELS} for c in configs}
    truth = {c: {f"{lv:g}": {"ok": True, "failed_units": []} for lv in LEVELS} for c in configs}
    wall, receive_s, kept_bytes = [], {c: [] for c in configs}, {c: [] for c in configs}
    by_loop: dict[str, dict[str, int]] = {}
    for name in summary["units"]:
        udir = run_dir / "units" / name
        rec = json.loads((udir / "unit.json").read_text())
        lv = rec["unit"]["level"]
        wall.append(float(rec["wall_s"]))
        for c, r in rec["receives"].items():
            receive_s[c].append(float(r["receive_s"]))
            kept_bytes[c].append(sum((udir / c / f).stat().st_size for f in r["files"]))
            if lv is None:
                continue
            got_lock, got_truth = _receive_ok(r)
            for table, good in ((lock, got_lock), (truth, got_truth)):
                if not good:
                    table[c][f"{float(lv):g}"]["ok"] = False
                    table[c][f"{float(lv):g}"]["failed_units"].append(name)
        for loop in e3.LOOP_CELLS:
            pair = [c for c in rec["receives"] if summary["receivers"][c]["loop"] == loop and c != anchor]
            if len(pair) == len(e3.ALPHAS):
                n = by_loop.setdefault(loop, {"compared": 0, "identical": 0})
                files = [f for f in rec["receives"][pair[0]]["files"] if f.startswith("iw")]
                n["compared"] += 1
                n["identical"] += _same_prompts(udir / pair[0], udir / pair[1], files)
    ok = {c: {lv: lock[c][f"{lv:g}"]["ok"] and truth[c][f"{lv:g}"]["ok"] for lv in LEVELS} for c in six}
    out = {
        "label": e3.LABEL,
        "status": "development data: mechanics, lock and truth only; decides E3's level by R-P4-4 and nothing else",
        "units": len(summary["units"]),
        "configurations": six,
        "lock": {c: lock[c] for c in six},
        "truth_kept": {c: truth[c] for c in six},
        "truth_lost_max_s": TRUTH_LOST_MAX_S,
        "level_rule": level_rule(ok),
        "anchor": {"config": anchor, "lock": lock.get(anchor), "truth_kept": truth.get(anchor), "decides": "nothing"},
        "timing": {"wall_s_per_unit": {"median": float(np.median(wall)), "max": float(np.max(wall))},
                   "receive_s": {c: {"median": float(np.median(v)), "max": float(np.max(v))}
                                 for c, v in receive_s.items()}},
        "storage": {"kept_bytes_per_receive": {c: {"median": float(np.median(v)), "max": float(np.max(v))}
                                               for c, v in kept_bytes.items()}},
        "alpha_tracks_identical": by_loop,
    }  # fmt: skip
    no_ratio(out)
    return out


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s49_e3_pilot", description="s49, the E3-dev pilot")
    ap.add_argument("--run-dir", type=Path, required=True, help="the pilot's run: <results>/E3-dev/<run id>")
    args = ap.parse_args(argv)
    manifest, started, _ = _read(args.run_dir)
    rule = rule_commit()
    require_before(rule, started["started_utc"])
    code = git_state(CODE_PATHS)
    if code["dirty"]:
        raise PilotRefused(f"uncommitted changes under s49's paths: {code['dirty']}")
    meta = {"provenance": {"run_dir": str(args.run_dir), "run_id": manifest["run_id"],
                           "git_describe": manifest["git_describe"], "started_utc": started["started_utc"],
                           "rule": rule, "code": code}}  # fmt: skip
    return _common.save(STUDY, pilot(args.run_dir), meta)


if __name__ == "__main__":
    main()
