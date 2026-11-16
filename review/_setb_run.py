"""Set B's run loader: the one door set B's scorer reads a run through, once the freeze is recorded.

`load_setb_run(run_dir, freeze=..., repo=...)` is E4-cal's loader (`_e4_run.load_run`) with set B's checks in place of
E4-cal's held-out guard and run id. It refuses (`RunRefused`), before it opens a run file: a `freeze` other than the one
`_setb_guard.require_frozen(repo)` gives now; E4-cal's run, a development run (E4-dev) or another experiment's; a run
that is not the committed set B spec's (experiments/E4-heldout.yaml at HEAD, unedited, experiment E4, configuration
set B, segment B alone, last committed after the freeze record and, where the run's code commit resolves, its ancestor).
Before it reads a unit: an unconfirmatory run; a started.json pre-registration record that is not `e4.PREREGISTERED_B`,
each file committed before the start, at `e4.PINNED_B`'s pins and HEAD's SHA-256s, so a run started before the freeze is
refused by its own record; a unit off segment B, unopened (`OffSegmentRefused`); reserve rounds or a pulsed CW reading
that are not the run's; a malformed record or a unit file off its done.json SHA-256. The scorer checks its paths.

A clipped pulsed twin loads (unit.json records `clip` and done.json covers it alone; its cell is not truth-kept). A run
with failed gates gives its `FailedGates`, one that passed them without manifest.json is refused, any other a `SetBRun`.
The reading file's order against the units' files is beside, deciding nothing (a faithful copy may lose file times).
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gnssaudit.experiments import e4
from gnssaudit.provenance import canonical_json, run_id
from gnssaudit.registry import load_intervals
from review._e4_run import (
    COMMIT,
    DEV_EXPERIMENT,
    SHA256,
    E4Run,
    E4Unit,
    FailedGates,
    RunRefused,
    _cells,
    _gates,
    _git,
    _git_ok,
    _git_verify,
    _index,
    _json,
    _keys,
    _planned,
    _same,
    _segments,
    _started,
    _summary,
    _unit,
    _utc,
    _verified,
)
from review._setb_guard import D20_FILE, MANIFEST_FILE, Freeze, FreezeRefused, require_frozen

REPO = Path(__file__).resolve().parents[1]
SETB_SPEC_REL = "experiments/E4-heldout.yaml"
SETB_EXPERIMENT, SETB_SET, SETB_SEGMENT = "E4", "B", "B"
SPEC_KEYS = ("id", "config_set", "seed", "segments", "families", "rules", "onset_s")
SETB_ANALYSIS_FILE = e4.SETB_ANALYSIS  # set B's analysis commit and the scorer's paths
PULSED_CW_READING_FILE = e4.PULSED_CW_READING  # in the run directory, written before any unit


class OffSegmentRefused(RunRefused):
    """A unit directory, summary unit or summary segment that is not segment B's: refused by its name, unopened."""


@dataclass(frozen=True)
class SetBRun(E4Run):
    """A verified set B run: E4-cal's record type, with the pulsed CW reading's order reported beside it (module
    docstring)."""

    pulsed_cw_reading_order: Mapping[str, Any] = field(kw_only=True)


# ------------------------------------------------------------------------------------------- the freeze and spec
def _same_freeze(freeze: Freeze, repo: Path) -> None:
    """The freeze given must be the one the repository's guard gives now (module docstring)."""
    if not isinstance(freeze, Freeze):
        raise TypeError(f"freeze must be review._setb_guard.Freeze, from require_frozen, not {type(freeze).__name__}")
    try:
        now = require_frozen(repo)
    except FreezeRefused as exc:
        raise RunRefused(f"set B is not open in {repo}: {exc} (require_frozen refused)") from exc
    if now != freeze:
        raise RunRefused(f"the Freeze given is not the freeze {repo} holds now ({now})")


def _at_head(repo: Path, rel: str, why: str) -> bytes:
    """The bytes of `rel` committed at HEAD of repo, which its working copy must equal."""
    head = _git(repo, "show", f"HEAD:{rel}")
    if head is None or head.returncode != 0:
        raise RunRefused(f"{rel} is not committed at HEAD of {repo}: {why}")
    path = repo / rel
    if not path.is_file() or path.read_bytes() != head.stdout:
        raise RunRefused(f"{rel}: the working copy differs from HEAD, an uncommitted edit")
    return head.stdout


def _committed_spec(repo: Path) -> dict[str, Any]:
    """experiments/E4-heldout.yaml as committed at HEAD, its working copy that commit's, and set B's."""
    head = _at_head(repo, SETB_SPEC_REL, "set B's spec is committed after registry/d20.yaml")
    try:
        doc = yaml.safe_load(head)
    except yaml.YAMLError as exc:
        raise RunRefused(f"{SETB_SPEC_REL} is not valid YAML: {exc}") from None
    spec = _keys(doc, SPEC_KEYS, SETB_SPEC_REL)
    if spec["id"] != SETB_EXPERIMENT or spec["config_set"] != SETB_SET:
        raise RunRefused(f"{SETB_SPEC_REL} is not set B's spec: experiment {spec['id']!r}, configuration set "
                         f"{spec['config_set']!r}")  # fmt: skip
    if int(spec["seed"]) != int(e4.CONFIG_SET_ROOTS[SETB_SET]):
        raise RunRefused(f"{SETB_SPEC_REL}: root {spec['seed']}, not set B's {e4.CONFIG_SET_ROOTS[SETB_SET]}")
    segs = spec["segments"]
    if not isinstance(segs, dict) or set(segs) != {SETB_SEGMENT}:
        raise RunRefused(f"{SETB_SPEC_REL}: segments {sorted(segs) if isinstance(segs, dict) else segs}, not "
                         f"segment B alone")  # fmt: skip
    iv = load_intervals().get(str(_keys(segs[SETB_SEGMENT], ("interval",), "segment B")["interval"]))
    if iv is None or (iv["dataset_id"], iv["file"]) not in e4.HELD_OUT_RECORDINGS:
        raise RunRefused(f"{SETB_SPEC_REL}: segment B's interval {segs[SETB_SEGMENT]['interval']!r} is not on "
                         f"segment B's recording {sorted(e4.HELD_OUT_RECORDINGS)}")  # fmt: skip
    return spec


def setb_run_id(repo: Path) -> str:
    """The run id `gnssaudit run` gives set B's committed spec (module docstring) in repo."""
    return run_id(_committed_spec(Path(repo)))


def _spec_after_d20(repo: Path, freeze: Freeze) -> str:
    """The commit that last changed set B's spec, a descendant of the commit that added registry/d20.yaml (or it)."""
    last = _git_ok(repo, "set B's spec", "log", "-1", "--format=%H", "--", SETB_SPEC_REL).stdout.decode().strip()
    if not COMMIT.fullmatch(last):
        raise RunRefused(f"{SETB_SPEC_REL}: git log names no commit that last changed it ({last!r})")
    anc = _git_ok(repo, "set B's spec", "merge-base", "--is-ancestor", freeze.d20_commit, last, ok=(0, 1))
    if anc.returncode == 1:
        raise RunRefused(f"{SETB_SPEC_REL} was last committed at {last[:12]}, which does not descend from "
                         f"registry/d20.yaml's commit {freeze.d20_commit[:12]}: its survey values are read after the "
                         f"freeze is recorded")  # fmt: skip
    return last


def _code_commit(repo: Path, describe: str) -> str:
    """The run's code commit, which resolves in repo (`_git_verify` returned True)."""
    found = _git_ok(repo, "the run's code commit", "rev-parse", "--verify", "--quiet", "--end-of-options",
                    f"{describe}^{{commit}}")  # fmt: skip
    return found.stdout.decode().strip()


def _spec_in_code(repo: Path, last: str, code: str, describe: str) -> None:
    """The spec's last commit is an ancestor of the run's code commit (or it)."""
    anc = _git_ok(repo, "set B's spec", "merge-base", "--is-ancestor", last, code, ok=(0, 1))
    if anc.returncode == 1:
        raise RunRefused(f"set B's spec ({SETB_SPEC_REL}) was last committed at {last[:12]}, which is not an ancestor "
                         f"of the run's code commit {describe} ({code[:12]}): the run did not start from it")  # fmt: skip


def _last_in_code(repo: Path, prereg: Mapping[str, Mapping[str, str]], code: str, describe: str) -> None:
    """Each recorded commit is its file's last change at the run's code commit, as the runner records it at its start
    (e4.committed_before, at HEAD, the code commit of a clean tree)."""
    for key, r in sorted(prereg.items()):
        last = _git_ok(repo, key, "log", "-1", "--format=%H", code, "--", r["path"]).stdout.decode().strip()
        if last != r["commit"]:
            raise RunRefused(f"{key}: started.json records {r['path']} at commit {r['commit'][:12]}, not its last change "
                             f"at the run's code commit {describe} ({last[:12] or 'none'}), which the runner "
                             f"records")  # fmt: skip


# --------------------------------------------------------------------------------------------- the record
def _r1() -> tuple[Mapping[str, str], Mapping[str, Any]]:
    """The runner's set B mapping and pins, read now, not at import."""
    files, pins = e4.PREREGISTERED_B, e4.PINNED_B
    if not set(pins) <= set(files):
        raise RunRefused(f"e4.PINNED_B pins {sorted(set(pins) - set(files))}, which PREREGISTERED_B does not record")
    return files, pins


def _key_of(files: Mapping[str, str], rel: str) -> str:
    keys = [k for k, v in files.items() if v == rel]
    if len(keys) != 1:
        raise RunRefused(f"e4.PREREGISTERED_B records {rel} under {keys}, not under one key")
    return keys[0]


def _preregistered_b(started: Mapping[str, Any], freeze: Freeze, repo: Path) -> dict[str, dict[str, str]]:
    """Set B's record in started.json (module docstring)."""
    files, pins = _r1()
    rec = started.get("preregistered")
    if not isinstance(rec, dict):
        raise RunRefused("started.json holds no pre-registration record (a confirmatory set B run records one)")
    if set(rec) != set(files):
        raise RunRefused(f"started.json's pre-registration record holds {sorted(rec)}, not set B's {sorted(files)} "
                         f"(e4.PREREGISTERED_B)")  # fmt: skip
    start = _utc(started["started_utc"], "started_utc")
    for key, rel in files.items():
        r = rec[key]
        if not isinstance(r, dict) or r.get("path") != rel:
            raise RunRefused(f"started.json's {key} record is not {rel}'s: {r}")
        if not COMMIT.fullmatch(str(r.get("commit"))) or not SHA256.fullmatch(str(r.get("sha256"))):
            raise RunRefused(f"started.json's {key} record has no commit or SHA-256: {r}")
        if not _utc(r.get("committed_utc"), f"{key}'s committed_utc") < start:
            raise RunRefused(f"{key} ({rel}) was last committed at {r['committed_utc']}, not before the run's start "
                             f"{started['started_utc']}: a run starts after its files are committed")  # fmt: skip
    for key, sha in pins.items():
        if not (isinstance(sha, str) and SHA256.fullmatch(sha)):
            raise RunRefused(f"{key}: set B's pin is {sha!r}, not a SHA-256: {files[key]} is not pinned yet, and no set "
                             f"B run is read before it is (e4.PINNED_B)")  # fmt: skip
        if rec[key]["sha256"] != sha:
            raise RunRefused(f"{key}: started.json records SHA-256 {rec[key]['sha256']}, not set B's pin {sha} "
                             f"(e4.PINNED_B)")  # fmt: skip
    man = _key_of(files, MANIFEST_FILE)
    if rec[man]["sha256"] != freeze.manifest_sha256:
        raise RunRefused(f"{man}: started.json records {MANIFEST_FILE} at SHA-256 {rec[man]['sha256']}, not the "
                         f"manifest registry/d20.yaml records ({freeze.manifest_sha256})")  # fmt: skip
    for rel, why in ((e4.PREREGISTRATION_FILE, "the frozen file the guard verified"),
                     (D20_FILE, "the file the guard verified"),
                     (SETB_ANALYSIS_FILE, "set B's analysis record, committed before set B runs")):  # fmt: skip
        key, want = _key_of(files, rel), hashlib.sha256(_at_head(repo, rel, why)).hexdigest()
        if rec[key]["sha256"] != want:
            raise RunRefused(f"{key}: started.json records {rel} at SHA-256 {rec[key]['sha256']}, not HEAD's ({want}, "
                             f"{why})")  # fmt: skip
    return rec


# ------------------------------------------------------------------------------------ the runner's hand-off
def _reserve_rounds(run_dir: Path, spec: Mapping[str, Any], summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The reserve rule's rounds: the summary's `lock_reserve.rounds` must be the run's lock_reserve/round_N.json files,
    in order and none missing, and the units with a reserve record exactly those of the groups the rounds replaced; []
    for a spec without the key."""
    rounds_dir = run_dir / e4.RESERVE_DIR
    on_disk = sorted(p.name for p in rounds_dir.glob("round_*.json")) if rounds_dir.is_dir() else []
    if e4.RESERVE_KEY not in spec:
        if "lock_reserve" in summary or on_disk:
            raise RunRefused(f"{run_dir}: a reserve record under a spec without {e4.RESERVE_KEY}")
        return []
    rec = _keys(summary.get("lock_reserve"), ("rounds",), "summary.json's lock_reserve")
    rounds = rec["rounds"]
    if not isinstance(rounds, list) or not all(isinstance(r, dict) for r in rounds):
        raise RunRefused("summary.json's lock_reserve.rounds is malformed: not a list of rounds")
    want = [f"round_{n}.json" for n in range(1, len(rounds) + 1)]
    if on_disk != sorted(want):
        raise RunRefused(f"{rounds_dir}: round files {on_disk}, not the summary's {want} (the reserve rule)")
    for name, r in zip(want, rounds, strict=True):
        if not _same(_json(rounds_dir / name), r):
            raise RunRefused(f"{rounds_dir / name}: not summary.json's round")
    latest: dict[str, tuple[int, list[str]]] = {}
    for r in rounds:
        for g in _keys(r, ("replaced",), "a reserve round")["replaced"]:
            g = _keys(g, ("group", "entry", "units", "pulsed_cw_reading"), "a reserve round's replaced group")
            if not isinstance(g["units"], list) or not isinstance(g["pulsed_cw_reading"], list):
                raise RunRefused(f"reserve group {g['group']}: units and pulsed_cw_reading are lists")
            latest[str(g["group"])] = (g["entry"], [str(n) for n in g["units"]])
    want_units = {n: (grp, entry) for grp, (entry, names) in latest.items() for n in names}
    have = {n: u["reserve"] for n, u in summary["units"].items() if isinstance(u, dict) and "reserve" in u}
    if set(have) != set(want_units):
        raise RunRefused(f"summary.json's units with a reserve record {sorted(have)} are not the units its rounds "
                         f"replaced {sorted(want_units)} (the reserve rule)")  # fmt: skip
    for n, r in have.items():
        r = _keys(r, ("group", "entry"), f"summary.json's unit {n}'s reserve record")
        if (r["group"], r["entry"]) != want_units[n]:
            raise RunRefused(f"{n}: its reserve record ({r['group']}, entry {r['entry']}) is not its group's latest "
                             f"round's {want_units[n]} (the reserve rule)")  # fmt: skip
    return rounds


def _pulsed_cw_reading(run_dir: Path, summary: Mapping[str, Any], rounds: list[dict[str, Any]]) -> Path:
    """The pulsed CW's reading (module docstring): the summary's list, pulsed_cw_reading.json's (that file) with each
    replaced unit's entry from its latest reserve round."""
    reading = summary.get("pulsed_cw_reading")
    if not isinstance(reading, list):
        raise RunRefused(f"summary.json records no pulsed CW reading (a list, {PULSED_CW_READING_FILE}'s)")  # fmt: skip
    path = run_dir / PULSED_CW_READING_FILE
    recorded = _json(path)
    try:
        want = e4.reading_after(recorded, rounds)
    except (KeyError, TypeError, ValueError) as exc:
        raise RunRefused(f"{path} and the reserve rounds do not give one reading: {exc!r}") from None
    if not _same(want, reading):
        raise RunRefused(f"{path}: not summary.json's pulsed_cw_reading, with each unit the reserve rule moved "
                         f"read on its latest entry")  # fmt: skip
    return path


def _reading_order(path: Path, run_dir: Path, planned: Collection[str]) -> dict[str, Any]:
    """The reading file's order against the units' files (module docstring), reported and deciding nothing."""
    at = path.stat().st_mtime_ns
    older = sorted(name for name in planned
                   if any(f.is_file() and f.stat().st_mtime_ns < at for f in (run_dir / "units" / name).rglob("*")))  # fmt: skip
    return {"older_units": older, "decides": "nothing"}


def _clipped(u: E4Unit) -> None:
    """A unit whose unit.json records a clip is a clipped pulsed twin (module docstring)."""
    clip = u.record["clip"]
    if u.is_clean or u.kind not in e4.PULSED:
        raise RunRefused(f"{u.name}: unit.json records a clip, and only a pulsed jammed twin's clip is recorded; any "
                         f"other twin's clip fails its unit")  # fmt: skip
    if not (isinstance(clip, dict) and set(clip) == {"count", "first_sample"}
            and all(type(v) is int for v in clip.values()) and clip["count"] >= 1 and clip["first_sample"] >= 0):  # fmt: skip
        raise RunRefused(f"{u.name}: unit.json's clip {clip!r} is not {{count >= 1, first_sample >= 0}}")
    if u.record.get("clip_count") != clip["count"]:
        raise RunRefused(f"{u.name}: unit.json's clip_count {u.record.get('clip_count')!r} is not its clip's count")
    if u.files != {"unit.json"}:
        raise RunRefused(f"{u.name}: a clipped twin is not received, yet done.json records "
                         f"{sorted(u.files - {'unit.json'})}")  # fmt: skip


# ------------------------------------------------------------------------------------------------ the loader
def load_setb_run(run_dir: Path, *, freeze: Freeze, repo: Path | None = None) -> SetBRun | FailedGates:
    """Set B's run at run_dir, verified (module docstring); its gate record if a gate failed. `freeze` is
    `require_frozen(repo)`'s, `repo` the repository set B's spec, the freeze and the record are checked in (this
    checkout by default)."""
    run_dir, repo = Path(run_dir), REPO if repo is None else Path(repo)
    _same_freeze(freeze, repo)
    experiment = run_dir.parent.name
    if experiment == DEV_EXPERIMENT:
        raise RunRefused(f"{run_dir}: a development run (E4-dev) is no set B run")
    if experiment != SETB_EXPERIMENT:
        raise RunRefused(f"{run_dir}: not an E4 run; set B's is results/E4/<the committed set B spec's run id>")
    if f"{experiment}/{run_dir.name}" == freeze.e4_cal_run_id:
        raise RunRefused(f"{run_dir}: E4-cal's run ({freeze.e4_cal_run_id}, as registry/d20.yaml records it) "
                         f"is set A's, not set B's")  # fmt: skip
    spec = _committed_spec(repo)
    last = _spec_after_d20(repo, freeze)
    want = run_id(spec)
    if run_dir.name != want:
        raise RunRefused(f"{run_dir}: not set B's run, whose run id is {want} ({SETB_SPEC_REL} committed)")

    started = _started(run_dir)
    if not started["confirmatory"]:
        raise RunRefused(f"{run_dir}: an unconfirmatory run (started.json: confirmatory false); set B is confirmatory")
    manifest = _json(run_dir / "manifest.json") if (run_dir / "manifest.json").exists() else None
    if manifest is not None:
        manifest = _keys(manifest, ("spec", "run_id", "summary", "started_utc", "git_describe"),
                         f"{run_dir}/manifest.json")  # fmt: skip
        if not _same(manifest["spec"], spec):
            raise RunRefused(f"{run_dir}: its manifest's spec is not {SETB_SPEC_REL}'s")
    prereg = _preregistered_b(started, freeze, repo)
    describe = str(started["git_describe"])
    git_verified = _git_verify(prereg, describe, repo)
    if git_verified is True:
        code = _code_commit(repo, describe)
        _last_in_code(repo, prereg, code, describe)
        _spec_in_code(repo, last, code, describe)

    keys = set(spec["segments"])
    if not (run_dir / "units").is_dir():
        raise RunRefused(f"{run_dir}: no units directory")
    on_disk = sorted(p.name for p in (run_dir / "units").iterdir())
    stray = [n for n in on_disk if n != f"survey-{SETB_SEGMENT}" and not n.startswith(f"{SETB_SEGMENT}-")]
    if stray:
        raise OffSegmentRefused(f"unit directories {stray} are not on segment B: refused by name, unopened")
    raw, summary = _summary(run_dir)
    if not set(summary["segments"]) <= keys:
        raise OffSegmentRefused(f"summary.json holds segments {sorted(summary['segments'])}, beyond segment B's "
                                f"{sorted(keys)}")  # fmt: skip
    for name, entry in summary["units"].items():
        if not name.startswith(f"{SETB_SEGMENT}-"):
            raise OffSegmentRefused(f"summary.json's unit {name} is not on segment B")
        if entry["family"] is not None and entry["family"] not in spec["families"]:
            raise RunRefused(f"summary.json's unit {name}: family {entry['family']!r} is not the spec's")
    planned = _planned(run_dir, summary, on_disk, prereg, started, manifest)
    reading = _pulsed_cw_reading(run_dir, summary, _reserve_rounds(run_dir, spec, summary))

    gates, failed = _gates(run_dir, summary)
    if failed:
        return FailedGates(run_dir, run_dir.name, experiment, str(summary["label"]), started, gates, failed,
                           git_verified)  # fmt: skip
    if manifest is None:
        raise RunRefused(f"{run_dir}: its gates passed but it has no manifest.json: the run did not finish")

    order = _reading_order(reading, run_dir, sorted(planned))
    files = {name: _verified(run_dir / "units" / name, describe) for name in sorted(planned)}
    segs = _segments(spec, summary)
    units = {name: _unit(name, run_dir, spec, segs, summary["units"][name], files[name]) for name in sorted(planned)}
    for u in units.values():
        if "clip" in u.record:
            _clipped(u)
    index = _index(units)
    return SetBRun(
        run_dir=run_dir, run_id=run_dir.name, experiment=experiment, dev=False, spec=spec,
        spec_sha256=hashlib.sha256(canonical_json(spec).encode()).hexdigest(), started=started,
        preregistered=prereg, label=str(summary["label"]), gates=gates,
        summary_sha256=hashlib.sha256(raw).hexdigest(), segments=segs, units=units,
        cells=_cells(summary, units, spec), index=index, git_verified=git_verified, pulsed_cw_reading_order=order,
    )  # fmt: skip
