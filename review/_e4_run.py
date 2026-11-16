"""The E4-cal run loader: the one door every E4-cal analysis reads a run through.

`load_run(run_dir)` reads a run written by `gnssaudit.experiments.e4`; before any unit data, it refuses (RunRefused):
- a run that is not E4-cal's, by run id or by its manifest's spec; a development run (E4-dev) or an unconfirmatory run
  unless `allow_dev`, which only tests set; a development run on a root a confirmatory run draws from;
- on a confirmatory run, a broken pre-registration record: the rules and s39 each committed strictly before
  started_utc, s39 at the rules' pin, and git agreeing where the repository holds the run's code commit (`_git_verify`);
- anything held out (HeldOutRefused), unopened: configuration set B, segment B's recording, a pulsed family, a unit off
  the run's segments;
- an inconsistent or malformed record, and any unit file whose SHA-256 is not its done.json's.
A run whose summary reports a failed gate returns its gate record (`FailedGates`), and no unit is read. Under a
post-data exclusion (`EXCLUSIONS`), a confirmatory E4-cal run whose one failed gate failed on exactly the listed units
is checked in full, then scored without them: a cell that loses one gets E4's rule again on the units it keeps
(`_without`); `deviation_record` is what each analysis writes beside its result. A passing or excluded run returns an
`E4Run`, labelled "conditional, exploratory; front-end premise unresolved" (`E4Run.label`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from gnssaudit.experiments import e2, e4
from gnssaudit.provenance import canonical_json, run_id, sha256_file
from gnssaudit.registry import load_intervals

REPO = Path(__file__).resolve().parents[1]
E4_CAL_SPEC = REPO / "experiments" / "E4-cal.yaml"
CAL_EXPERIMENT, CAL_SET = "E4", "A"
DEV_EXPERIMENT, DEV_SET = "E4-dev", "dev"  # the development set: tests only
COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
CHANNEL_FILE = re.compile(r"(iw|track)_ch(\d+)\.parquet")  # a jammed unit's reduced columns, a clean twin's track


@dataclass(frozen=True)
class Exclusion:
    """A post-data exclusion for one run (module docstring): the run, the one gate that failed, the units it failed
    on, the decision and the label every result read under it carries."""

    run_id: str
    gate: str
    units: tuple[str, ...]
    decision: str
    label: str
    decided: str

    @property
    def preregistered_verdict(self) -> str:
        """What the analyses wrote, and still write beside, under the pre-registered loader."""
        return f"not scored: {self.gate}"


D57 = Exclusion(
    run_id="632fbcf2cf02",
    gate="G-warmup-lock[A]",
    units=("A-slow-slow_cw_0p1-50-A-r13", "A-slow-slow_cw_2-50-A-r13", "A-slow-slow_envelope-60-A-r13"),
    decision="D-57",
    label="post-data exclusion of one realization whose scored ghost never locked at the warm-up, decided by the owner "
          "on 10 Nov 2026 before any score was read (D-57)",
    decided="10 Nov 2026, the owner, after E4-cal's first analysis output (s40, ca1457c, 01:29:21 UTC) and the "
            "brainstorm D-56 requires; docs/6 D-57",
)  # fmt: skip
EXCLUSIONS: Mapping[str, Exclusion] = {D57.run_id: D57}  # by run id; nothing else is excluded from any run


class RunRefused(ValueError):
    """The directory is not an E4-cal run the analyses may read (module docstring): nothing is scored from it."""


class HeldOutRefused(RunRefused):
    """The run reaches the held-out split or a pulsed unit: refused unread."""


# ------------------------------------------------------------------------------------------------ the record
@dataclass(frozen=True)
class Segment:
    """A segment of the run: its interval, channels (ch -> (sys, signal, PRN)), ghost and real channels, and its
    times on recording time (start, onset, end: the spec's onset_s and the interval's bounds at the spec's rate)."""

    key: str
    interval: str
    channels: Mapping[int, tuple[str, str, int]]
    ghost_ch: tuple[int, ...]
    real_ch: tuple[int, ...]
    t0_s: float
    onset_s: float
    end_s: float
    clock: Mapping[str, Any]


@dataclass(frozen=True)
class ChannelFlags:
    """One channel of one unit (unit.json). `present`: its records were kept (an iw or track file); `unlocked`:
    excluded at the end of the warm-up. Ghosts only (None on a real channel): the own-track truth computed, the truth
    lost after onset + settle and whether it is within the rules' bar, C-1 (its record, and whether it was computed
    on n_min epochs or more and under the rules' bar; None without a clean twin). `identity`: None where the unit has
    no pair or the channel is not in both twins."""

    ch: int
    prn: int
    ghost: bool
    scored: bool
    present: bool
    unlocked: bool
    short_fit_set: bool
    fit_records: int | None
    truth_computed: bool | None
    lost_truth_s: float | None
    lost_truth_ok: bool | None
    c1: Mapping[str, Any] | None
    c1_ok: bool | None
    identity: bool | None


@dataclass(frozen=True)
class E4Unit:
    """One unit: its plan record (`record["unit"]`, e4.Unit), its cell (family-level, e.g. noise-70; None for a clean
    twin) and the summary's cell key, its times on recording time, its channels' flags and its verified files."""

    name: str
    dir: Path
    segment: str
    block: str
    cell: str | None
    cell_key: str | None
    family: str | None
    kind: str | None
    level: float | None
    mode: str
    tau_s: float | None
    layout: str
    realization: int
    clean: str | None
    onset_s: float
    settle_s: float
    first_target_s: float
    end_s: float
    scored_ghost_ch: tuple[int, ...]
    ghost_ch: tuple[int, ...]
    real_ch: tuple[int, ...]
    channels: Mapping[int, ChannelFlags]
    lock_ok: bool
    identity_rule: str | None
    files: frozenset[str]
    record: Mapping[str, Any]

    @property
    def is_clean(self) -> bool:
        return self.block == "clean"


@dataclass(frozen=True)
class Cell:
    """A cell's record in the summary (e4.aggregate), its truth-kept verdict checked against E4's rule."""

    key: str
    block: str
    cell: str
    layout: str
    mode: str
    realizations: tuple[int, ...]
    units: tuple[str, ...]
    clean_twins: tuple[str, ...]
    scored_ghost_ch: tuple[int, ...]
    truth_kept: bool
    lost_ghost_s_max: Mapping[str, float | None]
    c1_rms_max_cyc: Mapping[str, float | None] | None
    own_vs_plain_max_cyc: Mapping[str, float | None] | None


@dataclass(frozen=True)
class FailedGates:
    """A run whose summary reports a failed gate: its gate record, for the analyses to report; nothing is scored."""

    run_dir: Path
    run_id: str
    experiment: str
    label: str
    started: Mapping[str, Any]
    gates: Mapping[str, Mapping[str, Any]]
    failed: tuple[str, ...]
    git_verified: bool | str | None = None  # as E4Run's


@dataclass(frozen=True)
class E4Run:
    """A verified E4-cal run (module docstring)."""

    run_dir: Path
    run_id: str
    experiment: str
    dev: bool
    spec: Mapping[str, Any]
    spec_sha256: str  # of the spec's canonical JSON; the run id is its first 12 hex digits
    started: Mapping[str, Any]
    preregistered: Mapping[str, Mapping[str, str]]
    label: str
    gates: Mapping[str, Mapping[str, Any]]
    summary_sha256: str
    segments: Mapping[str, Segment]
    units: Mapping[str, E4Unit]
    cells: Mapping[str, Cell]
    index: Mapping[tuple[str, str | None, str, int], str]  # (block, cell, layout, realization) -> unit name
    # the pre-registration record against git: True, "unavailable" (no git or repository, or the run's code commit
    # absent from it), or None on an unconfirmatory run, which records none (and whose `preregistered` is empty)
    git_verified: bool | str | None = None
    # a post-data exclusion (EXCLUSIONS): the decision, its label, the gate record, the units dropped, the
    # pre-registered outcome and the recomputed cells with their recorded verdicts; None on every other run
    deviation: Mapping[str, Any] | None = None

    def _unit(self, unit: E4Unit | str) -> E4Unit:
        name = unit if isinstance(unit, str) else unit.name
        if name not in self.units:
            raise LookupError(f"{name} is no unit of run {self.run_id}")
        return self.units[name]

    def select(
        self,
        *,
        block: str | None = None,
        cell: str | None = None,
        family: str | None = None,
        level: float | None = None,
        layout: str | None = None,
        mode: str | None = None,
        realizations: Collection[int] | None = None,
    ) -> list[E4Unit]:
        """The units that match every given field, by block, cell, layout and realization."""
        out = [u for u in self.units.values()
               if (block is None or u.block == block) and (cell is None or u.cell == cell)
               and (family is None or u.family == family) and (level is None or u.level == level)
               and (layout is None or u.layout == layout) and (mode is None or u.mode == mode)
               and (realizations is None or u.realization in realizations)]  # fmt: skip
        return sorted(out, key=lambda u: (u.block, u.cell or "", u.layout, u.realization))

    def truth_kept(self, unit: E4Unit | str) -> bool:
        """The verdict of the unit's cell: a cell that lost its truth is reported, not scored."""
        u = self._unit(unit)
        if u.cell_key is None:
            raise ValueError(f"{u.name} is a clean twin: it has no cell")
        return self.cells[u.cell_key].truth_kept

    def iw_series(self, unit: E4Unit | str, ch: int) -> pa.Table:
        """Channel ch as the witness reads it (`e4.iw_input`: the reduced columns with t_rx_s, or a clean twin's full
        track reduced); a channel the unit did not keep is refused, and so is a file e4.iw_input would read that is not
        among the unit's verified files (an iw file beside a clean twin's track, say)."""
        u = self._unit(unit)
        f = u.channels.get(ch)
        if f is None or not f.present:
            raise LookupError(f"{u.name}: channel {ch} was not kept (unlocked at the warm-up, or not a channel)")
        name = f"iw_ch{ch}.parquet" if (u.dir / f"iw_ch{ch}.parquet").is_file() else f"track_ch{ch}.parquet"
        if name not in u.files:
            raise RunRefused(f"{u.name}: {name}, which e4.iw_input reads for channel {ch}, is not a verified file")
        return e4.iw_input(u.dir, ch, self.segments[u.segment].ghost_ch)

    def truth(self, unit: E4Unit | str, ghost_ch: int) -> pa.Table:
        """A ghost's truth on the unit's own track (TRUTH_EPOCH_SAT, one truth_id per unit)."""
        u = self._unit(unit)
        f = u.channels.get(ghost_ch)
        if f is None or not f.ghost:
            raise LookupError(f"{u.name}: channel {ghost_ch} is not a ghost channel")
        name = f"ghost_truth_ch{ghost_ch}.parquet"
        if name not in u.files:
            raise LookupError(
                f"{u.name}: ghost channel {ghost_ch} has no truth ({u.record['truth'].get(str(ghost_ch))})"
            )
        return pq.read_table(u.dir / name)

    def clean_twin(self, unit: E4Unit | str) -> E4Unit | None:
        """The clean twin a jammed unit pairs with (its realization and layout), None without one."""
        u = self._unit(unit)
        return None if u.clean is None else self.units[u.clean]

    def check_pinned(self, key: str, path: Path) -> None:
        """Refuse a pre-registered file that is not the one the run's started.json recorded (s40 checks its s39
        against the run). Meant for s39's JSON: the pre-registered rules file is amended after the run, so its later
        versions differ from the recorded one by design. An unconfirmatory run records none."""
        if key not in self.preregistered:
            raise RunRefused(f"run {self.run_id} records no pre-registered {key} (an unconfirmatory run records none)")
        want = self.preregistered[key]["sha256"]
        got = sha256_file(path)
        if got != want:
            raise RunRefused(f"{path}: SHA-256 {got}, not the {key} the run's started.json records ({want})")


# ------------------------------------------------------------------------------------------------ the loader
def e4_cal_run_id() -> str:
    """The run id `gnssaudit run` gives experiments/E4-cal.yaml (the hash of its canonical JSON)."""
    return run_id(_e4_cal_spec())


def _e4_cal_spec() -> dict[str, Any]:
    spec = yaml.safe_load(E4_CAL_SPEC.read_text())
    if not isinstance(spec, dict):
        raise RunRefused(f"{E4_CAL_SPEC} holds no spec")
    return spec


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise RunRefused(f"{path} is missing") from None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunRefused(f"{path} does not decode: {exc}") from None


def _keys(obj: Any, keys: Collection[str], what: str) -> dict[str, Any]:
    """obj as a mapping holding every key the loader reads from it; a malformed record is refused."""
    if not isinstance(obj, dict):
        raise RunRefused(f"{what} is malformed: not a mapping")
    missing = sorted(set(keys) - set(obj))
    if missing:
        raise RunRefused(f"{what} is malformed: no {missing}")
    return obj


GIT_ENV_DROP = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes] | None:
    """A git command in repo itself (no repository above it is searched), None when git is not installed."""
    env = {k: v for k, v in os.environ.items() if k not in GIT_ENV_DROP}
    env["GIT_CEILING_DIRECTORIES"] = str(Path(repo).resolve().parent)
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=60, check=False, env=env)
    except FileNotFoundError:
        return None


def _git_ok(repo: Path, what: str, *args: str, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[bytes]:
    """A git command in repo that must run and exit with one of `ok`; any other outcome refuses the run."""
    out = _git(repo, *args)
    if out is None or out.returncode not in ok:
        why = "git is not installed" if out is None else f"exit {out.returncode}: {out.stderr.decode().strip()!r}"
        raise RunRefused(f"{what}: git {' '.join(args[:2])} failed in {repo} ({why})")
    return out


def _git_verify(prereg: Mapping[str, Mapping[str, str]], describe: str, repo: Path) -> bool | str:
    """The pre-registration record against git in repo. The run's code commit is started.json's
    git_describe, resolved in repo. Where it resolves (the dev repository), each recorded commit must be there, be a
    commit, have the recorded committer time (%cI, as an instant), hold its path with the recorded SHA-256 and be an
    ancestor of the code commit: True, or the run is refused. "unavailable" only with no git, no repository at repo
    (no .git there), or a repository that lacks the code commit too (the public snapshot); a recorded commit it holds
    is still checked, the ancestry aside. A dirty code version, a .git that git cannot read, and any git failure other
    than a commit's absence refuse."""
    if describe.endswith("-dirty"):
        raise RunRefused(f"started.json's code version {describe!r} is a dirty tree's, and no confirmatory run starts "
                         f"on one")  # fmt: skip
    top = _git(repo, "rev-parse", "--git-dir")
    if top is None:
        return "unavailable"  # no git
    if top.returncode != 0:
        if not os.path.lexists(Path(repo) / ".git"):
            return "unavailable"  # no repository
        raise RunRefused(f"{repo} holds a .git that git cannot read (exit {top.returncode}: "
                         f"{top.stderr.decode().strip()!r})")  # fmt: skip
    found = _git_ok(repo, "the run's code commit", "rev-parse", "--verify", "--quiet", "--end-of-options",
                    f"{describe}^{{commit}}", ok=(0, 1))  # fmt: skip
    code = found.stdout.decode().strip() if found.returncode == 0 else None
    verdict: bool | str = True if code is not None else "unavailable"
    for key, r in sorted(prereg.items()):
        sha, rel = r["commit"], r["path"]
        exists = _git_ok(repo, key, "cat-file", "-e", sha, ok=(0, 1))
        if exists.returncode == 1:
            if exists.stderr.strip():
                raise RunRefused(f"{key}: git cat-file -e {sha[:12]} failed in {repo} "
                                 f"({exists.stderr.decode().strip()!r})")  # fmt: skip
            if code is not None:
                raise RunRefused(f"{key}: commit {sha[:12]} is not in {repo}, though the run's code commit "
                                 f"{describe} is")  # fmt: skip
            continue  # the public snapshot
        kind = _git_ok(repo, key, "cat-file", "-t", sha).stdout.decode().strip()
        if kind != "commit":
            raise RunRefused(f"{key}: {sha[:12]} is a {kind}, not a commit")
        when = _git_ok(repo, key, "show", "-s", "--format=%cI", sha).stdout.decode().strip()
        if _utc(when, f"{key}'s commit time") != _utc(r["committed_utc"], f"{key}'s committed_utc"):
            raise RunRefused(f"{key}: commit {sha[:12]} was made at {when}, not at {r['committed_utc']} as recorded")
        blob = _git(repo, "show", f"{sha}:{rel}")  # its bytes as e4.committed_before reads them
        if blob is None or blob.returncode != 0:
            raise RunRefused(f"{key}: commit {sha[:12]} holds no {rel}, the recorded path")
        got = hashlib.sha256(blob.stdout).hexdigest()
        if got != r["sha256"]:
            raise RunRefused(f"{key}: {rel} at commit {sha[:12]} hashes to {got}, not to {r['sha256']} as recorded")
        if code is not None:
            anc = _git_ok(repo, key, "merge-base", "--is-ancestor", sha, code, ok=(0, 1))
            if anc.returncode == 1:
                raise RunRefused(f"{key}: commit {sha[:12]} is not an ancestor of the run's code commit {describe} "
                                 f"({code[:12]})")  # fmt: skip
    return verdict


def _dev_roots() -> frozenset[int]:
    """The roots a development run must not draw from: e4.confirmatory_roots where this branch has it (a guard that
    fails closed), the configuration sets' roots otherwise."""
    guard = getattr(e4, "confirmatory_roots", None)
    if guard is None:
        return frozenset(int(v) for v in e4.CONFIG_SET_ROOTS.values())
    try:
        return frozenset(int(v) for v in guard())
    except ValueError as exc:
        raise RunRefused(f"the development set's root guard fails closed: {exc}") from None


def _same(a: Any, b: Any) -> bool:
    """Equal as JSON records (keys as strings, tuples as lists)."""
    return canonical_json(json.loads(json.dumps(a))) == canonical_json(json.loads(json.dumps(b)))


def _utc(when: Any, what: str) -> datetime:
    try:
        t = datetime.fromisoformat(str(when))
    except ValueError:
        raise RunRefused(f"{what} {when!r} is no ISO time") from None
    if t.tzinfo is None:
        raise RunRefused(f"{what} {when!r} has no time zone")
    return t


def _held_out(spec: Mapping[str, Any]) -> None:
    """Refuse what the spec holds out: configuration set B, a segment on segment B's recording, a pulsed family."""
    reasons = []
    if spec.get("config_set") == "B":
        reasons.append("configuration set B is held out")
    intervals = load_intervals()
    for key, seg in sorted(spec["segments"].items()):
        iv = intervals.get(str(seg["interval"]))
        if iv is None:
            raise RunRefused(f"segment {key}: interval {seg['interval']!r} is not registered")
        if (iv["dataset_id"], iv["file"]) in e4.HELD_OUT_RECORDINGS:
            reasons.append(f"segment {key} ({seg['interval']}) is on the held-out recording {iv['file']}")
    pulsed = sorted(f for f in spec["families"] if e4.family_kind(spec, f) in e4.PULSED)
    if pulsed:
        reasons.append(f"pulsed families {pulsed} run only after the freeze")
    if reasons:
        raise HeldOutRefused("; ".join(reasons) + ": E4-cal's analyses never read them")


def _preregistered(started: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """The pre-registration record in started.json: the rules and s39 at their paths, each committed strictly before
    the run's start, s39 the rules' pin."""
    rec = started.get("preregistered")
    if not isinstance(rec, dict):
        raise RunRefused("started.json holds no pre-registration record (a confirmatory E4 run records one)")
    if set(rec) != set(e4.PREREGISTERED):
        raise RunRefused(f"started.json's pre-registration record holds {sorted(rec)}; it must hold "
                         f"{sorted(e4.PREREGISTERED)} exactly")  # fmt: skip
    start = _utc(started["started_utc"], "started_utc")
    for key, rel in e4.PREREGISTERED.items():
        r = rec[key]
        if not isinstance(r, dict) or r.get("path") != rel:
            raise RunRefused(f"started.json's {key} record is not {rel}'s: {r}")
        if not COMMIT.fullmatch(str(r.get("commit"))) or not SHA256.fullmatch(str(r.get("sha256"))):
            raise RunRefused(f"started.json's {key} record has no commit or SHA-256: {r}")
        if not _utc(r.get("committed_utc"), f"{key}'s committed_utc") < start:
            raise RunRefused(f"{key} ({rel}) was last committed at {r['committed_utc']}, not before the run's start "
                             f"({started['started_utc']})")  # fmt: skip
    for key, sha in e4.PINNED.items():
        if rec[key]["sha256"] != sha:
            raise RunRefused(f"{key}: started.json records SHA-256 {rec[key]['sha256']}, not the rules' pin ({sha})")
    return rec


def _spec(run_dir: Path, dev: bool, manifest: Any) -> dict[str, Any]:
    """The run's spec: E4-cal's (by run id, and the manifest's when there is one), or a development run's manifest's."""
    if dev:
        if manifest is None:
            raise RunRefused(f"{run_dir}: a development run's spec is its manifest's, and it has none")
        spec = manifest.get("spec")
        if not isinstance(spec, dict) or run_id(spec) != run_dir.name:
            raise RunRefused(f"{run_dir}: its manifest's spec is not the one its run id names")
    else:
        spec = _e4_cal_spec()
        if manifest is not None and not _same(manifest.get("spec"), spec):
            raise RunRefused(f"{run_dir}: its manifest's spec is not experiments/E4-cal.yaml's")
    return _keys(spec, ("id", "config_set", "seed", "segments", "families", "rules", "onset_s"), f"{run_dir}'s spec")


def _segments(spec: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Segment]:
    intervals = load_intervals()
    out = {}
    for key, rec in sorted(spec["segments"].items()):
        iv = intervals[str(rec["interval"])]
        s0, s1, fs = int(iv["sample_start"]), int(iv["sample_end"]), float(rec["fs_hz"])
        sm = summary["segments"].get(key)
        if sm is None:
            raise RunRefused(f"summary.json has no segment {key}")
        sm = _keys(sm, ("clock", "channels", "ghost_ch"), f"summary.json's segment {key}")
        clock = _keys(sm["clock"], ("sample_start", "fs_native_hz"), f"summary.json's segment {key} clock")
        if int(clock["sample_start"]) != s0 or float(clock["fs_native_hz"]) != fs:
            raise RunRefused(f"segment {key}: the run's clock {clock} is not interval {rec['interval']}'s at "
                             f"{fs} Hz")  # fmt: skip
        channels = {int(ch): (str(v[0]), str(v[1]), int(v[2])) for ch, v in sm["channels"].items()}
        ghosts = tuple(int(c) for c in sm["ghost_ch"])
        t0 = s0 / fs  # e2._segment_survey's t0 and e4._times' end, on the same operands
        out[key] = Segment(key, str(rec["interval"]), channels, ghosts,
                           tuple(ch for ch in sorted(channels) if ch not in ghosts), t0, t0 + float(spec["onset_s"]),
                           t0 + (s1 - s0) / fs, clock)  # fmt: skip
    return out


def _verified(udir: Path, describe: str) -> frozenset[str]:
    """The unit's files, each hashing as its done.json records, under the run's code version."""
    done = _keys(_json(udir / "done.json"), ("describe", "files"), f"{udir}/done.json")
    if done.get("describe") != describe:
        raise RunRefused(f"{udir}: done under code {done.get('describe')!r}, not the run's {describe!r}")
    files = done["files"]
    if not isinstance(files, dict) or "unit.json" not in files:
        raise RunRefused(f"{udir}: done.json does not cover unit.json")
    for name, want in sorted(files.items()):
        path = udir / name
        if not path.is_file():
            raise RunRefused(f"{path}: missing, though done.json records it")
        got = sha256_file(path)
        if got != want:
            raise RunRefused(f"{path.name} of {udir.name}: SHA-256 {got}, done.json records {want}")
    return frozenset(files)


def _channels(
    rec: Mapping[str, Any], seg: Segment, files: frozenset[str], scored: tuple[int, ...], rules: Mapping[str, Any]
) -> dict[int, ChannelFlags]:
    kept = {int(m.group(2)) for f in files if (m := CHANNEL_FILE.fullmatch(f))}
    fit = rec["fit_set"]
    c1s = rec.get("ghost_check") or {}
    ident = rec.get("identity") or {}
    out = {}
    for ch, (_, _, prn) in sorted(seg.channels.items()):
        ghost, key = ch in seg.ghost_ch, str(ch)
        lost = rec["lost_ghost_s"].get(key) if ghost else None
        c1 = c1s.get(key) if ghost else None
        c1_ok = None
        if c1 is not None:
            c1_ok = ("rms_cyc" in c1 and int(c1["n"]) >= int(c1["n_min"])
                     and float(c1["rms_cyc"]) <= float(rules["c1_rms_max_cyc"]))  # fmt: skip
        out[ch] = ChannelFlags(
            ch=ch, prn=prn, ghost=ghost, scored=ch in scored, present=ch in kept, unlocked=ch in rec["unlocked"],
            short_fit_set=key in fit["short"], fit_records=fit["records"].get(key),
            truth_computed=bool(rec["truth"][key]["computed"]) if ghost and key in rec["truth"] else None,
            lost_truth_s=None if lost is None else float(lost),
            lost_truth_ok=None if not ghost else lost is not None and float(lost) <= float(rules["lost_truth_max_s"]),
            c1=c1, c1_ok=c1_ok, identity=bool(ident[key]["passed"]) if key in ident else None,
        )  # fmt: skip
    return out


def _unit(
    name: str, run_dir: Path, spec: Mapping[str, Any], segs: Mapping[str, Segment], entry: Mapping[str, Any],
    files: frozenset[str],
) -> E4Unit:  # fmt: skip
    udir = run_dir / "units" / name
    rec = _keys(
        _json(udir / "unit.json"),
        ("unit", "clock", "fit_set", "lost_ghost_s", "truth", "unlocked", "lock_ok"),
        f"{udir}/unit.json",
    )
    u = _keys(rec["unit"], ("name", "segment", "block", "family", "level", "mode", "tau_s", "layout", "realization",
                            "clean", "scored"), f"{udir}/unit.json's unit")  # fmt: skip
    _keys(rec["fit_set"], ("first_target_s", "short", "records"), f"{udir}/unit.json's fit_set")
    if u["name"] != name:
        raise RunRefused(f"{udir}: unit.json records unit {u['name']}")
    for k, v in (("block", u["block"]), ("family", u["family"]), ("level", u["level"]), ("mode", u["mode"]),
                 ("layout", u["layout"]), ("realization", u["realization"]),
                 *((k, rec.get(k)) for k in e4.UNIT_FIELDS)):  # fmt: skip
        if not _same(entry.get(k), v):
            raise RunRefused(f"summary.json's {name}.{k} is not its unit.json's")
    if u["segment"] not in segs:
        raise RunRefused(f"{udir}: unit.json records segment {u['segment']!r}, not one of the run's {sorted(segs)}")
    seg = segs[u["segment"]]
    if not _same(rec["clock"], seg.clock):
        raise RunRefused(f"{name}: its clock {rec['clock']} is not segment {seg.key}'s")
    first = float(rec["fit_set"]["first_target_s"])
    if first != seg.onset_s + e2.SETTLE_S:
        raise RunRefused(f"{name}: its first target {first} s is not the onset {seg.onset_s} s + {e2.SETTLE_S} s")
    clean = u["block"] == "clean"
    fam, lv = u["family"], u["level"]
    cell = None if clean else f"{fam}{'' if lv is None else f'-{float(lv):g}'}"
    scored = tuple(seg.ghost_ch[int(i)] for i in u["scored"])
    return E4Unit(
        name=name, dir=udir, segment=seg.key, block=str(u["block"]), cell=cell,
        cell_key=None if clean else name.rsplit("-r", 1)[0], family=fam,
        kind=None if fam is None else e4.family_kind(spec, fam), level=None if lv is None else float(lv),
        mode=str(u["mode"]), tau_s=u["tau_s"], layout=str(u["layout"]), realization=int(u["realization"]),
        clean=u["clean"], onset_s=seg.onset_s, settle_s=e2.SETTLE_S, first_target_s=first, end_s=seg.end_s,
        scored_ghost_ch=scored, ghost_ch=seg.ghost_ch, real_ch=seg.real_ch,
        channels=_channels(rec, seg, files, scored, spec["rules"]), lock_ok=bool(rec["lock_ok"]),
        identity_rule=rec.get("identity_rule"), files=files, record=rec,
    )  # fmt: skip


def _cells(
    summary: Mapping[str, Any], units: Mapping[str, E4Unit], spec: Mapping[str, Any]
) -> dict[str, Cell]:  # fmt: skip
    """The summary's cells, each verdict checked against E4's rule (e4._cell_kept) on its units' records."""
    mine: dict[str, list[E4Unit]] = {}
    for u in units.values():
        if u.cell_key is not None:
            mine.setdefault(u.cell_key, []).append(u)
    if set(mine) != set(summary["cells"]):
        raise RunRefused(f"summary.json's cells {sorted(summary['cells'])} are not its units' {sorted(mine)}")
    out = {}
    for key, us in sorted(mine.items()):
        c = _keys(summary["cells"][key], ("units", "clean_twins", "truth_kept", "lost_ghost_s_max", "c1_rms_max_cyc",
                                          "own_vs_plain_max_cyc"), f"summary.json's cell {key}")  # fmt: skip
        cleans = sorted({u.clean for u in us if u.clean is not None})
        scored = sorted({ch for u in us for ch in u.scored_ghost_ch})
        rule = e4._cell_kept([u.record for u in us], [units[n].record for n in cleans], spec["rules"],
                             {str(ch) for ch in scored})  # fmt: skip
        for k, v in rule.items():
            if not _same(c.get(k), v):
                raise RunRefused(f"summary.json's cell {key}: {k} {c.get(k)} is not E4's rule on its units ({v})")
        if sorted(c["units"]) != sorted(u.name for u in us) or c["clean_twins"] != cleans:
            raise RunRefused(f"summary.json's cell {key} does not list its units and clean twins")
        u0 = us[0]
        out[key] = Cell(key, u0.block, str(u0.cell), u0.layout, u0.mode, tuple(sorted(u.realization for u in us)),
                        tuple(sorted(u.name for u in us)), tuple(cleans), tuple(scored), bool(c["truth_kept"]),
                        c["lost_ghost_s_max"], c["c1_rms_max_cyc"], c["own_vs_plain_max_cyc"])  # fmt: skip
    return out


def _excludes(exc: Exclusion | None, dev: bool, started: Mapping[str, Any], failed: tuple[str, ...],
              gates: Mapping[str, Mapping[str, Any]]) -> bool:  # fmt: skip
    """Whether the run's failed gates are exactly the exclusion's case (module docstring): its one gate, failed on
    exactly its units, on a confirmatory E4-cal run."""
    if exc is None or dev or not started["confirmatory"] or failed != (exc.gate,):
        return False
    listed = gates[exc.gate].get("units_failed")
    return isinstance(listed, list) and sorted(str(n) for n in listed) == sorted(exc.units)


def _without(
    cells: Mapping[str, Cell], units: Mapping[str, E4Unit], spec: Mapping[str, Any], dropped: Collection[str]
) -> tuple[dict[str, Cell], dict[str, Any]]:  # fmt: skip
    """The cells once the dropped units are gone: a cell that lost one gets E4's rule (e4._cell_kept, unchanged) on
    the units it keeps and the clean twins they pair with; the others are as verified. With each recomputed cell's
    recorded and recomputed verdicts, for the record."""
    out: dict[str, Cell] = {}
    record: dict[str, Any] = {}
    for key, c in cells.items():
        gone = sorted(n for n in c.units if n in dropped)
        if not gone:
            out[key] = c
            continue
        us = [units[n] for n in c.units if n not in dropped]
        if not us:
            raise RunRefused(f"cell {key}: every unit is excluded ({gone}); no cell is left to score")
        cleans = sorted({u.clean for u in us if u.clean is not None})
        scored = sorted({ch for u in us for ch in u.scored_ghost_ch})
        rule = e4._cell_kept([u.record for u in us], [units[n].record for n in cleans], spec["rules"],
                             {str(ch) for ch in scored})  # fmt: skip
        out[key] = replace(c, realizations=tuple(sorted(u.realization for u in us)),
                           units=tuple(sorted(u.name for u in us)), clean_twins=tuple(cleans),
                           scored_ghost_ch=tuple(scored), truth_kept=bool(rule["truth_kept"]),
                           lost_ghost_s_max=rule["lost_ghost_s_max"], c1_rms_max_cyc=rule["c1_rms_max_cyc"],
                           own_vs_plain_max_cyc=rule["own_vs_plain_max_cyc"])  # fmt: skip
        record[key] = {"units_dropped": gone, "realizations": list(out[key].realizations),
                       "recorded": {"truth_kept": c.truth_kept, "lost_ghost_s_max": dict(c.lost_ghost_s_max),
                                    "realizations": list(c.realizations)},
                       "recomputed": {k: rule[k] for k in ("truth_kept", "lost_ghost_s_max", "c1_rms_max_cyc",
                                                            "own_vs_plain_max_cyc")}}  # fmt: skip
    return out, record


def deviation_record(run: E4Run | FailedGates) -> dict[str, Any]:
    """What an analysis writes beside its result (module docstring): `{"deviation": ...}` on a run read under a
    post-data exclusion (EXCLUSIONS), nothing on any other."""
    if not isinstance(run, E4Run) or run.deviation is None:
        return {}
    return {"deviation": json.loads(json.dumps(run.deviation))}


def _started(run_dir: Path) -> dict[str, Any]:
    """started.json, holding the code version, the start and a boolean confirmatory flag."""
    started = _json(run_dir / "started.json")
    if (
        not isinstance(started, dict)
        or not {"git_describe", "started_utc", "confirmatory"} <= set(started)
        or (not isinstance(started["confirmatory"], bool))
    ):
        raise RunRefused(f"{run_dir}/started.json does not record the code version, start and confirmatory flag")
    return started


def _summary(run_dir: Path) -> tuple[bytes, dict[str, Any]]:
    """summary.json's bytes and record: every part a mapping, every unit entry complete, the label E4's."""
    try:
        raw = (run_dir / "summary.json").read_bytes()
    except FileNotFoundError:
        raise RunRefused(f"{run_dir}: no summary.json (the run did not reach its aggregation)") from None
    try:
        summary = _keys(json.loads(raw), ("label", "segments", "units", "cells", "gates", "preregistered"),
                        f"{run_dir}/summary.json")  # fmt: skip
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunRefused(f"{run_dir}/summary.json does not decode: {exc}") from None
    for part in ("segments", "units", "cells"):
        _keys(summary[part], (), f"summary.json's {part}")
    for name, entry in summary["units"].items():
        _keys(entry, ("block", "family", "level", "mode", "layout", "realization", *e4.UNIT_FIELDS),
              f"summary.json's unit {name}")  # fmt: skip
    if summary.get("label") != e4.LABEL:
        raise RunRefused(f"summary.json's label {summary.get('label')!r} is not E4's ({e4.LABEL!r})")
    return raw, summary


def _planned(
    run_dir: Path, summary: Mapping[str, Any], on_disk: Collection[str], prereg: Mapping[str, Any] | None,
    started: Mapping[str, Any], manifest: Mapping[str, Any] | None,
) -> set[str]:  # fmt: skip
    """summary.json's units, once they are the unit directories and agree with started.json and the manifest."""
    planned, found = set(summary["units"]), {n for n in on_disk if not n.startswith("survey-")}
    if planned != found:
        raise RunRefused(f"summary.json's units and the unit directories differ: missing {sorted(planned - found)}, "
                         f"unplanned {sorted(found - planned)}")  # fmt: skip
    if not _same(summary["preregistered"], prereg):
        raise RunRefused("summary.json's pre-registration record is not started.json's")
    if manifest is not None:
        for k, v in (("run_id", run_dir.name), ("summary", summary), ("started_utc", started["started_utc"]),
                     ("git_describe", started["git_describe"])):  # fmt: skip
            if not _same(manifest.get(k), v):
                raise RunRefused(f"{run_dir}: manifest.json's {k} is not the run's")
    return planned


def _gates(run_dir: Path, summary: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    """summary.json's gate records, each with a boolean `passed`, and the failed gates' names, sorted."""
    gates = summary.get("gates")
    if not isinstance(gates, dict) or not gates or not all(isinstance(g.get("passed"), bool) for g in gates.values()):
        raise RunRefused(f"{run_dir}: summary.json records no gates")
    return gates, tuple(sorted(n for n, g in gates.items() if not g["passed"]))


def _index(units: Mapping[str, E4Unit]) -> dict[tuple[str, str | None, str, int], str]:
    """Each unit's name by (block, cell, layout, realization), once every clean twin is a unit of the run."""
    index: dict[tuple[str, str | None, str, int], str] = {}
    for u in units.values():
        if u.clean is not None and u.clean not in units:
            raise RunRefused(f"{u.name}: its clean twin {u.clean} is no unit of the run")
        key = (u.block, u.cell, u.layout, u.realization)
        if key in index:
            raise RunRefused(f"{u.name} and {index[key]} are one (block, cell, layout, realization)")
        index[key] = u.name
    return index


def load_run(run_dir: Path, *, allow_dev: bool = False, repo: Path | None = None) -> E4Run | FailedGates:
    """E4-cal's run at run_dir, verified (module docstring); its gate record if a gate failed. `repo` is the git
    repository the pre-registration record is checked in (this checkout by default)."""
    run_dir = Path(run_dir)
    experiment = run_dir.parent.name
    if experiment == CAL_EXPERIMENT:
        if run_dir.name != e4_cal_run_id():
            raise RunRefused(f"{run_dir}: not E4-cal's run, whose run id is {e4_cal_run_id()} "
                             f"(experiments/E4-cal.yaml)")  # fmt: skip
        dev = False
    elif experiment == DEV_EXPERIMENT:
        if not allow_dev:
            raise RunRefused(f"{run_dir}: a development run (E4-dev) is not E4-cal's; only tests pass allow_dev")
        dev = True
    else:
        raise RunRefused(f"{run_dir}: not an E4 run; E4-cal's is results/E4/{e4_cal_run_id()}")
    started = _started(run_dir)
    manifest = _json(run_dir / "manifest.json") if (run_dir / "manifest.json").exists() else None
    if manifest is not None:
        manifest = _keys(manifest, ("spec", "run_id", "summary", "started_utc", "git_describe"),
                         f"{run_dir}/manifest.json")  # fmt: skip
    spec = _spec(run_dir, dev, manifest)
    _held_out(spec)
    want = DEV_SET if dev else CAL_SET
    if spec.get("config_set") != want or spec.get("id") != experiment:
        raise RunRefused(f"{run_dir}: spec of experiment {spec.get('id')!r}, configuration set "
                         f"{spec.get('config_set')!r}; {experiment} runs set {want}")  # fmt: skip
    if dev and int(spec["seed"]) in _dev_roots():
        raise RunRefused(f"{run_dir}: a development run on root {spec['seed']}, which a confirmatory run draws from")
    if dev and started["confirmatory"]:
        raise RunRefused(f"{run_dir}: development data is never confirmatory, but started.json says so")
    if not started["confirmatory"] and not allow_dev:
        raise RunRefused(f"{run_dir}: an unconfirmatory run (started.json: confirmatory false)")
    prereg: dict[str, dict[str, str]] | None = None
    git_verified: bool | str | None = None
    if started["confirmatory"]:
        prereg = _preregistered(started)
        git_verified = _git_verify(prereg, str(started["git_describe"]), REPO if repo is None else repo)
    elif "preregistered" in started:
        raise RunRefused(f"{run_dir}: an unconfirmatory run's started.json holds a pre-registration record, which "
                         f"e4.run_e4 records for a confirmatory run only")  # fmt: skip

    keys = set(spec["segments"])
    if not (run_dir / "units").is_dir():
        raise RunRefused(f"{run_dir}: no units directory")
    on_disk = sorted(p.name for p in (run_dir / "units").iterdir())
    stray = [n for n in on_disk if n not in {f"survey-{k}" for k in keys} and not any(n.startswith(f"{k}-")
                                                                                       for k in keys)]  # fmt: skip
    if stray:
        raise HeldOutRefused(f"unit directories {stray} are not on the run's segments {sorted(keys)}: refused "
                             f"unopened (run 3's B-* units are segment B's)")  # fmt: skip
    raw, summary = _summary(run_dir)
    if not set(summary["segments"]) <= keys:
        raise HeldOutRefused(f"summary.json holds segments {sorted(summary['segments'])}, beyond {sorted(keys)}")
    for name, entry in summary["units"].items():
        if not any(name.startswith(f"{k}-") for k in keys):
            raise HeldOutRefused(f"summary.json's unit {name} is not on the run's segments {sorted(keys)}")
        if entry["family"] is not None and entry["family"] not in spec["families"]:  # so _held_out saw its kind
            raise RunRefused(f"summary.json's unit {name}: family {entry['family']!r} is not the spec's")
    planned = _planned(run_dir, summary, on_disk, prereg, started, manifest)

    gates, failed = _gates(run_dir, summary)
    exc = EXCLUSIONS.get(run_dir.name)
    excluding = bool(failed) and _excludes(exc, dev, started, failed, gates)
    if failed and not excluding:
        return FailedGates(run_dir, run_dir.name, experiment, str(summary["label"]), started, gates, failed,
                           git_verified)  # fmt: skip
    if manifest is None and not excluding:  # a run excluded from aborted on its failed gate: it has none
        raise RunRefused(f"{run_dir}: its gates passed but it has no manifest.json: the run did not finish")

    describe = str(started["git_describe"])
    files = {name: _verified(run_dir / "units" / name, describe) for name in sorted(planned)}
    segs = _segments(spec, summary)
    units = {name: _unit(name, run_dir, spec, segs, summary["units"][name], files[name]) for name in sorted(planned)}
    cells = _cells(summary, units, spec)  # every check on every unit, the excluded ones too
    label = str(summary["label"])
    deviation: dict[str, Any] | None = None
    if excluding:
        assert exc is not None
        unlocked = sorted(n for n, u in units.items() if not u.lock_ok)
        if unlocked != sorted(exc.units):
            raise RunRefused(f"{run_dir}: the units recorded with lock_ok false are {unlocked}, not {exc.gate}'s "
                             f"units_failed {sorted(exc.units)}")  # fmt: skip
        cells, recomputed = _without(cells, units, spec, exc.units)
        units = {n: u for n, u in units.items() if n not in exc.units}
        label = f"{label}; {exc.label}"
        deviation = {"decision": exc.decision, "label": exc.label, "decided": exc.decided, "gate": exc.gate,
                     "gate_record": gates[exc.gate], "units_excluded": sorted(exc.units),
                     "preregistered_verdict": exc.preregistered_verdict, "cells_recomputed": recomputed}  # fmt: skip
    index = _index(units)
    return E4Run(
        run_dir=run_dir, run_id=run_dir.name, experiment=experiment, dev=dev, spec=spec,
        spec_sha256=hashlib.sha256(canonical_json(spec).encode()).hexdigest(), started=started,
        preregistered=prereg or {}, label=label, gates=gates,
        summary_sha256=hashlib.sha256(raw).hexdigest(), segments=segs, units=units,
        cells=cells, index=index, git_verified=git_verified, deviation=deviation,
    )  # fmt: skip
