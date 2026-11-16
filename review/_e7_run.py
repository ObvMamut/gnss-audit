"""E7's run loader: reads an E7 run, or E7-dev's for the pilot (s57), after the checks below.

E7's runs have E3's layout (`experiments.e3`, reused by `experiments.e7`): units/<unit>/<config>/iw_ch<ch>.parquet and
ghost_truth_ch<ch>.parquet, unit.json and done.json per unit, started.json, summary.json and the manifest. The loader
builds on E3's (`review._e3_run`: `Receiver`, `Unit`, `Series`, `E3Run`) and E4's checks (`review._e4_run`).
`load_e3_run` names its experiment and files in its body, so this loader repeats its sequence for E7 and adds the checks
marked "beyond E3's", among them reading the ghost channels from the first receive that holds every ghost's track.

Refused before any unit is read:
- held-out material: set B, a segment on the held-out recording, a pulsed family (`review._e4_run._held_out`) and,
  beyond E3's, a unit directory or summary unit named on no segment of the run (such as a B-* unit), refused unopened;
- a run that is not E7's: an E7-dev run unless `allow_dev` (only tests pass it), an E7-dev run marked confirmatory, any
  other experiment; `load_e7_pilot` reads E7-dev only and refuses E7's own run;
- beyond E3's, unit directories that are not the summary's units;
- on a confirmatory run, a pre-registration record that does not stand: the summary's record must name exactly the
  runner's pre-registered files (`experiments.e7.PREREGISTERED_E7`; refused if the runner names none), each with a path,
  commit and SHA-256; started.json must hold the same record, each file committed strictly before started_utc; and git
  must bear it out (`review._e4_run._git_verify`; a dirty code version is refused);
- a unit whose files do not hash as its done.json records, or done under another code version, or whose unit.json does
  not record it under the run's configurations.

Gives `E7Run`, an `E3Run` whose units are `E7Unit`s (with `f_hz`, the family's sweep centre), the spec's `families` and
the second receiver's files: `pocket_files` (unit -> PRN -> path, those done.json covers) and `pocket_unverified`
(those it does not: set aside, never read). Results read through it are "conditional, exploratory; front-end premise
unresolved" (`experiments.e4.LABEL`).
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from gnssaudit.truth.rxtime import TwinClock
from review._e3_run import E3Run, Receiver, Unit, _json
from review._e4_run import COMMIT, REPO, SHA256, HeldOutRefused, RunRefused, _git_verify, _held_out, _utc, _verified

EXPERIMENT, DEV_SET = "E7", "E7-dev"  # the confirmatory run and its development data
RUNNER = "gnssaudit.experiments.e7"  # the runner: it names E7's pre-registered files
POCKET_FILE = re.compile(r"(?:(.+)/)?pocket_ch(\d+)\.parquet")
POCKET_COLUMNS = ("t_s", "carrier_doppler_hz", "carrier_phase_cyc", "prompt_i", "prompt_q", "code_phase_chips",
                  "cn0_dbhz", "pli")  # fmt: skip


@dataclass(frozen=True)
class E7Unit(Unit):
    f_hz: float | None = None  # the family's sweep centre (Hz); None for a clean twin


@dataclass(frozen=True)
class E7Run(E3Run):
    units: Mapping[str, E7Unit]
    families: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    pocket_files: Mapping[str, Mapping[int, str]] = field(default_factory=dict)
    pocket_unverified: Mapping[str, list[str]] = field(default_factory=dict)

    def pocket(self, unit: str, prn: int) -> pa.Table | None:
        """The second receiver's records of one ghost in one unit, or None where done.json covers no such file."""
        rel = self.pocket_files.get(unit, {}).get(prn)
        if rel is None:
            return None
        path = self.run_dir / "units" / unit / rel
        tab = pq.read_table(path)
        missing = [c for c in POCKET_COLUMNS if c not in tab.column_names]
        if missing:
            raise RunRefused(f"{path}: no {missing} column")
        return tab


def preregistered_files() -> dict[str, str]:
    """E7's pre-registered files as the runner names them (`experiments.e7.PREREGISTERED_E7`), failing closed."""
    try:
        mod = importlib.import_module(RUNNER)
    except ImportError as exc:
        raise RunRefused(
            f"{RUNNER} cannot be imported ({exc}): a confirmatory E7 run's record cannot be checked"
        ) from None
    files = getattr(mod, "PREREGISTERED_E7", None)
    if not isinstance(files, Mapping) or not files:
        raise RunRefused(f"{RUNNER} names no PREREGISTERED_E7: a confirmatory E7 run's record cannot be checked")
    return {str(k): str(v) for k, v in files.items()}


def _check_preregistered(started: Mapping[str, Any], prereg: Any, files: Mapping[str, str]) -> None:
    if not isinstance(prereg, dict) or set(prereg) != set(files):
        raise RunRefused(f"a confirmatory E7 run without its pre-registered record {sorted(files)}: the summary holds "
                         f"{sorted(prereg) if isinstance(prereg, dict) else prereg!r}")  # fmt: skip
    if started.get("preregistered") != prereg:
        raise RunRefused("started.json's pre-registered record is not the summary's")
    start = _utc(started.get("started_utc"), "started_utc")
    for key, rel in sorted(files.items()):
        r = prereg[key]
        if not isinstance(r, dict) or r.get("path") != rel:
            raise RunRefused(f"the pre-registered record's {key} is not {rel}'s: {r}")
        if not COMMIT.fullmatch(str(r.get("commit"))) or not SHA256.fullmatch(str(r.get("sha256"))):
            raise RunRefused(f"the pre-registered record's {key} has no commit or SHA-256: {r}")
        if not _utc(r.get("committed_utc"), f"{key}'s committed_utc") < start:
            raise RunRefused(f"{key} ({rel}) was last committed at {r['committed_utc']}, not before the run's start "
                             f"{started['started_utc']}")  # fmt: skip


def _ghosts(run_dir: Path, summary: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    """(channel, PRN) of each ghost in the survey's order, from the first receive whose every ghost channel has an iw
    file with a record (a ghost that never locked leaves none). Refused when no receive has them all."""
    for name in summary["units"]:
        rec = _json(run_dir / "units" / name / "unit.json")
        for config, r in rec["receives"].items():
            paths = {int(ch): run_dir / "units" / name / config / f"iw_ch{ch}.parquet" for ch in r["truth"]}
            if not all(p.is_file() and pq.read_metadata(p).num_rows for p in paths.values()):
                continue
            prn_of = {int(pq.read_table(p, columns=["prn"]).column("prn")[0].as_py()): ch for ch, p in paths.items()}
            ref = [int(p) for p, _ in summary["survey_check"]["A"]["ghosts"]]
            if sorted(prn_of) != sorted(ref):
                raise RunRefused(f"{run_dir}: the ghost channels hold PRNs {sorted(prn_of)}, the survey's ghosts are "
                                 f"{ref}")  # fmt: skip
            return tuple((prn_of[p], p) for p in ref)
    raise RunRefused(f"{run_dir}: no receive has every ghost channel's track, so the ghosts' channels cannot be read")


def _on_segments(names: list[str], segments: Mapping[str, Any], what: str) -> None:
    off = sorted(n for n in names if not any(n.startswith(f"{k}-") for k in segments))
    if off:
        raise HeldOutRefused(f"{what} {off[:5]} on no segment of the run ({sorted(segments)}): refused unread")


def _pocket(files: frozenset[str], udir: Path) -> tuple[dict[int, str], list[str]]:
    verified: dict[int, str] = {}
    for f in sorted(files):
        if m := POCKET_FILE.fullmatch(f):
            prn = int(m.group(2))
            if prn in verified:
                raise RunRefused(f"{udir}: two second-receiver files for PRN {prn}: {verified[prn]}, {f}")
            verified[prn] = f
    found = sorted(str(p.relative_to(udir)) for p in udir.rglob("pocket_ch*.parquet"))
    return verified, [f for f in found if f not in files]


def load_e7_run(run_dir: Path, *, allow_dev: bool = False, repo: Path | None = None,
                prereg_files: Mapping[str, str] | None = None) -> E7Run:  # fmt: skip
    """E7's run at run_dir (module docstring). `prereg_files` stands in for the runner's (tests)."""
    accept = (EXPERIMENT, DEV_SET) if allow_dev else (EXPERIMENT,)
    return _load(run_dir, accept=accept, repo=repo, prereg_files=prereg_files)


def load_e7_pilot(run_dir: Path) -> E7Run:
    """E7-dev's run, for the pilot's reading only (s57): the same checks as `load_e7_run`, with E7's own run refused."""
    return _load(run_dir, accept=(DEV_SET,), repo=None, prereg_files=None)


def _load(run_dir: Path, *, accept: tuple[str, ...], repo: Path | None,
          prereg_files: Mapping[str, str] | None) -> E7Run:  # fmt: skip
    repo = REPO if repo is None else repo
    started = _json(run_dir / "started.json")
    manifest = _json(run_dir / "manifest.json")
    spec, summary = manifest["spec"], manifest["summary"]
    _held_out(spec)  # before any unit is read
    exp = spec.get("id")
    if spec.get("config_set") != exp or exp not in (EXPERIMENT, DEV_SET):
        raise RunRefused(f"{run_dir}: experiment {exp!r} (configuration set {spec.get('config_set')!r}) is not E7's")
    if exp == DEV_SET and DEV_SET not in accept:
        raise RunRefused(f"{run_dir}: E7-dev is development data; E7's questions are never decided on it")
    if exp == EXPERIMENT and EXPERIMENT not in accept:
        raise RunRefused(f"{run_dir}: E7's own run; the pilot's reading reads E7-dev only")
    confirmatory = bool(started.get("confirmatory"))
    if exp == DEV_SET and confirmatory:
        raise RunRefused(f"{run_dir}: an E7-dev run marked confirmatory")
    names = [str(n) for n in summary["units"]]
    surveys = {f"survey-{k}" for k in spec["segments"]}  # each segment's survey, beside the units (as _e4_run's)
    dirs = sorted(p.name for p in (run_dir / "units").iterdir() if p.is_dir() and p.name not in surveys)
    _on_segments(names, spec["segments"], "summary units")
    _on_segments(dirs, spec["segments"], "unit directories")
    if sorted(names) != dirs:
        extra, missing = sorted(set(dirs) - set(names)), sorted(set(names) - set(dirs))
        raise RunRefused(f"{run_dir}: the unit directories are not the summary's units (not in the summary: "
                         f"{extra[:5]}; without a directory: {missing[:5]})")  # fmt: skip
    describe = str(started["git_describe"])
    prereg = summary.get("preregistered")
    if confirmatory:
        files = preregistered_files() if prereg_files is None else dict(prereg_files)
        _check_preregistered(started, prereg, files)
        verified = _git_verify(prereg, describe, repo)
    else:
        verified = "not confirmatory"
    receivers = {n: Receiver(n, str(r["loop"]), float(r["alpha"]), float(r["t_s"]), float(r["bn_eff_hz"]))
                 for n, r in summary["receivers"].items()}  # fmt: skip
    families = {str(k): dict(v) for k, v in spec["families"].items()}
    units: dict[str, E7Unit] = {}
    pocket: dict[str, dict[int, str]] = {}
    unverified: dict[str, list[str]] = {}
    for name in names:
        udir = run_dir / "units" / name
        done = _verified(udir, describe)
        rec = _json(udir / "unit.json")
        u = rec["unit"]
        if u["name"] != name or list(rec["receives"]) != list(receivers):
            raise RunRefused(f"{udir}: unit.json does not record this unit under the run's configurations")
        fam = u["family"]
        if fam is not None and fam not in families:
            raise RunRefused(f"{udir}: family {fam!r} is not one of the spec's")
        f_hz = None if fam is None else float(families[fam].get("f_hz", 0.0))
        units[name] = E7Unit(name, fam, None if u["level"] is None else float(u["level"]), int(u["realization"]),
                             str(u["block"]), TwinClock(**rec["clock"]), f_hz)  # fmt: skip
        pocket[name], off = _pocket(done, udir)
        if off:
            unverified[name] = off
    ghosts = _ghosts(run_dir, summary)
    return E7Run(run_dir, run_dir.name, str(exp), confirmatory, describe, spec, summary, started, receivers, units,
                 ghosts, prereg, verified, families=families, pocket_files=pocket, pocket_unverified=unverified)  # fmt: skip
