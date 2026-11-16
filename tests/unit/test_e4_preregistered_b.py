"""What a confirmatory E4 start pre-registers, and registry/d20.yaml, which opens the held-out split.

A confirmatory start records in started.json the files the rules pre-register (`e4.record_preregistration`). Set A
records two, the rules and s39's null, and keeps them byte for byte: E4-cal runs from them and a resume compares its
record. Set B records eight (`EIGHT`; registry/d20.yaml among them, so that started.json itself shows its commit before
the start), with s39's, the manifest's and s46's SHA-256s pinned. A pin that is no SHA-256 refuses a set B start.

The runner opens set B, segment B and the pulsed families only once registry/d20.yaml is committed at HEAD, unedited, a
mapping of its six keys, and registry/preregistration.yaml is committed with `status: frozen` (alone, that is the freeze
commit, one commit before d20.yaml's). A set A spec reads neither.

Every repository is synthetic, under tmp_path: nothing here opens /srv/gnss, a set B path or a run."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from gnssaudit.experiments import e2, e4
from gnssaudit.provenance import run_id
from review import _setb_guard
from review import s46_setb_k_check_null as s46
from tests import helpers
from tests.helpers import Reached, file_sha
from tests.unit.test_e4 import started

REPO = Path(__file__).resolve().parents[2]
MANIFEST = "registry/heldout-manifest.yaml"
D20_FILE = "registry/d20.yaml"  # the commit after the freeze adds it
CAL: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())  # set A, confirmatory
DEV: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E4-pilot.yaml").read_text())  # the development set
SET_B: dict[str, Any] = {**CAL, "config_set": "B", "seed": e4.CONFIG_SET_ROOTS["B"],
                         e4.RESERVE_KEY: {"extra_entries": 30}}  # fmt: skip
# E4-cal's design on set B, under the reserve rule
SEGMENT_B = "fgi-jt2023-JT23_16.1.1_L1_E1-clean"  # an interval of the held-out recording: its name, never its bytes
PULSED = {"kind": "pulsed_noise", "bw_hz": 2.0e4, "prf_hz": 10.0, "duty": 0.1}
EIGHT = {
    "rules": "docs/12 Roadmap, Budget and Risks.md",
    "s39": "review/results/s39_e4_k_check_null.json",
    "note": "docs/15 Pre-registration H1–H5.md",
    "preregistration": "registry/preregistration.yaml",
    "manifest": MANIFEST,
    "s46": "review/results/s46_setb_k_check_null.json",
    "setb_analysis": "registry/setb-analysis.yaml",
    "d20": D20_FILE,
}
D20 = {"d20_date": "2026-11-12", "freeze_commit": "1" * 40, "note_sha256": "2" * 64, "manifest_sha256": "3" * 64,
       "e4_cal_run_id": "E4/632fbcf2cf02", "e4_cal_analysis_commit": "4" * 40}  # fmt: skip
FROZEN, DRAFT = "status: frozen\n", "status: draft\n"
FREEZE_AT, D20_AT, START = "2026-11-12T10:00:00+00:00", "2026-11-12T11:00:00+00:00", "2026-11-15T10:00:00+00:00"


git = partial(helpers.git, global_config=False)  # without the user's global git configuration


def new_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    return repo


def put(repo: Path, rel: str, data: str | bytes) -> None:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_bytes(data.encode() if isinstance(data, str) else data)


def commit(repo: Path, files: dict[str, str | bytes], date: str) -> str:
    for rel, data in files.items():
        put(repo, rel, data)
    git(repo, "add", *files)
    git(repo, "commit", "-q", "-m", "files", date=date)
    return git(repo, "rev-parse", "HEAD").strip()


def d20_text(doc: Any = None) -> str:
    return yaml.safe_dump(D20 if doc is None else doc, sort_keys=False)


def held(kind: str) -> dict[str, Any]:
    """E4-cal's spec moved onto what is held out: configuration set B, segment B's recording, a pulsed family."""
    if kind == "set B":
        return dict(SET_B)
    if kind == "segment B":
        return {**CAL, "segments": {k: {**v, "interval": SEGMENT_B} for k, v in CAL["segments"].items()}}
    return {**CAL, "families": {**CAL["families"], "burst": PULSED}}


HELD = ["set B", "segment B", "pulsed"]


def setb_repo(tmp: Path) -> Path:
    """Set B's eight files, each committed before START, in order: the freeze, d20.yaml, s46's null, the analysis
    record. s39's and the manifest's bytes are this repository's (the pinned files); the others are stand-ins."""
    repo = new_repo(tmp)
    commit(repo, {EIGHT["rules"]: "# R-P3-0 to R-P3-9\n", EIGHT["s39"]: (REPO / e4.S39_RESULT).read_bytes(),
                  EIGHT["note"]: "---\nstatus: frozen\n---\n", EIGHT["preregistration"]: FROZEN,
                  EIGHT["manifest"]: (REPO / MANIFEST).read_bytes()}, FREEZE_AT)  # fmt: skip
    commit(repo, {D20_FILE: d20_text()}, D20_AT)
    commit(repo, {EIGHT["s46"]: '{"null": "s46"}\n'}, "2026-11-13T10:00:00+00:00")
    commit(repo, {EIGHT["setb_analysis"]: "analysis_commit: " + "5" * 40 + "\n"}, "2026-11-14T10:00:00+00:00")
    return repo


# --------------------------------------------------------------------------------------- the two mappings
def test_set_a_keeps_its_two_files_byte_for_byte() -> None:
    """Set A's two files and one pin are record_preregistration's defaults; E4-cal's and the pilot's run ids."""
    assert e4.preregistered_for(CAL) == (e4.PREREGISTERED, e4.PINNED)
    files, pins = e4.preregistered_for(CAL)
    assert files is e4.PREREGISTERED and pins is e4.PINNED
    assert list(e4.PREREGISTERED.items()) == [("rules", "docs/12 Roadmap, Budget and Risks.md"),
                                              ("s39", "review/results/s39_e4_k_check_null.json")]  # fmt: skip
    assert e4.PINNED == {"s39": "740462f1e727f99bd68d9ba76e5936858d1486526cabd3a024efd2047ed02697"}
    defaults = inspect.signature(e4.record_preregistration).parameters
    assert defaults["files"].default is e4.PREREGISTERED and defaults["pins"].default is e4.PINNED
    assert e4.preregistered_for(DEV) == (e4.PREREGISTERED, e4.PINNED)  # never confirmatory: held out as set A is
    assert f"{CAL['id']}/{run_id(CAL)}" == "E4/632fbcf2cf02"
    assert f"{DEV['id']}/{run_id(DEV)}" == "E4-dev/1ed720a95e3c"


def test_set_b_records_eight_files(tmp_path: Path) -> None:
    """Eight files, three pinned (d20.yaml's SHA-256 is only recorded), each with its commit; a resume must match."""
    assert list(e4.PREREGISTERED_B.items()) == list(EIGHT.items())
    assert (e4.SETB_ANALYSIS, e4.S46_RESULT) == (EIGHT["setb_analysis"], EIGHT["s46"])
    assert e4.PINNED_B == {"s39": e4.S39_SHA256, "manifest": e4.MANIFEST_SHA256, "s46": e4.S46_SHA256}
    assert e4.preregistered_for(SET_B) == (e4.PREREGISTERED_B, e4.PINNED_B)
    # any spec the start rule reads as set B records set B's eight: a segment on the held-out recording too, whatever
    # its configuration set
    assert e4.is_set_b(held("segment B")) and held("segment B")["config_set"] == "A"
    assert e4.preregistered_for(held("segment B")) == (e4.PREREGISTERED_B, e4.PINNED_B)
    assert not e4.is_set_b(held("pulsed"))  # a pulsed family on set A is not set B: set A's two
    assert e4.preregistered_for(held("pulsed")) == (e4.PREREGISTERED, e4.PINNED)
    for bad in ("C", "b", None):  # an unknown configuration set is refused before anything else is read
        with pytest.raises(ValueError, match="config_set"):
            e4.preregistered_for({"config_set": bad})
    repo = setb_repo(tmp_path)
    run = tmp_path / "run"
    started(run, START)
    pins = {**e4.PINNED_B, "s46": file_sha(repo / EIGHT["s46"])}
    rec = e4.record_preregistration(run, repo=repo, files=e4.PREREGISTERED_B, pins=pins)
    assert list(rec) == list(EIGHT)
    for key, rel in EIGHT.items():
        last = git(repo, "log", "-1", "--format=%H", "--", rel).strip()
        assert rec[key]["path"] == rel and rec[key]["commit"] == last and rec[key]["sha256"] == file_sha(repo / rel)
    assert (rec["s39"]["sha256"], rec["manifest"]["sha256"]) == (e4.S39_SHA256, e4.MANIFEST_SHA256)
    assert rec["d20"]["committed_utc"] == D20_AT < START  # the d20 commit precedes the start, in started.json itself
    first = (run / "started.json").read_text()
    assert json.loads(first)["preregistered"] == rec
    assert e4.record_preregistration(run, repo=repo, files=e4.PREREGISTERED_B, pins=pins) == rec  # a resume
    assert (run / "started.json").read_text() == first
    commit(repo, {EIGHT["setb_analysis"]: "analysis_commit: " + "6" * 40 + "\n"}, "2026-11-14T12:00:00+00:00")
    with pytest.raises(e4.PreregistrationError, match="since the run started"):
        e4.record_preregistration(run, repo=repo, files=e4.PREREGISTERED_B, pins=pins)


UNPINNED = ["rules", "note", "preregistration", "setb_analysis", "d20"]  # set B's files that no SHA-256 pins


@pytest.mark.parametrize("key", UNPINNED)
def test_an_uncommitted_edit_of_a_file_without_a_pin_refuses_the_start(tmp_path: Path, key: str) -> None:
    """A file is recorded by its commit, so its working copy must be that commit's. For the five files without a pin,
    `committed_before`'s comparison is the only check: an edit refuses the start, naming that file alone."""
    assert set(UNPINNED) == set(EIGHT) - set(e4.PINNED_B)
    repo = setb_repo(tmp_path)
    run = tmp_path / "run"
    started(run, START)
    pins = {**e4.PINNED_B, "s46": file_sha(repo / EIGHT["s46"])}
    rel = EIGHT[key]
    committed = (repo / rel).read_bytes()
    put(repo, rel, committed + b"# edited after its commit\n")
    with pytest.raises(e4.PreregistrationError) as exc:
        e4.record_preregistration(run, repo=repo, files=e4.PREREGISTERED_B, pins=pins)
    assert str(exc.value) == (f"{key}: {rel} differs from its committed version "
                              "(committed before the run's start)")  # fmt: skip
    assert "preregistered" not in json.loads((run / "started.json").read_text())
    put(repo, rel, committed)
    assert set(e4.record_preregistration(run, repo=repo, files=e4.PREREGISTERED_B, pins=pins)) == set(EIGHT)


def test_the_manifest_pin_is_the_committed_manifest() -> None:
    """e4.MANIFEST_SHA256 is the manifest's SHA-256 at HEAD and in the tree, and the one the preregistration cites."""
    committed = subprocess.run(["git", "show", f"HEAD:{MANIFEST}"], cwd=REPO, capture_output=True, check=True).stdout
    at_head = hashlib.sha256(committed).hexdigest()
    assert e4.MANIFEST_SHA256 == at_head, f"e4.MANIFEST_SHA256 is not {MANIFEST} at HEAD ({at_head}): move the pin"
    assert file_sha(REPO / MANIFEST) == at_head, f"{MANIFEST} differs from its committed version"
    prereg = yaml.safe_load((REPO / e4.PREREGISTRATION_FILE).read_text())
    assert prereg["heldout_manifest"]["sha256"] == e4.MANIFEST_SHA256


# a pin that is no SHA-256: s46's sentinel before its null was committed
S46_UNPINNED = "unpinned: s46's null is committed and pinned here before set B starts"


def test_s46_is_pinned_to_its_committed_null() -> None:
    """e4.S46_SHA256 is the SHA-256 of s46's null at HEAD; the file holds bars at segment B's layout."""
    assert re.fullmatch(r"[0-9a-f]{64}", e4.S46_SHA256)
    committed = subprocess.run(["git", "show", f"HEAD:{e4.S46_RESULT}"], cwd=REPO, capture_output=True,
                               check=True).stdout  # fmt: skip
    at_head = hashlib.sha256(committed).hexdigest()
    assert e4.S46_SHA256 == at_head, f"e4.S46_SHA256 is not {e4.S46_RESULT} at HEAD ({at_head}): move the pin"
    assert file_sha(REPO / e4.S46_RESULT) == at_head, f"{e4.S46_RESULT} differs from its committed version"
    assert e4.PINNED_B["s46"] == at_head
    bars = json.loads(committed)
    s46.check_bars(bars)
    assert bars["layout"]["segment"] == "B" and bars["layout"]["n_epochs"] == s46.N_EPOCHS_B == 3098
    assert bars["layout"]["last_grid_s"] == 118.94  # the pre-registered layout


def test_a_pin_that_is_no_sha256_refuses_a_set_b_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With every file committed in time, the pin alone refuses the start; in run_e4, before the recording is read."""
    unpinned = {**e4.PINNED_B, "s46": S46_UNPINNED}
    repo = setb_repo(tmp_path)
    run = tmp_path / "run"
    started(run, START)
    with pytest.raises(e4.PreregistrationError, match="s46") as exc:
        e4.record_preregistration(run, repo=repo, files=e4.PREREGISTERED_B, pins=unpinned)
    assert S46_UNPINNED in str(exc.value) and "pin" in str(exc.value)
    assert "preregistered" not in json.loads((run / "started.json").read_text())
    pins = {**e4.PINNED_B, "s46": file_sha(repo / EIGHT["s46"])}
    assert set(e4.record_preregistration(run, repo=repo, files=e4.PREREGISTERED_B, pins=pins)) == set(EIGHT)
    monkeypatch.setattr(e4, "REPO", repo)
    monkeypatch.setattr(e4, "PINNED_B", unpinned)
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e2, "_segment_survey", lambda ctx, key: pytest.fail("the recording was read"))
    run_b = tmp_path / "results" / "E4" / "b"
    started(run_b, START, confirmatory=True)
    with pytest.raises(e4.PreregistrationError, match="s46") as exc_b:
        e4.run_e4(dict(SET_B), run_b)
    assert S46_UNPINNED in str(exc_b.value)
    assert "preregistered" not in json.loads((run_b / "started.json").read_text())


def stub_start(monkeypatch: pytest.MonkeyPatch, tmp: Path, repo: Path | None) -> None:
    """The survey and the pre-registration record raise Reached, so a run past run_e4's refusals stops there."""
    if repo is not None:
        monkeypatch.setattr(e4, "REPO", repo)
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp / "results"))
    monkeypatch.setattr(e2, "SHM_ROOT", tmp / "shm")

    def reached(*args: Any, **kwargs: Any) -> Any:
        raise Reached

    monkeypatch.setattr(e2, "_segment_survey", reached)
    monkeypatch.setattr(e4, "record_preregistration", reached)


@pytest.mark.parametrize("kind", ["set B", "segment B"])
def test_set_b_runs_only_confirmatory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """Set B, or a segment on the held-out recording, must start confirmatory (the spec's key or started.json's flag,
    the CLI's --confirmatory), so that started.json always records PREREGISTERED_B and its pins apply."""
    stub_start(monkeypatch, tmp_path, setb_repo(tmp_path))
    run = tmp_path / "results" / "E4" / "b"
    started(run, START)
    with pytest.raises(ValueError, match="--confirmatory"):
        e4.run_e4({**held(kind), "confirmatory": False}, run)
    assert "preregistered" not in json.loads((run / "started.json").read_text())
    for spec_flag, cli_flag in ((True, False), (False, True)):
        run = tmp_path / "results" / "E4" / f"b-{spec_flag}"
        started(run, START, confirmatory=cli_flag)
        with pytest.raises(Reached):
            e4.run_e4({**held(kind), "confirmatory": spec_flag}, run)


@pytest.mark.parametrize("which", ["E4-cal", "E4-cal exploratory", "E4-pilot", "pulsed on set A"])
def test_set_a_and_the_development_set_are_not_held_to_set_bs_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    """Each passes the set B rule: confirmatory E4-cal reaches the pre-registration record, the others the survey."""
    spec = {"E4-cal": CAL, "E4-cal exploratory": {**CAL, "confirmatory": False}, "E4-pilot": DEV,
            "pulsed on set A": {**held("pulsed"), "confirmatory": False}}[which]  # fmt: skip
    stub_start(monkeypatch, tmp_path, setb_repo(tmp_path) if which == "pulsed on set A" else None)
    run = tmp_path / "results" / str(spec["id"]) / "x"
    started(run, START)
    with pytest.raises(Reached):
        e4.run_e4(dict(spec), run)


@pytest.mark.parametrize("which", ["set A", "set B"])
def test_run_e4_inputs_follow_the_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str) -> None:
    """run_e4 records the spec's mapping (`preregistered_for`) and lists its files as inputs, after the recording
    (the steps between are stubbed: only the wiring is tested)."""
    spec = dict(CAL if which == "set A" else SET_B)
    repo = new_repo(tmp_path)
    commit(repo, {e4.PREREGISTRATION_FILE: FROZEN, D20_FILE: d20_text()}, D20_AT)
    monkeypatch.setattr(e4, "REPO", repo)
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e2, "SHM_ROOT", tmp_path / "shm")
    seen: dict[str, Any] = {}

    def record(run_dir: Path, *, repo: Path | None = None, files: Any = e4.PREREGISTERED, pins: Any = e4.PINNED) -> Any:
        seen.update(files=files, pins=pins)
        return {key: {"path": rel} for key, rel in files.items()}

    src = tmp_path / "recording.iq"
    monkeypatch.setattr(e4, "record_preregistration", record)
    monkeypatch.setattr(e2, "_segment_survey", lambda ctx, key: SimpleNamespace(source=SimpleNamespace(path=src)))
    monkeypatch.setattr(e4, "check_survey", lambda spec, seg: {})
    monkeypatch.setattr(e4, "plan_e4", lambda spec, seg: [])
    monkeypatch.setattr(e4, "storage_need", lambda ctx, units: 0)
    monkeypatch.setattr(e4, "require_free", lambda root, need: None)
    monkeypatch.setattr(e2, "_parallel", lambda ctx, fn, units: None)
    monkeypatch.setattr(e4, "aggregate", lambda ctx, units: ({}, []))
    run_dir = tmp_path / "results" / "E4" / "x"
    started(run_dir, START, confirmatory=True)
    out = e4.run_e4(spec, run_dir)
    files, pins = e4.preregistered_for(spec)
    assert seen == {"files": files, "pins": pins}
    assert out.inputs == [src, *(repo / rel for rel in files.values())]
    assert len(out.inputs) == 1 + (2 if which == "set A" else 8)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["preregistered"] == {key: {"path": rel} for key, rel in files.items()}


# ----------------------------------------------------------------------------------------------------- d20.yaml
STATES: dict[str, dict[str, str | bytes]] = {
    "neither": {},
    "frozen only": {e4.PREREGISTRATION_FILE: FROZEN},  # the freeze commit, one commit before d20.yaml's
    "d20.yaml only": {D20_FILE: d20_text()},
    "d20.yaml and a draft": {D20_FILE: d20_text(), e4.PREREGISTRATION_FILE: DRAFT},
    "both": {e4.PREREGISTRATION_FILE: FROZEN, D20_FILE: d20_text()},
}


@pytest.mark.parametrize("kind", HELD)
@pytest.mark.parametrize("state", list(STATES))
def test_the_held_out_split_opens_only_with_d20_yaml_and_the_frozen_preregistration(
    tmp_path: Path, state: str, kind: str
) -> None:
    """Set B, segment B and a pulsed family are refused unless d20.yaml and a frozen preregistration are both committed;
    the refusal names both files."""
    repo = new_repo(tmp_path)
    commit(repo, {"README": "x\n", **STATES[state]}, D20_AT)
    assert e4.d20_exists(repo) is (state == "both")
    if state == "both":
        e4.refuse_heldout(held(kind), repo=repo)
        return
    with pytest.raises(e4.HeldOut, match=r"registry/d20\.yaml.*registry/preregistration\.yaml"):
        e4.refuse_heldout(held(kind), repo=repo)


BAD_D20 = ["untracked", "edited since its commit", "a key missing", "an extra key", "not a mapping"]


@pytest.mark.parametrize("bad", BAD_D20)
def test_d20_yaml_counts_only_committed_unedited_and_with_its_six_keys(tmp_path: Path, bad: str) -> None:
    """As the scorer reads it (review/_setb_guard.read_d20), short of its values, which the scorer cross-checks."""
    repo = new_repo(tmp_path)
    commit(repo, {e4.PREREGISTRATION_FILE: FROZEN}, FREEZE_AT)
    text = {"a key missing": d20_text({k: v for k, v in D20.items() if k != "e4_cal_analysis_commit"}),
            "an extra key": d20_text({**D20, "extra": 1}),
            "not a mapping": d20_text(list(D20.values()))}.get(bad, d20_text())  # fmt: skip
    if bad == "untracked":
        put(repo, D20_FILE, text)
    else:
        commit(repo, {D20_FILE: text}, D20_AT)
    if bad == "edited since its commit":
        put(repo, D20_FILE, d20_text({**D20, "d20_date": "2026-11-13"}))
    assert e4.d20_exists(repo) is False
    with pytest.raises(e4.HeldOut, match=r"registry/d20\.yaml"):
        e4.refuse_heldout(dict(SET_B), repo=repo)


@pytest.mark.parametrize("rel", [e4.PREREGISTRATION_FILE, D20_FILE])
def test_a_d20_file_that_is_not_yaml_is_refused_by_name(tmp_path: Path, rel: str) -> None:
    """An unparsable file closes the held-out split with a HeldOut that names it, not a parser's traceback."""
    repo = new_repo(tmp_path)
    commit(repo, {e4.PREREGISTRATION_FILE: FROZEN, D20_FILE: d20_text(), rel: "status: [frozen\n"}, D20_AT)
    with pytest.raises(e4.HeldOut, match=re.escape(rel) + " is not valid YAML"):
        e4.d20_exists(repo)
    with pytest.raises(e4.HeldOut, match=re.escape(rel) + " is not valid YAML"):
        e4.refuse_heldout(dict(SET_B), repo=repo)


def test_a_d20_yaml_that_repeats_a_key_is_refused(tmp_path: Path) -> None:
    """PyYAML keeps a repeated key's last value, so the file could read differently to a person or a stricter parser."""
    repo = new_repo(tmp_path)
    commit(repo, {e4.PREREGISTRATION_FILE: FROZEN, D20_FILE: d20_text() + "freeze_commit: " + "9" * 40 + "\n"}, D20_AT)
    with pytest.raises(e4.HeldOut, match="duplicate key 'freeze_commit'"):
        e4.refuse_heldout(dict(SET_B), repo=repo)


def test_the_runner_reads_d20_yaml_under_the_scorers_name_and_keys() -> None:
    """src/ does not import review/, so the runner keeps its own copy of the scorer guard's file name and six keys."""
    assert (e4.D20_FILE, e4.D20_KEYS) == (D20_FILE, _setb_guard.D20_KEYS) and _setb_guard.D20_FILE == D20_FILE


def test_a_set_a_spec_never_reads_d20(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """E4-cal's and the pilot's specs (set A, segment A, no pulsed family) never reach the d20 check: E4-cal resumes as
    it started."""
    monkeypatch.setattr(e4, "d20_exists", lambda repo: pytest.fail("D-20 was read for a set A spec"))
    repo = new_repo(tmp_path)
    e4.refuse_heldout(CAL, repo=repo)
    e4.refuse_heldout(DEV, repo=repo)
