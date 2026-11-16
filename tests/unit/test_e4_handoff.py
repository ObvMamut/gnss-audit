"""Set B's runner: the two hand-off items of the held-out manifest's p5_handoff.

- **A clipped pulsed twin is recorded, not raised** (p5_handoff.clipped_twin). A pulsed jammed twin (pulsed noise or
  pulsed CW) whose injection raises inject.pipeline.ClipError writes a unit.json with `clip: {count, first_sample}` (the
  int16 values clipped and the first clipped output sample), is done, and makes its cell undecided: not truth-kept, its
  record naming the clip. It was never received, so G-warmup-lock names it instead of judging it. Any other twin's clip,
  set A's included, raises.
- **The pulsed CW's reading is recorded before any unit** (p5_handoff.pulsed_cw_reading). A run that is set B's or plans
  a pulsed CW unit writes `pulsed_cw_reading.json` after the survey and before the first unit: a list of
  `e4.PulsedLine.record()` dicts, one per pulsed CW unit and scored ghost (`[]` when there is none), which the summary's
  `pulsed_cw_reading` repeats. A resume keeps the file and refuses one that is not the run's design.
- **E4-cal is unchanged**: its run id and plan, no reading, and set A's cell and gate records keep their keys.

The twins are test_e4's fakes (tracks drawn from each unit's own ghosts, no receiver, no injector). Every repository and
run is synthetic, under pytest's temporary folder; a guard refuses any other path."""

from __future__ import annotations

import hashlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from gnssaudit.experiments import e2, e4
from gnssaudit.experiments.twin import Twin, jsonable
from gnssaudit.inject import ClipError
from gnssaudit.provenance import canonical_json, run_id
from tests import helpers
from tests.unit.test_e4 import SPEC, FakeRx, fake_world, segment, started, unit_json_rec
from tests.unit.test_heldout_manifest import E4_CAL_PLAN_SHA256, E4_CAL_RUN_ID, stand_in

REPO = Path(__file__).resolve().parents[2]
CAL: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
READING = "pulsed_cw_reading.json"
PULSED_FAMILIES = {"pulsed_noise": {"kind": "pulsed_noise", "bw_hz": 2.0e4, "prf_hz": 100.0, "duty": 0.01},
                   "pulsed_cw": {"kind": "pulsed_cw", "f_hz": -483.0, "prf_hz": 100.0, "duty": 0.01}}  # fmt: skip
# test_e4's design on set B's root with a pulsed block, as the manifest has it (seed block 14, both ghosts scored):
# realization 1 has a clean twin, 2 has none
SET_B: dict[str, Any] = {
    **SPEC, "config_set": "B", "seed": e4.CONFIG_SET_ROOTS["B"], "confirmatory": True,
    "families": {**SPEC["families"], **PULSED_FAMILIES}, "code_offsets": {"k": 3, "min_sep_chips": 2.0},
    "clean": {"data": 1}, e4.RESERVE_KEY: {"extra_entries": 2},  # set B runs under the reserve rule
    "blocks": {"pulsed": {"seed_block": 14, "K": 2, "cells": {"pulsed_noise": [70.0], "pulsed_cw": [60.0]}}},
}  # fmt: skip
NOISE_ONLY = {"main": {"seed_block": 10, "K": 1, "cells": {"noise": [70.0]}}}
SET_B_NO_PULSED_CW: dict[str, Any] = {**SET_B, "clean": {}, "blocks": NOISE_ONLY}
CLIPPED = "A-pulsed-pulsed_noise-70-A-r1"  # it pairs with a clean twin
CLIP = (7, 1234)  # ClipError's count (int16 values) and first clipped output sample
CLIPPED_CW = "A-pulsed-pulsed_cw-60-A-r2"  # it has no clean twin
# Runs off set B that plan a pulsed CW unit: on set A, and on the development set (its own experiment and root, never
# confirmatory)
PULSED_CW_ON_A: dict[str, Any] = {
    **SPEC, "families": {**SPEC["families"], **PULSED_FAMILIES}, "code_offsets": {"k": 3, "min_sep_chips": 2.0},
    "clean": {}, "blocks": {"pulsed": {"seed_block": 14, "K": 1, "cells": {"pulsed_cw": [60.0]}}},
}  # fmt: skip
PULSED_CW_ON_DEV: dict[str, Any] = {**PULSED_CW_ON_A, "id": "E4-dev", "config_set": "dev", "seed": 20261106}
D20 = {"d20_date": "2026-11-12", "freeze_commit": "1" * 40, "note_sha256": "2" * 64, "manifest_sha256": "3" * 64,
       "e4_cal_run_id": "E4/632fbcf2cf02", "e4_cal_analysis_commit": "4" * 40}  # fmt: skip
START = "2026-11-15T10:00:00+00:00"


# ------------------------------------------------------------------------------------------------ the guard
only_synthetic_paths = helpers.only_synthetic_paths  # the fixture, registered in this module by name


def test_the_guard_refuses_srv_gnss_and_any_path_outside() -> None:
    with pytest.raises(AssertionError, match="outside"):
        Path("/srv/gnss/results/E4/x/summary.json").read_text()
    with pytest.raises(AssertionError, match="outside"):
        Path("/etc/hostname").read_text()


# ------------------------------------------------------------------------------------------------ helpers
git = partial(helpers.git, global_config=False)  # without the user's global git configuration


def d20_repo(tmp: Path) -> Path:
    """The frozen preregistration and registry/d20.yaml committed: set B and the pulsed families pass refuse_heldout."""
    repo = tmp / "repo"
    (repo / "registry").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / e4.PREREGISTRATION_FILE).write_text("status: frozen\n")
    (repo / e4.D20_FILE).write_text(yaml.safe_dump(D20, sort_keys=False))
    git(repo, "add", e4.PREREGISTRATION_FILE, e4.D20_FILE)
    git(repo, "commit", "-q", "-m", "D-20")
    return repo


class ClipRx(FakeRx):
    """test_e4's fake twins, raising ClipError (as inject.pipeline does, before anything is received) for the units in
    `clips`; `reading_on_disk` records, at each injection, whether the run's pulsed CW reading was already there."""

    def __init__(self, seg: e2.Segment, clips: dict[str, tuple[int, int]] | None = None) -> None:
        super().__init__(seg)
        self.clips = clips or {}
        self.reading_on_disk: list[tuple[str, bool]] = []

    def __call__(self, ctx: e2.Context, u: Any, **kwargs: Any) -> tuple[Twin, None]:
        self.reading_on_disk.append((u.name, (ctx.run_dir / READING).is_file()))
        if u.name in self.clips:
            raise ClipError(*self.clips[u.name])
        return super().__call__(ctx, u, **kwargs)


def set_b_world(mp: pytest.MonkeyPatch, root: Path, rx: FakeRx) -> None:
    """test_e4's fake world, past the freeze, with the preregistration record stubbed (set B runs only confirmatory)."""
    fake_world(mp, root, rx)
    mp.setattr(e4, "REPO", d20_repo(root) if not (root / "repo").exists() else root / "repo")
    mp.setattr(e4, "record_preregistration", lambda run_dir, **kwargs: {"stand_in": "R-P3-5's record"})


def unit_rec(run_dir: Path, name: str) -> dict[str, Any]:
    return json.loads((run_dir / "units" / name / "unit.json").read_text())


@pytest.fixture(scope="module")
def setb_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ClipRx, dict[str, Any]]:
    """run_e4 on SET_B with fake twins: the clean twin r1, pulsed noise 70 r1 (clipped) and r2, pulsed CW 60 r1, r2."""
    root = tmp_path_factory.mktemp("setb")
    rx = ClipRx(segment(root, SET_B), {CLIPPED: CLIP})
    run_dir = root / "results" / "E4" / "b"
    started(run_dir, START, confirmatory=True)
    with pytest.MonkeyPatch.context() as mp:
        set_b_world(mp, root, rx)
        out = e4.run_e4(dict(SET_B), run_dir)
    return run_dir, rx, out.summary


# ------------------------------------------------------------------------------------------- a clipped twin
def test_a_clip_is_recorded_and_the_cell_undecided(setb_run: tuple[Path, ClipRx, dict[str, Any]]) -> None:
    """The clipped twin's unit.json records the clip; it is done with that alone (no truth, no C-1, no lock check) and
    its cell is not truth-kept."""
    run_dir, rx, s = setb_run
    udir = run_dir / "units" / CLIPPED
    rec = unit_rec(run_dir, CLIPPED)
    assert rec["clip"] == {"count": 7, "first_sample": 1234} and rec["clip_count"] == 7
    assert sorted(p.name for p in udir.iterdir()) == ["done.json", "unit.json"]
    assert set(json.loads((udir / "done.json").read_text())["files"]) == {"unit.json"}
    units = {u.name: u for u in e4.plan_e4(SET_B, rx.seg)}
    assert rec["unit"] == e4.unit_json(units[CLIPPED]) and units[CLIPPED].clean == "A-clean-data-r1"
    assert rec["lost_ghost_s"] == {"2": None, "3": None}
    assert all(not v["computed"] for v in rec["truth"].values()) and set(rec["truth"]) == {"2", "3"}
    assert set(rec["ghost_check"]) == {"2", "3"} and all(not v["computed"] for v in rec["ghost_check"].values())
    assert rec["lock_ok"] is None and rec["attempts"] == 0 and rec["unlocked"] == []
    assert s["units"][CLIPPED]["clip_count"] == 7
    cell = s["cells"]["A-pulsed-pulsed_noise-70-A"]
    assert cell["truth_kept"] is False and cell["clipped"] == {CLIPPED: {"count": 7, "first_sample": 1234}}
    pulsed_cw = s["cells"]["A-pulsed-pulsed_cw-60-A"]
    assert pulsed_cw["truth_kept"] is True and "clipped" not in pulsed_cw
    scored = {str(ch) for ch in cell["scored_ghost_ch"]}
    recs = [unit_rec(run_dir, n) for n in cell["units"]]
    cleans = [unit_rec(run_dir, n) for n in cell["clean_twins"]]
    rule = e4._cell_kept(recs, cleans, SET_B["rules"], scored)  # what the loader re-checks (_e4_run._cells)
    assert {k: cell[k] for k in rule} == rule
    rest = [r for r in recs if "clip" not in r]
    assert len(rest) == 1 and e4._cell_kept(rest, cleans, SET_B["rules"], scored)["truth_kept"] is True


def test_a_clip_alone_makes_the_cell_undecided() -> None:
    """Records that keep their cell's truth keep none once one carries a clip, and the cell's record names it."""
    ok, clean = unit_json_rec(), unit_json_rec(c1=False)
    clipped = {**unit_json_rec(), "clip": {"count": 3, "first_sample": 9}, "unit": {"name": "A-x-r2"}}
    assert e4._cell_kept([ok, ok], [clean], SET_B["rules"])["truth_kept"] is True
    out = e4._cell_kept([ok, clipped], [clean], SET_B["rules"])
    assert out["truth_kept"] is False and out["clipped"] == {"A-x-r2": {"count": 3, "first_sample": 9}}


def test_a_clipped_twin_fails_no_gate_and_the_warm_up_gate_names_it(
    setb_run: tuple[Path, ClipRx, dict[str, Any]],
) -> None:
    """G-warmup-lock names a clipped twin beside its failures: counted as a lock failure, it would fail set B's run."""
    _, _, s = setb_run
    gate = s["gates"]["G-warmup-lock[A]"]
    assert gate["passed"] is True and gate["units_failed"] == [] and gate["units_clipped"] == [CLIPPED]
    assert all(g["passed"] for g in s["gates"].values()), s["gates"]


def test_a_clipped_pulsed_cw_twin_is_recorded_its_cell_undecided_and_its_reading_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pulsed CW r2 has no clean twin; the reading, a design value, still covers the clipped unit's scored ghosts."""
    rx = ClipRx(segment(tmp_path, SET_B), {CLIPPED_CW: (5, 4321)})
    run_dir = tmp_path / "results" / "E4" / "b"
    started(run_dir, START, confirmatory=True)
    set_b_world(monkeypatch, tmp_path, rx)
    s = e4.run_e4(dict(SET_B), run_dir).summary
    clip = {"count": 5, "first_sample": 4321}
    rec = unit_rec(run_dir, CLIPPED_CW)
    assert rec["clip"] == clip and rec["clip_count"] == 5 and s["units"][CLIPPED_CW]["clip_count"] == 5
    assert sorted(p.name for p in (run_dir / "units" / CLIPPED_CW).iterdir()) == ["done.json", "unit.json"]
    assert rec["lost_ghost_s"] == {"2": None, "3": None} and rec["ghost_check"] is None and rec["lock_ok"] is None
    cell = s["cells"]["A-pulsed-pulsed_cw-60-A"]
    assert cell["truth_kept"] is False and cell["clipped"] == {CLIPPED_CW: clip}
    recs = [unit_rec(run_dir, n) for n in cell["units"]]
    rule = e4._cell_kept(recs, [], SET_B["rules"], {str(ch) for ch in cell["scored_ghost_ch"]})
    assert {k: cell[k] for k in rule} == rule
    noise = s["cells"]["A-pulsed-pulsed_noise-70-A"]
    assert noise["truth_kept"] is True and "clipped" not in noise
    assert s["gates"]["G-warmup-lock[A]"]["units_clipped"] == [CLIPPED_CW]
    assert all(g["passed"] for g in s["gates"].values()), s["gates"]
    (u,) = [u for u in e4.plan_e4(SET_B, rx.seg) if u.name == CLIPPED_CW]
    want = [json.loads(json.dumps(jsonable(e4.pulsed_cw_line_power(SET_B, rx.seg, u, g).record()))) for g in u.scored]
    assert len(want) == 2 and [r for r in s["pulsed_cw_reading"] if r["unit"] == CLIPPED_CW] == want
    assert json.loads((run_dir / READING).read_text()) == s["pulsed_cw_reading"]
    assert all(seen for _, seen in rx.reading_on_disk), rx.reading_on_disk


@pytest.mark.parametrize(("spec", "name"),[(SPEC, "A-main-noise-70-A-r3"),
                                            (SET_B_NO_PULSED_CW, "A-main-noise-70-A-r1"),
                                            (SET_B, "A-clean-data-r1")])  # fmt: skip
def test_a_clip_outside_the_pulsed_class_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: dict[str, Any], name: str
) -> None:
    """A clip of set A's noise unit, set B's, or set B's clean twin (it serves every cell of its realization) still
    raises ClipError and leaves no record."""
    seg = segment(tmp_path, spec)
    units = {u.name: u for u in e4.plan_e4(spec, seg)}
    rx = ClipRx(seg, {name: CLIP})
    fake_world(monkeypatch, tmp_path, rx)
    ctx = e4.Context(spec, tmp_path / "run", tmp_path / "work", "x", None, {"A": seg}, {}, {}, {}, plan=units)
    ctx.run_dir.mkdir()
    with pytest.raises(ClipError):
        (e4.run_clean if units[name].block == "clean" else e4.run_jammed)(ctx, units[name])
    assert not (ctx.unit_dir(name) / "unit.json").exists() and not (ctx.unit_dir(name) / "done.json").exists()


# ------------------------------------------------------------------------------------- the pulsed CW reading
def test_the_pulsed_cw_reading_is_written_before_the_first_unit(setb_run: tuple[Path, ClipRx, dict[str, Any]]) -> None:
    """The reading is on disk at every unit's injection, older than every unit's files, and equal to the summary's."""
    run_dir, rx, s = setb_run
    path = run_dir / READING
    assert {n for n, _ in rx.reading_on_disk} == set(s["units"])  # every unit was injected (the clipped one too)
    assert all(seen for _, seen in rx.reading_on_disk), rx.reading_on_disk
    first = min(p.stat().st_mtime_ns for n in s["units"] for p in (run_dir / "units" / n).iterdir())
    assert path.stat().st_mtime_ns <= first
    on_disk = json.loads((run_dir / "summary.json").read_text())["pulsed_cw_reading"]
    assert json.loads(path.read_text()) == s["pulsed_cw_reading"] == on_disk


def test_the_reading_is_one_pulsed_line_record_per_pulsed_cw_unit_and_scored_ghost(
    setb_run: tuple[Path, ClipRx, dict[str, Any]],
) -> None:
    """The only shape review/_setb_design.py reads: in plan order, each record e4.pulsed_cw_line_power's."""
    _, rx, s = setb_run
    pulsed_cw = [u for u in e4.plan_e4(SET_B, rx.seg) if u.family == "pulsed_cw"]
    want = [json.loads(json.dumps(jsonable(e4.pulsed_cw_line_power(SET_B, rx.seg, u, g).record())))
            for u in pulsed_cw for g in u.scored]  # fmt: skip
    reading = s["pulsed_cw_reading"]
    assert isinstance(reading, list) and len(reading) == 4
    assert [(r["unit"], r["ghost"]) for r in reading] == [(u.name, g) for u in pulsed_cw for g in u.scored]
    assert reading == want


def test_a_set_b_run_without_a_pulsed_cw_unit_records_an_empty_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reading is never omitted on set B: with no pulsed CW unit, the file and the summary hold []."""
    rx = ClipRx(segment(tmp_path, SET_B_NO_PULSED_CW))
    run_dir = tmp_path / "results" / "E4" / "b"
    started(run_dir, START, confirmatory=True)
    set_b_world(monkeypatch, tmp_path, rx)
    s = e4.run_e4(dict(SET_B_NO_PULSED_CW), run_dir).summary
    assert s["pulsed_cw_reading"] == [] == json.loads((run_dir / READING).read_text())
    assert json.loads((run_dir / "summary.json").read_text())["pulsed_cw_reading"] == []
    assert rx.reading_on_disk == [("A-main-noise-70-A-r1", True)]


@pytest.mark.parametrize("spec", [PULSED_CW_ON_A, PULSED_CW_ON_DEV], ids=["set A", "dev"])
def test_a_run_off_set_b_that_plans_a_pulsed_cw_unit_writes_the_reading_before_its_first_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: dict[str, Any]
) -> None:
    """The reading follows the pulsed CW unit, not the set: review/_setb_design.py refuses such a run without one."""
    repo = d20_repo(tmp_path)  # set_b_world keeps it
    # the development set's root guard reads the confirmatory specs committed at HEAD: E4-cal's, on set A's root
    (repo / "experiments").mkdir()
    cal = {"id": "E4", "config_set": "A", "seed": e4.CONFIG_SET_ROOTS["A"], "confirmatory": True}
    (repo / "experiments" / "cal.yaml").write_text(yaml.safe_dump(cal))
    git(repo, "add", "experiments/cal.yaml")
    git(repo, "commit", "-q", "-m", "E4-cal")
    rx = ClipRx(segment(tmp_path, spec))
    run_dir = tmp_path / "results" / spec["id"] / "x"
    started(run_dir, START)
    set_b_world(monkeypatch, tmp_path, rx)
    s = e4.run_e4(dict(spec), run_dir).summary
    assert not e4.is_set_b(spec)
    (u,) = e4.plan_e4(spec, rx.seg)
    want = [json.loads(json.dumps(jsonable(e4.pulsed_cw_line_power(spec, rx.seg, u, g).record()))) for g in u.scored]
    assert len(want) == 2 and s["pulsed_cw_reading"] == want == json.loads((run_dir / READING).read_text())
    assert json.loads((run_dir / "summary.json").read_text())["pulsed_cw_reading"] == want
    assert rx.reading_on_disk == [("A-pulsed-pulsed_cw-60-A-r1", True)]


def stub_units(mp: pytest.MonkeyPatch) -> None:
    """No unit runs, no reserve round (it reads the units' records), an empty aggregation: only the start is tested."""
    mp.setattr(e2, "_parallel", lambda ctx, fn, units: None)
    mp.setattr(e4, "lock_reserve", lambda ctx, units, run: list(units))
    mp.setattr(e4, "aggregate", lambda ctx, units: ({"label": e4.LABEL}, []))


def test_a_resume_refuses_a_reading_that_is_not_the_runs_or_that_follows_a_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file must be the recomputed reading byte for byte; one missing beside a unit directory is refused too."""
    rx = ClipRx(segment(tmp_path, SET_B))
    run_dir = tmp_path / "results" / "E4" / "b"
    started(run_dir, START, confirmatory=True)
    set_b_world(monkeypatch, tmp_path, rx)
    stub_units(monkeypatch)
    e4.run_e4(dict(SET_B), run_dir)
    path = run_dir / READING
    text, mtime = path.read_text(), path.stat().st_mtime_ns
    assert len(json.loads(text)) == 4
    e4.run_e4(dict(SET_B), run_dir)  # a resume
    assert path.read_text() == text and path.stat().st_mtime_ns == mtime
    path.write_text(json.dumps(json.loads(text)[:3], indent=2, sort_keys=True) + "\n")
    with pytest.raises(RuntimeError, match="pulsed_cw_reading.json"):
        e4.run_e4(dict(SET_B), run_dir)
    path.unlink()
    (run_dir / "units" / "A-pulsed-pulsed_cw-60-A-r1").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="before"):
        e4.run_e4(dict(SET_B), run_dir)
    assert not path.exists()


def test_a_clipped_unit_is_kept_on_resume_and_the_reading_is_not_rewritten(
    setb_run: tuple[Path, ClipRx, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clipped unit is done, so a resume injects nothing; the reading file and the cells stay as first written."""
    run_dir, rx, s = setb_run
    path = run_dir / READING
    text, mtime = path.read_text(), path.stat().st_mtime_ns
    calls = len(rx.reading_on_disk)
    set_b_world(monkeypatch, run_dir.parents[2], rx)
    again = e4.run_e4(dict(SET_B), run_dir).summary
    assert len(rx.reading_on_disk) == calls and again["cells"] == s["cells"]
    assert path.read_text() == text and path.stat().st_mtime_ns == mtime
    assert again["pulsed_cw_reading"] == s["pulsed_cw_reading"]


# ---------------------------------------------------------------------------------------- E4-cal unchanged
def test_e4_cal_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """E4-cal's run id and plan are those test_heldout_manifest pins; it plans no pulsed unit and writes no reading; set
    A's cell and G-warmup-lock records, without a clip, keep exactly their keys."""
    assert run_id(CAL) == E4_CAL_RUN_ID == "632fbcf2cf02"
    survey = [(int(p), float(d)) for p, d in CAL["survey_check"]["reference"]["A"]["ghosts"]]
    seg_a = stand_in(tmp_path / "plan", "A", CAL, survey)
    units = e4.plan_e4(CAL, seg_a)
    assert hashlib.sha256(canonical_json([e4.unit_json(u) for u in units]).encode()).hexdigest() == E4_CAL_PLAN_SHA256
    assert not {e4.family_kind(CAL, u.family) for u in units if u.family is not None} & set(e4.PULSED)
    assert not e4.is_set_b(CAL)

    src = tmp_path / "recording.iq"
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e2, "SHM_ROOT", tmp_path / "shm")
    monkeypatch.setattr(e4, "record_preregistration", lambda run_dir, **kwargs: {"stand_in": "R-P3-5's record"})
    monkeypatch.setattr(e2, "_segment_survey", lambda ctx, key: SimpleNamespace(source=SimpleNamespace(path=src)))
    monkeypatch.setattr(e4, "check_survey", lambda spec, seg: {})
    monkeypatch.setattr(e4, "plan_e4", lambda spec, seg: units)
    monkeypatch.setattr(e4, "storage_need", lambda ctx, units: 0)
    monkeypatch.setattr(e4, "require_free", lambda root, need: None)
    stub_units(monkeypatch)
    run_dir = tmp_path / "results" / "E4" / E4_CAL_RUN_ID
    started(run_dir, START, confirmatory=True)
    s = e4.run_e4(dict(CAL), run_dir).summary
    assert "pulsed_cw_reading" not in s and not (run_dir / READING).exists()
    assert "pulsed_cw_reading" not in json.loads((run_dir / "summary.json").read_text())

    cell = e4._cell_kept([unit_json_rec()], [unit_json_rec(c1=False)], CAL["rules"])
    assert set(cell) == {"lost_ghost_s_max", "c1_rms_max_cyc", "own_vs_plain_max_cyc", "truth_kept"}
    seg = segment(tmp_path)
    plan = {u.name: u for u in e4.plan_e4(SPEC, seg)}
    ctx = e4.Context(SPEC, tmp_path, tmp_path / "w", "x", None, {"A": seg}, {}, {}, {}, plan=plan)
    failed = {**unit_json_rec(), "lock_ok": False}
    (sfx, lock), *_ = e4._gates(ctx, {"A-main-noise-60-A-r1": unit_json_rec(), "A-main-noise-60-A-r2": failed})
    assert (sfx, lock.gate, lock.passed) == ("[A]", "G-warmup-lock", False)
    assert lock.details == {"units_failed": ["A-main-noise-60-A-r2"], "excluded_channels": {}}
