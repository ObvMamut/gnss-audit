"""Set B's reserve rule in E4's runner (`e4.lock_reserve`, stated in `e4.RESERVE_RULE`).

A group is the twins of one segment, layout and realization (every cell, mode and screen at it, and its clean twin),
which share its code phase. A group in which a twin missed the lock policy (within `rx_attempts`) on its ghosts alone
(any ghost, scored or not, the real channels locked) takes its layout's next unused entry and runs again whole, before
any scoring. A real-channel miss is not replaced, nor a group whose layout has no entry left: G-warmup-lock then fails.
The rule works in rounds, each written before its units run and decided from its recorded misses alone.

The twins are test_e4's fakes (no receiver, no injector), with the warm-up's misses given per (unit, entry) or per unit
(`LockRx`). Every run and repository is synthetic, under pytest's temporary folder; a guard refuses /srv/gnss, segment
B's recording and any path outside that folder and the repository."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from gnssaudit.experiments import e2, e4
from gnssaudit.experiments.twin import LockPolicy, Twin
from gnssaudit.inject.families import ghost_code_offsets_chips, ghost_code_reserves_chips
from gnssaudit.provenance import canonical_json, run_id
from tests import helpers
from tests.unit.test_e4 import SPEC, FakeRx, fake_world, segment, started
from tests.unit.test_e4_handoff import SET_B, set_b_world, unit_rec
from tests.unit.test_heldout_manifest import E4_CAL_PLAN_SHA256, E4_CAL_RUN_ID, stand_in

REPO = Path(__file__).resolve().parents[2]
CAL: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
MANIFEST: dict[str, Any] = yaml.safe_load((REPO / e4.MANIFEST_FILE).read_text())
START = "2026-11-15T10:00:00+00:00"
# test_e4's design made small, under the rule: the data layout's realizations 1 and 2 (r1 with its clean twin), the
# slow layout's 1 (with its clean twin, ghost 0 scored alone). k = 3, so the data layout's reserves are entry 3, then
# the extra entries 4 and 5; the slow layout's 2 and 3, then 4 and 5.
RES: dict[str, Any] = {
    **SPEC, "code_offsets": {"k": 3, "min_sep_chips": 2.0}, e4.RESERVE_KEY: {"extra_entries": 2},
    "clean": {"data": 1, "slow": 1},
    "blocks": {"main": {"seed_block": 10, "K": 2, "cells": {"noise": [70.0]}},
               "slow": {"seed_block": 11, "K": 1, "ghosts": "slow", "scored_ghosts": [0],
                        "cells": {"envelope": [60.0]}}},
}  # fmt: skip
CLEAN_1, MAIN_1, MAIN_2 = "A-clean-data-r1", "A-main-noise-70-A-r1", "A-main-noise-70-A-r2"
CLEAN_SLOW, SLOW_1 = "A-clean-slow-r1", "A-slow-envelope-60-A-r1"
GATE = "G-warmup-lock[A]"
G0, G1 = 2, 3  # test_e4's ghost channels (ghost 0 and ghost 1); its real channels are 0 and 1, min_locked_real 1
# Main r1 misses ghost 1 on its own entry; main r2 misses ghost 0 on its entry 2 and again on reserve entry 4
REPLACED: dict[str | tuple[str, int], list[int]] = {(MAIN_1, 1): [G1], (MAIN_2, 2): [G0], (MAIN_2, 4): [G0]}

Misses = Mapping[str | tuple[str, int], Sequence[int]]


# ------------------------------------------------------------------------------------------------ the guard
only_synthetic_paths = helpers.only_synthetic_paths  # the fixture, registered in this module by name


def test_the_guard_refuses_srv_gnss_and_any_path_outside() -> None:
    with pytest.raises(AssertionError, match="outside"):
        Path("/srv/gnss/results/E4/632fbcf2cf02/summary.json").read_text()
    with pytest.raises(AssertionError, match="outside"):
        Path("/etc/hostname").read_text()


# ------------------------------------------------------------------------------------------------ the fakes
class Crash(RuntimeError):
    """A run killed inside a round."""


class LockRx(FakeRx):
    """test_e4's fake twins with the warm-up's misses: `misses` maps (unit, entry), or a unit alone (every entry), to
    the channels left unlocked after the last attempt. Such a twin took every attempt, its unlocked channels excluded
    with a failed warm-up check each, and its lock_ok is the lock policy's. `ran` records each call's unit and entry
    (its realization's, or the reserve entry its group took). `crash` raises once, at a (unit, entry)."""

    def __init__(self, seg: e2.Segment, misses: Misses | None = None, crash: tuple[str, int] | None = None) -> None:
        super().__init__(seg)
        self.misses = dict(misses or {})
        self.crash = crash
        self.ran: list[tuple[str, int]] = []

    def __call__(self, ctx: e2.Context, u: Any, **kwargs: Any) -> tuple[Twin, None]:
        entry = int(getattr(ctx, "reserve", {}).get(u.name, {}).get("entry", u.realization))
        if self.crash == (u.name, entry):
            self.crash = None
            raise Crash(f"{u.name} killed on entry {entry}")
        self.ran.append((u.name, entry))
        tw, src = super().__call__(ctx, u, **kwargs)
        bad = sorted({*self.misses.get(u.name, ()), *self.misses.get((u.name, entry), ())})
        if not bad:
            return tw, src
        n = int(ctx.spec["rx_attempts"])
        policy = LockPolicy(frozenset(self.seg.ghost_ch), int(ctx.spec["min_locked_real"]))
        warmup = [{ch: {"records": 1000, "failed": "lock", "attempt": a + 1} for ch in bad} for a in range(n)]
        return replace(tw, tracks={ch: t for ch, t in tw.tracks.items() if ch not in bad},
                       excluded={ch: tw.tracks[ch] for ch in bad}, unlocked=bad,
                       lock_ok=policy.met(self.seg.channels, bad), attempts=n, warmup=warmup), src  # fmt: skip


def run(root: Path, spec: Mapping[str, Any], misses: Misses | None = None, *, name: str = "res",
        crash: tuple[str, int] | None = None,
        world: Callable[[pytest.MonkeyPatch, Path, FakeRx], None] = fake_world,
        parallel: Callable[..., None] | None = None) -> tuple[Path, LockRx, dict[str, Any]]:  # fmt: skip
    """run_e4 on spec with LockRx's twins under root (a resume when its run directory exists): the run directory, the
    receiver and the summary. `parallel` stands in for e2._parallel (another scheduling order)."""
    rx = LockRx(segment(root, dict(spec)), misses, crash)
    run_dir = root / "results" / "E4" / name
    if not (run_dir / "started.json").exists():
        started(run_dir, START, confirmatory=bool(spec["confirmatory"]))
    with pytest.MonkeyPatch.context() as mp:
        world(mp, root, rx)
        if parallel is not None:
            mp.setattr(e2, "_parallel", parallel)
        out = e4.run_e4(dict(spec), run_dir)
    return run_dir, rx, out.summary


def rounds_on_disk(run_dir: Path) -> dict[str, Any]:
    d = run_dir / e4.RESERVE_DIR
    return {p.name: json.loads(p.read_text()) for p in sorted(d.glob("round_*.json"))} if d.is_dir() else {}


def entries(rx: LockRx) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for name, entry in rx.ran:
        out.setdefault(name, []).append(entry)
    return out


def column(spec: Mapping[str, Any], entry: int) -> list[float]:
    return [float(x) for x in e4.code_entries(spec)[:, entry - 1]]


@pytest.fixture(scope="module")
def replaced(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, LockRx, dict[str, Any]]:
    """RES with REPLACED's misses: round 1 replaces data r1 (entry 1 -> 3) and r2 (2 -> 4); round 2 replaces r2 again
    (4 -> 5); round 3 finds no miss, so none is written."""
    return run(tmp_path_factory.mktemp("replaced"), RES, REPLACED)


# ------------------------------------------------------------------------------------------- a scored ghost
def test_a_scored_ghost_that_missed_is_replaced_whole_group_and_the_run_passes_the_gate(
    replaced: tuple[Path, LockRx, dict[str, Any]],
) -> None:
    """Only the groups with a miss run again, clean twin included, on their layout's next free entries; K stays
    (realizations 1 and 2); each replaced unit carries its reserve record."""
    run_dir, rx, s = replaced
    assert entries(rx) == {CLEAN_1: [1, 3], CLEAN_SLOW: [1], MAIN_1: [1, 3], MAIN_2: [2, 4, 5], SLOW_1: [1]}
    gate = s["gates"][GATE]
    assert gate["passed"] and gate["units_failed"] == [] and all(g["passed"] for g in s["gates"].values())
    assert gate["reserve"] == {"replaced": {"A-data-r1": 3, "A-data-r2": 5}, "exhausted_in_round": {},
                               "not_replaced_in_round": {}}  # fmt: skip
    assert s["cells"]["A-main-noise-70-A"]["realizations"] == [1, 2]
    for name, entry in ((CLEAN_1, 3), (MAIN_1, 3), (MAIN_2, 5), (CLEAN_SLOW, 1), (SLOW_1, 1)):
        rec = unit_rec(run_dir, name)
        assert rec["unit"]["code_offsets_chips"] == column(RES, entry), name
        assert rec["lock_ok"] is True and rec["unlocked"] == [], name
        assert s["units"][name].get("reserve") == rec.get("reserve"), name
    r2 = unit_rec(run_dir, MAIN_2)["reserve"]
    assert {k: r2[k] for k in ("rule", "group", "realization", "entry", "round")} == {
        "rule": "D-57 (3)", "group": "A-data-r2", "realization": 2, "entry": 5, "round": 2}  # fmt: skip
    assert [(h["entry"], h["round"], sorted(h["misses"])) for h in r2["replaced"]] == [(2, 1, [MAIN_2]),
                                                                                    (4, 2, [MAIN_2])]  # fmt: skip
    assert unit_rec(run_dir, CLEAN_1)["reserve"]["entry"] == 3 and "reserve" not in unit_rec(run_dir, SLOW_1)
    c1 = s["units"][MAIN_1]["ghost_check"]  # main r1 is paired with its clean twin on the new entry
    assert set(c1) == {"2", "3"} and all(v["rms_cyc"] < 1e-9 for v in c1.values())


def test_each_round_is_written_with_its_misses_and_the_retired_units_are_kept_aside(
    replaced: tuple[Path, LockRx, dict[str, Any]],
) -> None:
    """Round 1 reads every group, round 2 the two it replaced. Each records the groups' entries, units, misses and the
    new entry's code offsets; the units on an earlier entry move to lock_reserve/round_<n>/, never into units/."""
    run_dir, _, s = replaced
    rounds = rounds_on_disk(run_dir)
    assert list(rounds) == ["round_1.json", "round_2.json"]
    one, two = rounds["round_1.json"], rounds["round_2.json"]
    assert [(g["group"], g["from_entry"], g["entry"], g["units"]) for g in one["replaced"]] == [
        ("A-data-r1", 1, 3, [CLEAN_1, MAIN_1]), ("A-data-r2", 2, 4, [MAIN_2])]  # fmt: skip
    assert one["exhausted"] == one["not_replaced"] == [] and two["round"] == 2
    assert [(g["group"], g["from_entry"], g["entry"]) for g in two["replaced"]] == [("A-data-r2", 4, 5)]
    miss = one["replaced"][0]["misses"][MAIN_1]
    assert miss == {"miss": "ghost", "attempts": 30, "unlocked": [G1], "ghost_unlocked": [G1],
                    "real_locked": 2, "min_locked_real": 1,
                    "last_attempt": {str(G1): {"records": 1000, "failed": "lock", "attempt": 30}}}  # fmt: skip
    assert one["replaced"][0]["code_offsets_chips"] == column(RES, 3)
    assert one["replaced"][0]["pulsed_cw_reading"] == []  # no pulsed CW unit in the group
    aside = run_dir / e4.RESERVE_DIR
    kept = {(p.parent.name, p.name) for p in aside.glob("round_*/*")}
    assert kept == {("round_1", CLEAN_1), ("round_1", MAIN_1), ("round_1", MAIN_2), ("round_2", MAIN_2)}
    old = json.loads((aside / "round_2" / MAIN_2 / "unit.json").read_text())
    assert old["unit"]["code_offsets_chips"] == column(RES, 4) and old["unlocked"] == [G0] and not old["lock_ok"]
    assert sorted(p.name for p in (run_dir / "units").iterdir()) == sorted([CLEAN_1, CLEAN_SLOW, MAIN_1, MAIN_2,
                                                                            SLOW_1])  # fmt: skip
    lr = s["lock_reserve"]
    assert lr["rounds"] == [one, two] and lr["extra_entries"] == 2 and lr["rule"] == e4.RESERVE_RULE
    assert lr["reserves"] == {"A-data": [3, 4, 5], "A-slow": [2, 3, 4, 5]}
    assert lr["replaced"] == {"A-data-r1": 3, "A-data-r2": 5}


# ------------------------------------------------------------------------------------ an unscored ghost
@pytest.mark.parametrize("twin", [SLOW_1, CLEAN_SLOW], ids=["its-cell", "its-clean-twin"])
def test_a_ghost_no_cell_is_scored_on_that_missed_is_replaced_as_any_ghost(tmp_path: Path, twin: str) -> None:
    """The slow layout's ghost 1 (the slow class scores ghost 0) misses on entry 1, in the cell's twin or its clean
    twin: group A-slow-r1 takes the slow layout's first free entry, 2, and the data layout's groups stay on theirs."""
    run_dir, rx, s = run(tmp_path, RES, {(twin, 1): [G1]})
    assert entries(rx) == {CLEAN_1: [1], CLEAN_SLOW: [1, 2], MAIN_1: [1], MAIN_2: [2], SLOW_1: [1, 2]}
    gate = s["gates"][GATE]
    assert gate["passed"] and gate["units_failed"] == [] and all(g["passed"] for g in s["gates"].values())
    assert gate["reserve"] == {"replaced": {"A-slow-r1": 2}, "exhausted_in_round": {}, "not_replaced_in_round": {}}
    (one,) = rounds_on_disk(run_dir).values()
    assert one["exhausted"] == one["not_replaced"] == []
    (g,) = one["replaced"]
    assert (g["group"], g["from_entry"], g["entry"], g["units"]) == ("A-slow-r1", 1, 2, [CLEAN_SLOW, SLOW_1])
    assert {n: (m["miss"], m["ghost_unlocked"]) for n, m in g["misses"].items()} == {twin: ("ghost", [G1])}
    assert s["cells"]["A-slow-envelope-60-A"]["scored_ghost_ch"] == [G0]  # ghost 1 is still not scored
    for name in (CLEAN_SLOW, SLOW_1):
        rec = unit_rec(run_dir, name)
        assert rec["unit"]["code_offsets_chips"] == column(RES, 2) and rec["lock_ok"] is True, name
        assert (rec["reserve"]["group"], rec["reserve"]["entry"]) == ("A-slow-r1", 2), name
    assert not any("reserve" in unit_rec(run_dir, n) for n in (CLEAN_1, MAIN_1, MAIN_2))


# ------------------------------------------------------------------------------------- a real-channel miss
@pytest.mark.parametrize(
    ("misses", "group", "why", "failed"),
    [
        ({MAIN_2: [0, 1]}, "A-data-r2", {MAIN_2: "real_channels"}, [MAIN_2]),
        ({(MAIN_1, 1): [G0], CLEAN_1: [0, 1]}, "A-data-r1", {CLEAN_1: "real_channels", MAIN_1: "ghost"},
         [CLEAN_1, MAIN_1]),
        ({(MAIN_2, 2): [G0, 0, 1]}, "A-data-r2", {MAIN_2: "real_channels"}, [MAIN_2]),
        ({(SLOW_1, 1): [G1, 0, 1]}, "A-slow-r1", {SLOW_1: "real_channels"}, [SLOW_1]),
    ],
    ids=["real-channels", "one-twin-real-in-the-group", "ghost-and-real", "unscored-ghost-and-real"],
)  # fmt: skip
def test_a_real_channel_miss_is_not_replaced_and_the_gate_fails(
    tmp_path: Path, misses: Misses, group: str, why: dict[str, str], failed: list[str]
) -> None:
    """A real-channel miss (fewer than min_locked_real real channels locked), alone, beside a ghost's miss in its group
    or with a ghost unlocked too: G-warmup-lock fails as without the rule and names the group not replaced."""
    run_dir, rx, s = run(tmp_path, RES, misses)
    assert all(len(v) == 1 for v in entries(rx).values()) and len(rx.ran) == 5
    gate = s["gates"][GATE]
    assert not gate["passed"] and gate["units_failed"] == failed
    assert gate["reserve"] == {"replaced": {}, "exhausted_in_round": {}, "not_replaced_in_round": {group: 1}}
    (only,) = rounds_on_disk(run_dir).values()
    assert only["replaced"] == only["exhausted"] == [] and [g["group"] for g in only["not_replaced"]] == [group]
    assert {n: m["miss"] for n, m in only["not_replaced"][0]["misses"].items()} == why
    assert not (run_dir / e4.RESERVE_DIR / "round_1").exists()
    assert not any("reserve" in unit_rec(run_dir, n) for n in s["units"])


def test_exhausted_reserves_fail_the_gate(tmp_path: Path) -> None:
    """Main r2's ghost 0 misses on every entry: it takes the data layout's three reserves (3, 4, 5), one a round, and
    round 4 finds none left. G-warmup-lock fails on the unit's last record and names the group exhausted."""
    run_dir, rx, s = run(tmp_path, RES, {MAIN_2: [G0]})
    assert entries(rx)[MAIN_2] == [2, 3, 4, 5] and entries(rx)[MAIN_1] == [1]
    gate = s["gates"][GATE]
    assert not gate["passed"] and gate["units_failed"] == [MAIN_2]
    assert gate["reserve"] == {"replaced": {"A-data-r2": 5}, "exhausted_in_round": {"A-data-r2": 4},
                               "not_replaced_in_round": {}}  # fmt: skip
    rounds = rounds_on_disk(run_dir)
    assert list(rounds) == [f"round_{n}.json" for n in (1, 2, 3, 4)]
    assert [g["entry"] for g in rounds["round_4.json"]["exhausted"]] == [5] and rounds["round_4.json"]["replaced"] == []
    assert unit_rec(run_dir, MAIN_2)["reserve"]["entry"] == 5 and unit_rec(run_dir, MAIN_2)["unlocked"] == [G0]


def test_two_groups_take_their_layouts_entries_in_realization_order_and_a_layout_never_lends_one(
    tmp_path: Path,
) -> None:
    """Both data groups miss on every entry: round 1 gives r1 entry 3 and r2 entry 4, round 2 gives r1 entry 5 and finds
    none for r2, round 3 none for r1. The slow layout's entries (2-5) stay its own."""
    run_dir, rx, s = run(tmp_path, RES, {MAIN_1: [G0], MAIN_2: [G1]})
    assert entries(rx)[MAIN_1] == [1, 3, 5] and entries(rx)[MAIN_2] == [2, 4]
    assert s["gates"][GATE]["reserve"] == {"replaced": {"A-data-r1": 5, "A-data-r2": 4},
                                           "exhausted_in_round": {"A-data-r1": 3, "A-data-r2": 2},
                                           "not_replaced_in_round": {}}  # fmt: skip
    assert s["gates"][GATE]["units_failed"] == [MAIN_1, MAIN_2]
    assert entries(rx)[SLOW_1] == [1]


# ------------------------------------------------------------------------------------------- determinism
def reversed_parallel(ctx: Any, fn: Callable[[Any, Any], None], units: Sequence[Any]) -> None:
    for u in reversed(list(units)):
        fn(ctx, u)


def outcome(run_dir: Path, s: Mapping[str, Any]) -> Any:
    """What the rule decided: its rounds as written, every unit's record of itself and its reserve record."""
    recs = {n: {k: unit_rec(run_dir, n).get(k) for k in ("unit", "reserve", "unlocked", "lock_ok")} for n in s["units"]}
    return {"rounds": rounds_on_disk(run_dir), "units": recs, "lock_reserve": s["lock_reserve"],
            "gate": s["gates"][GATE]}  # fmt: skip


def test_the_replacement_is_deterministic_whatever_the_units_order(
    tmp_path: Path, replaced: tuple[Path, LockRx, dict[str, Any]]
) -> None:
    """The same misses with the units received in the opposite order give the same rounds, entries and records."""
    run_dir, rx, s = run(tmp_path, RES, REPLACED, parallel=reversed_parallel)
    assert rx.ran != replaced[1].ran  # another order
    assert outcome(run_dir, s) == outcome(replaced[0], replaced[2])
    for name in rounds_on_disk(run_dir):
        assert (run_dir / e4.RESERVE_DIR / name).read_bytes() == (replaced[0] / e4.RESERVE_DIR / name).read_bytes()


def test_a_round_depends_on_its_failing_groups_alone_not_their_order() -> None:
    """reserve_round gives one record in every order of the same failing groups: entries in (segment, layout,
    realization) order (r2 before r10, not as strings), a group with any other miss not replaced and taking no entry."""
    miss = {"miss": e4.RESERVE_MISS}
    failing = {f"A-data-r{r}": {"segment": "A", "layout": "data", "realization": r, "entry": r,
                                "misses": {f"u{r}": miss}} for r in (10, 2, 7)}  # fmt: skip
    failing["A-data-r5"] = {"segment": "A", "layout": "data", "realization": 5, "entry": 5,
                            "misses": {"u5": {"miss": "real_channels"}}}  # fmt: skip
    failing["A-slow-r3"] = {"segment": "A", "layout": "slow", "realization": 3, "entry": 3, "misses": {"s3": miss}}
    reserves = {"A-data": [11, 12, 13], "A-slow": [4, 5]}
    want = e4.reserve_round(1, failing, reserves, {"A-data": [11]})
    items = list(failing.items())
    for seed in range(6):
        random.Random(seed).shuffle(items)
        assert e4.reserve_round(1, dict(items), reserves, {"A-data": [11]}) == want
    assert [(g["group"], g["entry"]) for g in want["replaced"]] == [("A-data-r2", 12), ("A-data-r7", 13),
                                                                    ("A-slow-r3", 4)]  # fmt: skip
    assert [g["group"] for g in want["exhausted"]] == ["A-data-r10"]
    assert [g["group"] for g in want["not_replaced"]] == ["A-data-r5"]


# ------------------------------------------------------------------------------------------------ resume
def test_a_resume_after_a_kill_inside_a_round_finishes_as_the_uninterrupted_run(
    tmp_path: Path, replaced: tuple[Path, LockRx, dict[str, Any]]
) -> None:
    """Killed while round 1's main r2 runs on entry 4 (its round written, its earlier units moved aside), the run
    resumes from round 1, keeps the units done on their new entries, and ends where the uninterrupted run did."""
    with pytest.raises(Crash):
        run(tmp_path, RES, REPLACED, crash=(MAIN_2, 4))
    run_dir = tmp_path / "results" / "E4" / "res"
    assert list(rounds_on_disk(run_dir)) == ["round_1.json"] and not (run_dir / "summary.json").exists()
    _, rx, s = run(tmp_path, RES, REPLACED)
    assert entries(rx) == {MAIN_2: [4, 5]}  # the units done on their entries are kept; r2 is redone
    assert outcome(run_dir, s) == outcome(replaced[0], replaced[2])


@pytest.mark.parametrize("edit", ["an entry changed", "a miss changed", "a round missing before another"])
def test_a_resume_refuses_a_round_that_is_not_the_rules(tmp_path: Path, edit: str) -> None:
    """A written round must be the rule's on its own recorded misses, after the rounds before it; and the rounds run
    1, 2, ... with none missing. Otherwise the resume is refused before any unit runs again."""
    run_dir, _, _ = run(tmp_path, RES, REPLACED)
    d = run_dir / e4.RESERVE_DIR
    if edit == "a round missing before another":
        (d / "round_1.json").unlink()
    else:
        rec = json.loads((d / "round_1.json").read_text())
        if edit == "an entry changed":
            rec["replaced"][1]["entry"] = 5
        else:
            rec["replaced"][0]["misses"][MAIN_1]["miss"] = "real_channels"
        (d / "round_1.json").write_text(json.dumps(rec))
    rx = LockRx(segment(tmp_path, dict(RES)), REPLACED)
    with pytest.MonkeyPatch.context() as mp:
        fake_world(mp, tmp_path, rx)
        with pytest.raises(RuntimeError, match="resume refused"):
            e4.run_e4(dict(RES), run_dir)
    assert rx.ran == []


# ---------------------------------------------------------------------------------------- the draw itself
def test_the_reserves_are_their_own_draw_and_keep_the_k_offsets() -> None:
    """ghost_code_offsets_chips at a larger k redraws every offset (none of set B's 51 survives at k = 52, 60, 81 or
    102), so k stays 51 and the reserves are drawn apart: at least min_sep_chips from the offsets and from each other
    around the circle, in draw order; a set that cannot fit is refused."""
    spec = MANIFEST["spec"]
    offs, every = e4.code_offsets(spec), e4.code_entries(spec)
    assert every.shape == (2, 81) and np.array_equal(every[:, :51], offs)
    for i in range(2):
        seed = e4.disturbance_seed(int(spec["seed"]), e4.CODE_CONFIG, 0, i)
        for k in (52, 60, 81, 102):
            assert not np.isin(ghost_code_offsets_chips(seed, k, 2.0), offs[i]).any(), k
        d = np.abs(every[i][:, None] - every[i][None, :]) % 1023.0
        d = np.minimum(d, 1023.0 - d) + np.diag(np.full(81, np.inf))
        assert d.min() >= 2.0
        assert np.all((every[i] >= 0.0) & (every[i] < 1023.0))
    again = ghost_code_reserves_chips(123, 5, [1.0, 500.0], 2.0)
    assert np.array_equal(again, ghost_code_reserves_chips(123, 5, [1.0, 500.0], 2.0))
    assert np.array_equal(ghost_code_reserves_chips(123, 3, [1.0, 500.0], 2.0), again[:3])  # draw order: a prefix
    with pytest.raises(ValueError):
        ghost_code_reserves_chips(1, 511, [1.0, 500.0], 2.0)
    with pytest.raises(ValueError):
        ghost_code_reserves_chips(1, 2, [1.0], 1.5)


# ----------------------------------------------------------------------------------------------- the spec
@pytest.mark.parametrize("value", [{"extra_entries": -1}, {"extra_entries": True}, {"extra_entries": 1.5},
                                   {"n": 2}, {"extra_entries": 2, "rounds": 3}, 3, None,
                                   {"extra_entries": 600}])  # fmt: skip
def test_a_malformed_reserve_rule_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match=e4.RESERVE_KEY):
        e4.check_spec({**RES, e4.RESERVE_KEY: value})


def test_set_b_runs_only_under_the_rule_and_its_spec_inherits_it() -> None:
    """check_spec refuses a set B spec without lock_reserve; the manifest's spec sets it and set_b_spec keeps it."""
    spec_b = {**SET_B}
    spec_b.pop(e4.RESERVE_KEY)
    with pytest.raises(ValueError, match="runs under the reserve rule"):
        e4.check_spec(spec_b)
    assert MANIFEST["spec"][e4.RESERVE_KEY] == {"extra_entries": 30}
    survey = {"sha256": "ab" * 32, "ghosts": [[32, 1510.0], [31, -2440.0]]}
    assert e4.set_b_spec(MANIFEST, survey)[e4.RESERVE_KEY] == {"extra_entries": 30}


# ---------------------------------------------------------------------------------------------- set A
def test_set_a_its_spec_run_id_plan_and_draw_are_untouched(tmp_path: Path) -> None:
    """experiments/E4-cal.yaml has no lock_reserve, so E4-cal's run id, plan (code offsets among the unit records) and
    seeds are those it ran with: its entries are its 51 code offsets alone, and it lists no reserve seed."""
    assert e4.RESERVE_KEY not in CAL
    e4.check_spec(CAL)
    assert run_id(CAL) == E4_CAL_RUN_ID
    survey = [(int(p), float(d)) for p, d in CAL["survey_check"]["reference"]["A"]["ghosts"]]
    units = e4.plan_e4(CAL, stand_in(tmp_path, "A", CAL, survey))
    assert hashlib.sha256(canonical_json([e4.unit_json(u) for u in units]).encode()).hexdigest() == E4_CAL_PLAN_SHA256
    assert np.array_equal(e4.code_entries(CAL), e4.code_offsets(CAL)) and e4.code_reserves(CAL).shape == (2, 0)
    assert "code_reserves" not in e4.planned_seeds(CAL, units)
    assert set(e4.planned_seeds(CAL, units)) == {"jammer", "ghost", "code_offsets", "dither"}


def test_a_run_without_the_rule_fails_the_gate_as_before_and_writes_no_reserve_record(tmp_path: Path) -> None:
    """Without the key (as on set A), every unit runs once and the rule writes nothing (folder, summary, gate, unit)."""
    spec = {k: v for k, v in RES.items() if k != e4.RESERVE_KEY}
    run_dir, rx, s = run(tmp_path, spec, {(MAIN_2, 2): [G0]})
    assert all(len(v) == 1 for v in entries(rx).values()) and len(rx.ran) == 5
    gate = s["gates"][GATE]
    assert not gate["passed"] and gate["units_failed"] == [MAIN_2] and "reserve" not in gate
    assert not (run_dir / e4.RESERVE_DIR).exists() and "lock_reserve" not in s
    assert not any("reserve" in v for v in s["units"].values())
    assert not any("reserve" in unit_rec(run_dir, n) for n in s["units"])


# ---------------------------------------------------------------------------------- the pulsed CW reading
def test_a_replaced_pulsed_cw_unit_is_read_on_its_new_entry(tmp_path: Path) -> None:
    """On set B, pulsed CW r2 misses ghost 0 on its entry, so its group (pulsed noise and pulsed CW at r2) takes entry
    3. pulsed_cw_reading.json stays as written before any unit; round 1 records the group's reading on entry 3 before
    its units run again; the summary's reading is the units' as they ran (r2's on entry 3, not the stale one)."""
    pcw2 = "A-pulsed-pulsed_cw-60-A-r2"
    run_dir, rx, s = run(tmp_path, SET_B, {(pcw2, 2): [G0]}, world=set_b_world)
    assert entries(rx)[pcw2] == [2, 3] and entries(rx)["A-pulsed-pulsed_noise-70-A-r2"] == [2, 3]
    assert s["gates"][GATE]["passed"]
    file = json.loads((run_dir / e4.PULSED_CW_READING).read_text())
    seg = rx.seg
    units = {u.name: u for u in e4.plan_e4(SET_B, seg)}
    plan_reading = [e4.pulsed_cw_line_power(SET_B, seg, units[n], g).record() for n in sorted(units)
                    if units[n].family == "pulsed_cw" for g in units[n].scored]  # fmt: skip
    assert file == json.loads(json.dumps(e4.jsonable(e4.pulsed_cw_reading(SET_B, {"A": seg}, list(units.values())))))
    assert len(file) == len(plan_reading) == 4
    moved = replace(units[pcw2], code_offsets_chips=tuple(column(SET_B, 3)))
    new = json.loads(json.dumps(e4.jsonable([e4.pulsed_cw_line_power(SET_B, seg, moved, g).record()
                                             for g in moved.scored])))  # fmt: skip
    (group,) = rounds_on_disk(run_dir)["round_1.json"]["replaced"]
    assert group["group"] == "A-data-r2" and group["entry"] == 3 and group["pulsed_cw_reading"] == new
    got = {(r["unit"], r["ghost"]): r for r in s["pulsed_cw_reading"]}
    old = {(r["unit"], r["ghost"]): r for r in file}
    assert set(got) == set(old)
    for (name, g), r in got.items():
        if name == pcw2:
            assert r == new[g] and r["windows"] != old[(name, g)]["windows"]
        else:
            assert r == old[(name, g)]
    one = rounds_on_disk(run_dir)["round_1.json"]
    assert e4.reading_after(file, [one]) == s["pulsed_cw_reading"]
    stale = {**one}
    stale["replaced"] = [{**group, "pulsed_cw_reading": [{**new[0], "unit": "A-pulsed-pulsed_cw-60-A-r9"}]}]
    with pytest.raises(ValueError, match="does not"):
        e4.reading_after(file, [stale])
