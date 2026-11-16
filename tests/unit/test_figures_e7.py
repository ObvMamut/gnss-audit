"""f10-20, E7's deciding questions at the baseline (review/figures.py `e7`), drawn from s58's committed JSON; written
and tested before any E7 data. Each record here is s58's own: s58 scores a synthetic E7 run (tests/unit/e7_synth.py)
with E7's families and blocks (experiments/E7.yaml) through its command line, as it will score E7. Only the loader's
confirmatory flag and s58's two tree checks, which need E7's analysis record, are stood in for. No record is written
by hand; a test that changes a field does so to see the figure refuse it."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from review import _common, figures
from review import s58_e7 as s58
from review._e7_run import load_e7_run
from review.figures import SourceRefused
from tests.unit import e7_synth as syn
from tests.unit.e7_synth import BASELINE, HELD, Rx, U, at_lock

SPEC = yaml.safe_load((s58.REPO / "experiments" / "E7.yaml").read_text())
FAMILIES: dict[str, dict[str, Any]] = SPEC["families"]
K = 4  # realizations per shift cell
PERMUTATIONS = 999  # C3's, cut from 9 999 for the tests' time: p can still fall below 0.01


def deltas(family: str) -> list[float | None]:
    """Each ghost's delta in the family, as s58 computes it (no data)."""
    lock = s58.family_lock(FAMILIES[family], syn.SURVEY)
    assert lock is not None, f"{family} is not a swept CW"
    return [g["delta_hz"] for g in lock["ghosts"]]


def shift_rx(delta: float, r: int) -> Rx:
    """Capture falls with |delta|: every realization within 30 Hz, the first within 60 Hz, none beyond; a ghost on its
    lock point is captured there, which its carrier cannot show."""
    a = abs(delta)
    return at_lock(delta) if a <= 30.0 or (a <= 60.0 and r == 1) else HELD


def special(f_hz: float, g: int, r: int, delta: float) -> Rx | None:
    """The receives that miss: C1 twice (captured 7 Hz and 0.8 Hz off the lock point), C2's first share once (the code
    follows the ghost) and its second once (the carrier held, the code lost), and one receive without truth."""
    return {(40.0, 1, 2): Rx(capture_s=57.0, offset_hz=-delta + 7.0),
            (-15.0, 0, 3): Rx(capture_s=57.0, offset_hz=-delta + 0.8),
            (0.0, 0, 4): at_lock(delta, code_leaves=False),
            (-90.0, 1, 1): Rx(capture_s=57.0),
            (-140.0, 0, 2): Rx(truth=False)}.get((f_hz, g, r))  # fmt: skip


def e7_units() -> list[U]:
    """E7's blocks on E7's families, smaller: the shift block at K = 4, the level block at K = 2, the geometry block at
    K = 5 with one capture (C4: 1 of 10), the fast block at K = 2 and one clean twin."""
    blocks = SPEC["blocks"]
    units = [U("clean", None, None, 1)]
    for fam, levels in blocks["shift"]["cells"].items():
        d, f = deltas(fam), float(FAMILIES[fam]["f_hz"])
        for lv in levels:
            for r in range(1, K + 1):
                rx = {g: special(f, g, r, dg) or shift_rx(dg, r) for g, dg in enumerate(d) if dg is not None}
                units.append(U("shift", fam, lv, r, rx={BASELINE: rx}))
    for fam, levels in blocks["level"]["cells"].items():
        d0 = deltas(fam)[0]
        assert d0 is not None
        units += [U("level", fam, lv, r, rx={BASELINE: {0: at_lock(d0)}}) for lv in levels for r in (1, 2)]
    for fam, levels in blocks["geometry"]["cells"].items():
        units += [U("geometry", fam, lv, r, rx={BASELINE: {0: Rx(capture_s=57.0, offset_hz=-7.0)} if r == 3 else {}})
                  for lv in levels for r in range(1, 6)]  # fmt: skip
    for fam, levels in blocks["fast"]["cells"].items():
        d0 = deltas(fam)[0]
        units += [U("fast", fam, lv, r, rx={BASELINE: {} if d0 is None else {0: at_lock(d0)}}) for lv in levels
                  for r in (1, 2)]  # fmt: skip
    return units


def scored(root: Path, units: list[U]) -> Path:
    """s58's JSON for a synthetic run of `units`, written by s58's command line as for a confirmatory run."""
    run_dir = syn.make_run(root, units, FAMILIES)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_common, "RESULTS", root / "results")
        mp.setitem(s58.THRESHOLDS, "c3_permutations", PERMUTATIONS)
        mp.setattr(s58, "load_e7_run", lambda path: replace(load_e7_run(path), confirmatory=True))
        mp.setattr(s58, "check_clean", lambda: None)
        mp.setattr(s58, "check_analysis", lambda: {"path": s58.ANALYSIS, "sha256": "0" * 64,
                                                   "analysis_commit": "0" * 40})  # fmt: skip
        return s58.main(["--run-dir", str(run_dir)])


@pytest.fixture(scope="module")
def e7_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return scored(tmp_path_factory.mktemp("e7"), e7_units())


@pytest.fixture(scope="module")
def clean_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run of clean twins only: no question can be assessed."""
    return scored(tmp_path_factory.mktemp("e7-clean"), [U("clean", None, None, r) for r in (1, 2)])


def _doc(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


@pytest.fixture(autouse=True)
def _close() -> Iterator[None]:
    yield
    plt.close("all")


def _pin(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    monkeypatch.setattr(figures, "E7_S58", path)
    monkeypatch.setattr(figures, "E7_S58_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(figures, "E7_RUN", syn.RUN_ID)


def _found(fig: Figure, gid: str) -> list[Artist]:
    return fig.findobj(lambda a: a.get_gid() == gid)


def _one(fig: Figure, gid: str) -> Artist:
    found = _found(fig, gid)
    assert len(found) == 1, f"{gid}: {len(found)} artists"
    return found[0]


def _text(fig: Figure, gid: str) -> str:
    t = _one(fig, gid)
    assert isinstance(t, Text)
    return " ".join(t.get_text().split())


def _axes(fig: Figure, panel: str) -> Axes:
    ax = _one(fig, f"e7-panel/{panel}")
    assert isinstance(ax, Axes)
    return ax


def _xy(fig: Figure, gid: str) -> tuple[np.ndarray, np.ndarray]:
    line = _one(fig, gid)
    assert isinstance(line, Line2D)
    return np.asarray(line.get_xdata(), dtype=np.float64), np.asarray(line.get_ydata(), dtype=np.float64)


# ------------------------------------------------------------------------------------------------ the names and the pin
def test_the_constants_are_s58s() -> None:
    assert (figures.E7_BASELINE, figures.E7_SHIFT, figures.E7_EXPERIMENT, figures.E7_ANALYSIS) == (
        s58.BASELINE, s58.SHIFT, s58.EXPERIMENT, s58.ANALYSIS)  # fmt: skip
    assert figures.E7_BLOCKS == (s58.SHIFT, s58.LEVEL, s58.GEOMETRY, s58.FAST)
    assert figures.E7_STATUSES == (s58.HOLDS, s58.FAILS, s58.NOT_ASSESSED)
    assert figures.E7_OUTCOMES == (s58.CONFIRMED, s58.REFUTED, s58.PARTLY)
    assert tuple(sorted(figures.E7_QUESTIONS)) == s58.QUESTIONS == tuple(sorted(figures.E7_PANELS))
    assert figures.E7_S58 == _common.RESULTS / f"{s58.STUDY}.json"


def test_e7_draws_only_the_committed_s58_of_e7s_run() -> None:
    assert figures.E7_S58_SHA256 is not None and figures.E7_RUN is not None  # pinned in the commit after E7's score
    p = figures.e7_sources()["s58"]["meta"]["provenance"]
    assert (p["run_id"], p["experiment"], p["confirmatory"]) == (figures.E7_RUN, figures.E7_EXPERIMENT, True)


def test_e7_refuses_while_the_pin_block_is_empty(monkeypatch: pytest.MonkeyPatch, e7_path: Path) -> None:
    monkeypatch.setattr(figures, "E7_S58_SHA256", None)
    monkeypatch.setattr(figures, "E7_RUN", None)
    for draw in (figures.e7_sources, figures.e7_figures):
        with pytest.raises(SourceRefused, match="E7 is not scored yet"):
            draw()
    monkeypatch.setattr(sys, "argv", ["figures.py", "e7"])
    with pytest.raises(SourceRefused, match="E7 is not scored yet"):
        figures.main()
    monkeypatch.setattr(figures, "E7_S58", e7_path)
    monkeypatch.setattr(figures, "E7_S58_SHA256", hashlib.sha256(e7_path.read_bytes()).hexdigest())
    with pytest.raises(SourceRefused, match="E7 is not scored yet"):  # the run id is pinned with the SHA-256
        figures.e7_sources()


def test_make_figures_calls_e7_only_once_it_is_pinned() -> None:
    target = (s58.REPO / "Makefile").read_text().split("\nfigures:", 1)[1].split("\n\n", 1)[0]
    assert ("review/figures.py e7" in target) is (figures.E7_S58_SHA256 is not None)


@pytest.mark.parametrize(("key", "value", "match"), [
    ("run_id", "000000000000", "not E7's"),
    ("experiment", "E7-dev", "not E7's"),
    ("confirmatory", False, "not E7's"),
    ("analysis", None, "did not check"),
])  # fmt: skip
def test_a_record_of_another_run_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, e7_path: Path, key: str,
                                            value: Any, match: str) -> None:  # fmt: skip
    _pin(monkeypatch, e7_path)
    assert figures.e7_sources()["s58"] == _doc(e7_path)
    doc = _doc(e7_path)
    doc["meta"]["provenance"][key] = value
    path = tmp_path / "s58_e7.json"
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(figures, "E7_S58", path)
    with pytest.raises(SourceRefused, match="SHA-256"):  # the pin still names the scored file
        figures.e7_sources()
    _pin(monkeypatch, path)
    with pytest.raises(SourceRefused, match=match):
        figures.e7_sources()


def test_e7_draws_and_saves_the_pinned_record(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, e7_path: Path,
                                              capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    _pin(monkeypatch, e7_path)
    monkeypatch.setattr(figures, "OUT", tmp_path / "out")
    (path,) = figures.e7_figures()
    assert path == tmp_path / "out" / figures.E7_FIGURE and path.stat().st_size > 0
    monkeypatch.setattr(sys, "argv", ["figures.py", "e7"])
    figures.main()
    assert capsys.readouterr().out == f"figure at {path}\n"


# ------------------------------------------------------------------------------------------------ what it draws
def test_the_synthetic_run_reads_as_designed(e7_path: Path, clean_path: Path) -> None:
    """Both records exercise every status: on the E7 run C1 to C3 hold and C4 does not; on clean twins none is
    assessed."""
    q = _doc(e7_path)["questions"]
    assert [q[x]["status"] for x in s58.QUESTIONS] == [s58.HOLDS, s58.HOLDS, s58.HOLDS, s58.FAILS]
    assert (q["C1"]["n"], q["C1"]["within"], q["C3"]["near"]["n"], q["C4"]["n"], q["C4"]["captured"]) == (
        32, 30, K, 10, 1)  # fmt: skip
    a, b = q["C2"]["captured"], q["C2"]["held"]
    assert (a["n"] - a["passing"], b["n"] - b["passing"], q["C3"]["excluded"]["no_truth"]) == (1, 1, 1)
    assert _doc(e7_path)["outcome"]["outcome"] == s58.PARTLY
    assert {v["status"] for v in _doc(clean_path)["questions"].values()} == {s58.NOT_ASSESSED}


@pytest.mark.parametrize("which", ["e7", "clean"])
def test_each_panels_title_gives_its_question_and_its_status(which: str, e7_path: Path, clean_path: Path) -> None:
    doc = _doc(e7_path if which == "e7" else clean_path)
    fig = figures.draw_e7(doc)
    for q, panel in figures.E7_PANELS.items():
        assert _axes(fig, q).get_title(loc="left") == (
            f"({panel}) {q}, {figures.E7_QUESTIONS[q]}: {doc['questions'][q]['status']}")  # fmt: skip
    out = doc["outcome"]
    head = _text(fig, "e7-head")
    assert head.startswith("E7, its four deciding questions at the baseline (the 15 Hz, 1 ms loop, α = 0.002).")
    assert f"E7's outcome: {out['outcome']}" in head
    assert ("C4 does not hold" in head) is (which == "e7")
    assert ("C1, C2, C3 and C4 not assessed" in head) is (which == "clean")


def test_a_question_not_assessed_draws_its_axes_and_its_reason_and_no_mark(clean_path: Path) -> None:
    doc = _doc(clean_path)
    fig = figures.draw_e7(doc)
    for q in figures.E7_PANELS:
        reason = doc["questions"][q]["reason"]
        assert _text(fig, f"e7-unassessed/{q}") == f"not assessed: {figures.e7_reason(reason)}"
    assert _text(fig, "e7-unassessed/C1") == "not assessed: 0 receives, fewer than 20"
    assert _text(fig, "e7-unassessed/C3") == "not assessed: no receive in the shift block at the baseline"
    for panel in (*figures.E7_PANELS, "C2b"):
        ax = _axes(fig, panel)
        assert not ax.get_lines() and ax.get_xlabel() == figures.E7_AXES[panel][0]


def test_a_reason_is_printed_in_the_papers_symbols(e7_path: Path) -> None:
    """C3 without a receive in its near band, as s58 reads it on the run's own rows less that band's."""

    def th(key: str) -> float:
        value = s58.THRESHOLDS[key]
        assert value is not None
        return float(value)

    rows = [r for r in _doc(e7_path)["rows"] if r["delta_hz"] is None or not 2.0 <= abs(r["delta_hz"]) <= 15.0]
    c3 = s58.c3_distance(rows, near_hz=th("c3_near_hz"), near_min=th("c3_near_min"), alpha=th("c3_alpha"),
                         permutations=9, seed=int(th("c3_seed")), on_lock_hz=th("on_lock_hz"))  # fmt: skip
    reason = c3["reason"]
    assert reason == "no receive with 2.0 <= |delta| <= 15.0 Hz"
    assert figures.e7_reason(reason) == "no receive with 2.0 ≤ |δ| ≤ 15.0 Hz"


def test_the_labels_are_e7s(e7_path: Path) -> None:
    doc = _doc(e7_path)
    labels = _text(figures.draw_e7(doc), "e7-labels")
    assert (
        labels == "Conditional, exploratory; front-end premise unresolved; design committed locally; no third-party "
        "timestamp; new realizations on the development segment."
    )
    assert doc["labels"] == [s58.FRONT_END_LABEL, s58.DESIGN_LABEL, s58.SEGMENT_LABEL]


def test_each_mark_is_where_s58_puts_it(e7_path: Path) -> None:
    doc = _doc(e7_path)
    fig = figures.draw_e7(doc)
    q, on = doc["questions"], s58.THRESHOLDS["on_lock_hz"]
    cells = 0
    for key, counts in doc["summary"].items():  # (a): one point per shift and ghost, at its |delta|
        block, family, _, config, ghost = key.split("/")
        if (block, config) != (s58.SHIFT, BASELINE):
            continue
        g = int(ghost.removeprefix("ghost"))
        delta = doc["lock_points"][family]["ghosts"][g]["delta_hz"]
        (x,), (y,) = _xy(fig, f"e7-c3-cell/{family}/{g}")
        assert y == counts["fraction"] and abs(x - abs(delta)) <= figures.E7_DODGE_HZ
        line = _one(fig, f"e7-c3-cell/{family}/{g}")
        assert isinstance(line, Line2D)
        assert (line.get_markerfacecolor() == figures.SURFACE) is (abs(delta) < on)
        cells += 1
    assert cells == 2 * len(SPEC["blocks"]["shift"]["cells"])
    for i, b in enumerate(q["C3"]["bands"]):
        xs, ys = _xy(fig, f"e7-c3-band/{i}")
        assert list(xs) == [b["lo_hz"], b["hi_hz"]] and list(ys) == [b["fraction"]] * 2
    c3 = _text(fig, "e7-readings/C3")
    assert f"p = {figures.p_text(q['C3']['p'])} (rule: p < 0.01; {PERMUTATIONS} permutations)" in c3
    assert f"2 to 15 Hz: {K} of {K}, 1.000 captured (rule: at least 0.8)" in c3
    ends = np.concatenate([_xy(fig, f"e7-c1-points/g{g}")[0] for g in (0, 1)])  # (b): every receive C1 read
    assert sorted(ends) == sorted(r["end_lock_offset_hz"] for r in q["C1"]["receives"])
    assert "Within ±0.5 Hz: 30 of 32, 0.938 (rule: at least 0.9, with 20 receives or more)." in _text(
        fig, "e7-readings/C1"
    )
    for pool, gid in (("captured", "e7-c2a-points"), ("held", "e7-c2b-points")):  # (c): every receive of each pool
        assert sum(len(_xy(fig, f"{gid}/g{g}")[0]) for g in (0, 1)) == q["C2"][pool]["n"]
    a, b = q["C2"]["captured"], q["C2"]["held"]
    assert f"{a['passing']} of {a['n']}, {a['share']:.3f} within ±0.02 chips/s" in _text(fig, "e7-readings/C2")
    assert f"{b['passing']} of {b['n']}, {b['share']:.3f} within 1 chip" in _text(fig, "e7-readings/C2b")
    assert list(_xy(fig, "e7-c4-fraction")[0]) == [q["C4"]["fraction"]]  # (d): the fraction and its bound
    assert list(_xy(fig, "e7-c4-upper")[0]) == [0, q["C4"]["upper"]]
    assert f"1 of 10, 0.100; one-sided 95 % Clopper–Pearson upper bound {q['C4']['upper']:.3f} (rule: at most 0.2" in (
        _text(fig, "e7-readings/C4"))  # fmt: skip


def _drop_held_row(doc: dict[str, Any]) -> None:
    doc["rows"].remove(next(r for r in doc["rows"] if r["config"] == BASELINE and r["jammed"]
                            and r["truth"].get("captured") is False))  # fmt: skip


def _miscount_a_cell(doc: dict[str, Any]) -> None:
    key = next(k for k in doc["summary"] if k.startswith("shift/sweep-1M-0p1ms-f+000/"))
    doc["summary"][key]["evaluated"] += 1


def _drop_c1_receive(doc: dict[str, Any]) -> None:
    doc["questions"]["C1"]["receives"].pop()


@pytest.mark.parametrize(("change", "match"), [
    (_drop_held_row, "C2's held pool"),
    (_miscount_a_cell, "s58's C3 gives"),
    (_drop_c1_receive, "s58's C1 lists"),
])  # fmt: skip
def test_a_record_whose_receives_disagree_with_its_counts_is_refused(e7_path: Path, change: Any, match: str) -> None:
    doc = _doc(e7_path)
    figures.draw_e7(doc)
    change(doc)
    with pytest.raises(SourceRefused, match=match):
        figures.draw_e7(doc)


# ---------------------------------------------------------------------------------------------- the text and the bytes
@pytest.mark.parametrize("which", ["e7", "clean"])
def test_its_text_names_no_internal_id_and_it_saves(which: str, e7_path: Path, clean_path: Path,
                                                    tmp_path: Path) -> None:  # fmt: skip
    fig = figures.draw_e7(_doc(e7_path if which == "e7" else clean_path))
    texts = figures.figure_texts(fig)
    assert [hit for t in texts for hit in figures.forbidden(t)] == []
    assert figures.save(fig, tmp_path / figures.E7_FIGURE).stat().st_size > 0


def test_drawing_twice_gives_the_same_bytes(e7_path: Path, tmp_path: Path) -> None:
    paths = [figures.save(figures.draw_e7(_doc(e7_path)), tmp_path / f"{i}.png") for i in (1, 2)]
    assert paths[0].read_bytes() == paths[1].read_bytes()
