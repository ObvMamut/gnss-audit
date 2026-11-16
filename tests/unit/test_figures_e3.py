"""E3's figures (review/figures.py `e3`: f10-17, the ridge maps, and f10-18, the interventions) and table T2. They are
drawn here from s50's reading of a synthetic E3 run that has E3's own cells and configurations
(tests/unit/e3_synth.py), written to JSON as review._common writes it; the last tests draw the committed s50."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from review import figures
from review import s50_e3 as s50
from review._common import _jsonable
from review._e3_run import load_e3_run
from review.figures import SourceRefused
from tests import helpers
from tests.unit import e3_synth as syn

SPEC = yaml.safe_load((Path(__file__).resolve().parents[2] / "experiments" / "E3.yaml").read_text())
GRID = [(f, lv) for f, lvs in SPEC["blocks"]["main"]["cells"].items() for lv in lvs]
M3 = [(f, lv) for f, lvs in SPEC["blocks"]["m3"]["cells"].items() for lv in lvs]
BASE, ALPHA = s50.BASELINE, s50.CONFIG_INTERVENTIONS["M1-alpha"]


def _log10_r(fam: str, cfg: str, prn: int) -> float:
    """Ghost 0 (PRN 32): a ridge of 1.0 on the swept CW and 0.4 on the chirp that alpha = 0.05 halves; the M3 tones
    1.0 on the strongest code line and 0.25 on the weakest. Ghost 1: flat."""
    if prn != 32:
        return 0.0
    base = {"swept_cw": 1.0, "chirp": 0.4}.get(fam.split("-")[0], 0.0)
    if fam.startswith("m3-"):
        return 1.0 if fam.startswith("m3-on") else 0.25
    return base * (0.5 if cfg == ALPHA else 1.0)


@pytest.fixture(scope="module")
def s50_json(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("e3")
    rx = syn.receivers()
    cells = {c: {cfg: {prn: _log10_r(c[0], cfg, prn) for prn in (32, 31)} for cfg in rx} for c in GRID + M3}
    kinds = {f: SPEC["families"][f]["kind"] for f, _ in GRID + M3}
    run = load_e3_run(syn.make_run(root, cells, 3, kinds=kinds, ks={f: 3 for f, _ in M3},
                                   spec_over={"m3": SPEC["m3"]}))  # fmt: skip
    res = s50.h2(run, n_boot=200, seed=7)
    res["outcome"] = s50.outcome(res["triple"])
    meta = {"provenance": {"run_id": figures.E3_RUN, "confirmatory": True,
                           "analysis": {"path": s50.ANALYSIS, "sha256": "0" * 64}}}  # fmt: skip
    return json.loads(json.dumps(_jsonable({"meta": meta, **res})))


close_figures = helpers.close_figures  # the fixture, registered in this module by name


def _one(fig: Figure, gid: str) -> Artist:
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, f"{gid}: {len(found)} artists"
    return found[0]


def _text(fig: Figure, gid: str) -> str:
    t = _one(fig, gid)
    assert isinstance(t, Text)
    return " ".join(t.get_text().split())


def test_the_constants_are_s50s() -> None:
    assert figures.E3_BASELINE == s50.BASELINE
    assert (figures.E3_RIDGE_BAR, figures.E3_FLAT, figures.E3_BAND) == (s50.RIDGE_BAR, s50.FLAT, s50.BAND)
    assert figures.E3_ANALYSIS == s50.ANALYSIS
    assert list(figures.E3_INTERVENTIONS) == [*s50.CONFIG_INTERVENTIONS, *s50.CN0_INTERVENTIONS, "M3"]
    assert figures.E3_WIDE == f"{100 * (1 - s50.ALPHA / s50.N_INTERVENTIONS):g} %"
    assert figures.E3_BESIDE_IV == s50.BESIDE_INTERVENTIONS
    beside = {after: before for before, after in s50.BESIDE.values()}
    assert beside == {"bn5-t20-a0.002": "bn15-t20-a0.002"}  # T2's B_n,eff row reads these two


def test_every_cell_of_e3s_grid_is_named_and_placed() -> None:
    kinds = {figures.e3_cell(f"{f}@{lv:g}")[0] for f, lv in GRID}
    assert kinds == {"swept_cw", "chirp", "noise"}
    for f, lv in GRID:
        kind, span, period = figures.e3_cell(f"{f}@{lv:g}")
        _, periods, spans = figures.E3_GRIDS[kind]
        assert span in spans and period in periods
    assert {figures.e3_cell(f"{f}@{lv:g}")[0] for f, lv in M3} == {"m3"}
    with pytest.raises(SourceRefused):
        figures.e3_cell("pulsed_cw-a@70")


def test_e3_draws_only_the_committed_s50_of_e3s_run(monkeypatch: pytest.MonkeyPatch) -> None:
    assert figures.E3_S50_SHA256 != figures.E3_UNPINNED
    s50_doc = figures.e3_sources()["s50"]
    assert s50_doc["meta"]["provenance"]["run_id"] == figures.E3_RUN
    monkeypatch.setattr(figures, "E3_S50_SHA256", figures.E3_UNPINNED)
    with pytest.raises(SourceRefused, match="no SHA-256 pinned"):
        figures.e3_sources()


@pytest.mark.parametrize(("key", "value", "match"), [
    ("run_id", "000000000000", "not E3's"),
    ("confirmatory", False, "not E3's"),
    ("analysis", None, "did not check"),
])  # fmt: skip
def test_a_record_of_another_run_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, s50_json: dict[str, Any],
                                            key: str, value: Any, match: str) -> None:  # fmt: skip
    path = tmp_path / "s50_e3.json"
    path.write_text(json.dumps(s50_json))
    monkeypatch.setattr(figures, "E3_S50", path)
    monkeypatch.setattr(figures, "E3_S50_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    assert figures.e3_sources()["s50"] == s50_json
    doc = json.loads(path.read_text())
    doc["meta"]["provenance"][key] = value
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(figures, "E3_S50_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(SourceRefused, match=match):
        figures.e3_sources()


def test_f10_17_writes_each_cells_log10_r_and_outlines_the_maximum(s50_json: dict[str, Any]) -> None:
    fig = figures.draw_e3_ridge(s50_json)
    for g, rec in enumerate(s50_json["per_ghost"]):
        for name, v in rec["cells"].items():
            text = _text(fig, f"e3-cell/{g}/{name}")
            assert text.startswith(f"{v:+.2f}".replace("-", "−"))
        top = max((n for n in rec["cells"] if not n.startswith("noise")), key=lambda n: rec["cells"][n])
        box = _one(fig, f"e3-max/{g}")
        cell = figures.e3_cell(top)
        _, periods, spans = figures.E3_GRIDS[cell[0]]
        assert box.get_xy() == pytest.approx((spans.index(cell[1]) - 0.47, periods.index(cell[2]) - 0.47))  # type: ignore[attr-defined]
        assert box.axes is fig.axes[g * 3 + list(figures.E3_GRIDS).index(cell[0])]
    reading = figures.e3_p_reading(s50_json)
    p = f", p = {figures.p_text(reading[0])}" if reading else ""
    assert _text(fig, "e3-ridge-head") == f"H2's reading before Holm's correction: {s50_json['outcome']}{p}"
    for g, rec in enumerate(s50_json["per_ghost"]):
        state = ("supported" if rec["supported"] else "insensitive" if rec["insensitive"] else "flat" if rec["flat"]
                 else "not supported")  # fmt: skip
        line = _text(fig, f"e3-ridge-ghost/{g}")
        assert line.startswith(f"Ghost {g} (PRN {(32, 31)[g]}), {state}:")
        assert f"existence {'holds' if rec['existence']['holds'] else 'fails'}" in line
        assert f"the noise clause {'holds' if rec['noise']['holds'] else 'fails'}" in line
    assert "M1-α changes the height" in _text(fig, "e3-ridge-ghost/0")


def test_f10_18_draws_each_ratio_with_both_intervals_coloured_by_its_reading(s50_json: dict[str, Any]) -> None:
    fig = figures.draw_e3_interventions(s50_json)
    seen = set()
    for g, rec in enumerate(s50_json["per_ghost"]):
        for n, v in rec["interventions"].items():
            if not v["assessed"]:
                _one(fig, f"e3-none/{g}/{n}")
                continue
            point = _one(fig, f"e3-ratio/{g}/{n}")
            assert isinstance(point, Line2D)
            lo, hi = point.axes.get_xlim()  # type: ignore[union-attr]
            x = float(np.asarray(point.get_xdata(), dtype=np.float64)[0])
            assert x == pytest.approx(min(max(v["ratio"], lo), hi))
            assert point.get_marker() == ("o" if lo <= v["ratio"] <= hi else ">" if v["ratio"] > hi else "<")
            reading = {(True, False): "changes", (False, True): "insensitive", (True, True): "changes; insensitive",
                       (False, False): "neither"}[v["changes"], v["insensitive"]]  # fmt: skip
            colour = {"changes": figures.C1, "insensitive": figures.C2, "changes; insensitive": figures.C3,
                      "neither": figures.INK2}[reading]  # fmt: skip
            beside = n in s50.BESIDE_INTERVENTIONS  # hollow, deciding nothing
            assert point.get_markeredgecolor() == colour
            assert point.get_markerfacecolor() == (figures.SURFACE if beside else colour)
            label = _text(fig, f"e3-label/{g}/{n}")
            assert label.endswith(f"; K = {v['k']}; {reading}" + ("; beside, decides nothing" if beside else ""))
            for gid, key in (("e3-wide", "interval_bonferroni"), ("e3-band90", "interval_90")):
                line = _one(fig, f"{gid}/{g}/{n}")
                assert isinstance(line, Line2D)
                xs = np.asarray(line.get_xdata(), dtype=np.float64)
                assert xs == pytest.approx([min(max(v[key][k], lo), hi) for k in ("lo", "hi")])
            seen.add((g, n, v["changes"]))
    assert (0, "M1-alpha", True) in seen  # alpha = 0.05 halves ghost 0's ridge
    _one(fig, "e3-none/1/M3")  # M3 is read on ghost 0 only


def test_t2_tabulates_each_reading_and_the_contrasts_beside(s50_json: dict[str, Any]) -> None:
    table = figures.e3_t2(s50_json)
    rows = table.splitlines()
    assert rows[0] == "| Intervention | Ghost 0 (PRN 32) | Ghost 1 (PRN 31) |"
    assert len(rows) == 2 + len(figures.E3_INTERVENTIONS) + 6
    v = s50_json["per_ghost"][0]["interventions"]["M1-alpha"]
    assert f"{v['ratio']:.3f}; 99 % [{v['interval_bonferroni']['lo']:.3f}" in rows[2]
    assert "**changes**" in rows[2]
    m2u = next(r for r in rows if r.startswith(f"| {figures.E3_INTERVENTIONS['M2-unsmoothed'].replace(chr(10), ' ')}"))
    assert "beside, decides nothing" in m2u
    assert "not read on this ghost" in rows[6]
    label, ghost0, _ = (c.strip() for c in rows[7].strip("|").split("|"))
    assert label == "*Beside:* M1-α, swept CW only"
    assert float(ghost0.split()[0]) == pytest.approx(0.5, abs=0.05)  # alpha = 0.05 halves the swept CW on ghost 0


def test_e3_writes_both_figures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, s50_json: dict[str, Any]) -> None:
    path = tmp_path / "s50_e3.json"
    path.write_text(json.dumps(s50_json))
    monkeypatch.setattr(figures, "E3_S50", path)
    monkeypatch.setattr(figures, "E3_S50_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(figures, "OUT", tmp_path / "out")
    paths = figures.e3_figures()
    assert [p.name for p in paths] == list(figures.E3_FIGURES)
    assert all(p.stat().st_size > 0 for p in paths)


def test_f10_17s_colour_bar_stays_readable_and_marks_the_ridges_bar() -> None:
    """E3's ridge reaches log10 r = +10: the bar's ticks thin out to at most 12, and 0.5 is always one of them."""
    fig = figures.draw_e3_ridge(figures.e3_sources()["s50"])
    bar = fig.axes[-1]
    ticks = list(bar.get_yticks())
    assert len(ticks) <= 12 and figures.E3_RIDGE_BAR in ticks
    assert any(t.get_text().endswith("the ridge's bar") for t in bar.get_yticklabels())


COMMITTED_P_LINE = ("H2's p is twice ghost 1's, which H2's noise clause sets (an equivalence test on the noise "
                    "cells, each within ±0.15 by two one-sided tests): a t tail (9 degrees of freedom) of a "
                    "bootstrap-studentized statistic, which measures how firmly band-limited noise stays within ±0.15, "
                    "not the ridge.")  # fmt: skip


def test_both_e3_figures_give_h2s_p_with_the_clause_that_sets_it() -> None:
    """E3's p, 3.37e-9, is twice ghost 1's, which is its noise clause's (paper Section 4.4): each figure says so."""
    s50_doc = figures.e3_sources()["s50"]
    for draw, gid in ((figures.draw_e3_ridge, "e3-ridge-head"), (figures.draw_e3_interventions, "e3-iv-head")):
        fig = draw(s50_doc)
        assert _text(fig, gid) == "H2's reading before Holm's correction: supported, p = 3.37 × 10⁻⁹"
        assert _text(fig, f"{gid}-p") == COMMITTED_P_LINE


def _noise_k(doc: dict[str, Any], g: int, k: int) -> None:
    for iv in doc["per_ghost"][g]["noise"]["intervals_90"].values():
        iv["k"] = k


def test_a_p_that_another_clause_sets_is_not_drawn_and_an_inconsistent_one_is_refused() -> None:
    committed = figures.e3_sources()["s50"]
    assert figures.e3_p_reading(committed) == (committed["triple"]["p"], COMMITTED_P_LINE)
    doc = copy.deepcopy(committed)
    doc["per_ghost"][1]["existence"]["p"] = doc["per_ghost"][1]["p"] = 2 * doc["per_ghost"][1]["noise"]["p"]
    doc["triple"]["p"] = 2 * doc["per_ghost"][1]["p"]
    assert figures.e3_p_reading(doc) is None  # the existence clause sets it: no p is drawn
    fig = figures.draw_e3_ridge(doc)
    assert _text(fig, "e3-ridge-head") == "H2's reading before Holm's correction: supported"
    assert not fig.findobj(lambda a: a.get_gid() == "e3-ridge-head-p")
    doc = copy.deepcopy(committed)
    doc["triple"]["p"] = 1.0
    assert figures.e3_p_reading(doc) is None
    doc = copy.deepcopy(committed)
    doc["triple"]["p"] = 3 * doc["per_ghost"][1]["p"]
    with pytest.raises(SourceRefused, match="not twice ghost 1's"):
        figures.e3_p_reading(doc)
    doc = copy.deepcopy(committed)
    _noise_k(doc, 1, 10)
    next(iter(doc["per_ghost"][1]["noise"]["intervals_90"].values()))["k"] = 9
    with pytest.raises(SourceRefused, match="noise cells hold K"):
        figures.e3_p_reading(doc)
    doc = copy.deepcopy(committed)
    _noise_k(doc, 1, 6)
    assert figures.e3_p_reading(doc)[1].count("a t tail (5 degrees of freedom)") == 1  # type: ignore[index]


def test_p_values_and_configurations_are_written_in_words() -> None:
    assert figures.p_text(3.3677059455146823e-09) == "3.37 × 10⁻⁹"
    assert figures.p_text(2.357e-08) == "2.36 × 10⁻⁸"
    assert (figures.p_text(0.0123), figures.p_text(1.0)) == ("0.0123", "1")
    assert figures.e3_configuration(figures.E3_BASELINE) == "the 15 Hz, 1 ms loop, α = 0.002"
    default = "the default loop (B_n,eff 30.26 Hz, configured 35 Hz), α = 0.05"
    assert figures.e3_configuration("default-a0.05") == default
    with pytest.raises(SourceRefused, match="not one of E3's configurations"):
        figures.e3_configuration("bn99-t1-a0.002")


def test_f10_18_draws_a_ratio_that_both_changes_and_is_insensitive_as_both() -> None:
    """E3's M1-alpha on ghost 0 changes the ridge (its 99 % interval excludes 1) and is insensitive (its 90 % interval
    lies inside [0.8, 1.25]) at once: it is drawn in its own colour, labelled with both readings, and the legend says
    so (paper Table 4.1)."""
    s50_doc = figures.e3_sources()["s50"]
    v = s50_doc["per_ghost"][0]["interventions"]["M1-alpha"]
    assert v["changes"] and v["insensitive"]
    fig = figures.draw_e3_interventions(s50_doc)
    point = _one(fig, "e3-ratio/0/M1-alpha")
    assert isinstance(point, Line2D)
    assert point.get_markeredgecolor() == point.get_markerfacecolor() == figures.C3
    assert figures.C3 not in (figures.C1, figures.C2, figures.INK2)
    assert _text(fig, "e3-label/0/M1-alpha").endswith("; changes; insensitive")
    legend = fig.legends[0]
    entries = {t.get_text(): h for t, h in zip(legend.get_texts(), legend.legend_handles, strict=True)}
    both = entries["changes; insensitive: both at once"]
    assert isinstance(both, Line2D) and both.get_color() == figures.C3


def test_f10_18_prints_a_narrow_interval_with_three_decimals() -> None:
    """E3's M1-alpha on ghost 0 is 0.990 with 99 % [0.988, 0.990]: two decimals would print [0.99, 0.99]."""
    s50_doc = figures.e3_sources()["s50"]
    fig = figures.draw_e3_interventions(s50_doc)
    v = s50_doc["per_ghost"][0]["interventions"]["M1-alpha"]
    assert _text(fig, "e3-label/0/M1-alpha").startswith(
        f"{v['ratio']:.3f}; 99 % [{v['interval_bonferroni']['lo']:.3f}, {v['interval_bonferroni']['hi']:.3f}]"
    )
