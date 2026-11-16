"""Set B's figures (review/figures.py `setb`: f10-13 to f10-16), drawn from review s45 (set B's record) and s47 (E6 on
the calibration split) as committed, each pinned by SHA-256. These tests read those two committed JSONs and nothing
else: never set B's run."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from review import figures
from review.figures import SourceRefused
from tests import helpers

S45: dict[str, Any] = json.loads(figures.SETB_S45.read_text())
S47: dict[str, Any] = json.loads(figures.SETB_S47.read_text())


close_figures = helpers.close_figures  # the fixture, registered in this module by name


def _gid(fig: Figure, gid: str) -> list[Artist]:
    return fig.findobj(lambda a: a.get_gid() == gid)


def _xy(data: object) -> list[float]:
    """A line's data as floats."""
    return [float(x) for x in np.asarray(data, dtype=np.float64)]


def _text(fig: Figure, gid: str) -> str:
    """A text artist's words, the wrapping's line breaks read as spaces."""
    t = _one(fig, gid)
    assert isinstance(t, Text)
    return " ".join(t.get_text().split())


def _one(fig: Figure, gid: str) -> Artist:
    found = _gid(fig, gid)
    assert len(found) == 1, f"{gid}: {len(found)} artists"
    return found[0]


def test_the_pins_are_the_committed_records() -> None:
    for path, pin in ((figures.SETB_S45, figures.SETB_S45_SHA256), (figures.SETB_S47, figures.SETB_S47_SHA256)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pin
    src = figures.setb_sources()
    assert src["s45"]["provenance"]["run"]["run_id"] == figures.SETB_RUN


def test_a_source_whose_bytes_are_not_the_pinned_ones_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(figures, "SETB_S45_SHA256", "0" * 64)
    with pytest.raises(SourceRefused):
        figures.setb_sources()


@pytest.mark.parametrize(("which", "path", "value", "match"), [
    ("s45", ("provenance", "run", "run_id"), "000000000000", "not set B's"),
    ("s45", ("verdict",), "not scored: G-x", "scored nothing"),
    ("s47", ("meta", "provenance", "run_id"), "000000000000", "not E4-cal's"),
])  # fmt: skip
def test_a_record_of_another_run_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, which: str,
                                            path: tuple[str, ...], value: str, match: str) -> None:  # fmt: skip
    doc = copy.deepcopy(S45 if which == "s45" else S47)
    node = doc
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    f = tmp_path / f"{which}.json"
    f.write_text(json.dumps(doc))
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    monkeypatch.setattr(figures, f"SETB_{which.upper()}", f)
    monkeypatch.setattr(figures, f"SETB_{which.upper()}_SHA256", sha)
    with pytest.raises(SourceRefused, match=match):
        figures.setb_sources()


def test_f10_13_draws_every_baselines_c95_with_the_interval_its_arm_reads() -> None:
    fig = figures.draw_setb_h1b(S45)
    comp = S45["hypotheses"]["H1b"]["components"]
    rows = [("noise", comp["noise"], "interval_90")]
    rows += [(c, comp["structured"][c], "interval_95") for c in comp["structured"]]
    for c, rec, key in rows:
        for m, v in rec["models"].items():
            point = _one(fig, f"h1b-c95/{c}/{m}")
            assert isinstance(point, Line2D) and _xy(point.get_xdata()) == [v["c95"]]
            ci = _one(fig, f"h1b-ci/{c}/{m}")
            assert isinstance(ci, Line2D) and _xy(ci.get_xdata()) == [v[key]["lo"], v[key]["hi"]]
    assert "inconclusive" in _text(fig, "h1b-head")


def test_f10_14_marks_exactly_the_comparisons_that_falsify_h3_2() -> None:
    fig = figures.draw_setb_h3_2(S45)
    h = S45["hypotheses"]["H3"]["H3.2"]
    falsifying = set()
    for c, rec in h["classes"].items():
        for b, r in rec["comparisons"].items():
            mean = _one(fig, f"h32-mean/{c}/{b}")
            assert isinstance(mean, Line2D) and _xy(mean.get_ydata()) == [r["theta"]]
            assert mean.get_markerfacecolor() == (figures.C2 if r["falsifies"] else figures.C1)
            assert bool(_gid(fig, f"h32-label/{c}/{b}")) == r["falsifies"]
            if r["falsifies"]:
                falsifying.add((c, b))
    assert falsifying == {("pulsed_cw", "B1"), ("pulsed_cw", "B3c"), ("pulsed_cw", "B5")}
    assert "H3.2 falsified" in _text(fig, "h32-head")


def test_f10_15_draws_each_weightings_false_alarms_from_both_records() -> None:
    fig = figures.draw_h5a_alarms(S45, S47)
    for col, rec in enumerate((S47["all"], S45["hypotheses"]["H5a"])):
        n = rec["clause"]["decides"]["n_pairs"]
        counts = {"1e-3": {"IW": rec["clause"]["decides"]["n_fa"]}, "1e-2": {}}
        counts["1e-3"].update({b: v["r_fa"]["n_cn0"] for b, v in rec["comparators"].items()})
        counts["1e-2"].update({b: v["n_cn0"] for b, v in rec["beside"]["alpha_1e-2"]["comparators"].items()})
        for alpha, by in counts.items():
            for w, k in by.items():
                bar = _one(fig, f"fa/{col}/{alpha}/{w}")
                assert isinstance(bar, Rectangle) and bar.get_width() == pytest.approx(1000 * k / n)
                label = _one(fig, f"fa-label/{col}/{alpha}/{w}")
                assert isinstance(label, Text) and label.get_text().startswith(f"{k}")
        # B2 never alarms and falsifies H5a: no bar to colour, so a mark at 0 carries it
        assert rec["comparators"]["B2"]["r_fa"]["falsifies"] and counts["1e-3"]["B2"] == 0
        assert _gid(fig, f"fa-zero/{col}/1e-3/B2")


def test_f10_15_refuses_a_run_with_fault_pairs_or_two_counts_for_iw() -> None:
    faulty = copy.deepcopy(S45)
    faulty["hypotheses"]["H5a"]["pairs"]["faults"] = 1
    with pytest.raises(SourceRefused, match="fault pairs"):
        figures.draw_h5a_alarms(faulty, S47)
    split = copy.deepcopy(S45)
    split["hypotheses"]["H5a"]["comparators"]["B1"]["r_fa"]["n_iw"] += 1
    with pytest.raises(SourceRefused, match="differ"):
        figures.draw_h5a_alarms(split, S47)


def test_f10_16_draws_each_pairs_auc_and_the_deciding_mean() -> None:
    fig = figures.draw_setb_h4(S45)
    h = S45["hypotheses"]["H4"]
    for p, r in h["beside"]["pairs"].items():
        point = _one(fig, f"h4-auc/{p}")
        assert isinstance(point, Line2D) and _xy(point.get_xdata()) == [r["auc"]]
    mean = _one(fig, "h4-auc/mean")
    assert isinstance(mean, Line2D) and _xy(mean.get_xdata()) == [h["interval"]["theta"]]
    assert "inconclusive" in _text(fig, "h4-head")


def test_setb_writes_the_four_figures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(figures, "OUT", tmp_path)
    paths = figures.setb_figures()
    assert [p.name for p in paths] == list(figures.SETB_FIGURES)
    assert all(p.stat().st_size > 0 for p in paths)
