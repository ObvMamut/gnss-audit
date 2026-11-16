"""f10-19, the geometry of E3's capture (review/figures.py `e3-capture`), drawn from s54's committed JSON. The marks are
checked here on a synthetic s54 record whose line table is s54's own (`s54.line_structure`) for another sweep and other
ghosts, so that every position the figure draws must come from the record."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from review import figures
from review import s54_e3_capture as s54
from review.figures import SourceRefused

FAM, BASE = figures.E3_CAPTURE_FAMILY, figures.E3_BASELINE
GHOSTS = ((32, 730.0), (31, -1260.0))
REALIZATIONS = 6


def synthetic(captured1: int = 4) -> dict[str, Any]:
    """An s54 record with s54's line table for a 100 kHz sweep of 0.1 ms centred 2345 Hz off (despread lines every
    1 kHz from 345 Hz, lock points every 500 Hz) and ghosts at 730 and -1260 Hz, whose nearest lock points (845 and
    -1155 Hz, midpoints) lie above them; ghost 0 captured in 6 of 6, ghost 1 in captured1 of 6."""
    table = s54.line_structure({"span_hz": 1e5, "period_s": 1e-4, "f_hz": 2345.0}, GHOSTS)

    def summary(g: int, captured: int) -> dict[str, Any]:
        lock = table["ghosts"][g]["lock_point"]["hz"]
        return {"realizations": REALIZATIONS, "captured": captured, "unsettled_realizations": [2, 5] if g else [],
                "rx_carrier_hz_captured": [lock - 0.004, lock + 0.002] if captured else None}  # fmt: skip

    doc = {
        "meta": {"provenance": {"run_id": figures.E3_RUN, "confirmatory": True,
                                "sources_sha256": {figures.E3_S54_S50: figures.E3_S50_SHA256}}},
        "label": s54.LABEL,
        "definitions": {"offset_window_s": s54.WINDOW_S,
                        "capture": {"final_windows": s54.N_FINAL, "tol_hz": s54.TOL_HZ,
                                    "min_offset_hz": s54.MIN_OFFSET_HZ}},
        "line_structure": {"label": s54.NO_DATA_LABEL, "families": {FAM: table}},
        "receives": {
            "ghosts": [{"ghost": g, "channel": 7 + g, "prn": p, "doppler_hz": d} for g, (p, d) in enumerate(GHOSTS)],
            "summary": {f"{FAM}/{BASE}/ghost{g}": summary(g, n) for g, n in enumerate((REALIZATIONS, captured1))},
            "rows": [*({"cell": FAM, "config": BASE, "ghost": g, "t_s": s54.LOCK_T_S} for g in range(len(GHOSTS))),
                     {"cell": FAM, "config": "bn15-t20-a0.002", "ghost": 0, "t_s": 0.02}],
        },
    }  # fmt: skip
    return json.loads(json.dumps(doc))


@pytest.fixture(autouse=True)
def _close() -> Iterator[None]:
    yield
    plt.close("all")


def _found(fig: Figure, gid: str) -> list[Artist]:
    return fig.findobj(lambda a: a.get_gid() == gid)


def _one(fig: Figure, gid: str) -> Artist:
    found = _found(fig, gid)
    assert len(found) == 1, f"{gid}: {len(found)} artists"
    return found[0]


def _xs(fig: Figure, gid: str) -> np.ndarray:
    line = _one(fig, gid)
    assert isinstance(line, Line2D)
    return np.asarray(line.get_xdata(), dtype=np.float64)


def _text(fig: Figure, gid: str) -> str:
    t = _one(fig, gid)
    assert isinstance(t, Text)
    return " ".join(t.get_text().split())


def test_the_constants_are_s54s() -> None:
    assert figures.E3_CAPTURE_FAMILY in s54.CAPTURE_CELLS
    assert figures.E3_S54_S50 == s54.S50_JSON


def test_f10_19_draws_only_the_committed_s54_of_e3s_run(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = figures.e3_capture_sources()["s54"]
    assert doc["meta"]["provenance"]["run_id"] == figures.E3_RUN
    monkeypatch.setattr(figures, "E3_S54_SHA256", "0" * 64)
    with pytest.raises(SourceRefused, match="SHA-256"):
        figures.e3_capture_sources()


@pytest.mark.parametrize(("key", "value", "match"), [
    ("run_id", "000000000000", "not E3's"),
    ("confirmatory", False, "not E3's"),
    ("sources_sha256", {}, "not the committed s50's"),
])  # fmt: skip
def test_a_record_of_another_run_or_s50_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str,
                                                   value: Any, match: str) -> None:  # fmt: skip
    path = tmp_path / "s54_e3_capture.json"
    path.write_text(json.dumps(synthetic()))
    monkeypatch.setattr(figures, "E3_S54", path)
    monkeypatch.setattr(figures, "E3_S54_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    assert figures.e3_capture_sources()["s54"] == synthetic()
    doc = synthetic()
    doc["meta"]["provenance"][key] = value
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(figures, "E3_S54_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(SourceRefused, match=match):
        figures.e3_capture_sources()


def test_f10_19_places_every_mark_where_the_record_puts_it() -> None:
    doc = synthetic()
    table = doc["line_structure"]["families"][FAM]
    spacing, offset, grid = table["despread_spacing_hz"], table["despread_offset_hz"], table["costas"]["grid_hz"]
    assert (spacing, offset, grid) == (1000.0, 345.0, 500.0)  # the synthetic sweep is off the zero-offset grid
    fig = figures.draw_e3_capture(doc)
    for view in ("all", "g0", "g1"):
        lo, hi = _one(fig, f"e3cap-lines/{view}").axes.get_xlim()  # type: ignore[union-attr]
        for gid, step in (("e3cap-lines", spacing), ("e3cap-locks", grid)):
            want = [offset + k * step for k in range(-20, 21) if lo <= offset + k * step <= hi]
            assert _xs(fig, f"{gid}/{view}") == pytest.approx(want), f"{gid}/{view}"
    locks = list(_xs(fig, "e3cap-locks/all"))
    for g, (prn, doppler) in enumerate(GHOSTS):
        rec, summ = table["ghosts"][g], doc["receives"]["summary"][f"{FAM}/{BASE}/ghost{g}"]
        lock, carrier = rec["lock_point"], summ["rx_carrier_hz_captured"]
        assert lock["hz"] in locks and lock["kind"] == "midpoint" and lock["offset_hz"] > 0
        for view in ("all", f"g{g}"):
            assert _xs(fig, f"e3cap-ghost/{view}/{g}") == pytest.approx([doppler])
            assert _xs(fig, f"e3cap-carrier-range/{view}/{g}") == pytest.approx(carrier)
            assert _xs(fig, f"e3cap-carrier/{view}/{g}") == pytest.approx([sum(carrier) / 2])
        lo, hi = _one(fig, f"e3cap-ghost/g{g}/{g}").axes.get_xlim()  # type: ignore[union-attr]
        assert lo < min(doppler, lock["hz"], *carrier) and max(doppler, lock["hz"], *carrier) < hi
        assert not _found(fig, f"e3cap-ghost/g{g}/{1 - g}")  # a ghost's own view draws that ghost only
        assert _text(fig, f"e3cap-lock-label/g{g}") == (
            f"lock point {lock['hz']:g} Hz (a midpoint), {lock['offset_hz']:g} Hz above the ghost"
        ).replace("-", "−")
        count = _text(fig, f"e3cap-count/{g}")
        assert count.startswith(f"captured in {summ['captured']} of {REALIZATIONS} realizations")
        assert f"{carrier[0]:.3f} to {carrier[1]:.3f} Hz".replace("-", "−") in count
        assert ("(unsettled: 2, 5)" in count) is (g == 1)
        nearest = _text(fig, f"e3cap-nearest/{g}")
        assert nearest.startswith(f"nearest lines {rec['line_below']['hz']:g} and {rec['line_above']['hz']:g} Hz"
                                  .replace("-", "−"))  # fmt: skip
        assert f"ghost {g} (PRN {prn}): {doppler:g} Hz".replace("-", "−") == _text(fig, f"e3cap-ghost-label/all/{g}")
    head = _text(fig, "e3cap-head")
    assert head.startswith("E3, swept CW of 0.1 MHz span and 0.1 ms period at the baseline (the 15 Hz, 1 ms loop, "
                           "α = 0.002)")  # fmt: skip
    assert _text(fig, "e3cap-labels") == ("Exploratory, after scoring; decides nothing; conditional, exploratory; "
                                          "front-end premise unresolved; design committed locally; no third-party "
                                          "timestamp.")  # fmt: skip


def test_f10_19_draws_no_carrier_where_no_realization_was_captured() -> None:
    fig = figures.draw_e3_capture(synthetic(captured1=0))
    assert not _found(fig, "e3cap-carrier/all/1") and not _found(fig, "e3cap-carrier/g1/1")
    assert _text(fig, "e3cap-count/1") == f"captured in 0 of {REALIZATIONS} realizations (unsettled: 2, 5)"
    _one(fig, "e3cap-carrier/all/0")


def _set(path: tuple[str | int, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def change(doc: dict[str, Any]) -> None:
        x: Any = doc
        for k in path[:-1]:
            x = x[k]
        if value is KeyError:
            del x[path[-1]]
        else:
            x[path[-1]] = value

    return change


SUMMARY1 = ("receives", "summary", f"{FAM}/{BASE}/ghost1")


@pytest.mark.parametrize(("change", "match"), [
    (_set(("line_structure", "families", FAM), KeyError), f"s54 holds no line_structure.families.{FAM}"),
    (_set(("line_structure", "families", FAM, "costas", "grid_hz"), None),
     f"s54 holds no line_structure.families.{FAM}.costas.grid_hz"),
    (_set(("line_structure", "families", FAM, "ghosts", 1, "lock_point"), KeyError),
     f"s54 holds no line_structure.families.{FAM}.ghosts.1.lock_point"),
    (_set(SUMMARY1, KeyError), f"s54 holds no {'.'.join(SUMMARY1)}"),
    (_set((*SUMMARY1, "rx_carrier_hz_captured"), None), f"s54 holds no {'.'.join(SUMMARY1)}.rx_carrier_hz_captured"),
    (_set(("receives", "ghosts", 1, "prn"), 99), "receives.ghosts gives"),
    (_set(("receives", "rows", 0, "t_s"), 0.02), "ran at T"),
])  # fmt: skip
def test_f10_19_refuses_a_record_missing_a_value_or_out_of_step(change: Callable[[dict[str, Any]], None],
                                                                match: str) -> None:  # fmt: skip
    doc = synthetic()
    figures.draw_e3_capture(doc)
    change(doc)
    with pytest.raises(SourceRefused, match=re.escape(match)):
        figures.draw_e3_capture(doc)


def test_e3_capture_writes_its_figure_from_the_committed_s54(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(figures, "OUT", tmp_path / "out")
    paths = figures.e3_capture_figures()
    assert [p.name for p in paths] == [figures.E3_CAPTURE_FIGURE]
    assert paths[0].stat().st_size > 0
