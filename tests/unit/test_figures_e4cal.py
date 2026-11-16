"""E4-cal's figures (review/figures.py `e4cal`: f10-9 to f10-12).

The figures read review s40, s43 and s41 as committed, each pinned by SHA-256 in figures.py's pin block (a sentinel
while a pin is unfilled). The fast tests draw each figure from payloads in the analyses' schema, built here with the
analyses' own pieces where they decide something (`s40.verdicts`, `s43.k_check_reading`, `s43.oracle_labels`,
`s43.p5_forecast`, s41's drop rule) and passed through review._common's JSON form. The slow test draws them from the
analyses' own output on the synthetic runs their tests build.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from gnssaudit.experiments import e4
from gnssaudit.uq.iw import IWConfig
from review import _common, figures
from review import _e4_models as em
from review import _e4_run as er
from review import s40_e4_cal as s40
from review import s41_e5_cal as s41
from review import s43_e4_beside as s43
from review.figures import SourceRefused
from tests import helpers
from tests.helpers import roundtrip

REPO = Path(__file__).resolve().parents[2]
RUN = figures.E4CAL_RUN
SUMMARY = hashlib.sha256(b"E4-cal's summary.json, for these tests").hexdigest()
CFG = IWConfig()  # W 2 s: s39 has a bar at it
LABEL = e4.LABEL
NOISE70 = "A-main-noise-70-A"
# U_k per class and baseline (s40 g4.verdicts.upper_table): noise non-inferior to B1-B5 and not superior to B6; CW won
# against B1-B5 and not against B6; the slow class not won; swept CW not assessed. The amended rule fails (1 of 2
# structured classes is no strict majority); the original fails (no class won against all six).
U = {
    "noise": {"B1": 0.012, "B2": -1.9, "B3": 0.004, "B3c": 0.011, "B5": 0.015, "B6": 0.031},
    "cw": {"B1": -0.04, "B2": -1.7, "B3": -0.012, "B3c": -0.03, "B5": -0.006, "B6": 0.004},
    "slow": {"B1": -0.02, "B2": -1.5, "B3": 0.006, "B3c": -0.01, "B5": -0.003, "B6": -0.002},
}
NOT_ASSESSED = {"swept_cw": "no cell holds: A-main-swept_cw-70-A: truth lost (R-P3-2)"}
SHOWN = {"swept_cw": "no cell holds: swept CW at 70 dB-Hz: truth lost"}  # NOT_ASSESSED as the figures print it


def gids(fig: Figure) -> dict[str, list[Artist]]:
    out: dict[str, list[Artist]] = {}
    for a in fig.findobj(lambda a: a.get_gid() is not None):
        out.setdefault(str(a.get_gid()), []).append(a)
    return out


def line(fig: Figure, gid: str) -> Line2D:
    (a,) = gids(fig)[gid]
    assert isinstance(a, Line2D)
    return a


def ydata(fig: Figure, gid: str) -> list[float]:
    return [float(v) for v in line(fig, gid).get_ydata()]  # type: ignore[union-attr]


def xdata(fig: Figure, gid: str) -> list[float]:
    return [float(v) for v in line(fig, gid).get_xdata()]  # type: ignore[union-attr]


def words(fig: Figure) -> str:
    """Every text of the figure, wrapped lines joined: one space between words."""
    return " ".join(" ".join(t.get_text() for t in fig.findobj(Text)).split())


close_figures = helpers.close_figures  # the fixture, registered in this module by name


# ------------------------------------------------------------------------------------------- payloads (schema-true)
def provenance(**over: Any) -> dict[str, Any]:
    """s40's provenance of E4-cal's run (s40.provenance's keys)."""
    p = {"run_id": RUN, "run_dir": f"/results/E4/{RUN}", "experiment": "E4", "dev": False, "confirmatory": True,
         "git_verified": True, "s39_checked": True, "started_json_sha256": "1" * 64, "summary_json_sha256": SUMMARY,
         "spec_sha256": "2" * 64, "s39_sha256": e4.S39_SHA256, "s39_path": e4.S39_RESULT, "rules_sha256": "3" * 64,
         "rules_path": "docs/12 Roadmap, Budget and Risks.md",
         "code": {"head": "fceec50", "paths": list(s40.CODE_PATHS), "dirty": []}}  # fmt: skip
    return {**p, **over}


def comparison(b: str, upper: float | None) -> dict[str, Any]:
    """s40 compare's record for one baseline: an interval ending at upper, or none (the comparison fails for IW)."""
    if upper is None:
        rec: dict[str, Any] = {"upper": None, "reason": f"{b}: no valid prediction on the class's scored epochs; the "
                                                        "comparison fails for IW"}  # fmt: skip
    else:
        lo = upper - 0.03 if abs(upper) < 1 else upper - 0.08
        rec = {"tau_int_s": 0.03, "block_windows": 1, "mean": (lo + upper) / 2, "lo": lo, "upper": upper,
               "se": (upper - lo) / 3.92, "replicates_nonfinite": 0, "upper_class_block": upper,
               "d_tau": {"flag": False, "tau_w_windows": 1.1, "windows": 31, "excluded": 0, "changes_verdict": False,
                         "reading": "no time structure flagged"}}  # fmt: skip
    if b in s40.MODEL_LABELS:
        rec["label"] = s40.MODEL_LABELS[b]
    return rec


def s40_payload(upper: Mapping[str, Mapping[str, float | None]] = U,
                not_assessed: Mapping[str, str] = NOT_ASSESSED) -> dict[str, Any]:  # fmt: skip
    """s40's JSON in its schema: G4's classes from a U table, and its verdicts by s40.verdicts on that table."""
    cfg = em.config_json(CFG)
    v = s40.verdicts(upper, not_assessed)
    v["upper_table"] = {"classes": {c: dict(u) for c, u in upper.items()}, "model_labels": dict(s40.MODEL_LABELS)}
    classes = {c: {"label": LABEL, "cells": [f"A-main-{c}-60-A"], "units": [], "models_present": ["IW", *s40.BASELINES],
                   "models_missing": {}, "grid_records": 1000, "scored_epochs": 900,
                   "block_windows_max": 1, "n_boot": s40.BOOT_N, "seed": s40.SEED,
                   "model_labels": dict(s40.MODEL_LABELS),
                   "comparisons": {b: comparison(b, u[b]) for b in s40.BASELINES}}
               for c, u in upper.items()}  # fmt: skip
    assessment = {c: {"assessed": c in upper, "passing": [f"A-main-{c}-60-A"] if c in upper else [],
                      "reason": not_assessed.get(c), "cells": {}, "configuration": cfg["key"]}
                  for c in s40.CLASSES}  # fmt: skip
    g4 = {"label": LABEL, "realizations": list(s40.G4_REALIZATIONS), "configuration": cfg, "n_boot": s40.BOOT_N,
          "seed": s40.SEED, "assessment": assessment, "classes": classes, "controls": {}, "controls_absent": {},
          "verdicts": v}  # fmt: skip
    selection = {"label": LABEL, "chosen": cfg, "best": cfg["key"], "tied": [cfg["key"]], "fallback": None}
    return roundtrip({"meta": {"study": s40.STUDY}, "label": LABEL, "verdict": "scored", "provenance": provenance(),
                      "rules": s40.RULES, "selection": selection, "g4": g4})  # fmt: skip


S39 = json.loads((REPO / e4.S39_RESULT).read_text())


def k_record(t_w: float = 0.0150, f_w: float = 0.0300, computed: bool = True) -> dict[str, Any]:
    """s43 k_check's record at W = 2 s, with s39's committed bars; its reading by s43.k_check_reading."""
    bars = s43.s39_bars(S39, CFG.window_s)
    rec: dict[str, Any] = {
        "label": LABEL, "decides": "the labels of the oracle outputs only; G4's verdict does not read the oracle "
                                   "(R-P3-5)",
        "window_s": CFG.window_s, "bar_key": 'bars.T_W["2"].value', "bar": bars["bar"], "bar_se": bars["bar_se"],
        "f_max_key": 'acf_tolerance.f_max["2"]', "f_max": bars["f_max"], "k_small": s43.K_SMALL,
        "k_large": s43.K_LARGE,
    }  # fmt: skip
    if not computed:
        reason = "truth lost (R-P3-2) in ['A-oracle-noise-70-A']"
        return {**rec, "computed": False, "reading": "not computed", "k_label": s43.k_not_computed_label(reason),
                "reason": reason}  # fmt: skip
    reading, label = s43.k_check_reading(t_w, bars["bar"], f_w, bars["f_max"])
    return {**rec, "realizations": 51, "complete_grid_points": 6296, "t_w": t_w, "keys": 64,
            "keys_without_complete_point": 0, "n_epochs": 3148, "ghost_prns": [31, 32], "f_w": f_w, "f_w_se": 0.0021,
            "kappa_hat": 0.156, "per_row": {"median_rel_change": 0.092, "se": 0.316, "converged": True,
                                            "epochs": 6296.0, "bar": bars["per_row_bar"]},
            "computed": True, "reading": reading, "k_label": label}  # fmt: skip


def phi_block(r: float) -> dict[str, Any]:
    return {"rows": 400, "sum_num": r, "sum_den": 1.0, "sum_den_pred": 1.0, "sum_oracle": 2.0, "sum_oracle_clean": 1.0,
            "phi": r, "phi_pred": 1.0, "phi_over_phi_pred": r, "eiv_slope": 1.01, "bias": 0.002}  # fmt: skip


# per class (and control): its cells with their family and phi / phi_pred, the class's value, interval and K = 11 value
PHI = {
    "noise": ({"A-main-noise-60-A": ("noise", 0.97), "A-main-noise-65-A": ("noise", 1.01), NOISE70: ("noise", 1.04)},
              1.006, (0.981, 1.032), 0.991),
    "cw": ({"A-main-cw-50-A": ("cw", 0.88), "A-main-cw-55-A": ("cw", 0.91)}, 0.894, (0.861, 0.925), 0.902),
    "slow": ({"A-slow-slow_cw_2-60-A": ("slow_cw_2", 0.79), "A-slow-slow_envelope-60-A": ("slow_envelope", 0.95)},
             0.871, (0.802, 0.944), 0.880),
    "slow_cw_0p1": ({"A-slow-slow_cw_0p1-60-A": ("slow_cw_0p1", 0.41)}, 0.41, (0.33, 0.49), 0.43),
}  # fmt: skip


def oracle_record(name: str, k: Mapping[str, Any]) -> dict[str, Any]:
    """s43's oracle outputs for one class or control (_oracle_arm's keys), each cell labelled by s43.oracle_labels."""
    cells, value, (lo, hi), k11 = PHI[name]
    out_cells, labels = {}, []
    for key, (family, r) in cells.items():
        lab = s43.oracle_labels(family, noise70=key == NOISE70, k_record=k)
        labels += [x for x in lab if x not in labels]
        out_cells[key] = {"label": LABEL, "family": family, "k_labels": lab, **phi_block(r), "rows_dropped": 0,
                          "per_ghost": {}, "k11": {"label": s43.K11_LABEL, **phi_block(r)},
                          "iw_realizations": list(s43.G4_REALIZATIONS)}  # fmt: skip
    rec = {"label": LABEL, "computed": True, "cells": out_cells, "k_labels": labels, **phi_block(value),
           "rows_dropped": 0, "k11": {"label": s43.K11_LABEL, **phi_block(k11)},
           "interval_95": {"q": [lo, hi], "tau_int_s": 2.0, "block_windows": 3, "se": (hi - lo) / 3.92,
                           "replicates_nonfinite": 0, "n_boot": s43.BOOT_N, "seed": s43.SEED,
                           "limitation": s43.PHI_LIMITATION, "l_reading": s43.PHI_L_READING}}  # fmt: skip
    if name == "slow_cw_0p1":
        rec.update(decides=False, reason=s40.CONTROL_REASONS[name], p5_coverage_forecast=s43.p5_forecast(CFG.window_s),
                   iw_coverage_95={"c95": 0.871, "minus_p5": 0.871 - s43.P5_COVERAGE_0P1, "interval_95": [0.85, 0.89],
                                   "tau_int_s": 0.02, "block_windows": 1, "se": 0.01, "replicates_nonfinite": 0,
                                   "n_boot": s43.BOOT_N, "seed": s43.SEED})  # fmt: skip
    return rec


def s43_payload(s40_sha256: str, k: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """s43's JSON in its schema: the K check and the oracle outputs, for s40's JSON of that SHA-256."""
    k = dict(k_record() if k is None else k)
    assessment = {c: {"assessed": c not in NOT_ASSESSED, "reason": NOT_ASSESSED.get(c)} for c in s40.CLASSES}
    oracle = {"label": LABEL, "decides": s43.DECIDES, "k_check_reading": k["reading"],
              "configuration": em.config_key(CFG),
              "classes": {c: oracle_record(c, k) for c in ("noise", "cw", "slow")},
              "controls": {"slow_cw_0p1": oracle_record("slow_cw_0p1", k)},
              "controls_absent": {"chirp": "truth lost in every cell (R-P3-2)"}}  # fmt: skip
    prov = {**provenance(code={"head": "fceec50", "paths": list(s43.CODE_PATHS), "dirty": []}), "s40_checked": True,
            "s39_json": {"path": e4.S39_RESULT, "sha256": e4.S39_SHA256, "handed_in": False},
            "s40_json": {"path": str(_common.RESULTS / s43.S40_JSON), "sha256": s40_sha256}}  # fmt: skip
    return roundtrip({"meta": {"study": s43.STUDY}, "label": LABEL, "verdict": "scored", "decides": s43.DECIDES,
                      "provenance": prov, "rules": s43.RULES, "configuration": em.config_json(CFG), "k_check": k,
                      "assessment": assessment, "oracle": oracle})  # fmt: skip


# per pair: window AUC, its interval, the unit-level AUC beside
AUC = {"P1-N60": (0.93, (0.90, 0.96), 0.98), "P3-N60": (0.95, (0.93, 0.97), 1.0), "P2-N50": (0.58, (0.53, 0.63), 0.66),
       "P4-N50": (0.55, (0.50, 0.60), 0.61)}  # fmt: skip


def s41_payload(auc: Mapping[str, tuple[float | None, tuple[float, float] | None, float]] = AUC,
                mean_ci: tuple[float, float] = (0.73, 0.78)) -> dict[str, Any]:  # fmt: skip
    """s41's JSON in its schema: the endpoint and the unit level, the drop rule by s41's own form."""
    sides = {side: [f"A-{r.block}-{r.name}-A" for r in refs] for side, refs in s41.GROUPS.items()}
    pairs = {}
    for (p, n), name in zip(s41.PAIRS, auc, strict=True):
        a, ci, _ = auc[name]
        pairs[name] = {"auc": a, "ci95": None if ci is None else list(ci), "se": 0.01, "n_positive": 1302,
                       "n_negative": 1953 if n == "N60" else 1302, "positive_cells": sides[p],
                       "negative_cells": sides[n]}  # fmt: skip
    vals = [v[0] for v in auc.values()]
    mean = None if any(v is None for v in vals) else sum(v for v in vals if v is not None) / len(vals)
    missing = [name for name, v in auc.items() if v[0] is None]
    endpoint = {"label": LABEL, "unit": "the 2 s window, ghost windows only (R-P3-7)", "pairs": pairs,
                "mean": {"value": mean, "ci95": None if mean is None else list(mean_ci), "se": 0.012},
                "bootstrap": {"n_boot": s41.N_BOOT, "seed": s41.SEED, "level": 0.95, "kind": "percentile",
                              "block_length_note": s41.BLOCK_NOTE, "block_windows": 4, "tau_int_s": 2.16,
                              "strata": sorted({c for cs in sides.values() for c in cs}), "realizations": 70,
                              "windows": 31, "rows": 9000, "run": True},
                "drop_rule": s41._drop(mean, missing, sides, {})}  # fmt: skip
    unit = {"label": LABEL, "decides": "nothing", "unit": "a channel's mean Lambda over its windows",
            "pairs": {name: {"auc": v[2], "n_positive": 42, "n_negative": 63} for name, v in auc.items()},
            "mean": sum(v[2] for v in auc.values()) / len(auc)}  # fmt: skip
    prov = {"run_id": RUN, "experiment": "E4", "label": LABEL, "started_json_sha256": "1" * 64,
            "started_parsed_sha256": "4" * 64, "summary_json_sha256": SUMMARY, "s42_json_sha256": s41.S42_SHA256,
            "analysis": {"commit": "fceec50", "describe": "fceec50", "dirty": False}}  # fmt: skip
    return roundtrip({"meta": {"study": s41.STUDY, "provenance": prov}, "label": LABEL,
                      "decides": "whether Lambda stays in the method's claims (R-P3-7): the mean window AUC of the "
                                 "four pairs against 0.75",
                      "run": {"run_id": RUN, "experiment": "E4", "dev": False}, "cells": sides, "cells_missing": {},
                      "not_scored": [], "endpoint": endpoint, "unit_level": unit})  # fmt: skip


def write(path: Path, doc: Mapping[str, Any]) -> str:
    """doc written as review._common.save writes it; its SHA-256."""
    text = json.dumps(doc, indent=2) + "\n"
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


Edit = Callable[[dict[str, Any]], None]


@pytest.fixture
def pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, dict[str, Any]]]:
    """Writes s40, s43 and s41 (each edited first by its `edit`) into tmp_path, fills the pin block with their SHA-256
    and the summary's, and points figures/ at tmp_path/figures."""

    def go(s40_doc: dict[str, Any] | None = None, s43_doc: dict[str, Any] | None = None,
           s41_doc: dict[str, Any] | None = None, **edits: Edit) -> dict[str, dict[str, Any]]:  # fmt: skip
        docs: dict[str, dict[str, Any]] = {"s40": s40_doc or s40_payload()}
        edits.get("s40", lambda d: None)(docs["s40"])
        sha40 = write(tmp_path / "s40_e4_cal.json", docs["s40"])
        docs["s43"] = s43_doc or s43_payload(sha40)
        docs["s41"] = s41_doc or s41_payload()
        for name in ("s43", "s41"):
            edits.get(name, lambda d: None)(docs[name])
        sha43 = write(tmp_path / "s43_e4_beside.json", docs["s43"])
        sha41 = write(tmp_path / "s41_e5_cal.json", docs["s41"])
        for name, value in (("E4CAL_S40", tmp_path / "s40_e4_cal.json"), ("E4CAL_S40_SHA256", sha40),
                            ("E4CAL_S43", tmp_path / "s43_e4_beside.json"), ("E4CAL_S43_SHA256", sha43),
                            ("E4CAL_S41", tmp_path / "s41_e5_cal.json"), ("E4CAL_S41_SHA256", sha41),
                            ("E4CAL_SUMMARY_SHA256", SUMMARY), ("OUT", tmp_path / "figures")):  # fmt: skip
            monkeypatch.setattr(figures, name, value)
        return docs

    return go


# ------------------------------------------------------------------------------------------------ the sources
def test_the_run_id_is_e4_cals():
    assert figures.E4CAL_RUN == er.e4_cal_run_id()


def test_the_committed_pins_are_the_committed_sources():
    """Each pin is the SHA-256 of its committed file; the summary's is of the copy in run-summaries/."""
    assert figures.E4CAL_S40_SHA256 == hashlib.sha256(figures.E4CAL_S40.read_bytes()).hexdigest()
    assert figures.E4CAL_S43_SHA256 == hashlib.sha256(figures.E4CAL_S43.read_bytes()).hexdigest()
    assert figures.E4CAL_S41_SHA256 == hashlib.sha256(figures.E4CAL_S41.read_bytes()).hexdigest()
    summary = REPO / "run-summaries" / "E4" / RUN / "summary.json"
    assert figures.E4CAL_SUMMARY_SHA256 == hashlib.sha256(summary.read_bytes()).hexdigest()


def test_e4cal_refuses_until_its_pins_are_filled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pins = ("E4CAL_SUMMARY_SHA256", "E4CAL_S40_SHA256", "E4CAL_S43_SHA256", "E4CAL_S41_SHA256")
    for p in pins:
        monkeypatch.setattr(figures, p, figures.E4CAL_UNPINNED)
    monkeypatch.setattr(figures, "OUT", tmp_path / "figures")
    monkeypatch.setattr(figures, "E4CAL_S40", tmp_path / "absent.json")  # refused before any source is read
    with pytest.raises(SourceRefused, match="no SHA-256 pinned yet for " + ", ".join(pins)):
        figures.e4cal_sources()
    monkeypatch.setattr(sys, "argv", ["review/figures.py", "e4cal"])
    with pytest.raises(SourceRefused, match="no SHA-256 pinned yet"):
        figures.main()
    assert not (tmp_path / "figures").exists()
    monkeypatch.setattr(figures, "E4CAL_S40_SHA256", "0" * 64)  # one pin filled is not enough
    with pytest.raises(SourceRefused, match="for E4CAL_SUMMARY_SHA256, E4CAL_S43_SHA256, E4CAL_S41_SHA256"):
        figures.e4cal_sources()


def test_every_figure_carries_its_sources_label_with_a_deviation(pin: Callable[..., Any]):
    """A deviation's label (E4-cal's post-data exclusion) is in each source's top-level `label`, not in the nested
    records' (G4's verdicts, the K check), so each figure prints the top-level one, without the decision's id."""
    d57 = f"{LABEL}; post-data exclusion of one realization (D-57)"

    def relabel(d: dict[str, Any]) -> None:
        d["label"] = d57

    docs = pin(s40=relabel, s43=relabel, s41=relabel)
    figs = (figures.draw_e4cal_g4(docs["s40"]), figures.draw_e4cal_phi(docs["s43"]), figures.draw_e4cal_k(docs["s43"]),
            figures.draw_e4cal_e5(docs["s41"]))  # fmt: skip
    for fig in figs:
        assert "post-data exclusion of one realization" in words(fig) and "D-57" not in words(fig)


def test_the_pinned_sources_give_the_four_figures(pin: Callable[..., Any], tmp_path: Path):
    pin()
    paths = figures.e4cal_figures()
    assert [p.name for p in paths] == list(figures.E4CAL_FIGURES)
    assert all(p.parent == tmp_path / "figures" and p.stat().st_size > 10_000 for p in paths)


def test_a_source_whose_bytes_changed_after_its_pin_is_refused(pin: Callable[..., Any], tmp_path: Path):
    pin()
    path = tmp_path / "s43_e4_beside.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(SourceRefused, match="SHA-256"):
        figures.e4cal_sources()


def _set(*keys: str, value: Any) -> Edit:
    def edit(doc: dict[str, Any]) -> None:
        for k in keys[:-1]:
            doc = doc[k]
        doc[keys[-1]] = value

    return edit


@pytest.mark.parametrize(
    ("edits", "match"),
    [
        ({"s40": _set("verdict", value="not scored: G-identity")}, "s40 scored nothing"),
        ({"s41": _set("verdict", value="not scored: G-identity")}, "s41 scored nothing"),
        ({"s43": _set("provenance", "run_id", value="3077baee47ce")}, "s43 scored run 3077baee47ce"),
        ({"s41": _set("meta", "provenance", "summary_json_sha256", value="5" * 64)}, "s41 scored run"),
        ({"s40": _set("provenance", "experiment", value="E4-dev")}, "s40 scored run .* of E4-dev"),
        ({"s40": _set("provenance", "confirmatory", value=False)}, "s40 scored an unconfirmatory run"),
        ({"s43": _set("provenance", "s40_json", "sha256", value="6" * 64)}, "s43 read s40's JSON"),
        ({"s43": _set("configuration", "key", value="W5-gate5-fG4-off-off")}, "s43 scored configuration W5"),
        ({"s43": _set("provenance", "s39_json", "sha256", value=None)}, "s43's K check read s39"),
    ],
)
def test_a_source_that_is_not_e4_cals_or_not_its_partners_is_refused(pin: Callable[..., Any], edits: dict[str, Edit],
                                                                     match: str):  # fmt: skip
    pin(**edits)
    with pytest.raises(SourceRefused, match=match):
        figures.e4cal_sources()


def test_json_numbers_read_the_non_finite_strings_and_refuse_anything_else():
    assert math.isnan(figures.json_number(None)) and math.isnan(figures.json_number("nan"))
    assert figures.json_number("inf") == math.inf and figures.json_number("-inf") == -math.inf
    assert figures.json_number(3) == 3.0 and figures.json_number(-0.25) == -0.25
    for bad in (True, "0.1", [0.1], {"value": 0.1}):
        with pytest.raises(SourceRefused, match="is not a number"):
            figures.json_number(bad)


# ------------------------------------------------------------------------------------------------ f10-9, G4
def test_f10_9_draws_each_u_k_from_its_comparison():
    doc = s40_payload()
    fig = figures.draw_e4cal_g4(doc)
    for c, row in doc["g4"]["classes"].items():
        for b, r in row["comparisons"].items():
            assert ydata(fig, f"U/{c}/{b}") == [r["upper"], r["upper"]]
            assert ydata(fig, f"ci/{c}/{b}") == [r["lo"], r["upper"]]
            assert ydata(fig, f"mean/{c}/{b}") == [r["mean"]]
    drawn = gids(fig)
    assert "not-assessed/swept_cw" in drawn and not any(g.endswith("/swept_cw/B1") for g in drawn)
    # the binding ends are labelled: the largest U against B1-B5, and against all six where it is another's
    assert {g for g in drawn if g.startswith("U-label/")} == {
        "U-label/noise/B5",
        "U-label/noise/B6",
        "U-label/cw/B5",
        "U-label/cw/B6",
        "U-label/slow/B3",
    }


def test_f10_9_draws_a_missing_or_non_finite_u_as_no_interval():
    upper: dict[str, dict[str, float | None]] = {c: dict(u) for c, u in U.items()}
    upper["cw"]["B5"] = None  # no valid prediction: s40 writes upper None
    upper["slow"]["B3c"] = math.nan  # no finite replicate: review._common writes "nan"
    doc = s40_payload(upper)
    assert doc["g4"]["verdicts"]["upper_table"]["classes"]["slow"]["B3c"] == "nan"
    doc["g4"]["classes"]["slow"]["comparisons"]["B3c"].update(mean="nan", lo="nan", upper="nan")
    fig = figures.draw_e4cal_g4(doc)
    drawn = gids(fig)
    for c, b in (("cw", "B5"), ("slow", "B3c")):
        assert f"missing/{c}/{b}" in drawn and f"U/{c}/{b}" not in drawn
    assert "no interval: the comparison fails for IW" in words(fig)


def test_f10_9_states_both_rules_the_amended_deciding():
    fig = figures.draw_e4cal_g4(s40_payload())
    text = words(fig)
    v = s40_payload()["g4"]["verdicts"]
    assert "The amended rule, which decides G4 — fail" in text
    assert "The original rule, reported beside — fail" in text
    assert figures.public(s40.RULE_LABEL) == "amended before data on 4 Nov 2026, after a simulated forecast"
    assert (
        f"Both verdicts: {figures.public(s40.RULE_LABEL)}" in text
        and "Conditional, exploratory; front-end premise unresolved" in text
    )
    assert v["consequence"] in text
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles[0] == ("noise\namended rule (decides): non-inferior — yes\noriginal rule (beside): won — no")
    assert titles[1] == "CW\namended rule (decides): won — yes\noriginal rule (beside): won — no"
    assert titles[2] == "swept CW: not assessed, under either rule"
    assert titles[3] == "slow class\namended rule (decides): won — no\noriginal rule (beside): won — no"
    assert figures.public(NOT_ASSESSED["swept_cw"]) == SHOWN["swept_cw"] and SHOWN["swept_cw"] in text


def test_f10_9_prints_a_pass_where_s40_gives_one():
    upper = {c: dict(u) for c, u in U.items()}
    upper["slow"].update(B3=-0.001)  # the slow class won too: 2 of 2 structured classes, with noise non-inferior
    fig = figures.draw_e4cal_g4(s40_payload(upper))
    assert "The amended rule, which decides G4 — pass (freeze, with C4 as written)" in words(fig)
    assert "The original rule, reported beside — fail" in words(fig)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (_set("g4", "verdicts", "upper_table", "classes", "cw", "B3", value=-0.5), "U for cw against B3"),
        (_set("g4", "verdicts", "amended", "structured_won", "slow", value=True), "the amended rule's slow"),
        (_set("g4", "verdicts", "amended", "noise_noninferior", value=False), "the amended rule's noise"),
        (_set("g4", "verdicts", "original", "classes_won", "cw", value=True), "the original rule's cw"),
        (_set("g4", "verdicts", "original", "not_assessed", value={}), "original rule gives reasons for"),
    ],
)
def test_f10_9_refuses_a_g4_record_whose_table_or_outcomes_it_would_not_draw(edit: Edit, match: str):
    doc = s40_payload()
    edit(doc)
    with pytest.raises(SourceRefused, match=match):
        figures.draw_e4cal_g4(doc)


# ------------------------------------------------------------------------------------------------ f10-10, phi
def test_f10_10_draws_phi_over_phi_pred_per_class_cell_and_k11():
    doc = s43_payload("0" * 64, k_record(t_w=0.05))  # T_W above its bar, F_W inside: a fail
    assert doc["k_check"]["reading"] == "fail"
    fig = figures.draw_e4cal_phi(doc)
    o = doc["oracle"]
    for c, rec in {**o["classes"], **o["controls"]}.items():
        assert ydata(fig, f"phi/{c}") == [rec["phi_over_phi_pred"]]
        assert ydata(fig, f"phi-ci/{c}") == rec["interval_95"]["q"]
        assert ydata(fig, f"phi-k11/{c}") == [rec["k11"]["phi_over_phi_pred"]]
        cells = sorted(float(a.get_ydata()[0]) for a in gids(fig)[f"phi-cell/{c}"])  # type: ignore[attr-defined]
        assert cells == sorted(cell["phi_over_phi_pred"] for cell in rec["cells"].values())
    drawn = gids(fig)
    assert "phi-absent/swept_cw" in drawn and "phi-absent/chirp" in drawn
    text = words(fig)
    # the labels, footnoted: the fail's on every cell but noise-70's, the slow class's fixed one whatever the check
    slow = ("K unverified: not covered by the K check (the slow class lies outside the ACF range that the K check's "
            "null simulation validated)")  # fmt: skip
    assert figures.public(s43.K_LABELS["slow"]) == slow
    assert f"[1] {s43.K_LABELS['fail']}" in text and f"[2] {slow}" in text
    ticks = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert ticks == ["noise [1]", "CW [1]", "swept CW", "slow class [1, 2]", "chirp", "0.1 Hz CW [1, 2]"]
    assert f"K check: fail — “{s43.K_LABELS['fail']}”" in text
    assert (
        s43.K11_LABEL in text and "0.1 Hz CW: IW's c(0.95) = 0.871 [0.850, 0.890] against P5's forecast 0.836" in text
    )
    assert "swept CW: not assessed: " + SHOWN["swept_cw"] in text


def test_f10_10_on_a_pass_footnotes_only_the_slow_class():
    fig = figures.draw_e4cal_phi(s43_payload("0" * 64))
    ticks = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert ticks == ["noise", "CW", "swept CW", "slow class [1]", "chirp", "0.1 Hz CW [1]"]
    assert "K check: pass" in words(fig)


# ------------------------------------------------------------------------------------------------ f10-11, K
@pytest.mark.parametrize(("t_w", "f_w", "reading", "label"), [
    (0.0150, 0.030, "pass", ""),
    (0.0500, 0.030, "fail", s43.K_LABELS["fail"]),
    (0.0500, 0.090, "fail", s43.K_LABELS["acf"]),
])  # fmt: skip
def test_f10_11_draws_t_w_f_w_and_the_per_row_statistic_against_their_bars(t_w: float, f_w: float, reading: str,
                                                                           label: str):  # fmt: skip
    k = k_record(t_w=t_w, f_w=f_w)
    assert (k["reading"], k["k_label"]) == (reading, label)
    fig = figures.draw_e4cal_k(s43_payload("0" * 64, k))
    assert xdata(fig, "k-value/T_W") == [t_w] and xdata(fig, "k-bar/T_W") == [k["bar"]] * 2
    assert xdata(fig, "k-value/F_W") == [f_w] and xdata(fig, "k-bar/F_W") == [k["f_max"]] * 2
    assert xdata(fig, "k-se/F_W") == [f_w - k["f_w_se"], f_w + k["f_w_se"]]
    assert xdata(fig, "k-value/per-row statistic") == [k["per_row"]["median_rel_change"]]
    assert xdata(fig, "k-bar/per-row statistic") == [k["per_row"]["bar"]] * 2
    text = words(fig)
    assert f"at the chosen W = 2 s — {reading}" in text
    shown = figures.public(label)  # the ACF label names s39's range in words
    assert shown == label.replace("s39's validated range", "the range that the K check's null simulation validated")
    assert (f"Label on the oracle outputs: “{shown}”" if label else "No label.") in text
    assert text.count("(from the null simulation)") == 3


def test_f10_11_draws_the_bars_alone_when_the_check_was_not_computed():
    k = k_record(computed=False)
    fig = figures.draw_e4cal_k(s43_payload("0" * 64, k))
    drawn = gids(fig)
    assert not any(g.startswith("k-value/") for g in drawn)
    assert {"k-bar/T_W", "k-bar/F_W"} <= set(drawn)
    assert figures.public(k["reason"]) == "truth lost in ['band-limited noise at 70 dB-Hz']"
    assert "— not computed" in words(fig) and f"Not computed: {figures.public(k['reason'])}" in words(fig)


# ------------------------------------------------------------------------------------------------ f10-12, E5-cal
def test_f10_12_draws_each_window_auc_and_the_mean_against_the_drop_line():
    doc = s41_payload()
    fig = figures.draw_e4cal_e5(doc)
    end = doc["endpoint"]
    for name, rec in end["pairs"].items():
        assert xdata(fig, f"auc/{name}") == [rec["auc"]] and xdata(fig, f"auc-ci/{name}") == rec["ci95"]
        assert xdata(fig, f"auc-unit/{name}") == [doc["unit_level"]["pairs"][name]["auc"]]
    assert xdata(fig, "auc/mean") == [end["mean"]["value"]] and xdata(fig, "auc-ci/mean") == end["mean"]["ci95"]
    assert xdata(fig, "auc-threshold") == [0.75, 0.75]
    assert not end["drop_rule"]["dropped"]
    text = words(fig)
    assert f"mean {end['mean']['value']:.3f}: Λ stays in the method claims" in text
    assert f"Λ is dropped from the method claims if the mean is below 0.75; here {end['drop_rule']['reason']}" in text
    ticks = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    p1 = "ghost phase screen, σ_φ 0.6 rad\nagainst noise at 60 dB-Hz and its slow envelope\n1302 / 1953 windows"
    assert p1 in ticks
    with pytest.raises(SourceRefused, match="P5-N60: not one of E5's pairs"):
        figures.e5_pair("P5-N60")


def test_f10_12_reads_a_mean_below_the_line_or_missing_as_dropped():
    low = {**AUC, "P2-N50": (0.50, (0.45, 0.55), 0.52)}
    assert "Λ is dropped from the method claims" in words(figures.draw_e4cal_e5(s41_payload(low)))
    gone = {**AUC, "P4-N50": (None, None, 0.61)}
    fig = figures.draw_e4cal_e5(s41_payload(gone))
    assert "auc-none/P4-N50" in gids(fig) and "auc-none/mean" in gids(fig)
    assert "the mean is not computed: Λ is dropped from the method claims" in words(fig)


# ------------------------------------------------------------------------------------------------ the analyses' own
@pytest.mark.slow
def test_the_figures_draw_from_the_analyses_own_output(tmp_path: Path, pin: Callable[..., Any]):
    """s40, s43 and s41 on the synthetic runs their tests build (about 8 min), drawn through `e4cal`. The runs are
    development runs, and s41's E5 cells are a second run: the fields that only E4-cal's run gives (run id, experiment,
    the summary's SHA-256, a confirmatory run, the pinned s39) are set to E4-cal's before the files are pinned."""
    from tests.unit import e4_synth as synth
    from tests.unit import test_s40_e4_cal as t40
    from tests.unit import test_s41_e5_cal as t41
    from tests.unit import test_s43_e4_beside as t43

    (tmp_path / "e4").mkdir()
    (tmp_path / "e5").mkdir()
    rd = synth.build_synthetic_run(tmp_path / "e4", cells=t43.CELLS, realizations=t43.K, clean={"data": 4, "slow": 2},
                                   duration_s=t43.DURATION_S, blocks=t43.BLOCKS)  # fmt: skip
    base = er.load_run(rd, allow_dev=True)
    assert isinstance(base, er.E4Run)
    run = t43.extended(base)
    raw40 = s40.analyse_run(run, configs=t40.CONFIGS, design_realizations=(1, 2), g4_realizations=t43.G4R,
                            design_span_s=20.0, n_boot=500)  # fmt: skip
    doc40 = roundtrip({"meta": {"study": s40.STUDY}, **raw40})
    raw43 = s43.analyse_run(run, s40_result=doc40, s39_result=t43.S39, n_boot=500, **t43.REALIZATIONS)
    e5 = er.load_run(synth.build_synthetic_run(tmp_path / "e5", cells=t41.CELLS, realizations=3,
                                               clean={"data": 5, "slow": 2}, duration_s=26.0, unlocked=t41.UNLOCKED,
                                               blocks=t41.BLOCKS), allow_dev=True)  # fmt: skip
    assert isinstance(e5, er.E4Run)
    doc41 = roundtrip({"meta": {"study": s41.STUDY, "provenance": s41.provenance(e5)}, **s41.analyse(e5, n_boot=200)})
    as_e4_cal = {"run_id": RUN, "experiment": "E4", "summary_json_sha256": SUMMARY}
    doc40["provenance"].update(as_e4_cal, confirmatory=True, dev=False)
    doc41["meta"]["provenance"].update(as_e4_cal)
    doc41["run"].update(run_id=RUN, experiment="E4", dev=False)

    def s43_of(sha40: str) -> dict[str, Any]:
        doc = roundtrip({"meta": {"study": s43.STUDY}, **raw43})
        doc["provenance"].update(as_e4_cal, confirmatory=True, dev=False,
                                 s39_json={"path": e4.S39_RESULT, "sha256": e4.S39_SHA256, "handed_in": False},
                                 s40_json={"path": "review/results/s40_e4_cal.json", "sha256": sha40})  # fmt: skip
        return doc

    sha40 = hashlib.sha256((json.dumps(doc40, indent=2) + "\n").encode()).hexdigest()
    pin(s40_doc=doc40, s43_doc=s43_of(sha40), s41_doc=doc41)
    paths = figures.e4cal_figures()
    assert [p.name for p in paths] == list(figures.E4CAL_FIGURES)
    assert all(p.stat().st_size > 10_000 for p in paths)
