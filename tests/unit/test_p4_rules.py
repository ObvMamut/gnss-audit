"""E3's design: experiments/E3.yaml is the E3 rules as written, its root is its own, it names no held-out path, and
registry/e3-analysis.yaml pins s50's files at its analysis commit. These read only committed specs and review JSONs
that hold no r; never an E3 unit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from gnssaudit.experiments import e3, e4
from review import _e4_run, s50_e3

REPO = Path(__file__).resolve().parents[2]
SPEC: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E3.yaml").read_text())
S49 = json.loads((REPO / "review" / "results" / "s49_e3_pilot.json").read_text())
S51 = json.loads((REPO / "review" / "results" / "s51_m3_design.json").read_text())
MANIFEST: dict[str, Any] = yaml.safe_load((REPO / e4.MANIFEST_FILE).read_text())
E3_ROOT = 20261114  # the seed rule gives E3-dev the design date, 20261113, so E3 takes the next day
GRID = {  # (kind, span in Hz, period in s) of the 12 structured cells, and the noise cells' bandwidths
    "swept_cw": {(s, p) for s in (1e6, 10e6) for p in (1e-4, 2e-3, 1e-2)},
    "chirp": {(s, p) for s in (10e6, 20e6) for p in (1e-5, 2e-5, 5e-5)},
}
NOISE_BW = {2e6, 10e6}


def _families(block: str) -> dict[str, dict[str, Any]]:
    return {f: SPEC["families"][f] for f in SPEC["blocks"][block]["cells"]}


def test_e3_spec_is_the_rules() -> None:
    """The cells, levels, K, configurations and the run's settings."""
    assert SPEC["id"] == SPEC["config_set"] == "E3" and SPEC["confirmatory"] is True and SPEC[e3.DESIGN_REF] == "p4"
    assert list(SPEC["segments"]) == ["A"]
    main = _families("main")
    grid = {k: {(f["span_hz"], f["period_s"]) for f in main.values() if f["kind"] == k} for k in GRID}
    assert grid == GRID and sum(len(v) for v in grid.values()) == 12
    assert {f["bw_hz"] for f in main.values() if f["kind"] == "noise"} == NOISE_BW and len(main) == 14
    level = S49["level_rule"]["level_db_hz"]  # the level rule on the pilot (s49)
    assert level == 70.0 and S49["level_rule"]["dropped"] == {}
    assert all(v == [level] for v in SPEC["blocks"]["main"]["cells"].values()) and SPEC["blocks"]["main"]["K"] == 10
    assert SPEC["clean"] == {"data": 5}
    m3 = _families("m3")
    assert {n: f["f_hz"] for n, f in m3.items()} == {n: f["f_hz"] for n, f in S51["families"].items()}
    assert all(f["kind"] == "cw" for f in m3.values()) and SPEC["blocks"]["m3"]["K"] == 5
    assert {(k, tuple(v)) for k, v in SPEC["m3"].items()} == {
        ("on", tuple(n for n in S51["families"] if n.startswith("m3-on-"))),
        ("off", tuple(n for n in S51["families"] if n.startswith("m3-off-"))),
    }
    m3_level = S51["choice"]["level_db_hz"]  # s51's choice; s52 on the lock check keeps it (or its fallback, 50)
    assert all(v == [m3_level] for v in SPEC["blocks"]["m3"]["cells"].values())
    assert sorted(SPEC["levels_db_hz"]) == sorted({m3_level, level})  # the highest sets the int16 scale
    assert SPEC["configurations"] == {"loops": list(e3.LOOP_CELLS), "alphas": list(e3.ALPHAS), "anchor": True}
    names = [c.name for c in e3.receive_configs(SPEC)]
    assert len(names) == 7 and names[0] == s50_e3.BASELINE == "bn15-t1-a0.002"
    assert SPEC["code_offsets"]["k"] >= max(b["K"] for b in SPEC["blocks"].values())  # own code phases
    assert SPEC["pipelines"] == 3 and SPEC["rx_attempts"] == 30 and SPEC["onset_s"] == 55.0
    assert SPEC["survey_check"]["reference"]["A"]["ghosts"] == [[32, 1510.0], [31, -2440.0]]
    assert SPEC["abort_on_gate_failure"] is False


def test_e3_root_is_its_own_the_day_after_e3_devs() -> None:
    """E3's root is 20261114; check_spec refuses a root another spec or configuration set draws."""
    assert SPEC["seed"] == E3_ROOT != e3.DEV_ROOT
    e3.check_spec(SPEC)


def test_e3_spec_names_no_held_out_path() -> None:
    """Both guards pass the spec too: the runner's e3.refuse_heldout and the loader's."""
    marks = [str(p).split("*")[0] if "*" in str(p) else str(p) for p in MANIFEST["held_out_paths"]]
    marks += [Path(str(p)).name for p in MANIFEST["held_out_paths"] if "*" not in str(p)]
    text = (REPO / "experiments" / "E3.yaml").read_text()
    assert not [m for m in marks if m in text]
    e3.refuse_heldout(SPEC)
    _e4_run._held_out(SPEC)


def test_e3_analysis_pin_names_s50s_files() -> None:
    """Paths only: that each recorded file is its analysis commit's own needs the development history."""
    rec = yaml.safe_load((REPO / s50_e3.ANALYSIS).read_text())
    assert rec["analysis_paths"] == list(s50_e3.ANALYSIS_PATHS)
    assert {"review/s50_e3.py", "review/_e3_run.py", "review/_e3_ratio.py", "review/_e3_cn0.py"} <= set(
        rec["analysis_files"]
    )
