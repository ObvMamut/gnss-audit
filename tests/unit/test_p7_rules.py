"""E7's design: experiments/E7.yaml is the E7 rules as written, allowed by E7-dev's stop rule and sized by its reading
(s57), it names no held-out path, s57 and s58 name the runner's blocks, configurations and thresholds, and
registry/e7-analysis.yaml pins s58's files at its analysis commit. These read only committed specs and s57's JSON
(development data, which sets no threshold); never an E7 unit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from gnssaudit.experiments import e4, e7
from review import _e4_run
from review import s57_e7_pilot as s57
from review import s58_e7 as s58

REPO = Path(__file__).resolve().parents[2]
SPEC: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E7.yaml").read_text())
DEV: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E7-dev.yaml").read_text())
S57 = json.loads((REPO / "review" / "results" / "s57_e7_pilot.json").read_text())
MANIFEST: dict[str, Any] = yaml.safe_load((REPO / e4.MANIFEST_FILE).read_text())
SHIFT_F = {0.0, 10.0, -15.0, -40.0, -90.0, -140.0, -190.0, -240.0, 40.0, 60.0, 90.0, 160.0}


def test_e7_runs_by_the_pilots_stop_rule() -> None:
    """E7 stops if at least 5 baseline receives are captured and under 0.8 of them end within 0.5 Hz of their shifted
    lock point. s57's reading is committed, and it does not stop E7."""
    rule = S57["stop_rule"]
    assert rule["rule"] == "R-P7-9" and rule["stops"] is False
    assert S57["experiment"] == e7.DEV_SET


def test_e7_is_sized_by_the_pilots_reading() -> None:
    """E7's K per block is s57's chosen step; beyond the last cut, E7 runs at the last cut."""
    sz = S57["sizing"]
    k = sz["chosen_k"] if sz["chosen"] != s57.NO_FIT else sz["steps"][-1]["k"]
    got = {b: SPEC["clean"]["data"] if b == "clean" else SPEC["blocks"][b]["K"] for b in k}  # clean twins: `clean`
    assert got == k
    assert SPEC["clean"] == {"data": 5} and SPEC["code_offsets"]["k"] == 15  # no cut changes geometry's K
    assert SPEC["blocks"]["geometry"]["K"] == 15


def test_e7_spec_is_the_rules() -> None:
    """The pilot's spec with only the set, the root, the flag, the design branch and the sizes changed; the shift
    values, the level, geometry and fast cells, and the ghosts as written."""
    assert SPEC["id"] == SPEC["config_set"] == "E7" and SPEC["confirmatory"] is True and SPEC[e7.DESIGN_REF] == "p7"
    assert SPEC["seed"] == e7.ROOT_E7 == 20261116 != DEV["seed"]
    sizes = {"id", "config_set", "seed", "confirmatory", e7.DESIGN_REF, "clean", "code_offsets"}
    for key in set(SPEC) | set(DEV):
        if key not in sizes and key != "blocks":
            assert SPEC.get(key) == DEV.get(key), key
    for name, block in SPEC["blocks"].items():
        assert {k: v for k, v in block.items() if k != "K"} == {
            k: v for k, v in DEV["blocks"][name].items() if k != "K"
        }
    fam = SPEC["families"]
    assert {fam[f]["f_hz"] for f in SPEC["blocks"]["shift"]["cells"]} == SHIFT_F
    assert all(v == [70.0] for v in SPEC["blocks"]["shift"]["cells"].values())
    assert sorted(lv for v in SPEC["blocks"]["level"]["cells"].values() for lv in v) == [60.0, 65.0, 75.0]
    assert [fam[f]["period_s"] for f in SPEC["blocks"]["geometry"]["cells"]] == [0.0001037]
    assert {(fam[f]["span_hz"], fam[f]["period_s"]) for f in SPEC["blocks"]["fast"]["cells"]} == {
        (1e7, 8.62e-6),
        (1e6, 1e-5),
    }
    assert SPEC["survey_check"]["reference"]["A"]["ghosts"] == [[32, 1510.0], [31, -2440.0]]
    e7.check_spec(SPEC)


def test_the_pilot_runs_e7s_cells_blocks_and_configurations() -> None:
    cells = {tag: sum(len(lv) for lv in b["cells"].values()) for tag, b in DEV["blocks"].items()}
    assert cells == {b: n for b, n in s57.E7_CELLS.items() if b != "clean"}
    assert DEV["pipelines"] == 3
    assert (s58.BASELINE, s58.ANCHOR, s58.SLOW, s58.STOCK) == e7.E7_CONFIGS
    assert {*DEV["blocks"], "clean"} == {s58.SHIFT, s58.LEVEL, s58.GEOMETRY, s58.FAST, s58.CLEAN}
    assert DEV["configurations"] == list(e7.E7_CONFIGS)


def test_the_thresholds_are_the_ones_fixed_before_any_e7_data() -> None:
    assert s58.THRESHOLDS == {"on_lock_hz": 2.0, "c1_tol_hz": 0.5, "c1_min_share": 0.9, "c1_min_n": 20,
                              "c2_code_doppler_tol": 0.02, "c2_min_end_chips": 2.0, "c2_max_held_chips": 1.0,
                              "c2_min_share": 0.9, "c3_near_hz": 15.0, "c3_near_min": 0.8, "c3_alpha": 0.01,
                              "c3_permutations": 9999, "c3_seed": 20261116, "c4_conf": 0.95, "c4_max": 0.2,
                              "c4_min_n": 10}  # fmt: skip
    assert s58.MECHANICS == {"tol_hz": 0.5, "min_n": 5, "min_share": 0.8}


def test_e7_spec_names_no_held_out_path() -> None:
    marks = [str(p).split("*")[0] if "*" in str(p) else str(p) for p in MANIFEST["held_out_paths"]]
    marks += [Path(str(p)).name for p in MANIFEST["held_out_paths"] if "*" not in str(p)]
    text = (REPO / "experiments" / "E7.yaml").read_text()
    assert not [m for m in marks if m in text]
    e7.refuse_heldout(SPEC)  # E7's runner's guard (E3's refuses any set but E3's)
    _e4_run._held_out(SPEC)


def test_e7_analysis_pin_names_s58s_files() -> None:
    """Paths only: that each recorded file is its analysis commit's own needs the development history."""
    rec = yaml.safe_load((REPO / s58.ANALYSIS).read_text())
    assert rec["analysis_paths"] == list(s58.ANALYSIS_PATHS)
    assert {"review/s58_e7.py", "review/_e7_run.py", "review/s54_e3_capture.py"} <= set(rec["analysis_files"])
