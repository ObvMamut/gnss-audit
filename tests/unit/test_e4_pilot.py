"""E4's pilot spec (experiments/E4-pilot.yaml): E4-cal's cells with one realization each, on the development
configuration set (`config_set: dev`, root 20261106), exploratory. Development data, never analysed: the spec only has
to show that it runs what E4-cal runs, cell for cell, and that no pilot unit can reproduce a confirmatory draw."""

import copy
from pathlib import Path
from typing import Any

import yaml

from gnssaudit.experiments import e4
from tests.unit.test_e4 import segment

REPO = Path(__file__).resolve().parents[2]
CAL: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
PILOT: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E4-pilot.yaml").read_text())
DEV_ROOT = 20261106  # neither set A's root 20261029 nor set B's 20261104


def on_the_dev_set(spec: dict[str, Any]) -> dict[str, Any]:
    """E4-cal's whole plan on the development set, exploratory, as its own experiment E4-dev."""
    return {**copy.deepcopy(spec), "id": "E4-dev", "config_set": "dev", "seed": DEV_ROOT, "confirmatory": False}


def one_realization(spec: dict[str, Any]) -> dict[str, Any]:
    """E4-cal as the pilot runs it: on the dev set, each block's first realization only, one clean twin per layout."""
    out = on_the_dev_set(spec)
    for b in out["blocks"].values():
        if "realizations" in b:
            b["realizations"] = [b["realizations"][0], b["realizations"][0]]
        else:
            b["K"] = 1
    out["clean"] = {layout: 1 for layout in spec["clean"]}
    return out


def test_the_pilot_is_e4_cal_with_one_realization_per_cell_on_the_dev_set() -> None:
    assert PILOT == one_realization(CAL)
    assert PILOT["rx_attempts"] == CAL["rx_attempts"] == 30
    assert PILOT["seed"] not in e4.confirmatory_roots() and PILOT["confirmatory"] is False
    e4.check_spec(PILOT)


def test_the_runner_plans_one_pilot_unit_per_e4_cal_cell(tmp_path: Path) -> None:
    """24 units, one per cell kind of E4-cal, each a unit of E4-cal's whole plan on the dev root (same name,
    seeds and code offsets); that plan shares no draw with set A or set B (checked in test_e4.py), so no pilot unit
    reproduces a confirmatory draw."""
    pilot = e4.plan_e4(PILOT, segment(tmp_path, PILOT))
    cal = e4.plan_e4(CAL, segment(tmp_path, CAL))
    whole = e4.plan_e4(on_the_dev_set(CAL), segment(tmp_path, on_the_dev_set(CAL)))

    def cell(u: e4.Unit) -> tuple[Any, ...]:
        return (u.block, u.family, u.level, u.mode, u.tau_s, u.layout, u.scored)

    assert sorted(cell(u) for u in pilot) == sorted({cell(u) for u in cal})  # every cell kind, once
    by_block = {tag: sum(u.block == tag for u in pilot) for tag in (*CAL["blocks"], "clean")}
    assert by_block == {"main": 9, "chirp": 1, "oracle": 1, "mode_b": 3, "slow": 3, "e5": 5, "clean": 2}
    assert {u.realization for u in pilot if u.block == "oracle"} == {22}  # the K = 51 subset's kind: r 22
    assert {u.realization for u in pilot if u.block != "oracle"} == {1}
    assert set(pilot) <= set(whole)
