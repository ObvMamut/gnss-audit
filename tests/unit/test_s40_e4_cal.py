"""s40, E4-cal's design study and G4, on a synthetic E4 run (tests/unit/e4_synth.py): B6 is labelled idealised
wherever it appears. The slow test of tests/unit/test_figures_e4cal.py reads `CONFIGS` too."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gnssaudit.uq.iw import IWConfig
from review import s40_e4_cal as s40
from tests.helpers import roundtrip
from tests.unit import e4_synth as synth
from tests.unit import test_p3_rules as rules

K = 4
DESIGN, G4R = (1, 2), (3, 4)
DURATION_S = 35.0  # onset 13 s, t0 15 s: 20 s scored, two 10 s design windows, ten IW windows at W = 2 s
SPAN_S = 20.0
CELLS = {("noise", 60.0): 0.3, ("cw", 50.0): 1.0, ("slow_cw_2", 50.0): synth.CellSpec(ratio=1.0, block="slow"),
         ("slow_cw_0p1", 50.0): synth.CellSpec(ratio=1.0, block="slow")}  # fmt: skip
BLOCKS = {"slow": {"ghosts": "slow", "scored_ghosts": [0]}}
# a reduced grid: the default and one change of each factor
CONFIGS = (IWConfig(), IWConfig(window_s=1.0), IWConfig(window_s=5.0), IWConfig(gate_z=3.0), IWConfig(dyn="pospart"),
           IWConfig(fg_mult=2.0), IWConfig(amp="code_err"), IWConfig(common_mode="loo"))  # fmt: skip


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A development run: noise-60 and a CW-labelled cell (white, rho 1) in block main, the slow class's 2 Hz cell and
    its 0.1 Hz control in block slow (ghost 0 scored), K = 4, clean twins 1-2 of both layouts; no swept CW, no chirp."""
    return synth.build_synthetic_run(tmp_path_factory.mktemp("s40"), cells=CELLS, realizations=K,
                                     clean={"data": 2, "slow": 2}, duration_s=DURATION_S, blocks=BLOCKS)  # fmt: skip


@pytest.fixture(scope="module")
def result(run_dir: Path) -> dict[str, Any]:
    """s40 on the run: the design study on realizations 1-2 over the reduced grid, G4 on 3-4."""
    return s40.analyse(run_dir, allow_dev=True, configs=CONFIGS, design_realizations=DESIGN, g4_realizations=G4R,
                       design_span_s=SPAN_S)  # fmt: skip


def b6_places(x: Any) -> list[tuple[Any, ...]]:
    """Every place B6 appears in x, asserting each is labelled: {"label": "idealised"} on a comparison record, or
    inside a record whose model_labels map is {"B6": "idealised"}."""
    labels = {"B6": "idealised"}
    found: list[tuple[Any, ...]] = []

    def walk(x: Any, path: tuple[Any, ...], labelled: bool) -> None:
        if isinstance(x, dict):
            here = labelled or x.get("model_labels") == labels
            for k, v in x.items():
                if k == "B6":
                    found.append(path + (k,))
                    if path and path[-1] == "comparisons":
                        assert isinstance(v, dict) and v.get("label") == "idealised", path
                    else:
                        assert here, path
                walk(v, path + (k,), here)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                if v == "B6":
                    found.append(path + (i,))
                    assert labelled, path
                walk(v, path + (i,), labelled)

    walk(x, (), False)
    return found


def test_b6_is_labelled_idealised_wherever_it_appears(result: dict[str, Any]):
    """Every B6 comparison record carries the label; any other place B6 appears sits in a record whose model_labels
    says so."""
    labels = {"B6": "idealised"}
    found = b6_places(roundtrip(result))
    assert any(p[-2:] == ("comparisons", "B6") for p in found)  # the walk saw the comparisons
    assert any("upper_table" in p for p in found) and any("rules" in p for p in found)
    assert result["rules"]["baselines"] == {"models": list(rules.BASELINES), "model_labels": labels}
    for row in [*result["g4"]["classes"].values(), *result["g4"]["controls"].values()]:
        assert row["model_labels"] == labels and row["comparisons"]["B6"]["label"] == "idealised"
