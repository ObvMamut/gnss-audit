"""s43, the outputs reported beside G4: its selectors against E4-cal's plan, and H1b's arm on a synthetic E4 run
(tests/unit/e4_synth.py).

The constants and `extended` are the synthetic run on which the slow test of tests/unit/test_figures_e4cal.py runs
s43: K = 6 realizations of noise-70 and of a CW cell at 50 dB-Hz in block main, the slow class's 2 Hz cell and its
0.1 Hz control in block slow (ghost 0 scored), all white at rho = 1 over thermal, clean twins 1-4 of the data layout
and 1-2 of the slow, 45 s units (30 s scored, fifteen 2 s windows). `extended` adds two blocks by relabelling, pointing
at the same unit directories: an "oracle" block copying noise-70's six realizations as 7-12, and a mode B cell copying
realizations 1-2. Roles: the oracle over 1-6, IW's sigma-hat and every score on 3-6 (G4's), the K = 11 stand-in on 3-6,
the clean reference and clean sharpness on clean twins 1-4, the mode B arm on 1-2.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import yaml

from gnssaudit.eval.ghost_scoring import COVERAGE_LEVELS
from gnssaudit.experiments import e4
from gnssaudit.uq.iw import IWConfig
from review import _e4_models as em
from review import _e4_run as er
from review import s39_e4_k_check_null as s39
from review import s40_e4_cal as s40
from review import s43_e4_beside as s43
from tests.unit import e4_synth as synth
from tests.unit.test_e4 import segment

REPO = Path(__file__).resolve().parents[2]
S39 = json.loads((REPO / e4.S39_RESULT).read_text())
K = 6
G4R = (3, 4, 5, 6)
ORACLE_R = tuple(range(1, K + 1))
CLEAN_R = (1, 2, 3, 4)  # the slow layout has twins 1-2
MODE_B_R = (1, 2)
K_SMALL, K_LARGE = K, 2 * K
RHO = 1.0
DURATION_S = 45.0  # onset 13 s, t0 15 s: 30 s scored, fifteen IW windows at W = 2 s
CELLS = {("noise", 70.0): RHO, ("cw", 50.0): RHO, ("slow_cw_2", 50.0): synth.CellSpec(ratio=RHO, block="slow"),
         ("slow_cw_0p1", 50.0): synth.CellSpec(ratio=RHO, block="slow")}  # fmt: skip
BLOCKS = {"slow": {"ghosts": "slow", "scored_ghosts": [0]}}
CFG = IWConfig()  # the chosen configuration, as a parameter (s43 never selects)
NB = 500
NOISE70, CW50 = "A-main-noise-70-A", "A-main-cw-50-A"
ORACLE_KEY, MODE_B_KEY = "A-oracle-noise-70-A", "A-mode_b-noise-70-B10"
REALIZATIONS = {"g4_realizations": G4R, "oracle_realizations": ORACLE_R, "k11_realizations": G4R,
                "clean_realizations": CLEAN_R, "mode_b_realizations": MODE_B_R, "k_small": K_SMALL,
                "k_large": K_LARGE}  # fmt: skip


def extended(run: er.E4Run) -> er.E4Run:
    """The run with an oracle block (noise-70's realizations 1-6 copied as 7-12) and a mode B noise-70 cell
    (realizations 1-2 copied), each unit pointing at its source's directory and files."""
    units, cells = dict(run.units), dict(run.cells)
    src = cells[NOISE70]
    for key, block, mode, tau, shift, reals in ((ORACLE_KEY, "oracle", "A", None, K, ORACLE_R),
                                                (MODE_B_KEY, "mode_b", "B", 0.01, 0, MODE_B_R)):  # fmt: skip
        names = []
        for r in reals:
            u = run.units[f"{NOISE70}-r{r}"]
            name = f"{key}-r{r + shift}"
            units[name] = dataclasses.replace(u, name=name, block=block, cell_key=key, mode=mode, tau_s=tau,
                                              realization=r + shift,
                                              clean=None if mode == "B" else u.clean)  # fmt: skip
            names.append(name)
        cells[key] = dataclasses.replace(src, key=key, block=block, mode=mode, units=tuple(sorted(names)),
                                         realizations=tuple(r + shift for r in reals), clean_twins=())  # fmt: skip
    return dataclasses.replace(run, units=units, cells=cells)


def test_the_selectors_pick_e4_cals_planned_cells(tmp_path: Path):
    """Against the real plan (e4.plan_e4 on experiments/E4-cal.yaml, no run): noise-70 is main's realizations 1-21 and
    the oracle block's 22-51; mode B is noise-70, CW-60 and swept CW-70, 1-5 each, each with one mode A counterpart."""
    spec = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
    units = e4.plan_e4(spec, segment(tmp_path, spec))

    def noise70(block: str) -> list[int]:
        return sorted(u.realization for u in units if u.block == block and s43.is_noise70(u))

    assert noise70("main") == list(range(1, s39.K_SMALL + 1))
    assert noise70(s43.ORACLE_BLOCK) == list(range(s39.K_SMALL + 1, s39.K_LARGE + 1))
    n70 = next(u for u in units if s43.is_noise70(u))
    assert not s43.is_noise70(dataclasses.replace(n70, layout="dataless"))  # READINGS["k_units"]: the data layout
    cells: dict[tuple[Any, ...], list[e4.Unit]] = {}
    for u in units:
        if u.block != "clean":
            cells.setdefault((u.block, u.family, u.level, u.mode, u.tau_s, u.layout), []).append(u)
    mode_b = {k: v for k, v in cells.items() if s43.is_mode_b(v[0])}
    assert sorted((k[1], k[2]) for k in mode_b) == [("cw", 60.0), ("noise", 70.0), ("swept_cw", 70.0)]
    for key, us in mode_b.items():
        assert sorted(u.realization for u in us) == list(s43.MODE_B_REALIZATIONS), key
        twins = [k for k, v in cells.items() if s43.is_mode_a_counterpart(v[0], us[0])]
        assert len(twins) == 1 and twins[0][0] == "main" and twins[0][3] == "A", key
        assert not s43.is_mode_b(dataclasses.replace(us[0], family="chirp"))  # the three mode B families only


def test_h1b_scores_every_truth_kept_cell_whatever_iws_5_percent_rule_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """H1b is defined per class with no filter on IW. A swept CW cell at 30 times thermal keeps its truth while IW
    flags every window (sigma above 15 degrees), so G4's 5 % rule takes swept CW out of G4's scope; the cell still
    enters H1b's arm, scored with B1-B3c alone on their common epochs (recomputed independently), and the G4-scope
    record says why it has none.
    The cells at 100 times thermal (swept CW-65, and the CW class's only cell) lose their truth and stay out.
    IW's prediction is made invalid on every 7th row (its windows, so the 5 % rule, unchanged): G4's epochs lose those
    rows, H1b's keep them."""
    key, lost, cw = "A-main-swept_cw-70-A", "A-main-swept_cw-65-A", "A-main-cw-50-A"
    rd = synth.build_synthetic_run(tmp_path, cells={("noise", 70.0): 1.0, ("swept_cw", 70.0): 30.0,
                                                    ("swept_cw", 65.0): 100.0, ("cw", 50.0): 100.0},
                                   realizations=3, clean=2, duration_s=25.0)  # fmt: skip
    run = er.load_run(rd, allow_dev=True)
    assert isinstance(run, er.E4Run) and run.cells[key].truth_kept
    assert not run.cells[lost].truth_kept and not run.cells[cw].truth_kept
    reals = (2, 3)
    c_i = em.fit_b1_constant(run, realizations=(1, 2))[0]
    real_predict = em.predict

    def predict(inputs: em.UnitInputs, **kw: Any) -> dict[str, pa.Table]:
        out = real_predict(inputs, **kw)
        if "IW" in out:
            t = out["IW"]
            f = t.schema.field("valid")
            keep = t.column("valid").to_numpy(zero_copy_only=False) & (np.arange(t.num_rows) % 7 != 0)
            out["IW"] = t.set_column(t.schema.get_field_index("valid"), f, pa.array(keep, f.type))
        return out

    def baselines_only(cell: str) -> Any:  # independently of s43, IW not involved
        parts = []
        for u in s40._units(run, run.cells[cell], reals):
            inputs = em.unit_inputs(run, u, span=(CFG.window_s, len(em.targets(u, CFG.window_s))))
            preds = real_predict(inputs, c_i=c_i, models=s43.H1B_BASELINES)
            parts.append(em.score(inputs, preds, window_s=CFG.window_s).stats)
        return em.stack(parts)

    monkeypatch.setattr(em, "predict", predict)
    arms = s43.g4_arms(run, CFG, realizations=reals, c_i=c_i)
    a = arms.assessment["swept_cw"]
    assert a["assessed"] is False and a["cells"][key]["share"] > 0.05 and "swept_cw" not in arms.classes
    h = s43.h1b_arm(run, CFG, arms, realizations=reals, c_i=c_i, n_boot=NB, seed=s40.SEED)
    sw = h["classes"]["swept_cw"]
    assert sw["computed"] is True and sw["cells"] == [key] and sw["cells_truth_lost"] == [lost]
    assert sw["g4_scope"]["computed"] is False and "not assessed" in sw["g4_scope"]["reason"]
    c = h["classes"]["cw"]
    assert (c["computed"], c["cells"], c["cells_truth_lost"]) == (False, [], [cw]) and "truth lost" in c["reason"]
    st = baselines_only(key)
    assert sw["epochs"] == int(st.n.sum()) > 0 and set(sw["models_present"]) == set(s43.H1B_BASELINES)
    for b in s43.H1B_BASELINES:
        assert sw["baselines"][b]["c95"] == pytest.approx(float(st.coverage(b)[COVERAGE_LEVELS.index(0.95)]),
                                                         rel=1e-12), b  # fmt: skip
        assert sw["baselines"][b]["overconfident_point"] == (sw["baselines"][b]["c95"] < 0.90)
    noise = h["classes"]["noise"]
    assert noise["g4_scope"]["computed"] is True and noise["cells"] == noise["g4_scope"]["cells"]
    assert noise["epochs"] == int(baselines_only("A-main-noise-70-A").n.sum()) > noise["g4_scope"]["epochs"] > 0
    for n in ("slow", "chirp", "slow_cw_0p1"):
        rec = h["classes"].get(n) or h["controls"][n]
        assert rec["computed"] is False and "no cell" in rec["reason"], n
