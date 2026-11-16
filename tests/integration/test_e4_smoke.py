"""E4 end to end in miniature on FGI segment A: E4-cal's receiver, front end, timing, families and survey check, one
realization per block kind: a clean twin of each ghost layout E4-cal uses (main and slow), the main noise cell at
70 dB-Hz and the CW at 60 (f_J = -483 Hz), E5's common-mode phase after the ghosts (P3) and its ghost phase screen
(P1), and the slow-envelope noise on the slow layout (ghost 0 dataless and scored, ghost 1 with data). Development
data, checked for its mechanics only, on the development configuration set (`config_set: dev`, experiment E4-dev,
root 20261106), so it draws no jammer, ghost or code-offset seed of set A's. Each jammed unit keeps the reduced IW
columns, its own-track ghost truth and its observables, and no full track. C-1 holds on the binary where the
realization has a clean twin; for the screen and the after-phase it is taken against the clean twin's ghost, to which
the scored truth is linked within OWN_VS_PLAIN_MAX_CYC. The wall time and MB of every unit are written to the JSON
file GNSSAUDIT_E4_SMOKE_RECORD names, when set.

Run it with pytest's temporary files on disk (the storage guards), e.g.
  PYTEST_ADDOPTS="--basetemp=$HOME/tmp/pytest-e4" uv run pytest -m container tests/integration/test_e4_smoke.py
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from gnssaudit.cli.main import main
from gnssaudit.experiments import e4
from gnssaudit.provenance import git_describe
from gnssaudit.registry import dataset_file
from gnssaudit.uq.iw import IWConfig, iw_windows_multi
from gnssaudit.uq.loop import CarrierLoop
from gnssaudit.uq.prompts import block_series

pytestmark = [pytest.mark.container, pytest.mark.data, pytest.mark.slow]
REPO = Path(__file__).resolve().parents[2]
CAL = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
SPEC = {  # E4-cal's families, survey check, receiver and timing; one realization of each block kind it runs
    **{k: v for k, v in CAL.items() if k not in ("blocks", "clean", "confirmatory")},
    "id": "E4-dev",  # development data: its own experiment (results/E4-dev), a root of its own, never confirmatory
    "config_set": e4.DEV_SET,
    "seed": 20261106,
    "code_offsets": {"k": 1, "min_sep_chips": 2.0},
    "blocks": {
        "main": {"seed_block": 10, "K": 1, "cells": {"noise": [70.0], "cw": [60.0]}},
        "e5": {"seed_block": 13, "K": 1, "cells": {"p3_clock": None, "p1_screen": None}},
        "slow": {"seed_block": 12, "K": 1, "ghosts": "slow", "scored_ghosts": [0], "cells": {"slow_envelope": [60.0]}},
    },
    "clean": {"data": 1, "slow": 1},
    "abort_on_gate_failure": False,
    "confirmatory": False,  # development data: the confirmatory rules do not apply
}
CLOCK = "A-e5-p3_clock-A-r1"
SCREEN = "A-e5-p1_screen-A-r1"
SLOW = "A-slow-slow_envelope-60-A-r1"
JAMMED = ("A-main-noise-70-A-r1", "A-main-cw-60-A-r1", CLOCK, SCREEN, SLOW)
CLEAN = ("A-clean-data-r1", "A-clean-slow-r1")


def test_a_miniature_e4_on_segment_a(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        dataset_file("fgi-jt2023", "JT23_4.1.5_L1_E1.iq").stat()
    except FileNotFoundError:
        pytest.skip("FGI segment A's recording is not fetched")
    spec_path = tmp_path / "e4.yaml"
    spec_path.write_text(yaml.safe_dump(SPEC))
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    assert main(["run", str(spec_path)]) == 0
    (run_dir,) = (tmp_path / "results" / "E4-dev").iterdir()
    s = json.loads((run_dir / "manifest.json").read_text())["summary"]
    assert set(s["units"]) == {*JAMMED, *CLEAN} and s["label"] == e4.LABEL and s["preregistered"] is None
    assert all(g["passed"] for g in s["gates"].values()), s["gates"]
    assert s["short_fit_sets"] == {}
    ghosts = [int(ch) for ch in s["segments"]["A"]["ghost_ch"]]
    assert len(ghosts) == 2
    units = run_dir / "units"
    for name in (*JAMMED, *CLEAN):
        rec = json.loads((units / name / "unit.json").read_text())
        files = set(json.loads((units / name / "done.json").read_text())["files"])
        assert {"obs.parquet", *(f"ghost_truth_ch{ch}.parquet" for ch in ghosts)} <= files, name
        assert rec["lock_ok"] and all(isinstance(v, float) for v in rec["lost_ghost_s"].values()), name
        if name in CLEAN:
            assert any(f.startswith("track_ch") for f in files)
            continue
        assert not any(f.startswith("track_ch") for f in files)
        for f in sorted(f for f in files if f.startswith("iw_ch")):
            ghost = int(f[5:-8]) in ghosts
            assert tuple(pq.read_schema(units / name / f).names) == (e4.IW_GHOST_COLUMNS if ghost else
                                                                    e4.IW_REAL_COLUMNS)  # fmt: skip
        assert {f"iw_ch{ch}.parquet" for ch in ghosts} <= files
    expect = {"A-main-noise-70-A-r1": "own", "A-main-cw-60-A-r1": "own", CLOCK: "clean", SCREEN: "clean", SLOW: "own"}
    for name, ghost in expect.items():  # C-1 on the binary (1e-3 cycle RMS)
        c1 = s["units"][name]["ghost_check"]
        assert set(c1) == {str(ch) for ch in ghosts}
        for ch, v in c1.items():
            assert v["truth_ghost"] == ghost and v["n"] >= v["n_min"] and v["rms_cyc"] <= 1e-3, (name, ch, v)
    for name in (CLOCK, SCREEN):  # the scored truth is the plain one less phi_g + after
        for ch, v in s["units"][name]["truth"].items():
            assert not v["own_is_plain"] and v["own_vs_plain_max_cyc"] <= e4.OWN_VS_PLAIN_MAX_CYC, (name, ch, v)
    assert all(c["truth_kept"] for c in s["cells"].values()), s["cells"]
    assert s["cells"]["A-slow-slow_envelope-60-A"]["scored_ghost_ch"] == ghosts[:1]  # ghost 0 only
    survey = s["survey_check"]["A"]  # run 3's survey A, checked before any unit
    assert survey["ghosts"] == [[32, 1510.0], [31, -2440.0]] and survey["f_j_hz"] == -483.0
    assert survey["ghost_beats_hz"] == pytest.approx([7.0, -43.0])
    assert s["units"][SCREEN]["identity_rule"] == "screen_bound"  # its screen acts from sample 0
    assert set(s["gates"]["G-identity[A]"]["screened_units"]) == {SCREEN}
    _after_phase_is_in_truth(units, ghosts)
    _reduced_columns_give_the_same_iw(units / "A-clean-data-r1", ghosts)
    _record(run_dir, s)


def _after_phase_is_in_truth(units: Path, ghosts: list[int]) -> None:
    """Truth on the after-phase unit is the tracking error against the ghost as the twin holds it: the 35 Hz loop
    tracks a 1 Hz-corner phase, so the truth's SD after onset + settle stays far below the after-phase's own RMS
    (E4-cal's P3: sigma_rad 0.875, 0.139 cycle), which a truth from seg.ghosts would carry whole."""
    after_sd = float(CAL["families"]["p3_clock"]["sigma_rad"]) / (2 * np.pi)
    for ch in ghosts:
        tr = pq.read_table(units / CLOCK / f"ghost_truth_ch{ch}.parquet")
        t = tr.column("t_rx_s").to_numpy()
        ok = tr.column("valid").to_numpy(zero_copy_only=False) & (t >= 57.0)
        assert np.std(tr.column("e_cyc").to_numpy()[ok]) < 0.5 * after_sd, ch


def _reduced_columns_give_the_same_iw(udir: Path, ghosts: list[int]) -> None:
    """The one IW computed on this development run: a clean twin's full tracks against its reduced columns written
    and read back through the unit's clock (iw_input), every option of the design study's grid at its corners: on
    every channel without the amplitude step, on the ghosts with it (a real channel's reduced columns hold no
    code_err; E4 scores the ghosts)."""
    chans = sorted(int(p.stem.removeprefix("track_ch")) for p in udir.glob("track_ch*.parquet"))
    full = {ch: pq.read_table(udir / f"track_ch{ch}.parquet") for ch in chans}
    red_dir = udir.parent.parent / "reduced-check"
    red_dir.mkdir()
    (red_dir / "unit.json").write_text((udir / "unit.json").read_text())
    for ch, tab in full.items():
        pq.write_table(e4.reduced(tab, ghost=ch in ghosts), red_dir / f"iw_ch{ch}.parquet")
    red = {ch: e4.iw_input(red_dir, ch, ghosts) for ch in chans}
    for ch in chans:
        assert red[ch].column("t_rx_s").to_numpy().tobytes() == full[ch].column("t_rx_s").to_numpy().tobytes()
    loop = CarrierLoop.gnsssdr(35.0, 1e-3)
    for cfg in (IWConfig(), IWConfig(dyn="pospart", common_mode="loo", causal=True, window_s=1.0),
                IWConfig(dyn="pospart", amp="code_err", common_mode="loo", window_s=5.0, fg_mult=8.0),
                IWConfig(causal=True, amp="code_err", common_mode="loo", fg_mult=2.0)):  # fmt: skip
        tg = e4.iw_targets(55.0, 120.0, cfg.window_s)
        out = ghosts if cfg.amp == "code_err" else None
        a = iw_windows_multi({c: block_series(t) for c, t in full.items()}, tg, loop, cfg, outputs=out)
        b = iw_windows_multi({c: block_series(t) for c, t in red.items()}, tg, loop, cfg, outputs=out)
        assert a.num_rows == len(out or chans) * tg.size
        for name in a.column_names:
            np.testing.assert_array_equal(a.column(name).to_numpy(zero_copy_only=False),
                                          b.column(name).to_numpy(zero_copy_only=False), err_msg=name)  # fmt: skip


def _record(run_dir: Path, s: dict[str, Any]) -> None:
    """Per unit: wall time, receiver and injection time and MB, printed and written to GNSSAUDIT_E4_SMOKE_RECORD."""
    path = os.environ.get("GNSSAUDIT_E4_SMOKE_RECORD")
    rows = {n: {"wall_s": u["wall_s"], "inject_s": u["inject_s"], "rx_wall_s": u["rx_wall_s"],
                "mb": u["bytes"] / 1e6, "attempts": u["attempts"]} for n, u in s["units"].items()}  # fmt: skip
    print(json.dumps(rows, indent=1))
    if path:
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                    capture_output=True, text=True, check=True).stdout.strip())  # fmt: skip
        Path(path).write_text(json.dumps({"commit": git_describe(REPO), "dirty_tree": dirty, "run_dir": str(run_dir),
                                          "units": rows, "storage": s["storage"], "timing": s["timing"]},
                                         indent=1) + "\n")  # fmt: skip
