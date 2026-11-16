"""E3 end to end in miniature on FGI segment A: E3-dev's receiver, front end, timing and ghosts, one noise unit at
70 dB-Hz injected once and received under two configurations (15 Hz at T = 1 ms and at T = 20 ms, alpha 0.002).
Development data, checked for its mechanics only: the survey places the ghosts where run 3's survey A does, each receive
keeps E4's reduced columns and each ghost's own-track truth, and the twin's bytes are gone. Wall time and bytes per
receive are written to the JSON file GNSSAUDIT_E3_SMOKE_RECORD names, when set (for the pilot's sizing).

Run it with pytest's temporary files on disk (the storage guards), e.g.
  PYTEST_ADDOPTS="--basetemp=$HOME/tmp/pytest-e3" uv run pytest -m container tests/integration/test_e3_smoke.py
"""

import copy
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
import yaml

from gnssaudit.cli.main import main
from gnssaudit.experiments import e3, e4
from gnssaudit.registry import dataset_file

pytestmark = [pytest.mark.container, pytest.mark.data, pytest.mark.slow]
REPO = Path(__file__).resolve().parents[2]
DEV: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E3-dev.yaml").read_text())
SPEC = {
    **copy.deepcopy(DEV),
    "code_offsets": {"k": 1, "min_sep_chips": 2.0},
    "blocks": {"pilot": {"seed_block": 10, "K": 1, "cells": {"noise": [70.0]}}},
    "configurations": {"loops": ["bn15-t1", "bn15-t20"], "alphas": [0.002], "anchor": False},
    "pipelines": 1,
}
UNIT = "A-pilot-noise-70-r1"
CONFIGS = ("bn15-t1-a0.002", "bn15-t20-a0.002")


def test_a_miniature_e3_on_segment_a(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        dataset_file("fgi-jt2023", "JT23_4.1.5_L1_E1.iq").stat()
    except FileNotFoundError:
        pytest.skip("FGI segment A's recording is not fetched")
    spec_path = tmp_path / "e3-dev.yaml"
    spec_path.write_text(yaml.safe_dump(SPEC))
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    assert main(["run", str(spec_path)]) == 0
    (run_dir,) = (tmp_path / "results" / "E3-dev").iterdir()
    s = json.loads((run_dir / "manifest.json").read_text())["summary"]
    assert s["units"] == [UNIT] and s["label"] == e4.LABEL and s["preregistered"] is None
    assert s["survey_check"]["A"]["ghosts"] == [[32, 1510.0], [31, -2440.0]]
    assert list(s["receivers"]) == list(CONFIGS)
    assert [s["receivers"][c]["t_s"] for c in CONFIGS] == [0.001, 0.02]
    assert all(g["passed"] for g in s["gates"].values()), s["gates"]
    udir = run_dir / "units" / UNIT
    rec = json.loads((udir / "unit.json").read_text())
    files = set(json.loads((udir / "done.json").read_text())["files"])
    assert list(rec["receives"]) == list(CONFIGS)
    sizes: dict[str, Any] = {}
    for c in CONFIGS:
        r = rec["receives"][c]
        assert r["lock_ok"], (c, r["unlocked"])
        ghosts = [int(ch) for ch in r["truth"]]
        assert len(ghosts) == 2 and all(r["truth"][str(ch)]["computed"] for ch in ghosts), (c, r["truth"])
        assert all(isinstance(v, float) and v <= 1.0 for v in r["lost_ghost_s"].values()), (c, r["lost_ghost_s"])
        assert {f"{c}/ghost_truth_ch{ch}.parquet" for ch in ghosts} <= files
        for ch in ghosts:
            assert tuple(pq.read_schema(udir / c / f"iw_ch{ch}.parquet").names) == e4.IW_GHOST_COLUMNS
            t = pq.read_table(udir / c / f"ghost_truth_ch{ch}.parquet", columns=["t_rx_s"]).column("t_rx_s").to_numpy()
            onset = rec["clock"]["sample_start"] / rec["clock"]["fs_native_hz"] + float(SPEC["onset_s"])
            assert onset - e3.KEEP_BEFORE_ONSET_S <= t.min() < onset - e3.KEEP_BEFORE_ONSET_S + 2 * r["t_s"]
            assert pq.read_metadata(udir / c / f"iw_ch{ch}.parquet").num_rows == t.size  # row for row
        assert {f for f in files if f.startswith(f"{c}/iw_ch")} == {f"{c}/iw_ch{ch}.parquet" for ch in ghosts}
        assert r["overrides"]["Tracking_1C.cn0_smoother_alpha"] == "0.002"
        sizes[c] = {"receive_s": r["receive_s"], "bytes": sum((udir / f).stat().st_size for f in files
                                                             if f.startswith(c + "/"))}  # fmt: skip
    assert rec["injection"]["clip_count"] == 0
    assert not list((e3.e2.SHM_ROOT).glob(f"**/{UNIT}.bin")), "the twin's bytes outlived the unit"
    out = os.environ.get("GNSSAUDIT_E3_SMOKE_RECORD")
    if out:
        Path(out).write_text(json.dumps({"unit_wall_s": rec["wall_s"], "inject_s": rec["injection"]["inject_s"],
                                         "receives": sizes}, indent=1) + "\n")  # fmt: skip
