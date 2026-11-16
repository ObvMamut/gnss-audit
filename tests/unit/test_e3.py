"""E3's runner without Docker: the held-out guard, the root guard, the six receiver configurations (three loops, two
C/N0 smoother alphas) and their loop constants, one injection received under every configuration, the confirmatory
start's design check on a local branch, and what a receive keeps. Every repository and run directory is synthetic,
under pytest's temporary folder; a guard refuses /srv/gnss, segment B paths and anything outside the test's folder and
the repository."""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from gnssaudit.experiments import REGISTRY, e2, e3, e4
from gnssaudit.experiments.twin import Twin
from gnssaudit.inject import Disturbance
from gnssaudit.sdr.run import RunArtifacts
from tests import helpers
from tests.helpers import git

REPO = Path(__file__).resolve().parents[2]
DEV: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E3-dev.yaml").read_text())
MANIFEST: dict[str, Any] = yaml.safe_load((REPO / e4.MANIFEST_FILE).read_text())
SEGMENT_B = "fgi-jt2023-JT23_16.1.1_L1_E1-clean"  # an interval of the held-out recording (registry/intervals.yaml)
only_synthetic_paths = helpers.only_synthetic_paths  # the fixture, registered in this module by name


def confirmatory(**over: Any) -> dict[str, Any]:
    """E3-dev's spec made a confirmatory E3 spec (a root no committed spec holds, a design branch)."""
    return {**copy.deepcopy(DEV), "id": "E3", "config_set": "E3", "confirmatory": True, "seed": 20991231,
            "design_ref": "p4", **over}  # fmt: skip


# ------------------------------------------------------------------------------------------------ held out
def test_refuses_segment_b_even_past_the_freeze(monkeypatch: pytest.MonkeyPatch) -> None:
    """E4's start rule lets segment B through once the freeze exists (d20_exists); E3's guard has no such escape."""
    monkeypatch.setattr(e4, "d20_exists", lambda *_a, **_k: True)
    spec = {**DEV, "segments": {"A": {**DEV["segments"]["A"], "interval": SEGMENT_B}}}
    with pytest.raises(e4.HeldOut, match="held-out recording"):
        e3.refuse_heldout(spec)
    e3.refuse_heldout(DEV)  # segment A passes


def test_refuses_pulsed_and_config_set_b() -> None:
    with pytest.raises(e4.HeldOut, match="pulsed"):
        e3.refuse_heldout({**DEV, "families": {**DEV["families"], "pc": {"kind": "pulsed_cw", "f_hz": 1.0}}})
    for cs in ("B", "A", "dev", None):
        with pytest.raises(e4.HeldOut, match="configuration set"):
            e3.refuse_heldout({**DEV, "config_set": cs})


def test_e3_never_opens_a_held_out_path() -> None:
    """No E3 spec names a held-out path, and E3's checks read none (the module's open() guard would fail the test)."""
    # a wildcard path is matched by its whole prefix; a file path also by its name (the recording's file name)
    marks = [str(p).split("*")[0] if "*" in str(p) else str(p) for p in MANIFEST["held_out_paths"]]
    marks += [Path(str(p)).name for p in MANIFEST["held_out_paths"] if "*" not in str(p)]
    for path in sorted((REPO / "experiments").glob("E3*.yaml")):
        text = path.read_text()
        assert not [m for m in marks if m in text], path.name
    e3.refuse_heldout(DEV)
    e3.check_spec(DEV)
    assert len(e3.receive_configs(DEV)) == 7


# ---------------------------------------------------------------------------------------------- seeds
def test_a_root_used_by_another_spec_is_refused() -> None:
    committed = {int(yaml.safe_load(p.read_text())["seed"]) for p in (REPO / "experiments").glob("*.yaml")
                 if "seed" in yaml.safe_load(p.read_text()) and not p.name.startswith("E3")}  # fmt: skip
    for root in {20261029, 20261104, 20261106} | committed:
        with pytest.raises(ValueError, match="root"):
            e3.check_spec(confirmatory(seed=root))
    e3.check_spec(confirmatory())
    with pytest.raises(ValueError, match="own root"):
        e3.check_spec({**DEV, "seed": 20991231})


# ------------------------------------------------------------------------------------ configurations
def test_six_configurations_and_the_anchor() -> None:
    six = {"configurations": {"loops": ["bn15-t1", "bn15-t20", "bn5-t20"], "alphas": [0.002, 0.05]}}
    names = [(c.name, c.cell.name, c.alpha) for c in e3.receive_configs(six)]
    assert names == [("bn15-t1-a0.002", "bn15-t1", 0.002), ("bn15-t1-a0.05", "bn15-t1", 0.05),
                     ("bn15-t20-a0.002", "bn15-t20", 0.002), ("bn15-t20-a0.05", "bn15-t20", 0.05),
                     ("bn5-t20-a0.002", "bn5-t20", 0.002), ("bn5-t20-a0.05", "bn5-t20", 0.05)]  # fmt: skip
    anchored = e3.receive_configs({"configurations": {**six["configurations"], "anchor": True}})
    assert anchored[-1].name == "default-a0.002" and len(anchored) == 7
    with pytest.raises(ValueError, match="dropped on C/A"):
        e3.receive_configs({"configurations": {"loops": ["bn5-t1"], "alphas": [0.002]}})
    with pytest.raises(ValueError, match="six configurations"):
        e3.check_spec(confirmatory(configurations={"loops": ["bn15-t1"], "alphas": [0.002, 0.05]}))


def test_each_configuration_carries_its_own_loop_constants() -> None:
    """B_n,eff (Hz, to two decimals) from the configured bandwidth and T; alpha is written into the receiver's keys."""
    want = {"bn15-t1": (15.00, 1e-3), "bn15-t20": (15.01, 0.02), "bn5-t20": (5.00, 0.02), "default": (30.26, 1e-3)}
    for c in e3.receive_configs(DEV):
        bn, t = want[c.cell.name]
        assert c.t_s == t and abs(c.bn_eff_hz - bn) <= 0.011, (c.name, c.bn_eff_hz)
        assert c.overrides("1C")["Tracking_1C.cn0_smoother_alpha"] == f"{c.alpha:g}"
        assert {k: v for k, v in c.overrides("1C").items() if "alpha" not in k} == c.cell.overrides
    t20 = next(c for c in e3.receive_configs(DEV) if c.cell.name == "bn15-t20")
    assert t20.overrides("1C")["Tracking_1C.extend_correlation_symbols"] == "20"


# ------------------------------------------------------------------------------------ one injection
@dataclass(frozen=True)
class Clock:
    fs_native_hz: float
    sample_start: int
    decim: int
    delay: float


def test_one_injection_feeds_every_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fake injector and receiver: the twin's bytes are received once per configuration, then deleted."""
    calls: dict[str, list[Any]] = {"inject": [], "receive": [], "lost": []}
    shm = tmp_path / "shm"
    shm.mkdir()

    def fake_inject(name: str, *_a: Any, **_k: Any) -> tuple[Any, Any]:
        calls["inject"].append(name)
        path = shm / f"{name}.bin"
        path.write_bytes(b"\0" * 16)
        rep = SimpleNamespace(output_sha256="x", clip_count=0, achieved_db_hz={}, timings_s={"total": 1.0})
        return SimpleNamespace(path=path), rep

    def fake_receive(name: str, src: Any, _ch: Any, work: Path, _to: float, rx: Any, **kw: Any) -> Twin:
        assert src.path.exists(), "a receive after the twin's bytes were deleted"
        calls["receive"].append((name, rx.overrides.get("Tracking_1C.cn0_smoother_alpha"), kw["t_int_s"]))
        (work / name).mkdir(parents=True, exist_ok=True)
        art = RunArtifacts(work / name, "sha", work / name / "gnss-sdr.log", 0, {}, None, 1.0)
        return Twin(name, None, art, {}, None)

    def fake_truth(*_a: Any, **_k: Any) -> tuple[list[str], dict[Any, Any], dict[Any, Any], dict[str, Any]]:
        return [], {1: "truth"}, {}, {"lost_ghost_s": {1: None}, "truth": {}, "fit_set": {}}

    def fake_lost(truth: Any, onset: float, end: float, *, t_int_s: float) -> float:
        calls["lost"].append((truth, t_int_s))
        return 0.5

    monkeypatch.setattr(e3, "inject_twin", fake_inject)
    monkeypatch.setattr(e3, "receive", fake_receive)
    monkeypatch.setattr(e3, "require_free", lambda *_a, **_k: None)
    monkeypatch.setattr(e4, "_truth", fake_truth)
    monkeypatch.setattr(e4, "lost_truth_s", fake_lost)
    monkeypatch.setattr(e2, "SHM_ROOT", shm)
    monkeypatch.setattr(e2.SHM_BUDGET, "hold", lambda *_a, **_k: open(os.devnull))  # noqa: SIM115
    src = SimpleNamespace(sample_start=0, sample_end=30_690, fs_hz=30.69e6, path=tmp_path / "rec.iq")
    ghosts = [Disturbance("ghost", {"prn": 32, "doppler_hz": 1510.0, "doppler_rate_hzps": 0.0, "chip0": 17.3}, 0.0,
                          0.0, 45.0, 1),
              Disturbance("ghost", {"prn": 31, "doppler_hz": -2440.0, "doppler_rate_hzps": 0.0, "chip0": 118.3}, 0.0,
                          0.0, 45.0, 2)]  # fmt: skip
    seg = e2.Segment("A", src, Clock(30.69e6, 0, 4, 64.0), 1.0, 0.0, 1.0, 1.0,  # type: ignore[arg-type]
                     {0: ("G", "1C", 5), 1: ("G", "1C", 32), 2: ("G", "1C", 31)}, [1, 2], ghosts, 1.0, 0.0,
                     {5: 0.0, 32: 1510.0, 31: -2440.0})  # fmt: skip
    run = tmp_path / "run"
    run.mkdir()
    ctx = e3.Context(DEV, run, tmp_path / "work", "describe", None, {"A": seg}, {}, {}, {},
                     configs=e3.receive_configs(DEV))  # fmt: skip
    (tmp_path / "work").mkdir()
    units = e3.plan_e3(DEV, seg)
    assert len(units) == 18 and len({u.seed for u in units}) == 18
    u = units[0]
    e3.run_unit(ctx, u)
    assert calls["inject"] == [u.name]
    assert [n for n, _, _ in calls["receive"]] == [f"{u.name}@{c.name}" for c in ctx.configs]
    assert [(a, t) for _, a, t in calls["receive"]] == [(f"{c.alpha:g}", c.t_s) for c in ctx.configs]
    assert not (shm / f"{u.name}.bin").exists(), "the twin's bytes outlived its last receive"
    rec = json.loads((run / "units" / u.name / "unit.json").read_text())
    assert list(rec["receives"]) == [c.name for c in ctx.configs] and rec["label"] == e4.LABEL
    assert calls["lost"] == [("truth", c.t_s) for c in ctx.configs]  # truth lost at each configuration's own T
    assert all(r["lost_ghost_s"] == {"1": 0.5} for r in rec["receives"].values())
    assert (run / "units" / u.name / "done.json").exists()
    e3.run_unit(ctx, u)  # a resume keeps the unit
    assert calls["inject"] == [u.name]


# ------------------------------------------------------------------------------------ the confirmatory start
def test_confirmatory_start_needs_a_pushed_design(tmp_path: Path) -> None:
    """Each design file must be on the local design branch, committed before the run's start."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "p4")
    for rel in e3.PREREGISTERED_E3.values():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"{rel}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "design", date="2026-11-20T10:00:00+00:00")
    run = tmp_path / "run"
    run.mkdir()
    started = {"git_describe": "x", "started_utc": "2026-11-21T10:00:00+00:00", "confirmatory": True}
    (run / "started.json").write_text(json.dumps(started))
    rec = e3.check_design(run, confirmatory(), repo=repo)
    assert set(rec) == set(e3.PREREGISTERED_E3)
    with pytest.raises(e4.PreregistrationError, match="local branch"):
        git(repo, "branch", "elsewhere", "HEAD~0")
        git(repo, "switch", "-q", "--orphan", "empty")
        git(repo, "commit", "-q", "--allow-empty", "-m", "nothing", date="2026-11-20T11:00:00+00:00")
        git(repo, "switch", "-q", "p4")
        e3.check_design(run, confirmatory(design_ref="empty"), repo=repo)
    late = tmp_path / "late"
    late.mkdir()
    (late / "started.json").write_text(json.dumps({**started, "started_utc": "2026-11-19T10:00:00+00:00"}))
    with pytest.raises(e4.PreregistrationError, match="not before the run's start"):
        e3.check_design(late, confirmatory(), repo=repo)


def test_dev_run_is_never_confirmatory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="never confirmatory"):
        e3.check_spec({**DEV, "confirmatory": True})
    run = tmp_path / "run"
    run.mkdir()
    (run / "started.json").write_text(json.dumps({"git_describe": "x", "started_utc": "2026-11-21T10:00:00+00:00",
                                                  "confirmatory": True}))  # fmt: skip
    with pytest.raises(ValueError, match="never confirmatory"):
        e3.run_e3(copy.deepcopy(DEV), run)
    assert REGISTRY["E3"] is e3.run_e3 and REGISTRY["E3-dev"] is e3.run_e3


# ------------------------------------------------------------------------------------ what a receive keeps
def _track(ch: int, prn: int, t: Any) -> Any:
    import numpy as np
    import pyarrow as pa

    n = len(t)
    cols: dict[str, Any] = {c: np.zeros(n) for c in e4.IW_GHOST_COLUMNS}
    cols |= {"channel": np.full(n, ch, np.int32), "sys": ["G"] * n, "prn": np.full(n, prn, np.int16),
             "signal": ["1C"] * n, "sample_count": np.arange(n, dtype=np.uint64), "t_rx_s": np.asarray(t)}  # fmt: skip
    return pa.table(cols)


def test_a_receive_keeps_the_ghosts_from_five_seconds_before_onset_row_for_row_with_their_truth(tmp_path: Path) -> None:
    """The real channels' files are not kept; the ghosts' truth was computed on the whole track, then cut."""
    import numpy as np
    import pyarrow.parquet as pq

    t = 10.0 + 0.001 * np.arange(110_000)  # 10 s to 120 s at 1 ms
    tracks = {0: _track(0, 5, t), 7: _track(7, 32, t), 8: _track(8, 31, t)}
    tfiles = []
    for ch in (7, 8):
        tab = tracks[ch].select(["prn", "t_rx_s"]).append_column("e_cyc", [np.arange(t.size, dtype=float)])
        tfiles.append(e2._write(tmp_path, f"ghost_truth_ch{ch}.parquet", tab))
    onset = 65.0
    files = e3.keep_ghosts(tmp_path, tracks, [7, 8], tfiles, onset - e3.KEEP_BEFORE_ONSET_S)
    assert files == ["iw_ch7.parquet", "iw_ch8.parquet", "ghost_truth_ch7.parquet", "ghost_truth_ch8.parquet"]
    assert not (tmp_path / "iw_ch0.parquet").exists()
    for ch in (7, 8):
        iw = pq.read_table(tmp_path / f"iw_ch{ch}.parquet")
        tr = pq.read_table(tmp_path / f"ghost_truth_ch{ch}.parquet")
        assert tuple(iw.column_names) == e4.IW_GHOST_COLUMNS
        assert iw.num_rows == tr.num_rows == int(np.sum(t >= onset - 5.0))
        assert tr.column("t_rx_s").to_numpy().min() >= onset - 5.0
        assert iw.column("sample_count").to_numpy()[0] == np.argmax(t >= onset - 5.0)  # the same first record


def test_the_storage_estimate_counts_the_kept_ghost_records_and_the_dumps() -> None:
    """Two ghosts' reduced columns and truth over the seconds kept, at each configuration's record rate; the dumps."""
    src = SimpleNamespace(sample_start=0, sample_end=round(120 * 30.69e6), fs_hz=30.69e6)
    seg = SimpleNamespace(source=src, channels={i: None for i in range(9)}, ghost_ch=[7, 8])
    k = e4.KEPT_B_PER_RECORD
    for cfg in e3.receive_configs(DEV):
        kept, dumps = e3.receive_bytes(seg, cfg, 55.0)  # type: ignore[arg-type]
        records = round((120.0 - 50.0) / cfg.t_s)
        assert kept == pytest.approx(records * 2 * (k["iw_ghost"] + k["truth"]), rel=1e-3)
        assert dumps == 120_000 * 9 * e4.DUMP_B_PER_RECORD * e3.DUMP_RUNS_AT_ONCE
