"""E7's runner without Docker: its own configuration sets, roots and pre-registered files, the
four receive configurations (one with GNSS-SDR's stock lock-fail limit), swept-CW families shifted by f_hz, an optional
ghost Doppler rate, each family's lock points and every ghost's distance to the nearest one, the second-receiver
hook, the storage estimate and E7-dev's spec. Every repository and run directory is synthetic, under pytest's
temporary folder; a guard refuses /srv/gnss, segment B paths and anything outside the test's folder and the
repository (E3's tests' guard)."""

from __future__ import annotations

import builtins
import contextlib
import copy
import errno
import inspect
import io
import json
import os
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import yaml

from gnssaudit.experiments import REGISTRY, e2, e3, e4, e7
from gnssaudit.experiments.twin import Twin, receiver_spec
from gnssaudit.inject import Disturbance
from gnssaudit.inject.families import disturbance_seed, ghost_chips_at, ghost_phase_rad, ghost_specs, unit_waveform
from gnssaudit.io.fairdata import StorageGuardError
from gnssaudit.io.schemas import TRACK_STREAM, build
from gnssaudit.sdr import pocket as real_pocket
from gnssaudit.sdr.run import RunArtifacts
from gnssaudit.truth.ghost import ghost_truth
from gnssaudit.truth.rxtime import TwinClock
from review import s50_e3 as s50
from review import s58_e7 as s58

REPO = Path(__file__).resolve().parents[2]
E3_DEV: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E3-dev.yaml").read_text())
HELD_OUT_MARKS = ("JT23_16.1.1_L1_E1.iq", "survey-B", "/units/B-")
SEGMENT_B = "fgi-jt2023-JT23_16.1.1_L1_E1-clean"  # an interval of the held-out recording (registry/intervals.yaml)
CONFIGS = ["bn15-t1-a0.002", "default-a0.002", "bn15-t20-a0.002", "bn15-t1-a0.002-stock"]


@pytest.fixture(scope="module", autouse=True)
def only_synthetic_paths(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """open() refuses /srv/gnss, a segment B path, and any path outside pytest's temporary folder and the repository."""
    allowed = (str(tmp_path_factory.getbasetemp().resolve()), str(REPO.resolve()))

    def check(file: object) -> None:
        if not isinstance(file, (str, bytes, os.PathLike)):
            return
        name = os.path.realpath(os.fsdecode(file))
        inside = name == os.devnull or any(name == a or name.startswith(a + os.sep) for a in allowed)
        if name.startswith("/srv/gnss") or any(m in name for m in HELD_OUT_MARKS) or not inside:
            raise AssertionError(f"a path outside the test's folder and the repository was opened: {name}")

    real_open, real_io_open, real_os_open = builtins.open, io.open, os.open

    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        check(file)
        return real_open(file, *args, **kwargs)

    def guarded_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        check(file)
        return real_io_open(file, *args, **kwargs)

    def guarded_os_open(path: Any, *args: Any, **kwargs: Any) -> int:
        check(path)
        return real_os_open(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(builtins, "open", guarded_open)
        mp.setattr(io, "open", guarded_io_open)
        mp.setattr(os, "open", guarded_os_open)
        yield


def sweep(f_hz: float, **extra: float) -> dict[str, Any]:
    return {"kind": "swept_cw", "span_hz": 1.0e6, "period_s": 1.0e-4, "f_hz": f_hz, **extra}


def dev_spec(**over: Any) -> dict[str, Any]:
    """A small E7-dev spec on E3-dev's receiver, front end, timing and ghosts: two shifted sweeps, two levels."""
    spec = copy.deepcopy(E3_DEV)
    spec.update(id="E7-dev", config_set="E7-dev", seed=e7.DEV_ROOT_E7, configurations=list(CONFIGS),
                levels_db_hz=[60.0, 70.0], clean={"data": 2},
                families={"sweep-1M-0p1ms-f+000": sweep(0.0), "sweep-1M-0p1ms-f-015": sweep(-15.0, offset_s=2.0e-5)},
                blocks={"shift": {"seed_block": 10, "K": 2,
                                  "cells": {"sweep-1M-0p1ms-f+000": [70.0], "sweep-1M-0p1ms-f-015": [70.0]}},
                        "level": {"seed_block": 11, "K": 2, "cells": {"sweep-1M-0p1ms-f+000": [60.0]}}})  # fmt: skip
    spec.update(over)
    return spec


def confirmatory(**over: Any) -> dict[str, Any]:
    return dev_spec(**{"id": "E7", "config_set": "E7", "confirmatory": True, "seed": e7.ROOT_E7, "design_ref": "p7",
                       **over})  # fmt: skip


def git(repo: Path, *args: str, when: str | None = None) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}  # fmt: skip
    if when is not None:
        env |= {"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=True).stdout.strip()


# ------------------------------------------------------------------------------------- sets, guard, roots
def test_e7_and_its_development_twin_are_registered_on_e7s_runner() -> None:
    assert REGISTRY["E7"] is e7.run_e7 and REGISTRY["E7-dev"] is e7.run_e7
    assert e7.CONFIG_SETS == ("E7", "E7-dev") and e7.DEV_SET == "E7-dev"


def test_the_guard_refuses_segment_b_pulsed_families_and_every_other_configuration_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Segment B is refused whether or not D-20 exists, with no escape; so are pulsed families and any configuration
    set but E7's two (E3's included)."""
    monkeypatch.setattr(e4, "d20_exists", lambda *_a, **_k: True)
    spec = dev_spec()
    e7.refuse_heldout(spec)
    with pytest.raises(e4.HeldOut, match="held-out recording"):
        e7.refuse_heldout({**spec, "segments": {"A": {**spec["segments"]["A"], "interval": SEGMENT_B}}})
    with pytest.raises(e4.HeldOut, match="pulsed"):
        e7.refuse_heldout({**spec, "families": {**spec["families"], "pc": {"kind": "pulsed_cw", "f_hz": 1.0}}})
    for cs in ("E3", "E3-dev", "B", "A", "dev", None):
        with pytest.raises(e4.HeldOut, match="configuration set"):
            e7.refuse_heldout({**spec, "config_set": cs})


def test_each_set_draws_from_its_own_root() -> None:
    assert (e7.DEV_ROOT_E7, e7.ROOT_E7) == (20261115, 20261116)
    e7.check_spec(dev_spec())
    e7.check_spec(confirmatory())
    with pytest.raises(ValueError, match="own root"):
        e7.check_spec(dev_spec(seed=20991231))
    with pytest.raises(ValueError, match="own root"):
        e7.check_spec(confirmatory(seed=e7.DEV_ROOT_E7))


def test_a_root_another_committed_spec_draws_is_refused(tmp_path: Path) -> None:
    """E3's rule (e3.other_roots): no confirmatory spec draws from a root another committed spec holds."""
    repo = tmp_path / "repo"
    (repo / "experiments").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "p7")
    (repo / "experiments" / "other.yaml").write_text(f"id: other\nseed: {e7.ROOT_E7}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "a rival spec")
    with pytest.raises(ValueError, match="root"):
        e7.check_spec(confirmatory(), repo=repo)
    (repo / "experiments" / "E7.yaml").write_text(f"id: E7\nseed: {e7.ROOT_E7}\n")  # E7's own spec is no rival
    (repo / "experiments" / "other.yaml").write_text("id: other\nseed: 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "only E7 holds its root")
    e7.check_spec(confirmatory(), repo=repo)


def test_a_development_run_is_never_confirmatory() -> None:
    with pytest.raises(ValueError, match="never confirmatory"):
        e7.check_spec(dev_spec(confirmatory=True))
    with pytest.raises(ValueError, match="confirmatory must be"):
        e7.check_spec(dev_spec(confirmatory=None))
    with pytest.raises(ValueError, match="runs as experiment"):
        e7.check_spec(dev_spec(id="E7"))
    with pytest.raises(ValueError, match="design"):
        e7.check_spec({k: v for k, v in confirmatory().items() if k != "design_ref"})


# ------------------------------------------------------------------------------------ configurations
def test_e7s_four_receive_configurations() -> None:
    """The baseline, the anchor, T = 20 ms and the baseline with GNSS-SDR's stock carrier lock-fail limit: each carries
    its loop, alpha, T and B_n,eff as E3's do, and only the stock one sets max_carrier_lock_fail."""
    cfgs = e7.receive_configs(dev_spec())
    assert [c.name for c in cfgs] == CONFIGS == list(e7.E7_CONFIGS)
    assert [(c.cell.name, c.alpha, c.t_s, c.stock_lock) for c in cfgs] == [
        ("bn15-t1", 0.002, 1e-3, False), ("default", 0.002, 1e-3, False), ("bn15-t20", 0.002, 0.02, False),
        ("bn15-t1", 0.002, 1e-3, True)]  # fmt: skip
    base, stock = cfgs[0], cfgs[3]
    assert stock.bn_eff_hz == base.bn_eff_hz and abs(base.bn_eff_hz - 15.0) <= 0.011
    assert "Tracking_1C.max_carrier_lock_fail" not in base.overrides("1C")
    assert stock.overrides("1C") == {**base.overrides("1C"), "Tracking_1C.max_carrier_lock_fail": "5000"}


def test_the_stock_configuration_runs_gnss_sdrs_own_lock_fail_limit_and_keeps_the_fll_pull_in() -> None:
    """receiver_overrides raises the limit to 1000000; the stock configuration sets it back to v0.0.22's default
    (5000, gnss_sdr_flags.cc; `sdr.lock.stock_rule`), the pull-in unchanged."""
    from gnssaudit.sdr.lock import stock_rule

    spec = dev_spec()
    base, stock = (receiver_spec(spec, extra=c.overrides("1C")).overrides for c in e7.receive_configs(spec)[::3])
    assert base["Tracking_1C.max_carrier_lock_fail"] == "1000000"
    assert stock["Tracking_1C.max_carrier_lock_fail"] == str(stock_rule("1C").max_carrier_lock_fail) == "5000"
    assert base["Tracking_1C.enable_fll_pull_in"] == stock["Tracking_1C.enable_fll_pull_in"] == "true"
    assert {k: v for k, v in stock.items() if "max_carrier_lock_fail" not in k} == {
        k: v for k, v in base.items() if "max_carrier_lock_fail" not in k
    }


@pytest.mark.parametrize("bad", [["bn5-t1-a0.002"], ["bn15-t1-a0.0020"], ["bn15-t1"], ["fast-a0.002"],
                                 ["bn15-t1-a0.002", "bn15-t1-a0.002"], ["bn15-t1-a1.5"], []])  # fmt: skip
def test_a_configuration_name_that_is_not_a_known_loop_at_an_alpha_is_refused(bad: list[str]) -> None:
    with pytest.raises(ValueError, match="configuration"):
        e7.receive_configs(dev_spec(configurations=bad))


def test_a_confirmatory_run_receives_every_twin_under_exactly_e7s_configurations() -> None:
    e7.check_spec(confirmatory(configurations=list(reversed(CONFIGS))))  # the order of the receives is the spec's
    for bad in (CONFIGS[:3], [*CONFIGS, "bn5-t20-a0.002"], [*CONFIGS[:3], "bn15-t20-a0.002-stock"]):
        with pytest.raises(ValueError, match="exactly"):
            e7.check_spec(confirmatory(configurations=bad))
    e7.check_spec(dev_spec(configurations=CONFIGS[:1]))  # development data may receive under fewer


# ------------------------------------------------------------------------------------------ levels, families
def test_two_levels_with_one_integer_part_are_refused() -> None:
    """The jammer seed keys on int(level) (e2._cell): 70 and 70.5 dB-Hz would draw the same jammer."""
    with pytest.raises(ValueError, match="integer part"):
        e7.check_spec(dev_spec(levels_db_hz=[60.0, 70.0, 70.5]))


def test_a_swept_family_needs_a_positive_span_and_period_and_finite_shift_and_offset() -> None:
    for bad in ({"span_hz": 0.0}, {"period_s": -1e-4}, {"f_hz": float("nan")}, {"offset_s": float("inf")}):
        fams = {"sweep-1M-0p1ms-f+000": {**sweep(0.0), **bad}, "sweep-1M-0p1ms-f-015": sweep(-15.0)}
        with pytest.raises(ValueError, match="swept"):
            e7.check_spec(dev_spec(families=fams))


# ------------------------------------------------------------------------------------------ lock points
E3_SPEC: dict[str, Any] = yaml.safe_load((REPO / "experiments" / "E3.yaml").read_text())
SURVEY = (1510.0, -2440.0)  # E3's survey A ghosts (E3.yaml, survey_check.reference), E7's too
SHIFTS = (0.0, 10.0, -15.0, -40.0, -90.0, -140.0, -190.0, -240.0, 40.0, 60.0, 90.0, 160.0)  # E7-dev's shift block


def wrap(x: float, step: float = 500.0) -> float:
    """x onto (-step / 2, step / 2]."""
    r = x % step
    return r if r <= step / 2 else r - step


def s54_reading(span: float, period: float, f_hz: float) -> tuple[Any, Any]:
    from review import s54_e3_capture as s54

    d = s54.despread(s54.comb(span, period, f_hz))
    return d, s54.costas_grid(d, 1e-3)


def s54_delta(d: Any, g: float) -> float:
    """s54's distance from ghost g to its nearest lock point, as delta = f_g - lock point (s54's offset, turned)."""
    from review import s54_e3_capture as s54

    lp = s54.lock_point(d, g, 1e-3)
    assert lp is not None
    return -float(lp["offset_hz"])


def test_lock_points_are_s54s_on_every_e3_swept_family() -> None:
    """s54's comb, despread, costas_grid and lock_point (review/s54_e3_capture.py), recomputed in the runner's own code:
    the despread spacing, the 500 Hz grid's offset (none where the lines share no grid) and each ghost's distance to
    its nearest lock point, delta = f_g - lock point, which is s54's offset with its sign turned."""

    fams = [f for f in E3_SPEC["families"].values() if f["kind"] == "swept_cw"]
    assert len(fams) == 6
    gridded = 0
    for f in fams:
        span, period, f_hz = float(f["span_hz"]), float(f["period_s"]), float(f.get("f_hz", 0.0))
        lp = e7.lock_points(span, period, f_hz, SURVEY)
        d, step = s54_reading(span, period, f_hz)
        assert lp.despread_spacing_hz == float(d.spacing)
        if step is None:
            assert (lp.grid_step_hz, lp.grid_offset_hz, lp.delta_hz) == (None, None, (None, None))
            continue
        gridded += 1
        assert (lp.grid_step_hz, lp.grid_offset_hz) == (float(step), float(d.offset % step))
        assert lp.delta_hz == tuple(s54_delta(d, g) for g in SURVEY) == (10.0, 60.0)
    assert gridded == 4  # the 10 ms sweeps' 100 Hz lines share no 500 Hz grid


@pytest.mark.parametrize("f_hz", SHIFTS)
def test_a_shift_of_the_sweeps_centre_moves_every_lock_point_by_it(f_hz: float) -> None:
    """With E3's survey ghosts and the 0.1 ms, 1 MHz sweep at centre f: delta_0 = wrap(10 - f), delta_1 = wrap(60 - f)
    on (-250, 250]. s54 agrees, except where a ghost sits midway between two lock points (|delta| = 250): there s54's
    rounding (half to even) may name the other one, at the same distance."""

    lp = e7.lock_points(1.0e6, 1.0e-4, f_hz, SURVEY)
    assert (lp.despread_spacing_hz, lp.grid_step_hz, lp.grid_offset_hz) == (1000.0, 500.0, f_hz % 500.0)
    assert lp.delta_hz == (wrap(10.0 - f_hz), wrap(60.0 - f_hz))
    d, _ = s54_reading(1.0e6, 1.0e-4, f_hz)
    for g, delta in zip(SURVEY, lp.delta_hz, strict=True):
        theirs = s54_delta(d, g)
        assert delta is not None and (delta == theirs or abs(delta) == abs(theirs) == 250.0)


def test_a_sweep_whose_lines_share_no_500_hz_grid_has_no_lock_points() -> None:
    """The non-commensurate 0.1037 ms period and the 10 MHz, 8.62 us sweep: no common grid. The 1 MHz, 10 us sweep's
    100 kHz lines despread onto 1 kHz, so it has E3's lock points."""
    for span, period in ((1.0e6, 1.037e-4), (1.0e7, 8.62e-6)):
        lp = e7.lock_points(span, period, 0.0, SURVEY)
        d, step = s54_reading(span, period, 0.0)
        assert step is None and lp.despread_spacing_hz == float(d.spacing) < 3.0
        assert (lp.grid_step_hz, lp.grid_offset_hz, lp.delta_hz) == (None, None, (None, None))
    lp = e7.lock_points(1.0e6, 1.0e-5, 0.0, SURVEY)
    assert (lp.despread_spacing_hz, lp.grid_step_hz, lp.delta_hz) == (1000.0, 500.0, (10.0, 60.0))


def test_each_swept_family_of_a_spec_gets_its_lock_points() -> None:
    got = e7.family_lock_points(dev_spec(), SURVEY)
    assert set(got) == {"sweep-1M-0p1ms-f+000", "sweep-1M-0p1ms-f-015"}
    assert got["sweep-1M-0p1ms-f+000"]["delta_hz"] == [10.0, 60.0]
    assert got["sweep-1M-0p1ms-f-015"] == {"span_hz": 1.0e6, "period_s": 1.0e-4, "f_hz": -15.0, "t_s": 1e-3,
                                           "despread_spacing_hz": 1000.0, "grid_step_hz": 500.0,
                                           "grid_offset_hz": 485.0, "delta_hz": [25.0, 75.0]}  # fmt: skip


# -------------------------------------------------------------------------------------- the ghosts' rate
FS = 30.69e6
CLOCK = TwinClock(fs_native_hz=FS, sample_start=0, decim=4, delay=64.0)


def segment(spec: dict[str, Any], seconds: float = 60.0) -> e2.Segment:
    """A segment as E2's survey returns it (`e2._segment_survey`: the reference ghosts at rate 0, chip0 17.3 + 101 i,
    seeds on configuration 0), one real channel, on a source that is never read."""
    root = int(spec["seed"])
    ghosts = [Disturbance("ghost", {"prn": float(p), "doppler_hz": float(d), "doppler_rate_hzps": 0.0,
                                    "chip0": 17.3 + 101.0 * i}, 0.0, 0.0, float(spec["ghosts"]["cn0_db_hz"]),
                          disturbance_seed(root, 0, 0, i))
              for i, (p, d) in enumerate(spec["survey_check"]["reference"]["A"]["ghosts"])]  # fmt: skip
    src = SimpleNamespace(sample_start=0, sample_end=round(seconds * FS), fs_hz=FS, path=Path("/nonexistent/rec.iq"))
    return e2.Segment("A", src, CLOCK, 1.0, 0.0, 1.0, 1.0,  # type: ignore[arg-type]
                      {0: ("G", "1C", 5), 1: ("G", "1C", 32), 2: ("G", "1C", 31)}, [1, 2], ghosts, 1.0, 0.0,
                      {5: 0.0, 32: 1510.0, 31: -2440.0})  # fmt: skip


def rated(rates: list[float]) -> dict[str, Any]:
    spec = dev_spec()
    return dev_spec(ghosts={**spec["ghosts"], "doppler_rate_hzps": rates})


def test_without_a_rate_the_segment_is_e2s_own() -> None:
    """The default leaves E2's survey segment as it is, so E2, E3 and E4 (which never call with_rates) and E7 at rate
    0 inject the same ghosts; explicit zeros give an equal segment."""
    seg = segment(dev_spec())
    assert e7.with_rates(dev_spec(), seg) is seg
    assert e7.with_rates(rated([0.0, 0.0]), seg) == seg


def test_a_rate_reaches_the_injected_ghost_its_truth_spec_and_the_warm_up_check() -> None:
    spec = rated([0.5, -1.25])
    e7.check_spec(spec)
    seg = e7.with_rates(spec, segment(spec))
    u = next(u for u in e3.plan_e3(spec, seg) if u.family is not None)
    gs = ghost_specs(e4.disturbances(spec, seg, u))
    assert [(g.prn, g.doppler_hz, g.doppler_rate_hzps) for g in gs] == [(32, 1510.0, 0.5), (31, -2440.0, -1.25)]
    assert [g.code_offset_chips for g in gs] == list(u.code_offsets_chips)
    # the warm-up check expects each ghost at its Doppler at the end of the warm-up (30 s); the real one unchanged
    assert seg.expected_doppler_hz == {5: 0.0, 32: 1510.0 + 0.5 * 30.0, 31: -2440.0 - 1.25 * 30.0}
    for bad in ([0.5], [0.5, float("nan")], [0.5, "fast"]):
        with pytest.raises(ValueError, match="doppler_rate_hzps"):
            e7.check_spec(rated(bad))  # type: ignore[arg-type]


def test_ghost_truth_reads_the_carrier_the_injector_drew_rate_included() -> None:
    """The injector draws a ghost as `unit_waveform` of its disturbance (bits x code x carrier); the truth's carrier
    (`ghost_phase_rad` of the GhostSpec e4._truth builds, `ghost_specs`) is that carrier at every sample, so the ratio
    is the real +-1 of bits x code. Without the rate the truth's carrier is off by rate t Hz (50 and -125 Hz at 100 s:
    the squared ratio, free of the +-1, turns at twice that)."""
    spec = rated([0.5, -1.25])
    seg = e7.with_rates(spec, segment(spec))
    u = next(u for u in e3.plan_e3(spec, seg) if u.family is not None)
    ds = [d for d in e4.disturbances(spec, seg, u) if d.kind == "ghost"]
    idx = np.arange(round(100.0 * FS), round(100.0 * FS) + 8192, dtype=np.int64)
    for d, g in zip(ds, ghost_specs(ds), strict=True):
        drawn = unit_waveform(d, int(idx[0]), idx.size, FS)
        ratio = drawn * np.exp(-1j * ghost_phase_rad(g, idx, FS))
        assert np.max(np.abs(ratio.imag)) < 1e-6 and np.allclose(np.abs(ratio.real), 1.0, atol=1e-6)
        flat = drawn * np.exp(-1j * ghost_phase_rad(replace(g, doppler_rate_hzps=0.0), idx, FS))
        turn = np.angle(flat[1:] ** 2 * np.conj(flat[:-1] ** 2))
        assert float(np.mean(turn)) * FS / (4 * np.pi) == pytest.approx(g.doppler_rate_hzps * 100.0, rel=1e-3)


def test_ghost_truth_on_a_synthetic_ghost_with_a_rate() -> None:
    """A perfect track of ghost 0 at 0.5 Hz/s reads zero error under its own truth; a truth that dropped the rate would
    read 0.5 f_dot t^2 cycles, the error growing as the square of time."""
    spec = rated([0.5, -1.25])
    seg = e7.with_rates(spec, segment(spec))
    u = next(u for u in e3.plan_e3(spec, seg) if u.family is not None)
    g = ghost_specs(e4.disturbances(spec, seg, u))[0]
    clock = TwinClock.identity(4.0e6)
    stamps = np.arange(4_000, int(60 * 4.0e6), 4_000, dtype=np.uint64)
    acc = -(ghost_phase_rad(g, stamps.astype(np.int64), 4.0e6) + 2 * np.pi * 0.3)
    n = stamps.size
    cols: dict[str, Any] = dict.fromkeys(TRACK_STREAM.names)
    cols |= {"run_id": ["r"] * n, "channel": np.zeros(n), "sys": ["G"] * n, "prn": np.full(n, 32),
             "signal": ["1C"] * n, "k": np.arange(n), "sample_count": stamps, "t_rx_s": stamps / 4.0e6,
             "acc_phase_rad": acc, "acc_phase_rad_f32": None, "t_int_s": np.full(n, 1e-3)}  # fmt: skip
    track = build(TRACK_STREAM, cols, n)
    own = ghost_truth(track, g, clock=clock, converge_s=5.0, truth_id="g")
    valid = own.column("valid").to_numpy()
    assert valid.sum() > 50_000 and np.max(np.abs(own.column("e_cyc").to_numpy()[valid])) < 1e-6
    flat = ghost_truth(track, replace(g, doppler_rate_hzps=0.0), clock=clock, converge_s=5.0, truth_id="g")
    e, t = flat.column("e_cyc").to_numpy(), stamps / 4.0e6
    t20 = int(np.flatnonzero(t > 20.0)[0])
    assert e[-1] - e[t20] == pytest.approx(0.25 * (t[-1] ** 2 - t[t20] ** 2), rel=1e-6)


# ------------------------------------------------------------------------------------------- one unit
FS_OUT = FS / 4  # the twin's rate: 30.69 MHz decimated by 4
SECOND = {"kind": "pocketsdr", "pll_bw_hz": 15.0, "configs": ["bn15-t1-a0.002"]}


def records(ch: int, prn: int, t0: float, t1: float, *, drop: tuple[float, float] | None = None,
            prns: dict[float, int] | None = None) -> pa.Table:  # fmt: skip
    """A ghost channel's reduced columns every 1 ms on [t0, t1) of recording time, none in `drop` (a loss of lock and
    a re-acquisition); from each time in `prns` on, that PRN."""
    t = 1e-3 * np.arange(round(t0 * 1e3), round(t1 * 1e3))
    if drop is not None:
        t = t[(t < drop[0]) | (t >= drop[1])]
    stamps = np.rint((t * FS + CLOCK.delay) / CLOCK.decim).astype(np.uint64)
    p = np.full(t.size, prn, np.int16)
    for at, other in (prns or {}).items():
        p[t >= at] = other
    n = t.size
    cols: dict[str, Any] = {c: np.zeros(n) for c in e4.IW_GHOST_COLUMNS}
    cols |= {"channel": np.full(n, ch, np.int32), "sys": ["G"] * n, "prn": p, "signal": ["1C"] * n,
             "sample_count": stamps, "t_rx_s": CLOCK.file_time(stamps), "lock_test": np.full(n, 0.9),
             "cn0_dbhz": np.full(n, 45.0)}  # fmt: skip
    return pa.table(cols)


def test_a_tracks_episodes_record_each_loss_of_lock_and_what_is_reacquired() -> None:
    """A gap in the records is a loss of lock and a re-acquisition, a change of PRN on the channel too, and records that
    stop more than STOPPED_S before the twin's end are a loss with none."""
    whole = e7.episodes(records(1, 32, 50.0, 60.0), CLOCK, 1e-3, 60.0)
    assert (whole["drops"], whole["reacquisitions"], whole["stopped_s"]) == (0, 0, None)
    assert whole["episodes"] == [{"prn": 32, "start_s": pytest.approx(50.0, abs=1e-6),
                                  "end_s": pytest.approx(59.999, abs=1e-6), "records": 10_000}]  # fmt: skip
    gap = e7.episodes(records(1, 32, 50.0, 60.0, drop=(56.0, 56.2), prns={58.0: 7}), CLOCK, 1e-3, 60.0)
    assert (gap["drops"], gap["reacquisitions"], gap["prns"]) == (2, 2, [7, 32])
    assert [(e["prn"], round(e["start_s"], 3)) for e in gap["episodes"]] == [(32, 50.0), (32, 56.2), (7, 58.0)]
    stopped = e7.episodes(records(2, 31, 50.0, 57.0), CLOCK, 1e-3, 60.0)
    assert (stopped["drops"], stopped["reacquisitions"]) == (1, 0)
    assert stopped["stopped_s"] == pytest.approx(56.999, abs=1e-6)
    assert e7.episodes(records(2, 31, 50.0, 50.0), CLOCK, 1e-3, 60.0)["drops"] is None  # no record: nothing to read


def unit_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """E7's unit runner on a fake injector and receiver: the stock configuration loses ghost 0 at 56 s and re-acquires
    it at 56.2 s, and loses ghost 1 at 57 s for good; every other configuration tracks both to the end (60 s)."""
    calls: dict[str, Any] = {"inject": [], "receive": []}
    shm = tmp_path / "shm"
    shm.mkdir(parents=True)

    def fake_inject(name: str, *_a: Any, **_k: Any) -> tuple[Any, Any]:
        calls["inject"].append(name)
        path = shm / f"{name}.bin"
        path.write_bytes(b"\0" * 16)
        rep = SimpleNamespace(output_sha256="x", clip_count=0, achieved_db_hz={}, timings_s={"total": 1.0})
        return SimpleNamespace(path=path, item_type="ishort", fs_hz=FS_OUT), rep

    def fake_receive(name: str, src: Any, _ch: Any, work: Path, _to: float, rx: Any, **_k: Any) -> Twin:
        assert src.path.exists(), "a receive after the twin's bytes were deleted"
        stock = rx.overrides["Tracking_1C.max_carrier_lock_fail"] == "5000"
        calls["receive"].append((name, stock))
        (work / name).mkdir(parents=True, exist_ok=True)
        art = RunArtifacts(work / name, "sha", work / name / "gnss-sdr.log", 0, {}, None, 1.0)
        tracks = {0: records(0, 5, 40.0, 60.0), 1: records(1, 32, 40.0, 60.0, drop=(56.0, 56.2) if stock else None),
                  2: records(2, 31, 40.0, 57.0 if stock else 60.0)}  # fmt: skip
        return Twin(name, None, art, tracks, None)

    def fake_truth(*_a: Any, **_k: Any) -> tuple[list[str], dict[Any, Any], dict[Any, Any], dict[str, Any]]:
        return [], {}, {}, {"lost_ghost_s": {}, "truth": {}, "fit_set": {}}

    monkeypatch.setattr(e7, "inject_twin", fake_inject)
    monkeypatch.setattr(e3, "receive", fake_receive)
    monkeypatch.setattr(e7, "require_free", lambda *_a, **_k: None)
    monkeypatch.setattr(e4, "_truth", fake_truth)
    monkeypatch.setattr(e2.SHM_BUDGET, "hold", lambda *_a, **_k: open(os.devnull))  # noqa: SIM115
    seg = e7.with_rates(spec, segment(spec))
    run, work = tmp_path / "run", tmp_path / "work"
    run.mkdir()
    work.mkdir()
    ctx = e3.Context(spec, run, work, "describe", None, {"A": seg}, {}, {}, {},
                     configs=list(e7.receive_configs(spec)))  # fmt: skip
    return ctx, calls


def jammed(ctx: Any) -> e4.Unit:
    return next(u for u in e3.plan_e3(ctx.spec, ctx.segments["A"]) if u.family is not None)


class FullShm:
    """E2's /dev/shm budget, full for the first `full` checks (another process's twins), then with room."""

    def __init__(self, full: int) -> None:
        self.full, self.calls, self.held = full, 0, 0

    @contextlib.contextmanager
    def hold(self, nbytes: int, path: Path) -> Any:
        self.calls += 1
        if self.calls <= self.full:
            raise StorageGuardError(f"/dev/shm: writing {nbytes / 1e9:.1f} GB would leave 0.9 GB free")
        self.held += 1
        try:
            yield
        finally:
            self.held -= 1


def test_a_twin_waits_for_room_on_dev_shm_and_the_wait_is_recorded(tmp_path: Path) -> None:
    """/dev/shm is shared with other processes (the E7-dev run of 14 Nov 2026 stopped on the guard while another
    session's tests held twins there): a unit waits for room, polling, instead of stopping the run."""
    budget, t, slept = FullShm(full=3), [0.0], []

    def sleep(s: float) -> None:
        slept.append(s)
        t[0] += s

    with e7.hold_shm(10, tmp_path / "x.bin", budget=budget, wait_s=600.0, poll_s=30.0, sleep=sleep,
                     now=lambda: t[0]) as wait:  # fmt: skip
        assert budget.held == 1
    assert budget.held == 0 and slept == [30.0, 30.0, 30.0] and wait.seconds == 90.0


def test_the_storage_guard_stands_once_the_wait_runs_out(tmp_path: Path) -> None:
    budget, t = FullShm(full=100), [0.0]

    def sleep(s: float) -> None:
        t[0] += s

    with (
        pytest.raises(StorageGuardError, match="/dev/shm"),
        e7.hold_shm(10, tmp_path / "x.bin", budget=budget, wait_s=100.0, poll_s=30.0, sleep=sleep, now=lambda: t[0]),
    ):
        pass
    assert budget.calls == 5 and t[0] == 120.0  # checks at 0, 30, 60, 90 and 120 s; the last, past 100 s, stands


def test_a_unit_records_its_wait_for_dev_shm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _ = unit_context(tmp_path, monkeypatch, dev_spec())
    budget = FullShm(full=2)
    monkeypatch.setattr(e2, "SHM_BUDGET", budget)
    monkeypatch.setattr(e7.time, "sleep", lambda _s: None)
    u = jammed(ctx)
    e7.run_unit(ctx, u)
    rec = json.loads((ctx.unit_dir(u.name) / "unit.json").read_text())
    assert budget.calls == 3 and rec["shm_wait_s"] >= 0.0 and budget.held == 0


def test_one_injection_feeds_every_configuration_and_a_stock_drop_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, calls = unit_context(tmp_path, monkeypatch, dev_spec())
    u = jammed(ctx)
    e7.run_unit(ctx, u)
    assert calls["inject"] == [u.name]
    assert calls["receive"] == [(f"{u.name}@{c}", c.endswith("-stock")) for c in CONFIGS]
    assert not (tmp_path / "shm" / f"{u.name}.bin").exists(), "the twin's bytes outlived its last receive"
    udir = ctx.unit_dir(u.name)
    rec = json.loads((udir / "unit.json").read_text())
    assert rec["configurations"] == CONFIGS and sorted(rec["receives"]) == sorted(CONFIGS)  # the keys come sorted
    assert rec["label"] == e7.LABEL and rec["second_receiver"] is None
    stock = rec["receives"]["bn15-t1-a0.002-stock"]
    assert stock["overrides"]["Tracking_1C.max_carrier_lock_fail"] == "5000"
    assert stock["tracking"]["from_s"] == 50.0  # the kept records, from 5 s before onset
    assert (stock["tracking"]["1"]["drops"], stock["tracking"]["1"]["reacquisitions"]) == (1, 1)
    assert stock["tracking"]["2"]["drops"] == 1 and stock["tracking"]["2"]["stopped_s"] == pytest.approx(56.999)
    base = rec["receives"]["bn15-t1-a0.002"]["tracking"]
    assert base["1"]["drops"] == base["2"]["drops"] == 0
    assert (udir / "done.json").exists()
    e7.run_unit(ctx, u)  # a resume keeps the unit, though unit.json lists its receives in sorted order
    assert calls["inject"] == [u.name]
    with pytest.raises(RuntimeError, match="does not record"):
        e7.run_unit(replace(ctx, configs=ctx.configs[::-1]), u)  # another plan's order is not this unit


def fake_pocket(monkeypatch: pytest.MonkeyPatch, *, fail: bool = False) -> list[dict[str, Any]]:
    """gnssaudit.sdr.pocket as a stand-in: track_twin records its call, checks the
    twin is still there and writes one file per ghost."""
    seen: list[dict[str, Any]] = []

    def track_twin(twin_path: Path, **kw: Any) -> dict[str, Any]:
        seen.append({"twin_path": twin_path, "exists": twin_path.exists(), **kw})
        if fail:
            raise RuntimeError("libsdr did not build")
        out = {}
        for i, g in enumerate(kw["ghosts"]):
            (kw["out_dir"] / f"ghost{i}.csv").write_text(f"{g.prn}\n")
            out[str(g.prn)] = kw["out_dir"] / f"ghost{i}.csv"
        return out

    module = types.ModuleType("gnssaudit.sdr.pocket")
    module.track_twin = track_twin  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gnssaudit.sdr.pocket", module)
    return seen


def test_the_second_receiver_reads_the_twin_while_it_exists_with_the_injectors_ghosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = dev_spec(second_receiver=SECOND, ghosts={**dev_spec()["ghosts"], "doppler_rate_hzps": [0.5, -1.25]})
    seen = fake_pocket(monkeypatch)
    ctx, _ = unit_context(tmp_path, monkeypatch, spec)
    u = jammed(ctx)
    e7.run_unit(ctx, u)
    (call,) = seen
    assert call["exists"] and call["twin_path"].name == f"{u.name}.bin"
    t0 = float(CLOCK.file_time(np.zeros(1, dtype=np.int64))[0])  # the twin's first sample, on recording time
    assert (call["fs_hz"], call["sample_format"], call["pll_bw_hz"], call["start_s"]) == (FS_OUT, "ishort", 15.0, t0)
    # the twin's clock, so track_twin streams from the twin's first sample and stamps recording time (without it,
    # the first sample is taken as time 0: the ghosts' code would be given (taps - 1) / 2 native samples off)
    assert call["clock"] == ctx.segments["A"].clock
    real = inspect.signature(real_pocket.track_twin)  # the real one, imported before the stand-in replaces it
    real.bind(call["twin_path"], **{k: v for k, v in call.items() if k not in ("twin_path", "exists")})
    udir = ctx.unit_dir(u.name)
    assert call["out_dir"] == udir / e7.SECOND_RX_DIR
    gs = ghost_specs(e4.disturbances(spec, ctx.segments["A"], u))
    want = [(g.prn, g.doppler_hz + g.doppler_rate_hzps * t0, g.doppler_rate_hzps,
             float(ghost_chips_at(g, np.array([t0]))[0] % 1023.0), t0) for g in gs]  # fmt: skip
    got = [(g.prn, g.doppler_hz, g.doppler_rate_hzps, g.code_phase_chips, g.t0_s) for g in call["ghosts"]]
    assert got == want and [g[2] for g in got] == [0.5, -1.25]
    rec = json.loads((udir / "unit.json").read_text())["second_receiver"]
    assert rec["ok"] is True and rec["error"] is None and rec["beside"] == ["bn15-t1-a0.002"]
    assert rec["files"] == [f"{e7.SECOND_RX_DIR}/ghost0.csv", f"{e7.SECOND_RX_DIR}/ghost1.csv"]
    assert rec["outputs"] == {"32": f"{e7.SECOND_RX_DIR}/ghost0.csv", "31": f"{e7.SECOND_RX_DIR}/ghost1.csv"}
    done = json.loads((udir / "done.json").read_text())["files"]
    assert set(rec["files"]) <= set(done)
    assert not (tmp_path / "shm" / f"{u.name}.bin").exists()


def test_a_second_receiver_failure_is_recorded_and_the_unit_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = fake_pocket(monkeypatch, fail=True)
    ctx, _ = unit_context(tmp_path, monkeypatch, dev_spec(second_receiver=SECOND))
    u = jammed(ctx)
    e7.run_unit(ctx, u)
    assert len(seen) == 1
    udir = ctx.unit_dir(u.name)
    rec = json.loads((udir / "unit.json").read_text())
    assert rec["second_receiver"]["ok"] is False and "libsdr did not build" in rec["second_receiver"]["error"]
    assert rec["configurations"] == CONFIGS and (udir / "done.json").exists()
    assert not (tmp_path / "shm" / f"{u.name}.bin").exists()


@pytest.mark.parametrize("bad", [{**SECOND, "kind": "gnss-sdr"}, {**SECOND, "pll_bw_hz": 0.0},
                                 {**SECOND, "configs": ["bn5-t20-a0.002"]}, {**SECOND, "configs": []}])  # fmt: skip
def test_a_second_receiver_that_cannot_run_as_written_is_refused(bad: dict[str, Any]) -> None:
    e7.check_spec(dev_spec(second_receiver=SECOND))
    with pytest.raises(ValueError, match="second_receiver"):
        e7.check_spec(dev_spec(second_receiver=bad))


def test_the_storage_estimate_counts_the_four_receives_and_the_second_receivers_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E3's per-receive bytes (`e3.receive_bytes`) for each of the four configurations, one receive's dumps at a time,
    and the second receiver's SECOND_RX_B_PER_GHOST per ghost per twin; `pipelines` units' dumps at once."""
    ctx, _ = unit_context(tmp_path, monkeypatch, dev_spec())
    seg = ctx.segments["A"]
    units = e3.plan_e3(ctx.spec, seg)
    sizes = [e3.receive_bytes(seg, c, 55.0) for c in ctx.configs]
    one = sum(k for k, _ in sizes) + max(d for _, d in sizes)
    assert e7.unit_need(ctx, units[0]) == one
    assert e7.storage_need(ctx, units) == len(units) * (one - max(d for _, d in sizes)) + 3 * max(d for _, d in sizes)
    with_second, _ = unit_context(tmp_path / "2", monkeypatch, dev_spec(second_receiver=SECOND))
    assert e7.unit_need(with_second, units[0]) == one + 2 * e7.SECOND_RX_B_PER_GHOST == one + 4_000_000


# ------------------------------------------------------------------------------- the completion clause, the run
PINNED_PATHS = ("review/s58_e7.py", "src/pkg")  # the synthetic design's analysis paths
PINNED_FILES = {"review/s58_e7.py": "x = 1\n", "src/pkg/a b.py": "y = 1\n", "src/pkg/sub/é.py": "z = 1\n"}


def design_repo(tmp_path: Path, spec: dict[str, Any], when: str = "2026-11-20T10:00:00+00:00") -> Path:
    """A repository on the local branch p7 holding E7's design: the rules, E7's spec, the files under PINNED_PATHS
    and the analysis record s58's `--write-analysis` writes for them (`s58.write_analysis`), committed at `when`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "p7")
    files = {e7.PREREGISTERED_E7["rules"]: "rules\n", e7.PREREGISTERED_E7["spec"]: yaml.safe_dump(spec), **PINNED_FILES}
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "design", when=when)
    s58.write_analysis(repo, PINNED_PATHS)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "analysis record", when=when)
    return repo


def started(tmp_path: Path, name: str, when: str, confirmatory: bool = True) -> Path:
    run = tmp_path / name
    run.mkdir()
    (run / "started.json").write_text(json.dumps({"git_describe": "x", "started_utc": when,
                                                  "confirmatory": confirmatory}))  # fmt: skip
    return run


def test_a_confirmatory_start_needs_its_design_committed_before_it_on_the_design_branch(tmp_path: Path) -> None:
    """E3's completion clause (e3.check_design) on E7's three files: the rules, E7's spec and its analysis record,
    each committed strictly before started_utc and on the local branch design_ref; and the run's spec is the committed
    one."""
    assert e7.PREREGISTERED_E7 == {"rules": e4.RULES_DOC, "spec": "experiments/E7.yaml",
                                   "analysis": "registry/e7-analysis.yaml"}  # fmt: skip
    spec = confirmatory()
    repo = design_repo(tmp_path, spec)
    rec = e7.check_design(started(tmp_path, "run", "2026-11-21T10:00:00+00:00"), spec, repo=repo)
    assert set(rec) == set(e7.PREREGISTERED_E7)
    with pytest.raises(e4.PreregistrationError, match="experiments/E7.yaml"):
        e7.check_design(started(tmp_path, "other", "2026-11-21T10:00:00+00:00"), {**spec, "pipelines": 2}, repo=repo)
    with pytest.raises(e4.PreregistrationError, match="not before the run's start"):
        e7.check_design(started(tmp_path, "late", "2026-11-19T10:00:00+00:00"), spec, repo=repo)
    git(repo, "switch", "-q", "--orphan", "empty")
    git(repo, "commit", "-q", "--allow-empty", "-m", "nothing", when="2026-11-20T11:00:00+00:00")
    git(repo, "switch", "-q", "p7")
    with pytest.raises(e4.PreregistrationError, match="local branch"):
        e7.check_design(started(tmp_path, "off", "2026-11-21T10:00:00+00:00"), {**spec, "design_ref": "empty"},
                        repo=repo)  # fmt: skip


def test_a_confirmatory_start_refuses_files_at_head_other_than_those_the_analysis_record_pins(tmp_path: Path) -> None:
    """The analysis record (s58's `--write-analysis`) pins every file under its paths: at the start each must hash at
    HEAD as the record says, none changed, added or removed since; otherwise the start is refused, naming them."""
    spec = confirmatory()
    repo = design_repo(tmp_path, spec)
    after = "2026-11-21T10:00:00+00:00"
    assert set(e7.check_design(started(tmp_path, "run", after), spec, repo=repo)) == set(e7.PREREGISTERED_E7)
    (repo / "src/pkg/a b.py").write_text("y = 2\n")
    (repo / "src/pkg/new.py").write_text("w = 1\n")
    (repo / "review/s58_e7.py").unlink()
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "after the record", when="2026-11-20T11:00:00+00:00")
    with pytest.raises(e4.PreregistrationError, match=r"\['review/s58_e7.py', 'src/pkg/a b.py', 'src/pkg/new.py'\]"):
        e7.check_design(started(tmp_path, "changed", after), spec, repo=repo)


def test_the_runners_pinned_hashes_are_s50s_analysis_files(tmp_path: Path) -> None:
    """The runner cannot import review/ (`gnssaudit run` does not put the repository on sys.path), so it reads the
    record's hashes by s50's definition (`s50.analysis_files`, which s58's record uses), held equal here."""
    repo = design_repo(tmp_path, confirmatory())
    paths = (*PINNED_PATHS, "experiments")
    assert e7.pinned_files(repo, "HEAD", paths) == s50.analysis_files(repo, "HEAD", paths)
    assert "src/pkg/sub/é.py" in e7.pinned_files(repo, "HEAD", paths)


def test_a_development_run_started_as_confirmatory_is_refused(tmp_path: Path) -> None:
    run = started(tmp_path, "run", "2026-11-21T10:00:00+00:00")
    with pytest.raises(ValueError, match="never confirmatory"):
        e7.run_e7(dev_spec(), run)
    with pytest.raises(e4.HeldOut):
        e7.run_e7(dev_spec(config_set="E3-dev"), run)


def test_a_development_run_from_survey_to_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_e7 on the fake injector and receiver, the survey a stand-in: the survey's segment takes the spec's rates,
    every unit runs, and the summary carries E3's aggregation, the lock points, the rates and the second receiver."""
    spec = dev_spec(second_receiver=SECOND, ghosts={**dev_spec()["ghosts"], "doppler_rate_hzps": [0.5, 0.0]})
    fake_pocket(monkeypatch)
    _, calls = unit_context(tmp_path / "fakes", monkeypatch, spec)
    monkeypatch.setattr(e2, "_segment_survey", lambda ctx, key: segment(ctx.spec))
    monkeypatch.setattr(e7, "results_root", lambda: tmp_path / "results")
    monkeypatch.setattr(e2, "SHM_ROOT", tmp_path / "shm-root")
    run = started(tmp_path, "run", "2026-11-21T10:00:00+00:00", confirmatory=False)
    out = e7.run_e7(spec, run)
    units = e3.plan_e3(spec, e7.with_rates(spec, segment(spec)))
    assert sorted(calls["inject"]) == sorted(u.name for u in units) and len(units) == 8
    assert out.counts == {"units": 8, "receives": 32, "second_receives": 8, "gates_failed": 0}
    summary = json.loads((run / "summary.json").read_text())
    assert summary["label"] == e7.LABEL and summary["preregistered"] is None
    assert summary["ghost_rates_hzps"] == [0.5, 0.0]
    assert summary["lock_points"]["A"]["sweep-1M-0p1ms-f-015"]["delta_hz"] == [25.0, 75.0]
    assert summary["second_receiver"] == {"kind": "pocketsdr", "beside": ["bn15-t1-a0.002"], "ok": 8, "failed": {}}
    assert set(summary["configurations"]) == set(CONFIGS)
    assert not (tmp_path / "results" / "E7-dev-work" / "run").exists()


# ------------------------------------------------------------------------------------------- E7-dev's spec
E7_DEV = REPO / "experiments" / "E7-dev.yaml"


def name(f_hz: float) -> str:
    return f"sweep-1M-0p1ms-f{f_hz:+04.0f}"


def test_e7_devs_spec_is_the_pilot_on_e3_devs_receiver_front_end_timing_and_ghosts() -> None:
    spec: dict[str, Any] = yaml.safe_load(E7_DEV.read_text())
    assert (spec["id"], spec["config_set"], spec["confirmatory"], spec["seed"]) == ("E7-dev", "E7-dev", False,
                                                                                    e7.DEV_ROOT_E7)  # fmt: skip
    same = (
        "segments",
        "template",
        "decim",
        "fir_taps",
        "frontend_bw_hz",
        "quant",
        "receiver_patch",
        "max_channels",
        "min_locked_real",
        "rx_attempts",
        "min_cn0_dbhz",
        "survey_channels",
        "warmup_s",
        "pre_window_s",
        "onset_s",
        "ghosts",
        "workers_a",
        "timeout_s",
        "abort_on_gate_failure",
        "receiver_overrides",
        "pipelines",
    )
    assert {k: spec[k] for k in same} == {k: E3_DEV[k] for k in same} and spec["pipelines"] == 3
    assert spec["survey_check"] == E3_SPEC["survey_check"]  # the run's survey must give 1510 and -2440 Hz
    assert spec["configurations"] == CONFIGS and spec["second_receiver"] == SECOND
    assert (spec["code_offsets"], spec["clean"]) == ({"k": 2, "min_sep_chips": 2.0}, {"data": 2})
    assert spec["levels_db_hz"] == [60.0, 65.0, 70.0, 75.0]
    fams, blocks = spec["families"], spec["blocks"]
    assert set(blocks) == {"shift", "level", "geometry", "fast"} and all(b["K"] == 2 for b in blocks.values())
    assert len({b["seed_block"] for b in blocks.values()}) == 4
    assert blocks["shift"]["cells"] == {name(f): [70.0] for f in SHIFTS}
    for f in SHIFTS:
        assert fams[name(f)] == {"kind": "swept_cw", "span_hz": 1.0e6, "period_s": 1.0e-4, "f_hz": f}
    assert blocks["level"]["cells"] == {name(0.0): [60.0, 65.0, 75.0]}
    (geo,) = blocks["geometry"]["cells"]
    assert fams[geo] == {"kind": "swept_cw", "span_hz": 1.0e6, "period_s": 1.037e-4, "f_hz": 0.0}
    assert sorted((fams[f]["span_hz"], fams[f]["period_s"]) for f in blocks["fast"]["cells"]) == [
        (1.0e6, 1.0e-5),
        (1.0e7, 8.62e-6),
    ]
    assert all(v == [70.0] for b in ("geometry", "fast") for v in blocks[b]["cells"].values())
    e7.refuse_heldout(spec)
    e7.check_spec(spec)
    manifest: dict[str, Any] = yaml.safe_load((REPO / e4.MANIFEST_FILE).read_text())
    marks = [str(p).split("*")[0] if "*" in str(p) else str(p) for p in manifest["held_out_paths"]]
    marks += [Path(str(p)).name for p in manifest["held_out_paths"] if "*" not in str(p)]
    assert not [m for m in marks if m in E7_DEV.read_text()]


def test_e7_devs_plan_its_lock_points_and_its_storage() -> None:
    """38 units (2 clean, 24 shift, 6 level, 2 geometry, 4 fast) on distinct jammer draws, 152 GNSS-SDR receives and 38
    second-receiver runs; each shifted ghost at the distance the shift puts it; the storage estimate the run's start
    checks (`storage_need`), on a planning segment that reads no file."""
    spec: dict[str, Any] = yaml.safe_load(E7_DEV.read_text())
    got = e7.plan_summary(spec)
    assert (got["units"], got["receives"], got["second_receives"]) == (38, 152, 38)
    assert got["by_block"] == {"clean": 2, "shift": 24, "level": 6, "geometry": 2, "fast": 4}
    assert got["jammer_seeds"] == 36
    lp = got["lock_points"]["A"]
    for f in SHIFTS:
        assert lp[name(f)]["delta_hz"] == [wrap(10.0 - f), wrap(60.0 - f)]
    seg = e7.planning_segment(spec, "A")
    assert (seg.source.sample_end - seg.source.sample_start) / seg.source.fs_hz == 120.0
    assert len(seg.channels) == spec["max_channels"] and len(seg.ghost_ch) == 2
    sizes = [e3.receive_bytes(seg, c, 55.0) for c in e7.receive_configs(spec)]
    dumps = max(d for _, d in sizes)
    per_unit = sum(k for k, _ in sizes) + 2 * e7.SECOND_RX_B_PER_GHOST
    assert got["storage_bytes"] == 38 * per_unit + 3 * dumps


# ----------------------------------------------------------------------------------------------- E7's spec
E7_PATH = REPO / "experiments" / "E7.yaml"
SIZING_CUTS = (
    {"shift": 8},
    {"shift": 8, "level": 3},
    {"shift": 8, "level": 3, "fast": 3},
)  # the sizing rule's cuts, in order


def e7_spec() -> dict[str, Any]:
    spec: dict[str, Any] = yaml.safe_load(E7_PATH.read_text())
    return spec


def test_e7s_plan_its_lock_points_and_its_storage() -> None:
    """165 units (5 clean, 120 shift, 15 level, 15 geometry, 10 fast) on 160 distinct jammer draws, 660 GNSS-SDR
    receives and 165 second-receiver runs; E7-dev's lock points; the storage estimate the run's start checks."""
    spec = e7_spec()
    got = e7.plan_summary(spec)
    assert (got["units"], got["receives"], got["second_receives"]) == (165, 660, 165)
    assert got["by_block"] == {"clean": 5, "shift": 120, "level": 15, "geometry": 15, "fast": 10}
    assert got["jammer_seeds"] == 160 and got["configurations"] == CONFIGS
    assert got["lock_points"] == e7.plan_summary(yaml.safe_load(E7_DEV.read_text()))["lock_points"]
    seg = e7.planning_segment(spec, "A")
    sizes = [e3.receive_bytes(seg, c, 55.0) for c in e7.receive_configs(spec)]
    per_unit = sum(k for k, _ in sizes) + 2 * e7.SECOND_RX_B_PER_GHOST
    assert got["storage_bytes"] == 165 * per_unit + 3 * max(d for _, d in sizes)


@pytest.mark.parametrize("cut", SIZING_CUTS, ids=lambda c: "+".join(f"{t}{k}" for t, k in c.items()))
def test_a_sizing_cut_drops_only_the_cut_blocks_last_realizations(cut: dict[str, int]) -> None:
    """The sizing rule, made at each block's K alone: the spec still passes, and every unit it keeps is the full
    plan's, its jammer draw and code phases included (they are drawn for geometry's K, which no cut changes)."""
    spec = e7_spec()
    small = copy.deepcopy(spec)
    for tag, k in cut.items():
        small["blocks"][tag]["K"] = k
    e7.check_spec(small)
    full = {u.name: u for u in e3.plan_e3(spec, e7.planning_segment(spec, "A"))}
    kept = e3.plan_e3(small, e7.planning_segment(small, "A"))
    assert all(full[u.name] == u for u in kept)
    assert set(full) - {u.name for u in kept} == {n for n, u in full.items()
                                                  if u.block in cut and u.realization > cut[u.block]}  # fmt: skip


def test_e7s_root_is_drawn_by_no_other_committed_spec() -> None:
    """The root 20261116 is E7's alone. No other spec under experiments/ draws it, E7's own spec is no rival
    of itself, and once E7.yaml is committed the root guard (`e3.other_roots`, which reads HEAD) holds it against every
    other spec, E7-dev's included."""
    others = [yaml.safe_load(p.read_text()) for p in sorted((REPO / "experiments").glob("*.yaml")) if p != E7_PATH]
    assert e7.ROOT_E7 not in {int(d["seed"]) for d in others if isinstance(d, dict) and "seed" in d}
    assert e7.ROOT_E7 not in e3.other_roots(e7_spec())
    assert e7.ROOT_E7 in e3.other_roots({"id": "E7-dev"})


def test_a_twin_that_finds_dev_shm_full_when_it_reserves_its_room_waits_and_tries_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the budget's check and the twin's reservation (`inject.pipeline._create_part`), another process can
    take the room: the reservation fails at once with Errno 28, before any piece is computed, and the unit waits and
    tries again within the same wait (E7-dev's second start, 14 Nov 2026)."""
    ctx, calls = unit_context(tmp_path, monkeypatch, dev_spec())
    real, tries = e7.inject_twin, []

    def full_once(name: str, *a: Any, **k: Any) -> Any:
        tries.append(name)
        if len(tries) == 1:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(name, *a, **k)

    monkeypatch.setattr(e7, "inject_twin", full_once)
    slept: list[float] = []
    monkeypatch.setattr(e7.time, "sleep", slept.append)
    u = jammed(ctx)
    e7.run_unit(ctx, u)
    assert len(tries) == 2 and calls["inject"] == [u.name] and slept == [e7.SHM_POLL_S]
    assert (ctx.unit_dir(u.name) / "done.json").exists()


@pytest.mark.parametrize("full_first", [False, True], ids=["room", "full-once"])
def test_a_units_shm_wait_counts_the_waiting_not_the_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_first: bool
) -> None:
    """unit.json's shm_wait_s is the time before the twin's successful injection starts: the budget's waits, a failed
    reservation and the sleep after it, never the injection itself. E7-dev's reading (s57, 15 Nov 2026) found it equal
    to the injection time in every unit: 6729524 returned the time to the end of the injection."""
    ctx, _ = unit_context(tmp_path, monkeypatch, dev_spec())
    clock = [1000.0]

    def sleep(s: float) -> None:
        clock[0] += s

    monkeypatch.setattr(e7.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(e7.time, "sleep", sleep)
    real, tries = e7.inject_twin, []

    def slow(name: str, *a: Any, **k: Any) -> Any:
        tries.append(name)
        if full_first and len(tries) == 1:
            raise OSError(errno.ENOSPC, "No space left on device")
        clock[0] += 300.0  # the injection's own time
        return real(name, *a, **k)

    monkeypatch.setattr(e7, "inject_twin", slow)
    u = jammed(ctx)
    e7.run_unit(ctx, u)
    rec = json.loads((ctx.unit_dir(u.name) / "unit.json").read_text())
    assert rec["shm_wait_s"] == (e7.SHM_POLL_S if full_first else 0.0)


def test_another_os_error_in_the_injection_is_not_waited_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _ = unit_context(tmp_path, monkeypatch, dev_spec())

    def broken(*_a: Any, **_k: Any) -> Any:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(e7, "inject_twin", broken)
    monkeypatch.setattr(e7.time, "sleep", lambda _s: pytest.fail("waited on an I/O error"))
    with pytest.raises(OSError, match="Input/output"):
        e7.run_unit(ctx, jammed(ctx))
