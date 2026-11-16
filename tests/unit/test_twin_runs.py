"""Twin-run machinery shared by E0b and E2."""

import dataclasses
import gzip
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from gnssaudit.experiments import twin
from gnssaudit.experiments.twin import (
    Twin,
    ghost_sanity,
    keep_logs,
    provenance,
    receiver_run_count,
    receiver_spec,
    runs_of,
    sigma_disc_cyc,
    sigma_reported_cyc,
    throughput,
    track_as_obs,
    unlocked_channels,
)
from gnssaudit.inject import FrontEndSpec, InjectionReport, IQSource
from gnssaudit.sdr import RunArtifacts, SourceSpec
from gnssaudit.truth.rxtime import TwinClock
from tests.helpers import track_table

TWIN_1C = {"Tracking_1C.max_carrier_lock_fail": "1000000", "Tracking_1C.enable_fll_pull_in": "true"}  # lock deviation
CLOCK = TwinClock.identity(4e6)


def test_thermal_sigmas() -> None:
    """Reported phase: B3 on B_n,eff (with squaring loss); discriminator: 1 / sqrt(2 C/N0 T) per integration."""
    cn0 = 45.0
    want_rep = np.sqrt(30.0 / 10**4.5 * (1 + 1 / (2 * 1e-3 * 10**4.5))) / (2 * np.pi)
    assert sigma_reported_cyc(cn0, bn_eff_hz=30.0, t_s=1e-3) == pytest.approx(want_rep, rel=1e-9)
    assert sigma_disc_cyc(cn0, t_s=1e-3) == pytest.approx(1 / np.sqrt(2 * 10**4.5 * 1e-3) / (2 * np.pi), rel=1e-9)


def test_track_as_obs_turns_the_patched_phase_into_cycles() -> None:
    n = 4
    track = track_table(n, run_id=["r"] * n, channel=np.zeros(n), sys=["G"] * n, prn=np.full(n, 3), signal=["1C"] * n,
                        k=np.arange(n), sample_count=np.arange(1, n + 1, dtype=np.uint64) * 4000,
                        t_rx_s=np.arange(1, n + 1) * 1e-3,
                        acc_phase_rad=-2 * np.pi * np.array([10.0, 10.25, 10.5, 10.75]), dop_hz=np.full(n, 1000.0),
                        cn0_dbhz=np.full(n, 45.0), t_int_s=np.full(n, 1e-3))  # fmt: skip
    obs = track_as_obs(track, source_id="syn", receiver_id="clean")
    assert isinstance(obs, pa.Table)
    assert obs.column("cp_cyc").to_pylist() == [10.0, 10.25, 10.5, 10.75]  # -acc / 2 pi (GNSS-SDR's `-=`)
    assert obs.column("t_gps_s").to_pylist() == pytest.approx([1e-3, 2e-3, 3e-3, 4e-3])
    assert all(obs.column("valid").to_pylist()) and obs.column("cn0_dbhz").to_pylist() == [45.0] * 4


def test_every_receiver_log_is_kept_beside_the_results(tmp_path: Path) -> None:
    """The work directory, dumps included, is deleted after reduction; each run's GNSS-SDR log is not."""
    work, run_dir = tmp_path / "work", tmp_path / "run"
    for name, text in (("zero0", "Tracking of GPS L1 C/A signal started\n"), ("survey", "Loss of lock in channel 5\n")):
        (work / name).mkdir(parents=True)
        (work / name / "gnss-sdr.log").write_text(text)
    run_dir.mkdir()
    assert keep_logs(work, run_dir) == {"survey": "logs/survey.log.gz", "zero0": "logs/zero0.log.gz"}
    assert gzip.decompress((run_dir / "logs" / "survey.log.gz").read_bytes()) == b"Loss of lock in channel 5\n"


def test_throughput_is_reported_per_twin_with_the_shared_memory_peak(tmp_path: Path) -> None:
    """E0's outputs: the injector's real-time factor per family (one twin per family here) and GNSS-SDR's wall time
    per run; twins are written to /dev/shm one at a time, so the peak is the largest twin (int16 I and Q)."""

    def twin(name: str, inject_s: float, receiver_s: float, samples: int) -> Twin:
        report = InjectionReport(1.0, {}, 0, "a", "b", samples, ("ghost",), {"total": inject_s})
        art = RunArtifacts(tmp_path, "c", tmp_path / "log", 0, {}, None, receiver_s)
        return Twin(name, report, art, {}, None)

    out = throughput([twin("zero0", 50.0, 4.0, 400_000_000), twin("jam60", 80.0, 5.0, 400_000_000)], 100.0)
    assert out["injector_x_realtime"] == {"zero0": 2.0, "jam60": 1.25}
    assert out["receiver_x_realtime"] == {"zero0": 25.0, "jam60": 20.0}
    assert out["injector_x_realtime_median"] == pytest.approx(1.625) and out["shm_peak_bytes"] == 1_600_000_000


def test_spec_overrides_reach_the_receiver_and_its_record(tmp_path: Path) -> None:
    """Deviations from the GNSS-SDR v0.0.22 defaults are stated in the experiment spec and recorded with the runs."""
    lock = {**TWIN_1C, "Tracking_1C.pll_bw_hz": "15.0"}
    rx = receiver_spec({"receiver_overrides": lock})
    assert dict(rx.overrides) == lock and rx.template == "1C"
    art = RunArtifacts(tmp_path, "c", tmp_path / "log", 0, {}, None, 4.0)
    rec = provenance(rx, {"zero0": art})
    assert rec["overrides"] == lock and rec["runs"]["zero0"]["config_sha256"] == "c"


@pytest.mark.parametrize(
    ("overrides", "template"),
    [
        ({}, "1C"),
        ({"Tracking_1C.max_carrier_lock_fail": "5000"}, "1C"),  # the stock limit is not the deviation
        ({"Tracking_1C.max_carrier_lock_fail": "1000000"}, "1C"),  # the FLL pull-in is missing
        (TWIN_1C, "L5"),  # the deviation must name the run's signal
    ],
)
def test_a_twin_spec_without_the_lock_deviation_is_refused(overrides: dict[str, str], template: str) -> None:
    """The lock deviation: a carrier-lock limit that drops no channel, and FLL pull-in against a start-up false lock."""
    with pytest.raises(ValueError, match="or declare stock_receiver: true"):
        receiver_spec({"receiver_overrides": overrides}, template=template)


def test_a_stock_receiver_spec_runs_the_defaults() -> None:
    """The audit of GNSS-SDR as shipped (arm b) declares itself and keeps every default."""
    rx = receiver_spec({"stock_receiver": True}, template="L5")
    assert dict(rx.overrides) == {} and rx.template == "L5"
    l5_dev = {"Tracking_L5.max_carrier_lock_fail": "1000000", "Tracking_L5.enable_fll_pull_in": "true"}
    l5 = receiver_spec({"receiver_overrides": l5_dev}, template="L5")
    assert l5.template == "L5"


REPORT = InjectionReport(1.0, {}, 0, "s", "f", 10, (), {"total": 1.0})


def lock_track(prn: int, lock: float, t0: float = 5.0, t1: float = 40.0, dop: float = 1000.0) -> pa.Table:
    """A channel's records at 1 ms with a constant smoothed lock statistic and Doppler."""
    t = np.arange(t0, t1, 1e-3)
    n = t.size
    return track_table(n, run_id=["z"] * n, channel=[0] * n, sys=["G"] * n, signal=["1C"] * n, prn=[prn] * n,
                       k=list(range(n)), sample_count=(t * 4e6).astype(np.uint64), t_rx_s=t,
                       lock_test=np.full(n, lock), cn0_dbhz=np.full(n, 45.0), dop_hz=np.full(n, dop),
                       acc_phase_rad=np.zeros(n), t_int_s=[1e-3] * n)  # fmt: skip


def test_a_channel_not_locked_at_the_end_of_the_warm_up_is_found() -> None:
    """The twin runs keep every channel, so a false lock at start-up (code tracked, carrier not: the lock statistic
    near 0) must be caught before the analysis starts. Weak but real tracking (0.36 at 30 dB-Hz) is locked."""
    tracks = {0: lock_track(3, 0.95), 1: lock_track(17, 0.01), 2: lock_track(9, 0.36), 3: lock_track(5, 0.9, t1=20.0)}
    channels = {0: ("G", "1C", 3), 1: ("G", "1C", 17), 2: ("G", "1C", 9), 3: ("G", "1C", 5), 4: ("G", "1C", 0)}
    assert unlocked_channels(tracks, channels, warmup_s=30.0) == [1, 3]  # ch 3 has no records in the window


def test_a_channel_locked_at_the_wrong_frequency_is_found() -> None:
    """A Costas loop at T = 1 ms also locks 1/(2T) = 500 Hz off, where each integration flips sign and the lock
    statistic still reads 0.75 (E0 FGI-A, PRN 6), so the check also compares the Doppler with the PRN's surveyed one
    (150 Hz: true Doppler moves under 1 Hz/s). A PRN without a reference is judged on lock alone."""
    tracks = {
        0: lock_track(4, 0.95, dop=-2760.0),
        1: lock_track(6, 0.75, dop=-2250.0),  # 500 Hz off: the false lock of E0 FGI-A
        2: lock_track(9, 0.9, dop=-3300.0),  # 500 Hz off the other way
        3: lock_track(11, 0.9, dop=700.0),  # no reference
    }
    channels = {0: ("G", "1C", 4), 1: ("G", "1C", 6), 2: ("G", "1C", 9), 3: ("G", "1C", 11)}
    expected = {4: -2750.0, 6: -2750.0, 9: -2800.0}
    assert unlocked_channels(tracks, channels, warmup_s=30.0, expected_doppler_hz=expected) == [1, 2]
    assert unlocked_channels(tracks, channels, warmup_s=30.0) == []


def test_the_warm_up_check_records_each_channels_statistics_and_the_test_it_fails() -> None:
    """Per channel: records, lock median and mean, Doppler median, expected and offset; `failed` is the first test
    failed in the check's order (no_records, lock, doppler); the Doppler is recorded even where the lock test fails
    first, and unlocked_channels is exactly the channels with a failed test."""
    tracks = {
        0: lock_track(4, 0.95, dop=-2760.0),  # locked, 10 Hz from its reference
        1: lock_track(6, 0.75, dop=-2250.0),  # 500 Hz off: fails the Doppler test
        2: lock_track(9, 0.01, dop=-2300.0),  # fails the lock test first
        3: lock_track(5, 0.9, t1=20.0),  # no records in the window
    }
    channels = {0: ("G", "1C", 4), 1: ("G", "1C", 6), 2: ("G", "1C", 9), 3: ("G", "1C", 5), 4: ("G", "1C", 0),
                5: ("G", "1C", 7)}  # fmt: skip
    expected = {4: -2750.0, 6: -2750.0, 9: -2800.0}
    s = twin.warmup_stats(tracks, channels, 30.0, expected_doppler_hz=expected)
    assert sorted(s) == [0, 1, 2, 3, 5]  # PRN 0 is not assigned; channel 5 has no track at all
    assert s[0]["failed"] is None and abs(s[0]["records"] - 5000) <= 1 and s[0]["prn"] == 4
    assert s[0]["lock_median"] == pytest.approx(0.95) and s[0]["lock_mean"] == pytest.approx(0.95)
    assert s[0]["doppler_median_hz"] == pytest.approx(-2760.0) and s[0]["doppler_offset_hz"] == pytest.approx(-10.0)
    assert s[0]["doppler_expected_hz"] == -2750.0
    assert s[1]["failed"] == "doppler" and s[1]["doppler_offset_hz"] == pytest.approx(500.0)
    assert s[2]["failed"] == "lock" and s[2]["doppler_median_hz"] == pytest.approx(-2300.0)
    for ch in (3, 5):
        assert s[ch]["failed"] == "no_records" and s[ch]["records"] == 0 and s[ch]["lock_median"] is None
    assert s[3]["doppler_expected_hz"] is None and s[3]["doppler_offset_hz"] is None
    assert unlocked_channels(tracks, channels, warmup_s=30.0, expected_doppler_hz=expected) == [1, 2, 3, 5]
    assert unlocked_channels(tracks, channels, warmup_s=30.0) == [2, 3, 5]


def test_a_twin_whose_channel_is_not_locked_is_received_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The injected bytes are kept and only GNSS-SDR re-runs, at most three times; the attempts are recorded."""
    calls: list[int] = []
    locks = iter([0.01, 0.02, 0.9])

    def fake_parse(name: str, art: RunArtifacts, channels: object, clock: TwinClock, source_id: str, *,
                   t_int_s: float) -> Twin:  # fmt: skip
        calls.append(1)
        return Twin(name, None, art, {0: lock_track(17, next(locks))}, None)

    monkeypatch.setattr(twin, "inject", lambda *a, **k: REPORT)
    monkeypatch.setattr(twin, "render_config", lambda *a, **k: "")
    monkeypatch.setattr(
        twin, "run_receiver", lambda *a, **k: RunArtifacts(tmp_path, "c", tmp_path / "l", 0, {}, None, 1.0)
    )
    monkeypatch.setattr(twin, "parse_run", fake_parse)
    src = IQSource(path=Path(__file__), item_type="ibyte", fs_hz=4e6, sample_start=0, sample_end=10)
    rx = receiver_spec({"receiver_overrides": TWIN_1C})
    tw = twin.run_twin("zero1", src, [], FrontEndSpec(1, 1, 1.0), {0: ("G", "1C", 17)}, tmp_path / "w", 1.0, 60.0, rx,
                        clock=CLOCK, warmup_s=30.0)  # fmt: skip
    assert len(calls) == 3 and tw.attempts == 3 and tw.unlocked == []
    locks = iter([0.01, 0.01, 0.01])
    calls.clear()
    tw = twin.run_twin("zero2", src, [], FrontEndSpec(1, 1, 1.0), {0: ("G", "1C", 17)}, tmp_path / "w", 1.0, 60.0, rx,
                        clock=CLOCK, warmup_s=30.0)  # fmt: skip
    assert len(calls) == 3 and tw.unlocked == [0]


def _fake_receiver(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runs: list[dict[int, float]]) -> list[int]:
    """Receiver runs whose channels carry the given lock statistics, one dict per attempt."""
    calls: list[int] = []
    it = iter(runs)

    def fake_parse(name: str, art: RunArtifacts, channels: object, clock: TwinClock, source_id: str, *,
                   t_int_s: float) -> Twin:  # fmt: skip
        calls.append(1)
        locks = next(it)
        return Twin(name, None, art, {ch: lock_track(10 + ch, v) for ch, v in locks.items()}, None)

    monkeypatch.setattr(twin, "inject", lambda *a, **k: REPORT)
    monkeypatch.setattr(twin, "render_config", lambda *a, **k: "")
    monkeypatch.setattr(
        twin, "run_receiver", lambda *a, **k: RunArtifacts(tmp_path, "c", tmp_path / "l", 0, {}, None, 1.0)
    )
    monkeypatch.setattr(twin, "parse_run", fake_parse)
    return calls


SIX = {ch: ("G", "1C", 10 + ch) for ch in range(6)}  # channels 0-4 real, 5 the ghost
POLICY = twin.LockPolicy(must_lock=frozenset({5}), min_real=4)


def _run(name: str, tmp_path: Path, policy: twin.LockPolicy | None) -> Twin:
    src = IQSource(path=Path(__file__), item_type="ibyte", fs_hz=4e6, sample_start=0, sample_end=10)
    rx = receiver_spec({"receiver_overrides": TWIN_1C})
    return twin.run_twin(name, src, [], FrontEndSpec(1, 1, 1.0), SIX, tmp_path / "w", 1.0, 60.0, rx, clock=CLOCK,
                         warmup_s=30.0, lock_policy=policy)  # fmt: skip


def test_a_real_channel_that_never_locks_is_excluded_without_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A twin's channels start on identical bytes, so a bad start repeats in every run and a retry buys nothing: with
    enough real channels and every ghost locked, the channel is excluded and counted, and G-warmup-lock passes."""
    calls = _fake_receiver(monkeypatch, tmp_path, [{0: 0.9, 1: 0.01, 2: 0.9, 3: 0.9, 4: 0.9, 5: 0.9}])
    tw = _run("zero0", tmp_path, POLICY)
    assert len(calls) == 1 and tw.unlocked == [1] and tw.lock_ok
    (gate,) = twin.warmup_lock_gates([tw])
    assert gate[1].passed and gate[1].details["unlocked_channels"] == [1] and 1 not in tw.tracks


@pytest.mark.parametrize(
    "runs",
    [
        [{0: 0.9, 1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9, 5: 0.01}] * 3,  # the ghost never locks
        [{0: 0.9, 1: 0.01, 2: 0.01, 3: 0.9, 4: 0.9, 5: 0.9}] * 3,  # three real channels: below the minimum
    ],
)
def test_a_lost_ghost_or_too_few_real_channels_is_retried_then_fails(
    runs: list[dict[int, float]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_receiver(monkeypatch, tmp_path, runs)
    tw = _run("zero0", tmp_path, POLICY)
    assert len(calls) == 3 and not tw.lock_ok
    assert not twin.warmup_lock_gates([tw])[0][1].passed


def test_every_attempts_warm_up_statistics_and_the_excluded_track_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each attempt's statistics stay, in order (a re-run's cause is on record); the excluded track is set aside."""
    _fake_receiver(monkeypatch, tmp_path, [{0: 0.9, 1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9, 5: 0.01},
                                           {0: 0.9, 1: 0.01, 2: 0.9, 3: 0.9, 4: 0.9, 5: 0.9}])  # fmt: skip
    tw = _run("zero0", tmp_path, POLICY)
    assert tw.attempts == 2 and [sorted(a) for a in tw.warmup] == [list(range(6))] * 2
    assert tw.warmup[0][5]["failed"] == "lock" and tw.warmup[0][5]["lock_median"] == pytest.approx(0.01)
    assert tw.warmup[1][5]["failed"] is None and tw.warmup[0][1]["failed"] is None
    assert tw.warmup[1][1]["failed"] == "lock" and tw.unlocked == [1]
    twin.warmup_lock_gates([tw])
    assert 1 not in tw.tracks and tw.excluded[1].num_rows > 0 and sorted(tw.excluded) == [1]


def test_a_retry_that_meets_the_policy_ends_the_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_receiver(monkeypatch, tmp_path, [{0: 0.9, 1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9, 5: 0.01},
                                                   {0: 0.9, 1: 0.01, 2: 0.9, 3: 0.9, 4: 0.9, 5: 0.9}])  # fmt: skip
    tw = _run("zero0", tmp_path, POLICY)
    assert len(calls) == 2 and tw.lock_ok and tw.unlocked == [1] and tw.attempts == 2


# -------------------------------------------------------------------------- the attempt cap and the dump policy
TRK_B, OBS_B = 112, 56  # GNSS-SDR's dump bytes per channel and record: tracking, at most observables (e4)
RUN_KEPT = ["gnss-sdr.log", "pvt/gps_cnav_utc_model.xml", "receiver.conf"]  # what a freed attempt keeps


def files(d: Path) -> list[str]:
    """Every file under run directory d, relative to it."""
    return sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())


def full_run(channels: Iterable[int]) -> list[str]:
    """A run directory as DumpingRx writes it: RUN_KEPT and the dumps."""
    return sorted([*RUN_KEPT, "observables.dat", *(f"trk_{ch}.dat" for ch in channels)])


class DumpingRx:
    """twin.run_receiver and twin.parse_run replaced. Each run writes its directory as GNSS-SDR leaves one (the tracking
    and observables dumps, TRK_B and at most OBS_B bytes per channel and record, are the large files: 123.7 MB in a
    measured run, against 1.34 MB for pvt/ and 55 kB for the log) and, as run_receiver does, refuses a directory that
    is not empty. Run k (from 0) parses to tracks(k). Each parse records the dump bytes then on disk under the work
    folder (the run just made and any run not freed) and the files each earlier run directory still holds."""

    def __init__(self, mp: pytest.MonkeyPatch, channels: Iterable[int],
                 tracks: Callable[[int], dict[int, pa.Table]], *, records: int = 10) -> None:  # fmt: skip
        self.channels, self.tracks, self.records = sorted(channels), tracks, records
        self.dirs: list[Path] = []
        self.seen: list[dict[str, list[str]]] = []
        self.peak_dump_bytes = 0
        mp.setattr(twin, "render_config", lambda *a, **k: "")
        mp.setattr(twin, "run_receiver", self.run_receiver)
        mp.setattr(twin, "parse_run", self.parse_run)

    @property
    def one_run(self) -> int:
        return self.records * len(self.channels) * (TRK_B + OBS_B)

    def run_receiver(self, rx: Any, config_text: str, src: Any, workdir: Path, timeout_s: float) -> RunArtifacts:
        if workdir.exists() and any(workdir.iterdir()):
            raise FileExistsError(f"{workdir} is not empty; a receiver run needs a fresh directory")
        for sub in ("home", "pvt"):
            (workdir / sub).mkdir(parents=True, exist_ok=True)
        (workdir / "receiver.conf").write_text("cfg\n")
        (workdir / "gnss-sdr.log").write_text(f"run {len(self.dirs)}\n")
        (workdir / "pvt" / "gps_cnav_utc_model.xml").write_text("<xml/>\n")
        dumps = {ch: workdir / f"trk_{ch}.dat" for ch in self.channels}
        obs = workdir / "observables.dat"
        for p, n in [*((p, TRK_B * self.records) for p in dumps.values()),
                     (obs, OBS_B * len(self.channels) * self.records)]:  # fmt: skip
            with p.open("wb") as fh:
                fh.truncate(n)
        self.dirs.append(workdir)
        return RunArtifacts(workdir, "cfg", workdir / "gnss-sdr.log", 0, dumps, obs, 1.0)

    def parse_run(self, name: str, art: RunArtifacts, channels: object, clock: TwinClock, source_id: str, *,
                  t_int_s: float) -> Twin:  # fmt: skip
        on_disk = sum(p.stat().st_size for p in art.workdir.parent.glob("*/*.dat"))
        self.peak_dump_bytes = max(self.peak_dump_bytes, on_disk)
        self.seen.append({d.name: files(d) for d in self.dirs[:-1]})
        return Twin(name, None, art, self.tracks(len(self.dirs) - 1), None)


ONE = {0: ("G", "1C", 17)}


def failing(fails: int) -> Callable[[int], dict[int, pa.Table]]:
    """Channel 0 starts unlocked in the first `fails` runs and locked in every later one."""
    return lambda k: {0: lock_track(17, 0.01 if k < fails else 0.9)}


def _receive(tmp_path: Path, **kw: Any) -> Twin:
    src = SourceSpec(path=tmp_path / "t.bin", item_type="ishort", fs_hz=4e6)
    rx = receiver_spec({"receiver_overrides": TWIN_1C})
    return twin.receive("t", src, ONE, tmp_path / "w", 60.0, rx, clock=CLOCK, warmup_s=30.0, t_int_s=1e-3, **kw)


@pytest.mark.parametrize(("fails", "cap"), [(0, 5), (4, 5), (5, 5), (8, 5), (0, 1), (1, 1)])
def test_a_twin_is_received_at_most_max_attempts_times_and_stops_at_the_first_run_that_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: int, cap: int
) -> None:
    """A start that fails k times is received min(k + 1, cap) times; at the cap, the lock policy is unmet."""
    rx = DumpingRx(monkeypatch, ONE, failing(fails))
    tw = _receive(tmp_path, max_attempts=cap)
    n, bad = min(fails + 1, cap), min(fails, cap)
    assert len(rx.dirs) == tw.attempts == len(tw.warmup) == n and len(tw.failed) == n - 1
    assert tw.lock_ok is (fails < cap) and tw.unlocked == ([] if fails < cap else [0])
    assert [a[0]["failed"] for a in tw.warmup] == ["lock"] * bad + [None] * (n - bad)


def test_by_default_a_twin_is_received_at_most_three_times_and_every_runs_files_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2's behaviour: a failed run keeps its dumps until its runner deletes the work folder."""
    rx = DumpingRx(monkeypatch, ONE, failing(10))
    tw = _receive(tmp_path)
    assert twin.RX_ATTEMPTS == 3 and tw.attempts == 3 and not tw.lock_ok
    assert [d.name for d in rx.dirs] == ["t", "t~1", "t~2"]
    assert [files(d) for d in rx.dirs] == [full_run(ONE)] * 3 and rx.peak_dump_bytes == 3 * rx.one_run


@pytest.mark.parametrize(("fails", "cap"), [(3, 30), (7, 4)])
def test_a_failed_attempts_dumps_are_freed_once_its_warm_up_statistics_are_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: int, cap: int
) -> None:
    """A failed attempt's dumps go before the next run, so one run's dumps at most are on disk; its log, configuration,
    pvt/, RunArtifacts (`failed`) and statistics stay. The last run keeps its dumps, at the cap too."""
    rx = DumpingRx(monkeypatch, ONE, failing(fails))
    tw = _receive(tmp_path, max_attempts=cap, free_failed_dumps=True)
    n = min(fails + 1, cap)
    assert tw.attempts == n and tw.lock_ok is (fails < cap)
    assert [a.workdir for a in tw.failed] == rx.dirs[:-1] and tw.art.workdir == rx.dirs[-1]
    assert [a.config_sha256 for a in tw.failed] == ["cfg"] * (n - 1)
    for k, seen in enumerate(rx.seen):  # at each parse, every earlier run has lost its dumps and nothing else
        assert list(seen.values()) == [RUN_KEPT] * k
    assert [files(d) for d in rx.dirs] == [RUN_KEPT] * (n - 1) + [full_run(ONE)]
    assert rx.peak_dump_bytes == rx.one_run
    assert [a[0]["failed"] for a in tw.warmup[:-1]] == ["lock"] * (n - 1)


def test_a_dump_outside_its_attempts_own_run_directory_is_never_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dump recorded outside the attempt's run directory stops the twin, and nothing of that attempt is deleted."""
    rx = DumpingRx(monkeypatch, ONE, failing(5))
    outside = tmp_path / "elsewhere" / "trk_0.dat"
    outside.parent.mkdir()
    outside.write_bytes(b"keep")
    made = rx.run_receiver

    def stray(*args: Any) -> RunArtifacts:
        return dataclasses.replace(made(*args), tracking_dumps={0: outside})

    monkeypatch.setattr(twin, "run_receiver", stray)
    with pytest.raises(ValueError, match="own run directory"):
        _receive(tmp_path, max_attempts=30, free_failed_dumps=True)
    assert outside.read_bytes() == b"keep" and files(rx.dirs[0]) == full_run(ONE)


def test_a_run_directory_that_leads_out_of_the_work_folder_is_never_freed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An attempt directory that is a symlink to elsewhere passes the own-directory test alone, so the resolved run
    directory must also lie under the work folder: the twin stops, and nothing is deleted there."""
    DumpingRx(monkeypatch, ONE, failing(5))  # the receiver and the parse replaced
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "t").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="work folder"):
        _receive(tmp_path, max_attempts=30, free_failed_dumps=True)
    assert files(elsewhere) == full_run(ONE)


def test_every_receiver_run_is_recorded_and_counted(tmp_path: Path) -> None:
    """Re-runs of the warm-up lock check are runs too; the count and the run record come from one place."""
    art = RunArtifacts(tmp_path, "c", tmp_path / "log", 0, {}, None, 4.0)
    retried = Twin("zero1", None, art, {}, None, attempts=3, unlocked=[], failed=[art, art])
    runs = runs_of([Twin("zero0", None, art, {}, None), retried])
    assert sorted(runs) == ["zero0", "zero1", "zero1~1", "zero1~2"]
    assert receiver_run_count({"survey": art, **runs}) == 5


def ar1(sd: float, corr_epochs: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rho = np.exp(-1 / corr_epochs)
    w = rng.standard_normal(n) * sd * np.sqrt(1 - rho**2)
    x = np.zeros(n)
    x[0] = sd * rng.standard_normal()
    for i in range(1, n):
        x[i] = rho * x[i - 1] + w[i]
    return x


def test_ghost_sanity_is_judged_against_its_sampling_error() -> None:
    """The ghost's error SD must agree with B3 within its sampling error; the SD ratio's standard error comes from the
    integrated autocorrelation time of e^2 (loop-correlated error)."""
    good = ghost_sanity(ar1(0.01, 14.0, 60_000, 3), sigma_cyc=0.01, dt_s=1e-3)
    assert good["pass"] and 0.005 < good["se"] < 0.03 and abs(good["sd_over_b3"] - 1) < 3 * good["se"]
    low = ghost_sanity(ar1(0.00909, 14.0, 60_000, 4), sigma_cyc=0.01, dt_s=1e-3)  # the CTTC reading, 0.909
    assert not low["pass"]


def test_observables_pairs_keep_only_satellites_kept_in_both_twins(tmp_path: Path) -> None:
    """A channel excluded by the lock policy in one twin (PRN 6 in zero1) must leave the observables pair too, or the
    pair's epoch grid fails its alignment check."""
    art = RunArtifacts(tmp_path, "c", tmp_path / "l", 0, {}, None, 1.0)
    n = 6
    obs = pa.table({"prn": pa.array([4, 6, 7] * 2, pa.int16()), "t_gps_s": np.repeat([1.0, 2.0], 3)})
    a = Twin("zero0", None, art, {0: lock_track(4, 0.9), 1: lock_track(6, 0.9), 2: lock_track(7, 0.9)}, obs)
    b = Twin("zero1", None, art, {0: lock_track(4, 0.9), 2: lock_track(7, 0.9)}, obs)
    channels = {0: ("G", "1C", 4), 1: ("G", "1C", 6), 2: ("G", "1C", 7)}
    oa, ob = twin.common_obs(a, b, channels)
    assert oa is not None and ob is not None and oa.num_rows == ob.num_rows == n - 2
    assert set(oa.column("prn").to_pylist()) == {4, 7}
    assert twin.common_obs(a, Twin("x", None, art, {}, None), channels) == (None, None)


def test_a_satellite_without_valid_observables_in_one_twin_leaves_the_observables_pair(tmp_path: Path) -> None:
    """A channel can lock at the right frequency yet miss bit sync: no telemetry, so no valid observables in that
    twin. It stays in the tracking pairs and leaves the observables pair."""
    art = RunArtifacts(tmp_path, "c", tmp_path / "l", 0, {}, None, 1.0)
    tracks = {0: lock_track(4, 0.9), 1: lock_track(6, 0.9)}
    good = pa.table({"prn": pa.array([4, 6, 4, 6], pa.int16()), "t_gps_s": [1.0, 1.0, 2.0, 2.0],
                     "valid": [True, True, True, True]})  # fmt: skip
    no6 = good.set_column(2, "valid", pa.array([True, False, True, False]))
    channels = {0: ("G", "1C", 4), 1: ("G", "1C", 6)}
    oa, ob = twin.common_obs(Twin("a", None, art, tracks, good), Twin("b", None, art, tracks, no6), channels)
    assert (
        oa is not None
        and ob is not None
        and set(oa.column("prn").to_pylist()) == {4} == set(ob.column("prn").to_pylist())
    )
