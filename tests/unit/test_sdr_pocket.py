"""Pocket SDR as an exploratory second receiver: the 4/3 resampler, libsdr's AGC and 4-bit quantiser,
the ghost's start state, the harness CSV, and one synthetic run of the harness. Synthetic signals only."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy import signal

from gnssaudit.inject.families import GhostSpec, ghost_chips_at, ghost_modulation, ghost_phase_rad
from gnssaudit.sdr import pocket
from gnssaudit.truth.rxtime import TwinClock

FS_TWIN = 7.6725e6  # E3's twin rate: 30.69 MHz / 4


def _tone(f_hz: float, fs: float, n: int) -> np.ndarray:
    return np.exp(2j * np.pi * f_hz * np.arange(n) / fs)


def _freq(x: np.ndarray, fs: float) -> float:
    """The frequency of a complex tone from its phase slope."""
    return float(np.angle(np.sum(x[1:] * np.conj(x[:-1]))) * fs / (2 * np.pi))


def _reader(x: np.ndarray):
    return lambda a, b: x[a:b]


# ---------------------------------------------------------------------------------------- resampler
@pytest.mark.parametrize("f_hz", [1000.0, -1000.0, 1510.0, -2440.0])
def test_resampler_keeps_a_tones_frequency_and_sign(f_hz: float) -> None:
    x = _tone(f_hz, FS_TWIN, 60_000)
    y = np.concatenate(list(pocket.resample_stream(_reader(x), len(x), 0, len(x), chunk=9_000)))
    assert len(y) == math.ceil(len(x) * 4 / 3)
    inner = y[200:-200]
    assert _freq(inner, pocket.FS_POCKET_HZ) == pytest.approx(f_hz, abs=0.01)
    np.testing.assert_allclose(np.abs(inner), 1.0, atol=1e-3)


def test_resampler_chunks_are_seamless() -> None:
    rng = np.random.default_rng(7)
    n = 10_007
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ref = signal.resample_poly(x, 4, 3)
    start = 300  # output index 400
    for chunk in (999, 3_000, 30_000):
        y = np.concatenate(list(pocket.resample_stream(_reader(x), n, start, n, chunk=chunk)))
        np.testing.assert_allclose(y, ref[400:], rtol=0, atol=1e-12)


def test_resampler_output_sample_zero_is_the_starts_time() -> None:
    """Output m of a stream from input sample a sits at input position a + 3 m / 4: a tone's phase continues."""
    x = _tone(1000.0, FS_TWIN, 30_000)
    a = 3 * 1_000
    y = next(pocket.resample_stream(_reader(x), len(x), a, len(x), chunk=6_000))
    t = (a + 0.75 * np.arange(len(y))) / FS_TWIN
    np.testing.assert_allclose(y[100:4000], np.exp(2j * np.pi * 1000.0 * t[100:4000]), atol=1e-3)


def test_resampler_refuses_a_start_off_the_three_sample_grid() -> None:
    x = np.zeros(3_000, dtype=complex)
    with pytest.raises(ValueError, match="multiple of 3"):
        next(pocket.resample_stream(_reader(x), len(x), 301, len(x), chunk=999))


# ---------------------------------------------------------------------------------------- AGC and quantiser
def test_quantiser_holds_libsdrs_agc_level_and_interleaves_i_then_q() -> None:
    rng = np.random.default_rng(3)
    n = 200_000
    x = 1000.0 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) + 300.0 * _tone(1000.0, 1e6, n)
    q = pocket.Agc().quantise(x)
    assert q.dtype == np.int8 and q.shape == (2 * n,)
    assert q.min() >= -7 and q.max() <= 7
    i, qq = q[0::2].astype(float), q[1::2].astype(float)
    assert np.std(i) == pytest.approx(pocket.AGC_LEVEL, rel=0.03)
    assert np.std(qq) == pytest.approx(pocket.AGC_LEVEL, rel=0.03)
    # I is the real part and Q the imaginary part: the tone keeps its sign through the 4-bit quantiser
    spec = np.fft.fft(i + 1j * qq)
    peak = np.fft.fftfreq(n, 1e-6)[np.argmax(np.abs(spec))]
    assert peak == pytest.approx(1000.0, abs=10.0)


def test_agc_scales_each_block_by_the_previous_blocks_statistics() -> None:
    """libsdr's AGC (-SCALE=0) re-scales every second from the second before; the first block uses its own."""
    rng = np.random.default_rng(5)
    n = 100_000
    blocks = [s * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) for s in (100.0, 200.0, 200.0)]
    agc = pocket.Agc()
    out = [agc.quantise(b)[0::2].astype(float) for b in blocks]
    assert np.std(out[0]) == pytest.approx(pocket.AGC_LEVEL, rel=0.03)
    assert np.std(out[1]) > 3.5  # still on the first block's scale: twice the level, clipped at 7
    assert np.std(out[2]) == pytest.approx(pocket.AGC_LEVEL, rel=0.03)


# ---------------------------------------------------------------------------------------- the ghost's start state
def test_ghost_from_spec_matches_the_injectors_code_and_doppler() -> None:
    g = GhostSpec(prn=32, doppler_hz=1510.0, doppler_rate_hzps=0.7, cn0_db_hz=45.0, chip0=100.25, seed=1,
                  code_offset_chips=3.5)  # fmt: skip
    pg = pocket.PocketGhost.from_spec(g, 10.0)
    assert pg.prn == 32 and pg.t0_s == 10.0
    assert pg.doppler_hz == pytest.approx(1510.0 + 0.7 * 10.0)
    assert pg.code_phase_chips == pytest.approx(float(np.mod(ghost_chips_at(g, np.array([10.0]))[0], 1023.0)))
    for t in (10.0, 37.25, 61.0):
        dop, chips = pg.at(t)
        assert dop == pytest.approx(1510.0 + 0.7 * t)
        want = float(np.mod(ghost_chips_at(g, np.array([t]))[0], 1023.0))
        assert (chips - want + 511.5) % 1023.0 - 511.5 == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("chips", [0.0, 0.25, 511.5, 1022.9])
def test_code_offset_is_the_delay_to_the_next_code_start(chips: float) -> None:
    coff = pocket.coff_of(chips)
    assert 0.0 <= coff < 1e-3
    w = (chips + coff * 1.023e6) % 1023.0
    assert min(w, 1023.0 - w) < 1e-9
    assert pocket.chips_of(np.array([coff]))[0] == pytest.approx(chips % 1023.0, abs=1e-9)


def test_stream_start_sits_on_the_three_sample_grid_in_recording_time() -> None:
    clock = TwinClock(fs_native_hz=30.69e6, sample_start=30_690_123, decim=4, delay=64.0)
    t_first = float(clock.file_time(np.zeros(1, dtype=np.int64))[0])
    a0, t0 = pocket.stream_start(FS_TWIN, 5.0, clock)
    assert a0 % 3 == 0 and a0 >= 0
    assert t0 == pytest.approx(t_first + a0 / FS_TWIN, abs=1e-12)
    assert t0 <= 5.0 < t0 + 3 / FS_TWIN
    assert pocket.stream_start(FS_TWIN, 0.25, None) == (1_918_125, pytest.approx(0.25))
    assert pocket.stream_start(FS_TWIN, -1.0, None) == (0, 0.0)


# ---------------------------------------------------------------------------------------- the harness CSV
def test_harness_csv_becomes_the_reduced_columns(tmp_path: Path) -> None:
    csv = tmp_path / "ch.csv"
    csv.write_text(
        "ms,sample,coff_s,doppler_hz,adr_cyc,prompt_i,prompt_q,cn0_dbhz,pli,state,lock\n"
        "0,0,0.000977517106549365,1510,0,120.5,-3.25,40,1,3,1\n"
        "1,10230,0.000977516,1510.5,1.51,118,2,40,1,3,2\n"
    )
    tab = pocket.read_harness_csv(csv, t_start_s=50.0)
    assert tab.column_names == list(pocket.COLUMNS)
    d = tab.to_pydict()
    assert d["t_s"] == pytest.approx([50.0, 50.001])
    assert d["carrier_doppler_hz"] == [1510.0, 1510.5]
    assert d["carrier_phase_cyc"] == [0.0, 1.51]
    assert d["prompt_i"] == [120.5, 118.0] and d["prompt_q"] == [-3.25, 2.0]
    assert d["code_phase_chips"] == pytest.approx([23.0, 23.001132], abs=1e-6)
    assert d["cn0_dbhz"] == [40.0, 40.0] and d["pli"] == [1.0, 1.0] and d["state"] == [3, 3]


def test_track_twin_names_the_build_script_when_the_harness_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GNSSAUDIT_POCKETSDR_HARNESS", str(tmp_path / "no-such-harness"))
    twin = tmp_path / "twin.bin"
    twin.write_bytes(b"\0" * 400)
    ghost = pocket.PocketGhost(prn=1, doppler_hz=0.0, doppler_rate_hzps=0.0, code_phase_chips=0.0, t0_s=0.0)
    with pytest.raises(pocket.HarnessMissing, match="tools/pocketsdr/build.sh"):
        pocket.track_twin(twin, fs_hz=FS_TWIN, sample_format="ishort", ghosts=[ghost], out_dir=tmp_path)


def test_track_twin_refuses_two_ghosts_on_one_prn(tmp_path: Path) -> None:
    ghost = pocket.PocketGhost(prn=7, doppler_hz=0.0, doppler_rate_hzps=0.0, code_phase_chips=0.0, t0_s=0.0)
    with pytest.raises(ValueError, match="one ghost per PRN"):
        pocket.track_twin(tmp_path / "x.bin", fs_hz=FS_TWIN, sample_format="ishort", ghosts=[ghost, ghost],
                          out_dir=tmp_path)  # fmt: skip


def test_a_failing_harness_is_reported_not_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A harness that exits non-zero leaves no parquet file, and track_twin returns the failure with its log."""
    fake = tmp_path / "fake_harness"
    fake.write_text(f'#!/bin/sh\n[ "$1" = -V ] && echo {pocket.POCKETSDR_COMMIT} && exit 0\necho broken >&2\nexit 3\n')
    fake.chmod(0o755)
    monkeypatch.setenv("GNSSAUDIT_POCKETSDR_HARNESS", str(fake))
    twin = tmp_path / "twin.bin"
    twin.write_bytes(np.zeros(2 * 30_000, dtype=np.int16).tobytes())
    ghost = pocket.PocketGhost(prn=5, doppler_hz=0.0, doppler_rate_hzps=0.0, code_phase_chips=0.0, t0_s=0.0)
    res = pocket.track_twin(twin, fs_hz=FS_TWIN, sample_format="ishort", ghosts=[ghost], out_dir=tmp_path / "out")
    assert res["files"] == {}
    assert res["error"] is not None and "PRN 5" in res["error"] and "exited 3" in res["error"]
    assert "broken" in res["error"]
    assert not (tmp_path / "out" / "pocket_ch5.parquet").exists()


def test_track_twin_refuses_an_unknown_sample_format(tmp_path: Path) -> None:
    ghost = pocket.PocketGhost(prn=1, doppler_hz=0.0, doppler_rate_hzps=0.0, code_phase_chips=0.0, t0_s=0.0)
    with pytest.raises(ValueError, match="sample_format"):
        pocket.track_twin(tmp_path / "x.bin", fs_hz=FS_TWIN, sample_format="float32", ghosts=[ghost],
                          out_dir=tmp_path)  # fmt: skip


# ---------------------------------------------------------------------------------------- the harness, synthetic C/A
CN0 = 45.0
GHOSTS = (
    GhostSpec(prn=32, doppler_hz=1510.0, doppler_rate_hzps=0.0, cn0_db_hz=CN0, chip0=211.3, seed=11),
    GhostSpec(prn=31, doppler_hz=-2440.0, doppler_rate_hzps=0.5, cn0_db_hz=CN0, chip0=777.8, seed=12),
)
SECONDS = 6.0


def _synthetic_twin(path: Path) -> None:
    """Two unit-amplitude C/A ghosts with data bits plus white noise at 45 dB-Hz each, as int16 interleaved I/Q at
    E3's twin rate (sample 0 at recording time 0)."""
    n = int(SECONDS * FS_TWIN)
    n0 = 10 ** (-CN0 / 10)  # C = 1 per ghost
    sigma = math.sqrt(n0 * FS_TWIN / 2)
    scale = 1000.0 / sigma  # noise at about 1000 counts RMS per component
    rng = np.random.default_rng(20261114)
    block = 1 << 20
    with path.open("wb") as fh:
        for a in range(0, n, block):
            idx = np.arange(a, min(a + block, n), dtype=np.int64)
            x = sum(ghost_modulation(g, idx, FS_TWIN) for g in GHOSTS)
            x = x + sigma * (rng.standard_normal(len(idx)) + 1j * rng.standard_normal(len(idx)))
            iq = np.empty(2 * len(idx), dtype=np.int16)
            iq[0::2], iq[1::2] = np.rint(scale * x.real), np.rint(scale * x.imag)
            fh.write(iq.tobytes())


@pytest.mark.pocketsdr
def test_harness_tracks_a_synthetic_ca_signal(tmp_path: Path) -> None:
    if not pocket.harness_path().is_file():
        pytest.skip(f"the Pocket SDR harness is not built ({pocket.harness_path()}): run tools/pocketsdr/build.sh")
    twin = tmp_path / "twin.bin"
    _synthetic_twin(twin)
    ghosts = [pocket.PocketGhost.from_spec(g, 0.0) for g in GHOSTS]
    out = tmp_path / "pocket"
    res = pocket.track_twin(twin, fs_hz=FS_TWIN, sample_format="ishort", ghosts=ghosts, out_dir=out, start_s=0.5)
    assert res["error"] is None, res
    for g in GHOSTS:
        tab = pq.read_table(out / f"pocket_ch{g.prn}.parquet").to_pydict()
        t = np.asarray(tab["t_s"])
        assert t[0] == pytest.approx(0.5, abs=1e-6)
        np.testing.assert_allclose(np.diff(t), 1e-3, rtol=0, atol=1e-9)
        assert set(tab["state"]) == {3}  # never dropped
        last = t >= t[-1] - 1.0
        dop = np.asarray(tab["carrier_doppler_hz"])
        true_dop = g.doppler_hz + g.doppler_rate_hzps * (t + 1e-3)
        err_hz = float(np.median(dop[last] - true_dop[last]))
        # the code: the replica's code phase at each row's first sample against the injector's
        chips = np.asarray(tab["code_phase_chips"])
        want = np.mod(ghost_chips_at(g, t), 1023.0)
        code_err = (chips - want + 511.5) % 1023.0 - 511.5
        # the carrier: NCO phase plus the prompt's residual, less the ghost's phase, is constant modulo half a cycle
        resid = np.arctan(np.asarray(tab["prompt_q"]) / np.asarray(tab["prompt_i"])) / (2 * np.pi)
        theta = ghost_phase_rad(g, np.rint(t * FS_TWIN).astype(np.int64), FS_TWIN) / (2 * np.pi)
        d = (np.asarray(tab["carrier_phase_cyc"]) + resid - theta)[t >= t[-1] - 2.0]
        d = np.mod(d - d[0] + 0.25, 0.5) - 0.25
        cn0 = float(np.asarray(tab["cn0_dbhz"])[-1])
        pli = float(np.median(np.asarray(tab["pli"])[last]))
        print(f"PRN {g.prn}: Doppler error {err_hz:+.3f} Hz, code error {np.median(code_err[last]):+.4f} chips, "
              f"carrier residual SD {np.std(d):.4f} cyc, C/N0 {cn0:.2f} dB-Hz, PLI {pli:.3f}")  # fmt: skip
        assert abs(err_hz) < 1.0
        assert np.all(np.abs(code_err[last]) < 0.2)
        assert np.std(d) < 0.03
        assert abs(cn0 - CN0) < 3.0
