"""The newer injector families (pulsed, slow-envelope, power-law phase, ghost screen, dataless and code-offset ghosts),
and the older ones byte for byte.

The pinned hashes were computed on the injector before the newer families were added: every existing spec must keep
its bytes.
"""

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from scipy import signal, special

from gnssaudit.inject import (
    Disturbance,
    FrontEndSpec,
    GhostSpec,
    IQSource,
    QuantSpec,
    SinkSpec,
    clean_twin,
    disturbance_seed,
    gain,
    ghost_code_chips,
    ghost_modulation,
    ghost_phase_rad,
    inject,
    phase_process,
    render,
    unit_waveform,
)
from gnssaudit.inject import families as F
from gnssaudit.inject.families import ghost_code_offset_chips, ghost_code_offsets_chips, ghost_specs
from gnssaudit.inject.pipeline import _injected
from gnssaudit.sim.despread import Despreader
from gnssaudit.truth.ghost import ghost_truth
from gnssaudit.truth.rxtime import TwinClock
from gnssaudit.uq.loop import CarrierLoop
from tests.helpers import track_table

FGI_FS = 30.69e6
N0_A = 1.7734847546080346e-07  # run 3's floor on segment A (survey-A)
SCALE_A = 385.7261712700003
SEED = 20261024  # E2-v3's root


# ------------------------------------------------------------------------------- existing specs keep their bytes
def _fgi_like(path: Path, n: int) -> None:
    """n complex samples on FGI's alphabet +-1..+-4, from integer arithmetic only (no RNG whose stream could move)."""
    k = np.arange(2 * n, dtype=np.uint64)
    h = (k * np.uint64(2654435761) + np.uint64(12345)) >> np.uint64(13)
    lvl = (h % np.uint64(8)).astype(np.int8)
    np.where(lvl < 4, lvl - 4, lvl - 3).astype(np.int8).tofile(path)


def _e2v3_ghosts() -> list[Disturbance]:
    """E2-v3's two ghosts on segment A (survey-A of run 3), with config 0's seeds."""
    layout = [(32, 1510.0), (31, -2440.0)]
    return [
        Disturbance("ghost", {"prn": float(p), "doppler_hz": d, "doppler_rate_hzps": 0.0, "chip0": 17.3 + 101.0 * i},
                    0.0, 0.0, 45.0, disturbance_seed(SEED, 0, 0, i))
        for i, (p, d) in enumerate(layout)
    ]  # fmt: skip


def _noise_unit(onset_s: float) -> list[Disturbance]:
    jam = Disturbance("noise", {"bw_hz": 2.0e6}, onset_s, 0.01, 70.0, disturbance_seed(SEED, 100, 3, 0))
    return [*_e2v3_ghosts(), jam]


def _tone_unit() -> list[Disturbance]:
    tones = Disturbance("phase", {"n_tones": 12.0, "f_min_hz": 0.05, "f_max_hz": 50.0, "a_rad": 0.05}, 0.02, 0.0, 0.0,
                        disturbance_seed(SEED, 7, 0, 0))  # fmt: skip
    return [*_e2v3_ghosts(), tones]


@pytest.fixture(scope="module")
def fgi_source(tmp_path_factory: pytest.TempPathFactory) -> IQSource:
    path = tmp_path_factory.mktemp("fgi") / "fgi_like.iq"
    start, n = 12_345, int(0.1 * FGI_FS)
    _fgi_like(path, start + n)
    return IQSource(path=path, item_type="ibyte", fs_hz=FGI_FS, sample_start=start, sample_end=start + n)


MODE_A = FrontEndSpec(decim=4, fir_taps=129, scale=SCALE_A)
MODE_B = FrontEndSpec(decim=4, fir_taps=129, scale=SCALE_A, mode="B", agc_tau_s=0.01, quant=QuantSpec(4, False),
                      dither_seed=disturbance_seed(SEED, 800, 0, 0), analog_sd=1.5042083675561735)  # fmt: skip
PINNED_UNITS = {
    "noise-A": "a795bba78e87175c55be4cf258d44e07ef53714d512eccf62f5587678e6263b4",
    "clean-A": "f9cbd9b10ac1d54bf45204cdb02280fe54c1abddb1ecdc325318ef46fd54981a",
    "noise-B10": "84031eb36191705038c11bb78892a31876c90f0374e95e7bc73dc5b2477d68e7",
    "tones-A": "65a14ceb5e9e368f55221208917fbfa599761d55269f551a32bcb7ff9779dc0d",
}


def _unit(name: str) -> tuple[list[Disturbance], FrontEndSpec]:
    return {
        "noise-A": (_noise_unit(0.05), MODE_A),
        "clean-A": (clean_twin(_noise_unit(0.05)), MODE_A),
        "noise-B10": (_noise_unit(0.05), MODE_B),
        "tones-A": (_tone_unit(), MODE_A),
    }[name]


@pytest.mark.parametrize("name", sorted(PINNED_UNITS))
def test_existing_units_keep_their_bytes(name: str, fgi_source: IQSource, tmp_path: Path) -> None:
    """E2-v3-like units on an FGI-like recording (run 3's floor and scale, 0.1 s off the block grid): a jammed and a
    clean twin in mode A, the jammed one in mode B at 10 ms, and E0's phase-tone cell. Their SHA-256 are pinned from
    before the newer families existed."""
    ds, fe = _unit(name)
    rep = inject(fgi_source, ds, fe, SinkSpec("file", tmp_path / "o.bin"), n0_per_hz=N0_A)
    assert rep.output_sha256 == PINNED_UNITS[name]


def _existing_waveforms() -> dict[str, Disturbance]:
    g0 = _e2v3_ghosts()[1]
    return {
        "noise": Disturbance("noise", {"bw_hz": 2.0e6, "f_hz": 3.0e5}, 0.008, 0.002, 60.0, 5),
        "noise-common": Disturbance("noise", {"bw_hz": 8.0e6, "f_hz": 0.0, "common": 1.0}, 0.0, 0.0, 69.0, 6),
        "cw": Disturbance("cw", {"f_hz": 1234.5}, 0.0, 0.0, 60.0, 7),
        "swept_cw": Disturbance("swept_cw", {"span_hz": 1.0e6, "period_s": 0.01}, 0.0, 0.0, 60.0, 8),
        "swept_cw-offset": Disturbance(
            "swept_cw", {"span_hz": 1.0e6, "period_s": 0.01, "offset_s": 0.0037}, 0.0, 0.0, 60.0, 8
        ),  # fmt: skip
        "chirp": Disturbance("chirp", {"span_hz": 1.0e7, "period_s": 1e-5}, 0.0, 0.0, 60.0, 9),
        "ghost": g0,
        "ghost-screen": NEW_ADDITIVE["ghost-screen"],  # pinned before the screen seed existed: its default
    }


PINNED_WAVEFORMS = {
    "noise": "6e3a050ce44d97746b921cf80883a8ccc4e7852d5d7294ce781907a274d7ab6c",
    "noise-common": "daa89cb52f26fbfa4a261deab3f13603ff86bd7ca51e842938d531392303afdc",
    "cw": "5f4efd5fa222ca156010e74d51629612656af19e40707f3f55b44b50f328ea91",
    "swept_cw": "5fc98d987bf0df03dfbf2251f0457472c4f8c0b4aa653905fe95cf1eb9313752",
    "swept_cw-offset": "88be9768ff97d12b44ff847759dcf46fc020919e779ba35f69e86991a0e03f1b",
    "chirp": "06138804500a90577dfe030821c11243377f16765946633329494c35a5b7e455",
    "ghost": "b0703fe1ea25e526629af21ed0b5789b4f9d80fb734f333c0b5c2173bfd346ac",
    "phase-tones": "93160e5da5843c9af19f43edb5c531ec0168c6ba376e29d78909d9b6e1aeaa69",
    "ghost-screen": "d0671882e4414389e355175f7b4a472a4c280a71e28785779612d7d9ec2769e2",
}


def _waveform_sha(name: str) -> str:
    n0, n = 3 * 65536 - 777, 3 * 65536  # off the block grid, across an onset ramp and three block edges
    if name == "phase-tones":
        tones = _tone_unit()[-1]
        x = phase_process(Disturbance("phase", tones.params, 0.008, 0.002, 0.0, tones.seed), n0, n, FGI_FS)
    else:
        x = unit_waveform(_existing_waveforms()[name], n0, n, FGI_FS)
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@pytest.mark.parametrize("name", sorted(PINNED_WAVEFORMS))
def test_existing_waveforms_keep_their_values(name: str) -> None:
    assert _waveform_sha(name) == PINNED_WAVEFORMS[name]


# --------------------------------------------------------------------------------------------- the new families
FS = 8.0e6
N0 = 1e-4


def _ghost(seed: int = disturbance_seed(1, 2, 3, 4), **extra: float) -> Disturbance:
    params = {"prn": 21.0, "doppler_hz": 900.0, "doppler_rate_hzps": -0.5, "chip0": 3.0, **extra}
    return Disturbance("ghost", params, 0.0, 0.0, 45.0, seed)


def _phase_noise(alpha: float, *, after: bool = False, onset_s: float = 0.0) -> Disturbance:
    params = {"sigma_rad": 0.3, "fc_hz": 0.05, "alpha": alpha, **({"after_ghosts": 1.0} if after else {})}
    return Disturbance("phase_noise", params, onset_s, 0.01 if onset_s else 0.0, 0.0, disturbance_seed(1, 2, 3, 9))


NEW_ADDITIVE = {
    "pulsed_noise": Disturbance(
        "pulsed_noise",
        {"bw_hz": 1.0e6, "f_hz": 2.0e5, "prf_hz": 1000.0, "duty": 0.1},
        0.01,
        0.002,
        60.0,
        disturbance_seed(1, 2, 3, 5),
    ),
    "pulsed_cw": Disturbance(
        "pulsed_cw", {"f_hz": 3.3e5, "prf_hz": 1.0e4, "duty": 0.01}, 0.0, 0.0, 60.0, disturbance_seed(1, 2, 3, 6)
    ),
    "slow_noise": Disturbance(
        "slow_noise", {"bw_hz": 1.0e6, "env_sd_db": 3.0, "env_fc_hz": 5.0}, 0.0, 0.0, 60.0, disturbance_seed(1, 2, 3, 7)
    ),
    "ghost-dataless": _ghost(dataless=1.0),
    "ghost-screen": _ghost(screen_sigma_rad=0.6, screen_fc_hz=1.0),
    "ghost-code-offset": _ghost(code_offset_chips=511.25),
}


@pytest.mark.parametrize("name", sorted(NEW_ADDITIVE))
def test_new_additive_families_do_not_depend_on_chunking(name: str) -> None:
    d = NEW_ADDITIVE[name]
    n0, n = 12_345, 1 << 22  # off the block grid
    whole = render(d, n0, n, FS, N0)
    assert np.any(whole)
    for c in (1 << 18, 1 << 20, 1 << 22):
        parts = np.concatenate([render(d, n0 + s, min(c, n - s), FS, N0) for s in range(0, n, c)])
        assert np.array_equal(parts, whole), c


@pytest.mark.parametrize("name", sorted(NEW_ADDITIVE))
def test_new_additive_families_scale_exactly_with_the_gain(name: str) -> None:
    d = NEW_ADDITIVE[name]
    unit = unit_waveform(d, 777, 1 << 17, FS)
    assert np.array_equal(render(d, 777, 1 << 17, FS, N0), np.float64(gain(d.level_db_hz, N0)) * unit)


@pytest.mark.parametrize("alpha", [2.0, 3.0])
def test_power_law_common_phase_does_not_depend_on_chunking(alpha: float) -> None:
    d = _phase_noise(alpha, onset_s=0.2)
    whole = phase_process(d, 5, 1 << 22, FS)
    assert np.any(whole)
    for c in (1 << 18, 1 << 20):
        parts = np.concatenate([phase_process(d, 5 + s, c, FS) for s in range(0, 1 << 22, c)])
        assert np.array_equal(parts, whole), c


def test_pulsed_bursts_have_their_duty_cycle_rate_and_unit_mean_power() -> None:
    """Bursts are on for duty / PRF in every 1 / PRF at peak power 1 / duty (mean power 1). The gate cuts a running
    waveform: in a burst the samples are the ungated noise or CW of the same seed (the CW keeps its phase from burst
    to burst), times 1 / sqrt(duty)."""
    for name, rel in (("pulsed_noise", 0.03), ("pulsed_cw", 1e-3)):
        d = NEW_ADDITIVE[name]
        prf, duty = d.params["prf_hz"], d.params["duty"]
        x = unit_waveform(Disturbance(d.kind, d.params, 0.0, 0.0, 0.0, d.seed), 0, int(0.2 * FS), FS)
        on = np.abs(x) > 0
        running = Disturbance(name.removeprefix("pulsed_"), d.params, 0.0, 0.0, 0.0, d.seed)  # type: ignore[arg-type]
        np.testing.assert_allclose(x[on], unit_waveform(running, 0, x.size, FS)[on] / np.sqrt(duty), rtol=1e-12)
        assert np.mean(np.abs(x) ** 2) == pytest.approx(1.0, rel=rel), name
        assert on.mean() == pytest.approx(duty, abs=prf / FS), name  # at most one sample per burst
        edges = np.flatnonzero(np.diff(on.astype(np.int8)) == 1)
        assert np.allclose(np.diff(edges), FS / prf, atol=1), name  # one burst per period
        assert np.mean(np.abs(x[on]) ** 2) == pytest.approx(1.0 / duty, rel=rel), name


def test_pulse_train_offset_is_drawn_or_fixed() -> None:
    d = NEW_ADDITIVE["pulsed_cw"]
    fixed = Disturbance(d.kind, {**d.params, "offset_s": 2.5e-5}, 0.0, 0.0, 0.0, d.seed)
    on = np.abs(unit_waveform(fixed, 0, int(1e-3 * FS), FS)) > 0
    assert np.flatnonzero(on)[0] == round(2.5e-5 * FS)
    other = Disturbance(d.kind, d.params, 0.0, 0.0, 0.0, d.seed + 1)
    a, b = (np.abs(unit_waveform(x, 0, int(1e-3 * FS), FS)) > 0 for x in (d, other))
    assert not np.array_equal(a, b)  # the start offset is a realization's draw


def test_a_pulse_trains_start_is_refused_for_an_invalid_train() -> None:
    """`gate_start_s` refuses what the gate refuses (a missing or non-positive prf_hz, a duty outside (0, 1]), so
    experiments.e4.pulsed_cw_line_power cannot read a start the injector would never use."""
    d = NEW_ADDITIVE["pulsed_cw"]
    assert 0 <= F.gate_start_s(d) < 1 / d.params["prf_hz"]
    assert F.gate_start_s(Disturbance(d.kind, {**d.params, "offset_s": 2.5e-5}, 0.0, 0.0, 0.0, d.seed)) == 2.5e-5
    bad = ({"prf_hz": 0.0}, {"prf_hz": -100.0}, {"duty": 0.0}, {"duty": 1.5})
    missing = [{k: v for k, v in d.params.items() if k != key} for key in ("prf_hz", "duty")]
    for params in [{**d.params, **b} for b in bad] + missing:
        with pytest.raises(ValueError, match="a pulse train needs"):
            F.gate_start_s(Disturbance(d.kind, params, 0.0, 0.0, 0.0, d.seed))


def _grid_psd_check(fc: float, p: float, sigma: float, seed: int, stream: int) -> None:
    """The grid process against sigma^2 (f_c^2 + f^2)^(-p/2) / I, I its integral over all f: first differences
    (which flatten the steep spectrum against window leakage), Welch with Hann, in log-spaced bands."""
    x = sigma * F._slow_grid(seed, stream, fc, p)
    fg = F.SLOW_GRID_HZ
    integral = fc ** (1 - p) * np.sqrt(np.pi) * special.gamma((p - 1) / 2) / special.gamma(p / 2)
    f, pxx = signal.welch(np.diff(x), fs=fg, nperseg=1 << 15)  # one-sided
    want = 2 * sigma**2 * (fc**2 + f**2) ** (-p / 2) / integral * (2 * np.sin(np.pi * f / fg)) ** 2
    for lo in np.geomspace(max(4 * fc, 0.2), 100.0, 8)[:-1]:
        band = (f >= lo) & (f < 1.6 * lo)
        assert np.mean(pxx[band]) / np.mean(want[band]) == pytest.approx(1.0, rel=0.1), lo


def test_the_screen_integral_used_for_the_psd_check() -> None:
    """The check's normalisation, int (f_c^2 + f^2)^(-p/2) df = f_c^(1-p) sqrt(pi) Gamma((p-1)/2) / Gamma(p/2)."""
    import sympy as sp

    f, fc = sp.symbols("f f_c", positive=True)
    for p in (sp.Rational(5, 2), sp.Integer(2), sp.Integer(3)):
        got = 2 * sp.integrate((fc**2 + f**2) ** (-p / 2), (f, 0, sp.oo))
        want = fc ** (1 - p) * sp.sqrt(sp.pi) * sp.gamma((p - 1) / 2) / sp.gamma(p / 2)
        assert sp.simplify(got - want) == 0, p


@pytest.mark.parametrize(("fc", "p"), [(1.0, 2.5), (0.1, 2.5), (0.05, 2.0), (0.05, 3.0)])
def test_slow_grid_process_has_its_power_law_spectrum(fc: float, p: float) -> None:
    _grid_psd_check(fc, p, 0.6, 11, 5)


def test_slow_grid_process_has_unit_variance() -> None:
    """Normalised on the discrete grid: unit variance in expectation (8 draws of one period, corner 1 Hz)."""
    v = [float(np.var(F._slow_grid(s, 5, 1.0, 2.5))) for s in range(8)]
    assert np.mean(v) == pytest.approx(1.0, abs=0.03)


def test_slow_values_between_grid_points_are_interpolated_on_the_absolute_grid() -> None:
    x = F._slow_grid(3, 5, 1.0, 2.5)
    k = np.arange(100, 110)
    at_grid = F._slow_at(3, 5, 1.0, 2.5, k / F.SLOW_GRID_HZ)
    assert np.allclose(at_grid, x[k], atol=1e-12)
    mid = F._slow_at(3, 5, 1.0, 2.5, np.asarray((k + 0.25) / F.SLOW_GRID_HZ, dtype=np.float64))
    assert np.allclose(mid, 0.75 * x[k] + 0.25 * x[k + 1], atol=1e-12)


def test_slow_envelope_noise_is_band_limited_noise_times_a_lognormal_envelope() -> None:
    """a(t) = exp(s x(t) - s^2), x the unit grid process (Lorentzian, corner env_fc_hz), s = env_sd_db ln 10 / 20:
    E[a^2] = 1, and the envelope power's SD is env_sd_db."""
    d = NEW_ADDITIVE["slow_noise"]
    s = d.params["env_sd_db"] * np.log(10) / 20
    t = np.arange(777, 777 + (1 << 17)) / FS
    noise = Disturbance("noise", {"bw_hz": 1.0e6}, 0.0, 0.0, 60.0, d.seed)
    env = np.exp(s * F._slow_at(d.seed, F.ENVELOPE_STREAM, 5.0, 2.0, t) - s * s)
    np.testing.assert_allclose(unit_waveform(d, 777, 1 << 17, FS), unit_waveform(noise, 777, 1 << 17, FS) * env,
                               rtol=1e-12)  # fmt: skip
    a2 = np.exp(2 * s * F._slow_grid(d.seed, F.ENVELOPE_STREAM, 5.0, 2.0) - 2 * s * s)
    assert np.mean(a2) == pytest.approx(1.0, abs=0.02)
    assert np.std(10 * np.log10(a2)) == pytest.approx(3.0, rel=0.03)


def test_the_screen_rides_on_the_injected_ghost_and_on_its_phase() -> None:
    """phi_g: the screened ghost is the plain ghost times exp(j phi_g), and ghost_phase_rad (which truth reads) adds
    the same phi_g: RMS sigma, from the ghost's own seed."""
    plain, screened = _ghost(), NEW_ADDITIVE["ghost-screen"]
    n0, n = 3 * 65536 + 17, 400_000
    idx = np.arange(n0, n0 + n, dtype=np.int64)
    phi = np.angle(unit_waveform(screened, n0, n, FS) * np.conj(unit_waveform(plain, n0, n, FS)))
    d_theta = ghost_phase_rad(GhostSpec.of(screened), idx, FS) - ghost_phase_rad(GhostSpec.of(plain), idx, FS)
    assert np.std(d_theta) > 0.01
    np.testing.assert_allclose(phi, np.angle(np.exp(1j * d_theta)), atol=1e-9)
    np.testing.assert_array_equal(ghost_modulation(GhostSpec.of(screened), idx, FS), unit_waveform(screened, n0, n, FS))
    sp = GhostSpec.of(screened).screen
    assert sp is not None
    long_t = np.arange(0, 1 << 20) / F.SLOW_GRID_HZ
    assert np.std(sp.at(long_t)) == pytest.approx(0.6, rel=0.1)


def _track(acc_rad: np.ndarray, stamps: np.ndarray, fs: float) -> pa.Table:
    n = stamps.size
    return track_table(n, run_id=["r"] * n, channel=np.zeros(n), sys=["G"] * n, prn=np.full(n, 21), signal=["1C"] * n,
                       k=np.arange(n), sample_count=stamps, t_rx_s=stamps / fs, acc_phase_rad=acc_rad,
                       t_int_s=np.full(n, 1e-3))  # fmt: skip


def test_the_ghosts_truth_includes_its_screen() -> None:
    """A receiver that follows the screened ghost perfectly has zero error against its truth; against the plain
    ghost's phase it would show phi_g (RMS sigma = 0.6 rad)."""
    fs = 4.0e6
    stamps = np.arange(4_000, int(60 * fs), 4_000, dtype=np.uint64)
    screened = GhostSpec.of(NEW_ADDITIVE["ghost-screen"])
    plain = GhostSpec.of(_ghost())
    acc = -(ghost_phase_rad(screened, stamps.astype(np.int64), fs) + 2 * np.pi * 0.3)
    clock = TwinClock.identity(fs)
    good = ghost_truth(_track(acc, stamps, fs), screened, clock=clock, converge_s=5.0, truth_id="g")
    ok = good.column("valid").to_numpy()
    np.testing.assert_allclose(good.column("e_cyc").to_numpy()[ok], 0.0, atol=1e-9)
    bad = ghost_truth(_track(acc, stamps, fs), plain, clock=clock, converge_s=5.0, truth_id="g")
    assert np.std(bad.column("e_cyc").to_numpy()[ok]) * 2 * np.pi > 0.1


def test_a_dataless_ghost_has_no_bit_transitions() -> None:
    """The dataless ghost is the data ghost without its +-1 bits: its 1 ms prompts never change sign."""
    fs = 4.0e6
    params = {"prn": 9.0, "doppler_hz": 0.0, "doppler_rate_hzps": 0.0, "chip0": 0.0}
    data = Disturbance("ghost", params, 0.0, 0.0, 0.0, 2)
    dataless = Disturbance("ghost", {**params, "dataless": 1.0}, 0.0, 0.0, 0.0, 2)
    n = int(0.5 * fs)
    xd, x0 = unit_waveform(data, 0, n, fs), unit_waveform(dataless, 0, n, fs)
    ratio = np.real(xd * np.conj(x0))
    assert set(np.round(ratio).astype(int)) == {-1, 1}  # the bits, and only the bits, differ
    eta = Despreader(prn=9, fs_hz=fs, doppler_hz=0.0).despread(x0)
    assert np.all(np.real(eta * np.conj(eta[0])) > 0.99)
    eta_d = Despreader(prn=9, fs_hz=fs, doppler_hz=0.0).despread(xd)
    assert np.any(np.real(eta_d * np.conj(eta_d[0])) < -0.99)
    np.testing.assert_array_equal(ghost_modulation(GhostSpec.of(dataless), np.arange(n, dtype=np.int64), fs), x0)


def test_each_realization_gets_its_own_code_phase_and_an_independent_thermal_projection() -> None:
    """The offset shifts the code (and its bit edges) by any number of chips. Two realizations' ghosts project the same
    white noise to nearly uncorrelated values (the code's autocorrelation, tested below); one offset gives the same."""
    fs = 4.0e6
    offs = [ghost_code_offset_chips(disturbance_seed(20261029, 0, r, 0)) for r in range(1, 4)]
    assert all(0.0 <= o < 1023.0 for o in offs) and len(set(offs)) == 3
    assert offs[0] == ghost_code_offset_chips(disturbance_seed(20261029, 0, 1, 0))
    idx = np.arange(0, int(0.2 * fs), dtype=np.int64)
    base = GhostSpec.of(_ghost(dataless=1.0))
    shifted = [GhostSpec.of(_ghost(dataless=1.0, code_offset_chips=o)) for o in offs]
    np.testing.assert_allclose(ghost_code_chips(shifted[0], idx, fs) - ghost_code_chips(base, idx, fs), offs[0],
                               atol=1e-6)  # fmt: skip
    rng = np.random.default_rng(1)
    w = (rng.standard_normal(idx.size) + 1j * rng.standard_normal(idx.size)) / np.sqrt(2)
    per_ms = int(1e-3 * fs)

    def prompts(g: GhostSpec) -> np.ndarray:
        return (w * np.conj(ghost_modulation(g, idx, fs))).reshape(-1, per_ms).sum(axis=1)

    z = [prompts(g) for g in shifted]
    n = z[0].size
    for i in range(3):
        for j in range(i + 1, 3):
            rho = abs(np.vdot(z[i], z[j])) / np.sqrt(np.vdot(z[i], z[i]).real * np.vdot(z[j], z[j]).real)
            assert rho < 4 / np.sqrt(n), (i, j)
    np.testing.assert_array_equal(prompts(shifted[0]), z[0])


def test_by_default_the_common_phase_does_not_reach_the_ghosts() -> None:
    """The common-mode phase rotates the recording and the additive interference; the ghosts are added after it."""
    g, ph = _ghost(), _phase_noise(2.0)
    x, _ = _injected(None, [g, ph], 1000, 1 << 18, FS, N0, None)
    np.testing.assert_array_equal(x, render(g, 1000, 1 << 18, FS, N0))
    assert ghost_specs([g, ph]) == [GhostSpec.of(g)]


@pytest.mark.parametrize("kind", ["phase_noise", "phase"])
def test_a_common_phase_after_the_ghosts_reaches_them_and_their_truth(kind: str) -> None:
    """With `after_ghosts` the common-mode phase rotates the whole stream, ghosts included; ghost_specs hands truth each
    ghost with that phase in its own (ghost_phase_rad adds it, ghost_modulation is the ghost as the twin carries it)."""
    g = _ghost(dataless=1.0)
    if kind == "phase_noise":
        ph = _phase_noise(3.0, after=True, onset_s=0.01)
    else:
        tones = {"n_tones": 3.0, "f_min_hz": 1.0, "f_max_hz": 20.0, "a_rad": 0.2, "after_ghosts": 1.0}
        ph = Disturbance("phase", tones, 0.0, 0.0, 0.0, 9)
    lo, n = 1000, 1 << 18
    x, _ = _injected(None, [g, ph], lo, n, FS, N0, None)
    (spec,) = ghost_specs([g, ph])
    assert spec.after == (ph,)
    idx = np.arange(lo, lo + n, dtype=np.int64)
    amp = gain(g.level_db_hz, N0)
    np.testing.assert_allclose(x, amp * ghost_modulation(spec, idx, FS), rtol=0, atol=1e-12 * amp)
    np.testing.assert_allclose(ghost_phase_rad(spec, idx, FS) - ghost_phase_rad(GhostSpec.of(g), idx, FS),
                               phase_process(ph, lo, n, FS), atol=1e-9)  # fmt: skip
    assert np.std(phase_process(ph, lo, n, FS)) > 1e-3


def test_order_and_clean_twin_of_the_new_kinds() -> None:
    """The clean twin silences every new disturbance and keeps the ghost (dataless, code phase) without its screen."""
    ds = [NEW_ADDITIVE["ghost-screen"], _phase_noise(2.0, after=True), NEW_ADDITIVE["slow_noise"],
          Disturbance("phase", {"n_tones": 1.0, "f_min_hz": 4.0, "f_max_hz": 4.0, "a_rad": 0.4}, 0.0, 0.0, 0.0, 22),
          NEW_ADDITIVE["pulsed_cw"], _ghost(dataless=1.0, code_offset_chips=7.5)]  # fmt: skip
    clean = clean_twin(ds)
    assert clean[0].params["screen_sigma_rad"] == 0.0 and GhostSpec.of(clean[0]).screen is None
    assert clean[1].params["sigma_rad"] == 0.0 and clean[3].params["a_rad"] == 0.0
    assert clean[2].level_db_hz == -np.inf and clean[4].level_db_hz == -np.inf
    assert clean[5] == ds[5]


def test_report_order_puts_the_after_ghosts_phase_last(fgi_source: IQSource, tmp_path: Path) -> None:
    ds = [_phase_noise(2.0, after=True), *_tone_unit(), NEW_ADDITIVE["pulsed_noise"]]
    rep = inject(fgi_source, ds, MODE_A, SinkSpec("file", tmp_path / "o.bin"), n0_per_hz=N0_A)
    assert rep.order == ("pulsed_noise", "phase", "ghost", "ghost", "phase_noise")


def test_a_unit_with_every_new_family_does_not_depend_on_chunks_or_workers(fgi_source: IQSource,
                                                                           tmp_path: Path) -> None:  # fmt: skip
    ghosts = [Disturbance(g.kind, {**g.params, "dataless": 1.0, "screen_sigma_rad": 0.3, "screen_fc_hz": 0.5,
                                   "code_offset_chips": 100.0 * i + 0.5}, 0.0, 0.0, 45.0, g.seed)
              for i, g in enumerate(_e2v3_ghosts())]  # fmt: skip
    ds = [*ghosts, _phase_noise(3.0, after=True, onset_s=0.03),
          Disturbance("slow_noise", {"bw_hz": 2.0e6, "env_sd_db": 2.0, "env_fc_hz": 1.0}, 0.05, 0.01, 65.0, 31),
          Disturbance("pulsed_noise", {"bw_hz": 2.0e6, "prf_hz": 1e3, "duty": 0.1}, 0.02, 0.0, 60.0, 32)]  # fmt: skip
    shas = {inject(fgi_source, ds, MODE_A, SinkSpec("file", tmp_path / f"o{c}.bin"), n0_per_hz=N0_A,
                   chunk=c).output_sha256 for c in (1 << 18, 1 << 20)}  # fmt: skip
    shas.add(inject(fgi_source, ds, MODE_A, SinkSpec("file", tmp_path / "w.bin"), n0_per_hz=N0_A,
                    workers=2).output_sha256)  # fmt: skip
    assert len(shas) == 1


@pytest.mark.parametrize(("sigma", "fc", "share"), [(0.1, 0.1, 0.0095), (0.1, 1.0, 0.28), (0.3, 0.1, 0.085),
                                                (0.6, 1.0, 10.1)])  # fmt: skip
def test_what_the_default_loop_leaves_of_a_screen(sigma: float, fc: float, share: float) -> None:
    """The default loop (35 Hz, T = 1 ms, kappa = 1/2) reports H phibar of the screen at the block start, where truth
    reads phi. What it leaves, H phibar - phi, as a share of B3's thermal variance at 45 dB-Hz, by the frequency-domain
    sum over the grid process's own spectrum, against a Monte Carlo of the loop's recursion on two draws of it (one
    grid step is one 1 ms integration, so phibar is the mean of the interpolation's two ends)."""
    loop = CarrierLoop.gnsssdr(35.0, 1e-3)
    b3 = loop.bn_eff_hz() / 10**4.5 * (1 + 1 / (2e-3 * 10**4.5))
    f = np.fft.fftfreq(F.SLOW_GRID_N, 1e-3)
    w = 2 * np.pi * f * 1e-3
    left = np.abs(loop.freq_response(w, "phase") * (1 + np.exp(1j * w)) / 2 - 1) ** 2
    weight = (fc**2 + f**2) ** (-1.25)
    predicted = float(np.sum(left * sigma**2 * weight / weight.sum())) / b3
    mc = []
    for seed in (0, 1):
        x = sigma * F._slow_grid(seed, F.SCREEN_STREAM, fc, 2.5)
        e = loop.filter(0.5 * (x + np.roll(x, -1)) / (2 * np.pi), "phase") * 2 * np.pi - x
        mc.append(float(np.var(e[20_000:])) / b3)
    assert np.mean(mc) == pytest.approx(predicted, rel=0.03)
    assert predicted == pytest.approx(share, rel=0.03)


def test_a_screen_seed_draws_a_new_screen_and_keeps_the_rest_of_the_ghost() -> None:
    """Two ghosts of one seed (psi_0, bits, code) with their own `screen_seed` differ in the screen only; without the
    key the screen is the one drawn before the key existed (the pinned `ghost-screen` waveform)."""
    n0, n = 3 * 65536 + 17, 400_000
    idx = np.arange(n0, n0 + n, dtype=np.int64)
    plain = _ghost()
    a, b = (_ghost(screen_sigma_rad=0.6, screen_fc_hz=1.0, screen_seed=float(r)) for r in (1, 2))
    sa, sb = GhostSpec.of(a).screen, GhostSpec.of(b).screen
    assert sa is not None and sb is not None
    t = idx / FS
    assert np.std(sa.at(t) - sb.at(t)) > 0.05  # different screens (RMS 0.6 rad each)
    for d, sc in ((a, sa), (b, sb)):
        unscreened = unit_waveform(d, n0, n, FS) * np.exp(-1j * sc.at(t))
        np.testing.assert_allclose(unscreened, unit_waveform(plain, n0, n, FS), atol=1e-9)
        np.testing.assert_allclose(ghost_phase_rad(GhostSpec.of(d), idx, FS) - sc.at(t),
                                   ghost_phase_rad(GhostSpec.of(plain), idx, FS), atol=1e-9)  # fmt: skip
    default = GhostSpec.of(NEW_ADDITIVE["ghost-screen"]).screen
    assert default is not None and default.key == ()
    for bad in (1.5, -1.0, 2.0**53):
        with pytest.raises(ValueError, match="screen_seed"):
            GhostSpec.of(_ghost(screen_sigma_rad=0.6, screen_fc_hz=1.0, screen_seed=bad))


def _circular_gaps(x: np.ndarray) -> np.ndarray:
    """Every pairwise distance around the 1023-chip circle."""
    d = np.abs(x[:, None] - x[None, :]) % 1023.0
    d = np.minimum(d, 1023.0 - d)
    return d[np.triu_indices(x.size, 1)]


@pytest.mark.parametrize("k", [21, 51, 511])
def test_code_offsets_for_a_set_of_realizations_keep_their_separation(k: int) -> None:
    """K offsets on [0, 1023), every two at least 2 chips (or the given separation) apart around the code's circle,
    deterministic from the seed; a separation under 2 chips, or one that cannot fit, is refused."""
    for seed in range(5):
        x = ghost_code_offsets_chips(seed, k)
        assert x.shape == (k,) and np.all((x >= 0.0) & (x < 1023.0))
        assert _circular_gaps(x).min() >= 2.0 - 1e-9
        np.testing.assert_array_equal(x, ghost_code_offsets_chips(seed, k))
        assert not np.array_equal(x, ghost_code_offsets_chips(seed + 1, k))
    wide = ghost_code_offsets_chips(7, 21, 30.0)
    assert _circular_gaps(wide).min() >= 30.0 - 1e-9
    with pytest.raises(ValueError, match="at least 2 chips"):
        ghost_code_offsets_chips(0, 21, 1.0)
    with pytest.raises(ValueError, match="do not fit"):
        ghost_code_offsets_chips(0, 512)


@pytest.mark.parametrize("prn", [31, 32])
def test_thermal_projections_correlate_as_the_code_autocorrelation(prn: int) -> None:
    """Two realizations' projections of the same white noise correlate as the replicas' inner product over an
    integration, the C/A autocorrelation at their offset: 1 - |delta| within a chip, and beyond a chip at most the
    sidelobes: 65/1023 = 0.0635 for PRNs 31 and 32 in theory, 0.0641 (PRN 31) and 0.0638 (PRN 32) on the injector's
    sampled replica (a few chip edges fall one sample off in float), under a bound of 0.065. At FGI's 30.69 MS/s a
    chip is 30 samples, so every offset of a whole number of samples is a circular shift of one dataless code period
    (zero Doppler); with the ghosts' Doppler the inner product moves by under 1e-3 (four offsets)."""
    fs, per = 30.69e6, 30_690
    idx = np.arange(per, dtype=np.int64)
    base = ghost_modulation(GhostSpec(prn, 0.0, 0.0, 45.0, 0.0, 1, dataless=True), idx, fs)
    r = np.fft.ifft(np.fft.fft(base) * np.conj(np.fft.fft(base))).real / per  # shift k samples = k / 30 chips
    lag = np.minimum(np.arange(per), per - np.arange(per)) / 30.0
    assert 65 / 1023 - 1e-9 <= np.max(np.abs(r[lag >= 1.0])) <= 0.065
    np.testing.assert_allclose(r[lag < 1.0], 1.0 - lag[lag < 1.0], atol=65 / 1023)
    assert r[9] == pytest.approx(0.7, abs=0.07)  # 0.3 chip
    for delta in (0.3, 1.0, 2.5, 117.2):  # whole numbers of samples
        g1 = GhostSpec(prn, -2440.0, 0.0, 45.0, 17.3, 1, dataless=True)
        g2 = GhostSpec(prn, -2440.0, 0.0, 45.0, 17.3, 1, dataless=True, code_offset_chips=delta)
        rho = float(np.real(np.vdot(ghost_modulation(g1, idx, fs), ghost_modulation(g2, idx, fs)))) / per
        assert rho == pytest.approx(float(r[round(delta * 30)]), abs=1e-3), delta


def test_independent_uniform_offsets_often_fall_within_a_chip() -> None:
    """Why the set draw exists: K uniform offsets put some pair within 1 chip with probability
    1 - (1 - K / 1023)^(K - 1), 0.34 at K = 21 and 0.92 at K = 51 (Monte Carlo, 4000 sets)."""
    rng = np.random.default_rng(5)
    for k, want in ((21, 0.34), (51, 0.92)):
        exact = 1 - (1 - k / 1023) ** (k - 1)
        assert exact == pytest.approx(want, abs=0.005)
        hits = [_circular_gaps(rng.uniform(0, 1023, k)).min() < 1.0 for _ in range(4000)]
        assert np.mean(hits) == pytest.approx(exact, abs=4 * np.sqrt(exact * (1 - exact) / 4000))
