"""Production Lambda (`uq/circularity.py`): band, statistic, calibration, coherence, verdict.

The simulated cases run `sim.correlator.track` (Costas discriminator, the default loop at a configured 35 Hz, T = 1 ms,
kappa = 1/2) on 8 channels of 39 s at 45 dB-Hz, with no data bits. d is the discriminator in radians and m the
in-phase residual normalised by its window mean.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from scipy import optimize
from scipy.signal import windows

from gnssaudit.sim.correlator import TrackingConfig, thermal_noise, track
from gnssaudit.uq import circularity as circ
from gnssaudit.uq.baselines import Flag
from gnssaudit.uq.loop import CarrierLoop
from review.s10_statistics import lambda_stat
from tests import helpers

T = 1e-3
W_S = 2.0
N_WIN = 2000
S37_JSON = Path(__file__).resolve().parents[2] / "review" / "results" / "s37_iw_default_loop.json"
C = circ.Circularity


loop35 = helpers.loop35  # the fixture, registered in this module by name


# ------------------------------------------------------------------------------------------------ band
def test_band_at_the_default_and_5_hz_loops_is_s37s() -> None:
    q5 = json.loads(S37_JSON.read_text())["q5_lambda_e5"]
    for bn, key in ((35.0, "band_35Hz"), (5.0, "band_5Hz")):
        band = circ.lambda_band(CarrierLoop.gnsssdr(bn, T), W_S)
        assert [band.lo_hz, band.hi_hz, band.n_bins] == q5[key]
    band = circ.lambda_band(CarrierLoop.gnsssdr(35.0, T), W_S)
    assert (band.lo_hz, band.hi_hz, band.n_bins) == (15.5, 50.0, 70)


def half_power_hz(loop: CarrierLoop, lo: float, hi: float) -> float:
    """The frequency in [lo, hi] where |H_d|^2 = 1/2."""

    def excess(f: float) -> float:
        return float(np.abs(loop.freq_response(np.array([2 * np.pi * f * T]), "disc"))[0] ** 2 - 0.5)

    return cast(float, optimize.brentq(excess, lo, hi, xtol=1e-10))


@pytest.mark.parametrize("w_s", [1.0, 2.0, 5.0])
def test_band_starts_where_the_loop_puts_half_power_into_d(loop35: CarrierLoop, w_s: float) -> None:
    # |H_d|^2 = 1/2 at about 15.1 Hz: the band's first bin is the first grid frequency at or above it
    f_half = half_power_hz(loop35, 5.0, 20.0)
    band = circ.lambda_band(loop35, w_s)
    assert band.lo_hz - 1 / w_s < f_half <= band.lo_hz
    assert band.hi_hz == 50.0
    assert band.n_bins == round((50.0 - band.lo_hz) * w_s) + 1
    assert np.all(band.hd2 >= 0.5)


def test_band_refuses_a_window_off_the_sample_grid(loop35: CarrierLoop) -> None:
    with pytest.raises(ValueError, match="whole number"):
        circ.lambda_band(loop35, 2.0005)


@pytest.mark.parametrize("w_s", [1.0, 2.0, 5.0])
def test_low_band_is_the_loops_tracking_band_resolved_from_dc(loop35: CarrierLoop, w_s: float) -> None:
    # |H_d|^2 < 1/2: from 2 NW / W, where a bin's DPSS main lobe clears that of DC, to just below the Lambda band
    band = circ.low_band(loop35, w_s)
    assert band.lo_hz == pytest.approx(2 * 4.0 / w_s)
    assert band.hi_hz + 1 / w_s == pytest.approx(circ.lambda_band(loop35, w_s).lo_hz)
    assert np.all(band.hd2 < 0.5)
    assert band.n_bins >= 2 * 4.0
    if w_s == 2.0:
        assert (band.lo_hz, band.hi_hz, band.n_bins) == (4.0, 15.0, 23)


def test_low_band_refuses_a_tracking_band_the_window_does_not_resolve() -> None:
    loop5 = CarrierLoop.gnsssdr(5.0, T)
    assert 2.1 < half_power_hz(loop5, 0.5, 10.0) < 2.2  # its tracking band, |H_d|^2 < 1/2, ends at 2.1 Hz
    with pytest.raises(ValueError, match="empty"):
        circ.low_band(loop5, 2.0)  # 2 NW / W = 4 Hz
    with pytest.raises(ValueError, match="fewer than 2 NW"):
        circ.low_band(loop5, 5.0)  # 1.6 to 2.0 Hz, 3 bins


# ------------------------------------------------------------------------------------------------ statistic
def _white_null(loop: CarrierLoop, n_windows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = loop.filter(rng.standard_normal(20_000 + n_windows * N_WIN), "disc")[20_000:]
    return d, rng.standard_normal(n_windows * N_WIN)


def test_lambda_is_s10s_statistic_on_each_window_less_its_mean(loop35: CarrierLoop) -> None:
    d, m = _white_null(loop35, 3, seed=1)
    d, m = d + 0.3, m - 0.2  # offsets that the production statistic removes per window
    lam = circ.lambda_windows(d, m, loop35, window_s=W_S)
    tapers = np.asarray(windows.dpss(N_WIN, 4.0, 7))
    f = np.fft.rfftfreq(N_WIN, T)
    hd2 = np.abs(loop35.freq_response(2 * np.pi * f * T, "disc")) ** 2
    sel = (hd2 >= 0.5) & (f <= 50.0)
    assert lam.shape == (3,)
    for w in range(3):
        dw, mw = d[w * N_WIN : (w + 1) * N_WIN], m[w * N_WIN : (w + 1) * N_WIN]
        assert lam[w] == pytest.approx(lambda_stat(dw - dw.mean(), mw - mw.mean(), hd2, sel, tapers), rel=1e-12)


def test_lambda_does_not_see_a_window_mean() -> None:
    # at the 5 Hz loop the band starts at 2.5 Hz, where the 7th taper leaks a DC offset at -19 dB relative to the first
    # taper's DC gain
    loop5 = CarrierLoop.gnsssdr(5.0, T)
    d, m = _white_null(loop5, 4, seed=2)
    ref = circ.lambda_windows(d, m, loop5, window_s=W_S)
    assert circ.lambda_windows(d + 5.0, m - 5.0, loop5, window_s=W_S) == pytest.approx(ref, abs=1e-9)


def test_lambda_runs_on_leading_channel_axes_and_drops_a_partial_window(loop35: CarrierLoop) -> None:
    rng = np.random.default_rng(3)
    d = rng.standard_normal((2, 3, 2 * N_WIN + 500))
    m = rng.standard_normal((2, 3, 2 * N_WIN + 500))
    lam = circ.lambda_windows(d, m, loop35, window_s=W_S)
    assert lam.shape == (2, 3, 2)
    assert lam[1, 2] == pytest.approx(circ.lambda_windows(d[1, 2], m[1, 2], loop35, window_s=W_S), rel=1e-12)


def test_lambda_refuses_mismatched_inputs(loop35: CarrierLoop) -> None:
    with pytest.raises(ValueError, match="shape"):
        circ.lambda_windows(np.zeros(4000), np.zeros(3999), loop35, window_s=W_S)


def test_nominal_variance_is_two_trigamma_over_bins() -> None:
    # s10: 2 psi'(7) / 70 = 0.0043870 at the default loop; L = 2 NW - 1
    assert circ.n_tapers(4.0) == 7
    assert circ.nominal_variance(70, 7) == pytest.approx(0.0043870050845525015, rel=1e-12)


# ------------------------------------------------------------------------------------------------ calibration
def test_null_calibration_fits_mean_and_variance_and_standardises() -> None:
    lam = np.random.default_rng(4).normal(0.03, 0.2, size=(5, 40))
    cal = circ.NullCalibration.fit(lam)
    assert cal.n_windows == 200
    assert cal.mean == pytest.approx(lam.mean())
    assert cal.var == pytest.approx(lam.var(ddof=1))
    z = cal.z(lam)
    assert z.shape == lam.shape
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.var(ddof=1) == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [np.array([0.1, np.nan, 0.2]), np.array([0.1]), np.array([0.2, 0.2, 0.2])])
def test_null_calibration_refuses_non_finite_short_or_constant_input(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        circ.NullCalibration.fit(bad)


# ------------------------------------------------------------------------------------------------ coherence
def test_independent_white_channels_have_coherence_one_over_l(loop35: CarrierLoop) -> None:
    # magnitude-squared coherence of L independent complex Gaussian eigencoefficient pairs is Beta(1, L - 1)
    rng = np.random.default_rng(5)
    n_ch, n_w = 6, 60
    x = rng.standard_normal((n_ch, n_w * N_WIN))
    y = rng.standard_normal((n_ch, n_w * N_WIN))
    coh = circ.coherence(x, y, loop35, window_s=W_S)
    assert coh.coh_d.shape == coh.coh_m.shape == (n_ch, n_w)
    for c in (coh.coh_d, coh.coh_m):
        per_window = c.mean(axis=0)  # windows are independent; channels within a window share pairs
        se = per_window.std(ddof=1) / np.sqrt(n_w)
        assert abs(per_window.mean() - 1 / 7) <= 4 * se


def test_coherence_is_one_for_identical_channels(loop35: CarrierLoop) -> None:
    x = np.random.default_rng(6).standard_normal((1, 2 * N_WIN))
    coh = circ.coherence(np.repeat(x, 3, axis=0), np.repeat(2 * x, 3, axis=0), loop35, window_s=W_S)
    assert coh.coh_d == pytest.approx(1.0, abs=1e-12)
    assert coh.coh_m == pytest.approx(1.0, abs=1e-12)


def test_coherence_band_is_low_by_default_and_lambda_by_name(loop35: CarrierLoop) -> None:
    rng = np.random.default_rng(7)
    x, y = rng.standard_normal((3, 2 * N_WIN)), rng.standard_normal((3, 2 * N_WIN))
    default = circ.coherence(x, y, loop35, window_s=W_S)
    low = circ.coherence(x, y, loop35, window_s=W_S, band=circ.low_band(loop35, W_S))
    by_name = circ.coherence(x, y, loop35, window_s=W_S, band="lambda")
    by_band = circ.coherence(x, y, loop35, window_s=W_S, band=circ.lambda_band(loop35, W_S))
    for a, b in ((default, low), (by_name, by_band)):
        assert a.coh_d == pytest.approx(b.coh_d, rel=1e-12)
        assert a.coh_m == pytest.approx(b.coh_m, rel=1e-12)
    assert not np.allclose(default.coh_d, by_name.coh_d)
    with pytest.raises(ValueError, match="grid"):
        circ.coherence(x, y, loop35, window_s=W_S, band=circ.low_band(loop35, 1.0))
    with pytest.raises(ValueError, match="unknown"):
        circ.coherence(x, y, loop35, window_s=W_S, band=cast(Any, "high"))


def test_coherence_needs_two_channels(loop35: CarrierLoop) -> None:
    with pytest.raises(ValueError, match="two channels"):
        circ.coherence(np.zeros((1, N_WIN)), np.zeros((1, N_WIN)), loop35, window_s=W_S)


# ------------------------------------------------------------------------------------------------ verdict (table)
def test_verdict_maps_lambda_and_coherence_to_the_kind_of_process() -> None:
    """Lambda in the null is additive; above it phase, common-mode if d is coherent; below it amplitude, read with m."""
    cal = circ.NullCalibration(mean=0.1, var=0.04, n_windows=1000)
    lam = 0.1 + 0.2 * np.array([0.0, 0.0, 4.0, 4.0, 4.0, 4.0, -4.0, -4.0, -4.0, -4.0])
    coh_d = np.array([0.9, 0.1, 0.9, 0.9, 0.1, 0.1, 0.9, 0.1, 0.9, 0.1])
    coh_m = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.1])
    v = circ.verdict(lam, circ.Coherence(coh_d=coh_d, coh_m=coh_m), cal)
    expected = [C.ADDITIVE, C.ADDITIVE, C.COMMON_PHASE, C.COMMON_PHASE, C.SATELLITE_PHASE, C.SATELLITE_PHASE,
                C.COMMON_AMPLITUDE, C.COMMON_AMPLITUDE, C.SATELLITE_AMPLITUDE, C.SATELLITE_AMPLITUDE]  # fmt: skip
    assert v.kind.tolist() == [int(k) for k in expected]
    assert v.flags.dtype == np.uint32
    assert v.flags.tolist() == [0, 0] + [int(Flag.CIRCULARITY)] * 8
    assert set(circ.ACTIONS) == set(C)


def test_verdict_is_a_two_sided_test_at_alpha() -> None:
    cal = circ.NullCalibration(mean=0.0, var=1.0, n_windows=1000)
    coh = circ.Coherence(coh_d=np.zeros(4), coh_m=np.zeros(4))
    lam = np.array([1.95, 1.97, -1.95, -1.97])
    assert circ.verdict(lam, coh, cal).flags.tolist() == [0, 16, 0, 16]
    assert circ.verdict(lam, coh, cal, alpha=0.01).flags.tolist() == [0, 0, 0, 0]


def test_verdict_refuses_non_finite_input() -> None:
    cal = circ.NullCalibration(mean=0.0, var=1.0, n_windows=1000)
    with pytest.raises(ValueError, match="finite"):
        circ.verdict(np.array([0.0, np.nan]), circ.Coherence(coh_d=np.zeros(2), coh_m=np.zeros(2)), cal)


# ------------------------------------------------------------------------------------------------ simulated tracking
SIM_CH = 8
SIM_BURN = 1000
SIM_WINDOWS = 19
SIM_K = SIM_BURN + SIM_WINDOWS * N_WIN
CN0_DBHZ = 45.0
CN0_LOW_DBHZ = 35.0  # the case `clean_35dBHz`
SIM_CFG = TrackingConfig(bn_hz=35.0, t_s=T, pilot=False)


def _shaped(rng: np.random.Generator, rows: int, psd: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Stationary Gaussian rows with two-sided PSD psd(f) (units^2/Hz), by FFT shaping."""
    f = np.fft.fftfreq(SIM_K, T)
    g = np.sqrt(psd(f) / T)
    return np.fft.ifft(np.fft.fft(rng.standard_normal((rows, SIM_K)), axis=1) * g, axis=1).real


def phase_screen_rad(rng: np.random.Generator, rows: int, sigma: float = 0.3, fc: float = 10.0) -> np.ndarray:
    """(f_c^2 + f^2)^(-5/4) normalised to sigma^2 (s37's phase screen, p = 2.5)."""
    c = sigma**2 * fc**1.5 * math.gamma(1.25) / (math.sqrt(math.pi) * math.gamma(0.75))
    return _shaped(rng, rows, lambda f: c * (fc**2 + f**2) ** -1.25)


def amplitude_process(rng: np.random.Generator, rows: int, rms: float = 0.15, fc: float = 30.0) -> np.ndarray:
    """A Lorentzian (AR(1)-like) amplitude process of RMS rms and corner fc (s37's amplitude process)."""
    return _shaped(rng, rows, lambda f: rms**2 / (np.pi * fc) / (1 + (f / fc) ** 2))


def disturbance(case: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(theta in cycles, amplitude) for one case's SIM_CH channels."""
    theta = np.zeros((SIM_CH, SIM_K))
    amp = np.ones((SIM_CH, SIM_K))
    if case == "phase_satellite":
        theta = phase_screen_rad(rng, SIM_CH) / (2 * np.pi)
    elif case == "phase_common":
        theta = np.repeat(phase_screen_rad(rng, 1) / (2 * np.pi), SIM_CH, axis=0)
    elif case == "phase_satellite_weak":
        theta = phase_screen_rad(rng, SIM_CH, sigma=0.1) / (2 * np.pi)
    elif case == "phase_common_weak":
        theta = np.repeat(phase_screen_rad(rng, 1, sigma=0.1) / (2 * np.pi), SIM_CH, axis=0)
    elif case == "amplitude_satellite":
        amp = 1 + amplitude_process(rng, SIM_CH)
    elif case == "amplitude_common":
        amp = np.repeat(1 + amplitude_process(rng, 1), SIM_CH, axis=0)
    return theta, amp


def simulate(cases: tuple[str, ...], seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(d in radians, m) per case; all cases run in one `track` call, each on its own SIM_CH channels and draws."""
    rngs = [np.random.default_rng([seed, i]) for i in range(len(cases))]
    parts = [disturbance(case, rng) for case, rng in zip(cases, rngs, strict=True)]
    cn0 = [CN0_LOW_DBHZ if case.endswith("35dBHz") else CN0_DBHZ for case in cases]
    eta = np.concatenate(
        [thermal_noise(rng, (SIM_CH, SIM_K), 10 ** (c / 10), T) for c, rng in zip(cn0, rngs, strict=True)]
    )
    out = track(SIM_CFG, np.concatenate([p[0] for p in parts]), eta, amplitude=np.concatenate([p[1] for p in parts]))
    res = {}
    for i, case in enumerate(cases):
        rows = slice(i * SIM_CH, (i + 1) * SIM_CH)
        d = 2 * np.pi * out.d[rows, SIM_BURN:]
        ib = out.prompt.real[rows, SIM_BURN:].reshape(SIM_CH, SIM_WINDOWS, N_WIN)
        res[case] = (d, (ib / ib.mean(axis=-1, keepdims=True) - 1).reshape(SIM_CH, -1))
    return res


Sims = dict[str, tuple[np.ndarray, circ.Coherence]]
RawSims = dict[str, tuple[np.ndarray, np.ndarray]]
CASES = ("clean_fit", "clean", "phase_satellite", "phase_common", "amplitude_satellite", "amplitude_common",
         "clean_35dBHz", "phase_satellite_weak", "phase_common_weak")  # fmt: skip


@pytest.fixture(scope="module")
def raw_sims() -> RawSims:
    return simulate(CASES, seed=4000)


@pytest.fixture(scope="module")
def sims(raw_sims: RawSims, loop35: CarrierLoop) -> Sims:
    """Lambda and the coherences on the default (low) band, per case."""
    return {
        case: (circ.lambda_windows(d, m, loop35, window_s=W_S), circ.coherence(d, m, loop35, window_s=W_S))
        for case, (d, m) in raw_sims.items()
    }


@pytest.fixture(scope="module")
def clean_null(sims: Sims) -> circ.NullCalibration:
    return circ.NullCalibration.fit(sims["clean_fit"][0])  # the null is fitted on clean twins


def _shift_in_se(lam: np.ndarray, cal: circ.NullCalibration) -> float:
    """Mean Lambda against the null mean, in standard errors of the window mean under the calibrated null."""
    return float((lam.mean() - cal.mean) / np.sqrt(cal.var / lam.size))


@pytest.mark.parametrize("case", ["phase_satellite", "phase_common"])
def test_phase_only_process_gives_positive_lambda(sims: Sims, clean_null: circ.NullCalibration, case: str) -> None:
    lam, _ = sims[case]
    assert _shift_in_se(lam, clean_null) > 5.0
    assert np.mean(lam > clean_null.mean) > 0.9


@pytest.mark.parametrize("case", ["amplitude_satellite", "amplitude_common"])
def test_amplitude_only_process_gives_negative_lambda(sims: Sims, clean_null: circ.NullCalibration, case: str) -> None:
    lam, _ = sims[case]
    assert _shift_in_se(lam, clean_null) < -5.0
    assert np.mean(lam < clean_null.mean) > 0.9


def test_common_mode_phase_gives_high_coherence_of_d(sims: Sims) -> None:
    common, satellite = sims["phase_common"][1], sims["phase_satellite"][1]
    assert np.mean(common.coh_d) > circ.COH_HIGH
    assert np.mean(common.coh_d > circ.COH_HIGH) > 0.9
    assert np.mean(satellite.coh_d) < circ.COH_HIGH
    assert np.mean(satellite.coh_d < circ.COH_HIGH) > 0.9


def test_common_red_phase_screen_gets_high_coherence_of_d_at_the_default_band(
    raw_sims: RawSims, sims: Sims, loop35: CarrierLoop
) -> None:
    # a weak red phase screen (0.1 rad, corner 10 Hz) dominates thermal more at low frequency than in the Lambda band
    common, satellite = sims["phase_common_weak"][1], sims["phase_satellite_weak"][1]
    assert np.mean(common.coh_d > circ.COH_HIGH) > 0.9
    assert np.mean(satellite.coh_d < circ.COH_HIGH) > 0.9
    d, m = raw_sims["phase_common_weak"]
    assert common.coh_d.mean() > circ.coherence(d, m, loop35, window_s=W_S, band="lambda").coh_d.mean()


def test_common_mode_amplitude_gives_high_coherence_of_m(sims: Sims) -> None:
    common, satellite = sims["amplitude_common"][1], sims["amplitude_satellite"][1]
    assert np.mean(common.coh_m > circ.COH_HIGH) > 0.9
    assert np.mean(satellite.coh_m < circ.COH_HIGH) > 0.9


@pytest.mark.parametrize(
    ("case", "kind"),
    [
        ("clean", C.ADDITIVE),
        ("phase_satellite", C.SATELLITE_PHASE),
        ("phase_common", C.COMMON_PHASE),
        ("phase_satellite_weak", C.SATELLITE_PHASE),
        ("phase_common_weak", C.COMMON_PHASE),
        ("amplitude_satellite", C.SATELLITE_AMPLITUDE),
        ("amplitude_common", C.COMMON_AMPLITUDE),
    ],
)
def test_verdict_on_simulated_tracking(
    sims: Sims, clean_null: circ.NullCalibration, case: str, kind: circ.Circularity
) -> None:
    lam, coh = sims[case]
    v = circ.verdict(lam, coh, clean_null)
    assert np.mean(v.kind == kind) > 0.85
    flagged = (v.flags & np.uint32(Flag.CIRCULARITY)) != 0
    assert np.array_equal(flagged, v.kind != C.ADDITIVE)


def test_clean_null_mean_rises_as_c_n0_falls(sims: Sims, clean_null: circ.NullCalibration) -> None:
    # Direction only. A proposed mechanism gives the sign but not the size: atan(Q / I) has a second-order term of about
    # -n_Q n_I, adding power sigma_n^4 to d and none to m, for a clean null mean near log(1 + sigma_n^2) (rad^2 per
    # integration): 0.016 at 45 dB-Hz and 0.147 at 35 dB-Hz, against +0.034 and +0.159 here (152 windows each, SE 0.014
    # and 0.013). A null fitted at one C/N0 fails at another, and under an additive jammer (a lower effective C/N0).
    low = sims["clean_35dBHz"][0]
    se = np.hypot(np.sqrt(clean_null.var / clean_null.n_windows), low.std(ddof=1) / np.sqrt(low.size))
    assert (low.mean() - clean_null.mean) / se > 5.0
