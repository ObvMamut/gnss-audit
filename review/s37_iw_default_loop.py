"""S37: the in-phase witness (IW) at GNSS-SDR's default carrier loop, simulated before any E4 data.

Exploratory: it decides nothing, and every E4 number in it is a forecast. It recomputes, at the loop C/A tracks with
(configured 35 Hz, B_n,eff = 30.256 Hz, T = 1 ms, replica timing kappa = 1/2), the constants of a 5 Hz textbook loop:
1. `loop_constants`: the crossovers |H_phi| = |1 - H_phi| and |H_phi| = |H_d| (phase and discriminator transfers), the
   Lambda band, and per window W the mean-removal factor and nu (exact quadratic-form moments);
2. the stop rule: the window moments against Monte Carlo, and the identity Var(d) - Var(H_d m) + Var(H_phi m) = Var(e)
   with the block-average term it drops (`identity_check`, `block_average_term`);
3. `phi_pred`: the share of a disturbance's error variance the noise term recovers, with and without 50 bit/s data;
4. `cm_removal_bias`: the common-mode step's bias on independent channels, self-included and leave-one-out;
5. `lambda_shift`: Lambda's shift and E5's power (AUC) for phase-only and amplitude-only processes;
6. `gate_cell`: the gated IW against its positive part at kappa = 1/2;
7. `forecast_cell`: the G4 forecast, IW against B3 and B5 on simulated Costas-tracked cells at run 3's shares.
Inputs: s38's JSON (pinned by SHA-256): the ghosts' thermal variance, the mode A shares and the channel count.
Usage: uv run python -m review.s37_iw_default_loop (seeded, deterministic; about 10 minutes on 18 cores).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, signal, special, stats
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import windows

from gnssaudit.sim import despread as ds
from gnssaudit.sim.correlator import TrackingConfig, thermal_noise, track
from gnssaudit.uq import iw
from gnssaudit.uq.loop import CarrierLoop
from review._common import RESULTS, save
from review.s02_window_and_p5 import ar1
from review.s08_gate_bias import bandpass
from review.s10_statistics import f16, lambda_stat
from review.s32_g3_rerun_forecast import pinned_json

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
IntArray = NDArray[np.int64]
Psd = Callable[[FloatArray], FloatArray]

T = 1e-3
BN_DEFAULT_HZ = 35.0
WINDOWS_S = (1.0, 2.0, 5.0, 10.0)
W_S = 2.0
N_WIN = 2000
F_MAX_LAMBDA = 50.0
BIT_SAMPLES = 20  # 50 bit/s at T = 1 ms
N_GRID = 1 << 20
SEED = 20261029
F_L1 = 1575.42e6
FS_DESPREAD = 2.046e6
GHOST_PRN, GHOST_DOPPLER_HZ = 31, 1500.0  # run 3's ghosts sit at 1500 and -2500 Hz, both 0 mod 100 Hz

S38_JSON = RESULTS / "s38_e4_design_inputs.json"
S38_SHA256 = "1fa41da277067a0d2d0ed3f9e33f701b2f14c438bfb9fd0dc905c51fca6be707"


def default_loop() -> CarrierLoop:
    return CarrierLoop.gnsssdr(BN_DEFAULT_HZ, T)


def _w(f: FloatArray | float, loop: CarrierLoop) -> FloatArray:
    return np.atleast_1d(2 * np.pi * np.asarray(f, dtype=float) * loop.t_s)


# ------------------------------------------------------------------------------------------------ 1. constants
def crossover_two_transfer_hz(loop: CarrierLoop) -> float:
    """Lowest frequency (Hz) where the two-transfer weight |H_phi|^2 - |H_d|^2 turns negative."""

    def weight(f: float) -> float:
        w = _w(f, loop)
        return float(np.abs(loop.freq_response(w))[0] ** 2 - np.abs(loop.freq_response(w, "disc"))[0] ** 2)

    f = np.geomspace(1e-2, 0.5 / loop.t_s, 20_000)
    w = _w(f, loop)
    g = np.abs(loop.freq_response(w)) ** 2 - np.abs(loop.freq_response(w, "disc")) ** 2
    i = int(np.argmax(g < 0))
    return cast(float, optimize.brentq(weight, f[i - 1], f[i], xtol=1e-9))


def lambda_band(loop: CarrierLoop, w_s: float, f_max: float = F_MAX_LAMBDA) -> tuple[float, float, int]:
    """Lambda's band on the W-second frequency grid (s10's selection): |H_d|^2 >= 1/2 and f <= f_max; (lo, hi, bins)."""
    f = np.fft.rfftfreq(round(w_s / loop.t_s), loop.t_s)
    sel = (np.abs(loop.freq_response(_w(f, loop), "disc")) ** 2 >= 0.5) & (f <= f_max)
    idx = np.flatnonzero(sel)
    if idx.size == 0 or idx[-1] - idx[0] + 1 != idx.size:
        raise ValueError("the Lambda band is empty or not contiguous")
    return float(f[idx[0]]), float(f[idx[-1]]), int(idx.size)


def gate_nu(loop: CarrierLoop, n_win: int, fg_hz: float) -> float:
    """nu of the G-filtered noise behind the gate's chi-square SE (uq/iw.py iw_windows)."""
    sos = signal.butter(4, fg_hz * 2 * loop.t_s, output="sos")
    imp = np.zeros(50_000)
    imp[0] = 1.0
    hg = np.asarray(signal.sosfilt(sos, loop.filter(imp, "disc")), dtype=np.float64)
    return iw.window_variance_moments(iw.autocov_white_through(hg, n_win), n_win)[1]


def loop_constants(loop: CarrierLoop, windows_s: Sequence[float]) -> dict[str, Any]:
    b = loop.bn_eff_hz()
    h = loop.impulse_response(200_000)
    one_minus_h = -h
    one_minus_h[0] += 1.0
    out: dict[str, Any] = {
        "loop": loop.name, "configured_hz": loop.bn_hz, "t_s": loop.t_s, "bn_eff_hz": b,
        "crossover_single_h_hz": loop.crossover_hz(),
        "crossover_two_transfer_hz": crossover_two_transfer_hz(loop),
        "b5_factor_docs4": 2 * b * loop.t_s / (1 + 2 * b * loop.t_s),
        "b5_factor_white_exact": loop.noise_gain() / loop.discriminator_gain(),
        "single_h_identity_error_white": (loop.discriminator_gain() - float(one_minus_h @ one_minus_h))
        / loop.noise_gain(),
        "windows": {},
    }  # fmt: skip
    for w_s in windows_s:
        n = round(w_s / loop.t_s)
        factor, nu = iw.window_variance_moments(iw.autocov_white_through(h, n), n)
        lo, hi, nb = lambda_band(loop, w_s)
        out["windows"][f"{w_s:.1f}"] = {
            "n": n, "factor": factor, "nu": nu,
            "factor_asymptote": 1 - 1 / (2 * b * w_s), "nu_asymptote": 2 * b * w_s,
            "eiv_noise_var": float(special.polygamma(1, nu / 2)),
            "jensen_offset": float(special.digamma(nu / 2) - np.log(nu / 2)),
            "lambda_band_hz": [lo, hi], "lambda_bins": nb,
            "gate_nu": {f"{m}xBn": gate_nu(loop, n, m * b) for m in (2, 4, 8)},
        }  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------ 2. the stop rule
def _jackknife(values: FloatArray, stat: Callable[[FloatArray], float], groups: int = 50) -> float:
    parts = np.array_split(np.arange(values.size), groups)
    loo = np.array([stat(np.delete(values, p)) for p in parts])
    return float(np.sqrt((groups - 1) / groups * np.sum((loo - loo.mean()) ** 2)))


def window_moments_mc(loop: CarrierLoop, w_s: float, *, n_windows: int, rng: np.random.Generator) -> dict[str, float]:
    """Monte Carlo of the window moments (factor, nu) of H_phi-filtered unit white noise, with jackknife SEs."""
    n, burn = round(w_s / loop.t_s), 50_000
    x = loop.filter(rng.standard_normal(n * n_windows + burn))[burn:]
    s2 = x.reshape(n_windows, n).var(axis=1) / loop.noise_gain()

    def nu(v: FloatArray) -> float:
        return float(2 * np.mean(v) ** 2 / np.var(v, ddof=1))

    return {"factor": float(s2.mean()), "factor_se": float(s2.std(ddof=1) / np.sqrt(n_windows)),
            "nu": nu(s2), "nu_se": _jackknife(s2, nu), "n_windows": n_windows}  # fmt: skip


IdentityCase = Literal[
    "white_noise_only", "white_noise_inband_dynamics", "coloured_noise_random_walk", "inband_dynamics_only"
]
Block = Literal["trapezoid", "continuous"]
IDENTITY_Z = 2.5  # the stop rule's bar on the identity with the block-average term, in Monte Carlo SE


def block_average_response(w: FloatArray, block: Block) -> ComplexArray:
    """A(w): the block average theta_bar_k as a filter on the block-start phase theta_k (w in rad/sample). The
    simulations use the trapezoid (theta_k + theta_k+1)/2; a continuous phase's true block average is
    e^{jw/2} sin(w/2)/(w/2) (aliasing ignored)."""
    if block == "trapezoid":
        return np.asarray((1 + np.exp(1j * w)) / 2, dtype=np.complex128)
    return np.asarray(np.exp(1j * w / 2) * np.sinc(w / (2 * np.pi)), dtype=np.complex128)


def block_average_term(
    loop: CarrierLoop, psd: Psd, *, block: Block = "trapezoid", n_grid: int = 1 << 18
) -> dict[str, float]:
    """The term the two-transfer identity drops when the correlator sees the block average. With u = A theta + n,
    e = phi - theta_k has dynamics transfer 1 - H_phi A and d has H_d A, so E[estimate] - Var(e) = beta =
    (1/2pi) int (|H_d A|^2 - |1 - H_phi A|^2) S_theta dw. Returns beta, Var(e_dyn) = (1/2pi) int |1 - H_phi A|^2
    S_theta dw and their ratio, for S_theta = psd(f) (f in Hz, any scale)."""
    w = np.linspace(0.0, np.pi, n_grid + 1)[1:]
    a = block_average_response(w, block)
    e2 = np.abs(1 - loop.freq_response(w) * a) ** 2
    d2 = np.abs(loop.freq_response(w, "disc") * a) ** 2
    s = psd(w / (2 * np.pi * loop.t_s))
    beta, dyn = float(np.trapezoid((d2 - e2) * s, w) / np.pi), float(np.trapezoid(e2 * s, w) / np.pi)
    return {"beta": beta, "dyn_var": dyn, "ratio": beta / dyn}


def inband_psd(loop: CarrierLoop) -> Psd:
    """s08's in-band dynamics (`bandpass`, f0 = 1.5 B_n,eff): the second-order Butterworth band 0.7 f0 to 1.4 f0."""
    f0 = 1.5 * loop.bn_eff_hz()
    sos = signal.butter(2, [0.7 * f0 * 2 * loop.t_s, 1.4 * f0 * 2 * loop.t_s], btype="band", output="sos")
    return lambda f: np.abs(signal.sosfreqz(sos, worN=2 * np.pi * f * loop.t_s)[1]) ** 2


def random_walk_psd(t_s: float = T) -> Psd:
    """A random walk with unit steps: 1 / |1 - e^{-j 2 pi f T}|^2."""
    return lambda f: 1.0 / np.abs(1 - np.exp(-2j * np.pi * f * t_s)) ** 2


def identity_check(loop: CarrierLoop, case: IdentityCase, *, n: int, rng: np.random.Generator) -> dict[str, float]:
    """The two-transfer identity Var(d) - Var(H_d m) + Var(H_phi m) = Var(e) at the loop's own timing, e referenced to
    the block-start true phase theta_k and u = theta_bar + q, with m independent of q; beside it the single-H form
    (1 - H_phi in place of H_d). bias_pred is the block-average term: beta / Var(e_dyn) (spectral,
    `block_average_term`) times the sample Var(e_dyn). "inband_dynamics_only" sets q = m = 0, so the estimate is
    Var(d) and isolates the term. rel_se from 20 batch means."""
    skip = 100_000
    psd: Psd | None = None
    if case == "coloured_noise_random_walk":  # tests/known_answer/test_iw.py's kappa = 0 case
        pole = np.exp(-2 * np.pi * 3.0 * loop.t_s)

        def coloured() -> FloatArray:
            return 5.0 * np.asarray(signal.lfilter([1 - pole], [1, -pole], rng.standard_normal(n))) + 0.05 * (
                rng.standard_normal(n)
            )

        m, q = coloured(), coloured()
        theta = 2e-3 * np.cumsum(rng.standard_normal(n + 1))
        psd = random_walk_psd(loop.t_s)
    else:
        sig = np.sqrt(1 / (2 * 10**4.5 * loop.t_s))
        m, q = sig * rng.standard_normal(n), sig * rng.standard_normal(n)
        theta = np.zeros(n + 1)
        if case in ("white_noise_inband_dynamics", "inband_dynamics_only"):  # s08's in-band dynamics
            theta, psd = bandpass(rng, n + 1, 1.5 * loop.bn_eff_hz(), 1.0), inband_psd(loop)
            if case == "inband_dynamics_only":
                m, q = np.zeros(n), np.zeros(n)
            else:  # 3x the thermal variance
                e_th = loop.filter(0.5 * (theta[:-1] + theta[1:])) - theta[:-1]
                theta *= np.sqrt(3.0 * np.var(loop.filter(q)[skip:]) / np.var(e_th[skip:]))
    theta_bar = 0.5 * (theta[:-1] + theta[1:])
    u = theta_bar + q
    e = loop.filter(u) - theta[:-1]
    d = loop.filter(u, "disc")
    hm, sm = loop.filter(m), loop.filter(m, "disc")
    sl = slice(skip, None)
    ratio = 0.0 if psd is None else block_average_term(loop, psd)["ratio"]
    dyn_var = float(np.var((loop.filter(theta_bar) - theta[:-1])[sl]))
    est = float(np.var(d[sl]) - np.var(sm[sl]) + np.var(hm[sl]))
    single = float(np.var(d[sl]) - np.var((m - hm)[sl]) + np.var(hm[sl]))
    truth = float(np.var(e[sl]))
    batches = np.array_split(np.arange(skip, n), 20)
    diffs = np.array([np.var(d[b]) - np.var(sm[b]) + np.var(hm[b]) - np.var(e[b]) for b in batches])
    return {"estimate": est, "single_h_estimate": single, "truth": truth,
            "rel_se": float(diffs.std(ddof=1) / np.sqrt(diffs.size) / truth),
            "dyn_var": dyn_var, "block_term_ratio": ratio, "bias_pred": ratio * dyn_var}  # fmt: skip


# ------------------------------------------------------------------------------------------------ 3. phi_pred
def ar1_psd(fc: float, t_s: float = T) -> Psd:
    """s02's AR(1) spectrum (corner fc) as a function of frequency in Hz."""
    a = np.exp(-2 * np.pi * fc * t_s)
    return lambda f: (1 - a * a) / np.abs(1 - a * np.exp(-2j * np.pi * f * t_s)) ** 2


def tone_psd(fb: float) -> Psd:
    """A circular tone at +-fb Hz: unit weight at the grid bins nearest +fb and -fb."""

    def psd(f: FloatArray) -> FloatArray:
        out = np.zeros(f.shape)
        for target in {fb, -fb}:
            out[int(np.argmin(np.abs(f - target)))] += 1.0
        return out

    return psd


def bits_spectrum(s: FloatArray, n_bit: int = BIT_SAMPLES) -> FloatArray:
    """The spectrum of b_k x_k for random +-1 data in n_bit-sample bits with a random edge: S convolved with the Fejer
    kernel, as the product of x's autocovariance with the bits' triangle (1 - |tau| / n_bit)_+ (s on an FFT grid)."""
    lag = np.fft.fftfreq(s.size, 1.0 / s.size)
    r = np.fft.ifft(s) * np.clip(1 - np.abs(lag) / n_bit, 0.0, None)
    return np.asarray(np.fft.fft(r).real, dtype=np.float64)


@cache
def _p5_grid(loop_key: tuple[str, float, float], n_grid: int) -> tuple[FloatArray, FloatArray]:
    name, bn, t_s = loop_key
    kappa = float(name.split("kappa=")[1].split(",")[0])
    loop = CarrierLoop.gnsssdr(bn, t_s, kappa=kappa) if name.startswith("gnsssdr") else CarrierLoop.textbook(bn, t_s)
    if loop.name != name:
        raise ValueError(f"cannot rebuild loop {name}")
    f = np.fft.fftfreq(n_grid, t_s)
    return f, np.abs(loop.freq_response(_w(f, loop))) ** 2


def boxcar2(f: FloatArray, n: int, t_s: float = T) -> FloatArray:
    """|B_W|^2 of the centred n-sample boxcar."""
    x = np.pi * f * t_s
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(np.abs(np.sin(x)) < 1e-15, 1.0, np.sin(n * x) / (n * np.sin(x)))
    return b * b


def phi_pred(loop: CarrierLoop, psd: Psd, w_s: float, *, bits: bool, n_grid: int = N_GRID) -> float:
    """The one-projection prediction with H_phi: the expected fraction of the disturbance's error variance that the
    normalised, mean-removed noise term recovers, (1/kappa_W) sum |H_phi|^2 (1 - |B_W|^2) S / sum |H_phi|^2 S, with B_W
    the centred W-sample boxcar and kappa_W the white value. With bits, the disturbance is first multiplied by the
    50 bit/s data (`bits_spectrum`)."""
    f, h2 = _p5_grid((loop.name, loop.bn_hz, loop.t_s), n_grid)
    s = psd(f)
    if bits:
        s = bits_spectrum(s)
    proj = 1 - boxcar2(f, round(w_s / loop.t_s), loop.t_s)
    kappa = np.sum(h2 * proj) / np.sum(h2)
    return float(np.sum(h2 * proj * s) / np.sum(h2 * s) / kappa)


def phi_mc(args: tuple[float, float, int]) -> dict[str, float]:
    """s02's Monte Carlo of the ungated noise term at the default loop, for one AR(1) corner."""
    fc, w_s, seed = args
    loop = default_loop()
    rng = np.random.default_rng(seed)
    n = round(w_s / T)
    n_total, burn, sig = max(4_000_000, 400 * n), 20_000, 0.05
    m = sig * ar1(rng, n_total + burn, fc)
    q = sig * ar1(rng, n_total + burn, fc)
    truth = np.var(loop.filter(q)[burn:])
    out = iw.iw_windows(1.0 + m[burn:], np.zeros(n_total), loop, iw.IWConfig(window=n, gated=False))
    return {"corner_hz": fc, "W_s": w_s, "phi_mc": float(out.noise.mean() / truth),
            "phi_mc_se": float(out.noise.std(ddof=1) / np.sqrt(out.noise.size) / truth),
            "phi_pred": phi_pred(loop, ar1_psd(fc), w_s, bits=False)}  # fmt: skip


# ------------------------------------------------------------------------------------------------ 4. common mode
def median_variance(n: int) -> float:
    """Var of the median of n iid N(0, 1), from the order statistics' densities (the mean of the two middle ones for
    even n)."""
    if n == 1:
        return 1.0
    x = np.linspace(-9.0, 9.0, 40_001)
    lphi, lcdf, lsf = stats.norm.logpdf(x), stats.norm.logcdf(x), stats.norm.logsf(x)
    if n % 2:
        k = n // 2
        logc = math.lgamma(n + 1) - 2 * math.lgamma(k + 1)
        return float(trapezoid(x**2 * np.exp(logc + k * lcdf + k * lsf + lphi), x))
    k = n // 2  # median = (X_(k) + X_(k+1)) / 2
    logc1 = math.lgamma(n + 1) - math.lgamma(k) - math.lgamma(n - k + 1)
    ex2 = float(trapezoid(x**2 * np.exp(logc1 + (k - 1) * lcdf + k * lsf + lphi), x))  # E X_(k)^2 = E X_(k+1)^2
    logc2 = math.lgamma(n + 1) - 2 * math.lgamma(k)
    inner = cumulative_trapezoid(x * np.exp((k - 1) * lcdf + lphi), x, initial=0.0)  # int_{x<y} x F^(k-1) f
    exy = float(trapezoid(x * np.exp(logc2 + (k - 1) * lsf + lphi) * inner, x))
    return 0.25 * (2 * ex2 + 2 * exy)


def cm_removal_theory(n_ch: int, mode: Literal["self", "loo"], n_win: int) -> float:
    """Expected Var_W(x - beta med) / Var_W(x) - 1 with no common mode: -1/N leave-one-out (one fitted degree of
    freedom); self-included -(rho_n + (1 - rho_n)/N) with rho_n = 1 / (n^2 Var(med_n)), since Cov(x_i, med) = 1/n for
    Gaussian data (x_bar and med - x_bar are independent); rho_n -> 2/(pi n)."""
    if mode == "loo":
        return -1.0 / n_win
    rho = 1.0 / (n_ch**2 * median_variance(n_ch))
    return -(rho + (1 - rho) / n_win)


def cm_removal_bias(
    n_ch: int, mode: Literal["self", "loo"], *, n_win: int = N_WIN, n_windows: int = 2000, seed: int = SEED
) -> tuple[float, float]:
    """Monte Carlo of the common-mode step's bias on white, independent channels: (mean, SE over windows)."""
    rng = np.random.default_rng(seed)
    per_window: list[FloatArray] = []
    for start in range(0, n_windows, 100):
        nw = min(100, n_windows - start)
        x = rng.standard_normal((n_ch, nw, n_win))
        acc = np.zeros(nw)
        for i in range(n_ch):
            med = np.median(x if mode == "self" else np.delete(x, i, axis=0), axis=0)
            beta = np.sum(x[i] * med, axis=1) / np.sum(med * med, axis=1)
            r = x[i] - beta[:, None] * med
            acc += r.var(axis=1) / x[i].var(axis=1) - 1.0
        per_window.append(acc / n_ch)
    v = np.concatenate(per_window)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


# ------------------------------------------------------------------------------------------------ 5. Lambda and E5
@dataclass(frozen=True)
class Process:
    """A disturbance for Lambda: additive, phase-only or amplitude-only, with its two-sided spectrum relative to the
    thermal level S_n (a function of frequency in Hz)."""

    kind: Literal["additive", "phase", "amplitude"]
    rel_psd: Psd


def lambda_shift(loop: CarrierLoop, process: Process, w_s: float) -> float:
    """Expected Lambda minus its null: the band mean of log R, R = 1 + S_theta/S_n (phase only) or 1 / (1 + S_a/S_n)
    (amplitude only). A point evaluation: it ignores the tapers' smoothing over +-NW/W."""
    if process.kind == "additive":
        return 0.0
    lo, hi, _ = lambda_band(loop, w_s)
    f = np.fft.rfftfreq(round(w_s / loop.t_s), loop.t_s)
    rel = process.rel_psd(f[(f >= lo) & (f <= hi)])
    r = 1 + rel if process.kind == "phase" else 1 / (1 + rel)
    return float(np.mean(np.log(r)))


def auc(shift: float, null_sd: float, n_windows: int = 1) -> float:
    """ROC AUC of a mean shift against an equal-variance Gaussian null, averaging n_windows independent windows."""
    return float(stats.norm.cdf(abs(shift) * np.sqrt(n_windows) / (null_sd * np.sqrt(2))))


def phase_screen_psd(sigma_rad: float, fc_hz: float, p: float, sn: float) -> Psd:
    """(f_c^2 + f^2)^(-p/2) normalised to sigma^2 over all f, relative to the thermal level sn (rad^2/Hz)."""
    c = sigma_rad**2 * fc_hz ** (p - 1) * math.gamma(p / 2) / (math.sqrt(math.pi) * math.gamma((p - 1) / 2))
    return lambda f: c * (fc_hz**2 + f**2) ** (-p / 2) / sn


def amplitude_psd(rms: float, fc_hz: float, sn: float) -> Psd:
    """A Lorentzian (AR(1)-like) amplitude process of RMS rms and corner fc, relative to sn."""
    return lambda f: rms**2 / (np.pi * fc_hz) / (1 + (f / fc_hz) ** 2) / sn


def _synth(rel: Psd, sn: float, n: int, rng: np.random.Generator) -> FloatArray:
    """A stationary Gaussian series with two-sided PSD rel(f) sn (units^2/Hz), by FFT shaping (circular)."""
    f = np.fft.fftfreq(n, T)
    g = np.sqrt(rel(f) * sn / T)
    return np.asarray(np.fft.ifft(np.fft.fft(rng.standard_normal(n)) * g).real, dtype=np.float64)


def lambda_mc(args: tuple[Literal["phase", "amplitude"], float, float, float, int, int]) -> dict[str, Any]:
    """Monte Carlo of Lambda's shift for one phase screen or amplitude process, against the null on the same draws."""
    kind, level, fc, sn, reps, seed = args
    loop = default_loop()
    rng = np.random.default_rng(seed)
    nw = 4.0
    tapers = np.asarray(windows.dpss(N_WIN, nw, int(2 * nw - 1)))
    f = np.fft.rfftfreq(N_WIN, T)
    hd2 = np.abs(loop.freq_response(_w(f, loop), "disc")) ** 2
    sel = (hd2 >= 0.5) & (f <= F_MAX_LAMBDA)
    rel = phase_screen_psd(level, fc, 2.5, sn) if kind == "phase" else amplitude_psd(level, fc, sn)
    sig = np.sqrt(sn / T)
    n_series, burn = 1 << 15, 20_000
    alt, null = np.empty(reps), np.empty(reps)
    for i in range(reps):
        q = sig * rng.standard_normal(n_series)
        m = sig * rng.standard_normal(n_series)
        x = _synth(rel, sn, n_series + 1, rng)
        theta_bar = 0.5 * (x[:-1] + x[1:])
        if kind == "phase":
            d, mm = loop.filter(theta_bar + q, "disc"), m
        else:
            d, mm = loop.filter(q, "disc"), m + x[:-1]
        d0 = loop.filter(q, "disc")
        sl = slice(burn, burn + N_WIN)
        alt[i] = lambda_stat(d[sl], mm[sl], hd2, sel, tapers)
        null[i] = lambda_stat(d0[sl], m[sl], hd2, sel, tapers)
    return {"kind": kind, "level": level, "fc_hz": fc, "shift_mc": float(alt.mean() - null.mean()),
            "shift_mc_se": float(np.std(alt - null, ddof=1) / np.sqrt(reps)),
            "shift_pred": lambda_shift(loop, Process(kind, rel), W_S), "reps": reps}  # fmt: skip


# ------------------------------------------------------------------------------------------------ 6. the gate
def gate_cell(args: tuple[str, float | None, int]) -> dict[str, Any]:
    """s12's scenario at kappa = 1/2: e = H_phi u - theta_start, d = H_d u, u = theta_bar + q."""
    dyn, f_amp, seed = args
    loop = default_loop()
    rng = np.random.default_rng(seed)
    n = 3_000_000
    sig = np.sqrt(1 / (2 * 10**4.5 * T))
    m, q = sig * rng.standard_normal(n), sig * rng.standard_normal(n)
    theta = np.zeros(n + 1)
    if dyn != "none":
        theta = bandpass(rng, n + 1, 1.5 * loop.bn_eff_hz(), 1.0)
        e_th = loop.filter(0.5 * (theta[:-1] + theta[1:])) - theta[:-1]
        theta *= np.sqrt(float(dyn.removeprefix("inband_x")) * np.var(loop.filter(q)[10_000:]) / np.var(e_th[10_000:]))
    a = np.zeros(n) if f_amp is None else bandpass(rng, n, f_amp, 0.02)
    u = 0.5 * (theta[:-1] + theta[1:]) + q
    e = loop.filter(u) - theta[:-1]
    out = iw.iw_windows((1 + a) * (1 + m), loop.filter(u, "disc"), loop, iw.IWConfig(window=N_WIN, gate_z=5.0))
    burn = 5
    v, dr, se = out.noise[burn:], out.dyn_raw[burn:], out.dyn_se[burn:]
    eb = e[: out.noise.size * N_WIN].reshape(-1, N_WIN)[burn:]
    truth = float(np.mean(eb**2))
    zt = stats.t.ppf(0.975, out.nu)
    res: dict[str, Any] = {"dynamics": dyn, "amp_band_hz": f_amp if f_amp is not None else "none"}
    for k, s2 in {"gate5": v + dr * (dr > 5 * se), "pospart": v + np.maximum(dr, 0.0)}.items():
        res[k] = {"mean_ratio": float(np.mean(s2) / truth),
                  "coverage95_t": float(np.mean(np.abs(eb) <= zt * np.sqrt(s2)[:, None])),
                  "mean_sigma_over_true": float(np.mean(np.sqrt(s2)) / np.sqrt(truth))}  # fmt: skip
    res["gate_fire_rate"] = float(np.mean(dr > 5 * se))
    return res


# ------------------------------------------------------------------------------------------------ 7. the G4 forecast
def log_score(e: FloatArray, s2: FloatArray, nu: float | None) -> FloatArray:
    """Log predictive density of e under N(0, s2) (nu None) or a t_nu scaled by sqrt(s2)."""
    if nu is None:
        return np.asarray(stats.norm.logpdf(e, scale=np.sqrt(s2)), dtype=np.float64)
    return np.asarray(stats.t.logpdf(e / np.sqrt(s2), nu) - 0.5 * np.log(s2), dtype=np.float64)


def swept_period(prn: int, doppler_hz: float, f_hz: float, rng: np.random.Generator, n_periods: int = 1,
                 offset_s: float | None = None, psi: float | None = None) -> ComplexArray:  # fmt: skip
    """Run 3's swept CW (1 MHz span, 10 ms sawtooth, centre f_hz) despread at chip level against a C/A code at a Doppler,
    over n_periods sweep periods (10 blocks each); the sweep's phase and timing drawn unless given."""
    dsp = ds.Despreader(prn=prn, fs_hz=FS_DESPREAD, doppler_hz=doppler_hz)
    psi = float(rng.uniform(0, 2 * np.pi)) if psi is None else psi
    off = float(rng.uniform(0, 1e-2)) if offset_s is None else offset_s
    x = ds.swept_cw(10 * n_periods * dsp.ns, FS_DESPREAD, f_hz - 5e5, 1e6, 1e-2, 1.0, psi, off, 0)
    return np.asarray(dsp.despread(x), dtype=np.complex128)


def swept_series(f_hz: float, k: int, rng: np.random.Generator, step: int = 100) -> ComplexArray:
    """swept_period tiled over k blocks, its timing sliding against the code by the ghost's code Doppler
    (f_D / f_L1 s per s), re-despread every `step` blocks; the period's 20 blocks cover a 50 Hz centre offset."""
    psi, off0 = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 1e-2))
    out = np.empty(k, dtype=np.complex128)
    for j in range(0, k, step):
        c = swept_period(GHOST_PRN, GHOST_DOPPLER_HZ, f_hz, rng, 2, off0 - GHOST_DOPPLER_HZ / F_L1 * j * T, psi)
        out[j : j + step] = np.resize(c, step)[: min(step, k - j)]
    return out


@dataclass(frozen=True)
class Cell:
    name: str
    family: Literal["noise", "tone", "swept"]
    share: float
    bits: bool
    param: float = 0.0  # tone beat (Hz) or swept centre offset (Hz)


def _interference(cell: Cell, k: int, rng: np.random.Generator) -> ComplexArray:
    if cell.family == "noise":
        return (rng.standard_normal(k) + 1j * rng.standard_normal(k)) / np.sqrt(2)
    if cell.family == "tone":
        return np.exp(1j * (2 * np.pi * cell.param * T * np.arange(k) + rng.uniform(0, 2 * np.pi)))
    return swept_series(cell.param, k, rng)


def cn0_for_thermal(thermal_cyc2: float, bn_eff_hz: float) -> float:
    """The C/N0 (Hz) whose B3 thermal variance is thermal_cyc2."""
    target = thermal_cyc2 * (2 * np.pi) ** 2
    return cast(float, optimize.brentq(lambda c: bn_eff_hz / c * (1 + 1 / (2 * T * c)) - target, 1e2, 1e8))


SHARE_REL_TOL = 0.01  # a forecast cell's share against its target (run 3's, s38): the bisection's stopping rule


def calibrate_gain(
    share_at: Callable[[float], float],
    target: float,
    *,
    lo: float,
    hi: float,
    rel_tol: float = SHARE_REL_TOL,
    iters: int = 40,
) -> dict[str, Any]:
    """The amplitude gain g at which share_at(g), increasing in g, equals target: bisection in log g. A target the
    function never reaches, or jumps past (a loop that loses lock returns inf), is reported with the largest share
    found below it and the reason, not forced."""
    a, b = lo, hi
    fa, fb = share_at(a), share_at(b)
    best = fa if fa < target else -np.inf
    if fb < target:
        return {"gain": b, "share": fb, "reached": False, "best_share": float(max(best, fb)),
                "reason": f"the share at the largest gain ({b:g}) is {fb:.4g}, below the target {target:.4g}"}  # fmt: skip
    if fa > target:
        return {"gain": a, "share": fa, "reached": False, "best_share": float(best),
                "reason": f"the share at the smallest gain ({a:g}) is {fa:.4g}, above the target {target:.4g}"}  # fmt: skip
    g, fg = b, fb
    for _ in range(iters):
        g = math.sqrt(a * b)
        fg = share_at(g)
        if abs(fg / target - 1) <= rel_tol:
            return {"gain": g, "share": fg, "reached": True, "best_share": fg}
        if fg < target:
            a, best = g, max(best, fg)
        else:
            b, fb = g, fg
    return {"gain": a, "share": best, "reached": False, "best_share": float(best),
            "reason": f"no gain within {rel_tol:.0%}: the share jumps past the target {target:.4g}, from {best:.4g} "
                      f"at gain {a:.6g} to {fb:.4g} at {b:.6g} (inf: a channel lost lock)"}  # fmt: skip


LOST_LOCK_CYC = 0.25  # |e| beyond a quarter cycle: a Costas slip (half a cycle) or worse
FIRST_WINDOW = 2  # W = 2 s windows dropped at the start of a forecast cell (4 s: the loop's settling)


def scored_instants(k: int) -> IntArray:
    """The records a forecast cell is scored at: every 20th (one per data bit, the 20 ms grid), from the first window
    kept (4 s) to the last whole W = 2 s window."""
    return np.arange(FIRST_WINDOW * N_WIN, (k // N_WIN) * N_WIN, BIT_SAMPLES)


def scored_share(phi_cyc: FloatArray, idx: IntArray, thermal_cyc2: float) -> float:
    """The interference share a cell is scored at: the mean over channels (rows) of mean e^2 at the scored instants,
    over thermal, minus 1. The calibration and the reported realised share both use it, on the same draws."""
    return float(np.mean(np.mean(phi_cyc[:, idx] ** 2, axis=1)) / thermal_cyc2 - 1.0)


def forecast_cell(args: tuple[Cell, float, int, float, int]) -> dict[str, Any]:
    """One G4 forecast cell: n_ch channels tracked by `sim.correlator.track` (Costas, M2M4 C/N0) at the thermal level
    whose B3 value is thermal_cyc2, the interference scaled to the cell's share, the first 4 s dropped. Scored every
    20 ms per W = 2 s window: IW (gate z = 5, and positive part) as t_nu, B3 and B5 as Gaussian; paired per-channel
    log-score differences and 95 % coverage, "p10" being the window's 95 % quantile of |h - mean h| / sqrt(factor),
    h = H_phi m~ (s05)."""
    cell, thermal_cyc2, n_ch, seconds, seed = args[0], args[1], args[2], args[3], args[4]
    loop = default_loop()
    b = loop.bn_eff_hz()
    rng = np.random.default_rng(int(seed))
    k = int(seconds / T)
    cn0 = cn0_for_thermal(thermal_cyc2, b)
    var_th_rad2 = thermal_cyc2 * (2 * np.pi) ** 2
    bits = np.ones((n_ch, k))
    if cell.bits:
        bits = np.repeat(np.where(rng.random((n_ch, k // BIT_SAMPLES + 1)) < 0.5, -1.0, 1.0), BIT_SAMPLES, axis=1)
        bits = bits[:, rng.integers(0, BIT_SAMPLES) :][:, :k]
    thermal = thermal_noise(rng, (n_ch, k), cn0, T)
    jam = np.zeros((n_ch, k), dtype=np.complex128)
    if cell.share > 0:  # linear first guess: the share through H_phi, averaged over the interference's phase
        for r in range(n_ch):
            x = _interference(cell, k, rng)
            xb = x * bits[r]
            power = 0.5 * np.mean(np.abs(loop.filter(xb.real) + 1j * loop.filter(xb.imag))[5000:] ** 2)
            jam[r] = x * np.sqrt(cell.share * var_th_rad2 / power)
    cfg = TrackingConfig(bn_hz=BN_DEFAULT_HZ, t_s=T, pilot=False)
    skip = FIRST_WINDOW * N_WIN
    idx = scored_instants(k)

    def share_at(g: float) -> float:
        """The share the cell would be scored at (the nonlinear loop's own, over the whole scored span), inf if a
        channel lost lock."""
        o = track(cfg, np.zeros((n_ch, k)), thermal + g * jam, bits=bits)
        if np.max(np.abs(o.phi[:, skip:])) > LOST_LOCK_CYC:
            return float("inf")
        return scored_share(o.phi, idx, thermal_cyc2)

    # a 500 Hz line or a strong jammer drives the Costas loop nonlinear, and the linear guess can then miss the share
    # by up to 10x: one gain for the cell is set on the share it is scored at
    cal = calibrate_gain(share_at, cell.share, lo=0.02, hi=3.0) if cell.share > 0 else {"gain": 0.0, "reached": True}
    out = track(cfg, np.zeros((n_ch, k)), thermal + cal["gain"] * jam, bits=bits)
    locked = [r for r in range(n_ch) if np.max(np.abs(out.phi[r, skip:])) <= LOST_LOCK_CYC]
    head = {"cell": cell.name, "family": cell.family, "share": cell.share, "bits": cell.bits, "param_hz": cell.param,
            "calibration": cal, "n_channels": n_ch, "n_locked": len(locked)}  # fmt: skip
    if len(locked) < 2:
        return head | {"scored": False, "reason": "fewer than 2 channels kept lock"}
    factor, _ = iw.noise_term_moments(loop, N_WIN)
    two_pi = 2 * np.pi
    nb = k // N_WIN
    scores: dict[str, list[float]] = {m: [] for m in ("iw_gate5", "iw_pospart", "b3", "b5")}
    cover: dict[str, list[float]] = {m: [] for m in ("iw_gate5", "iw_pospart", "b3", "b5", "p10", "oracle_cond")}
    e_all: list[FloatArray] = []
    ratio_iw: list[float] = []
    for r in locked:
        e = out.phi[r]
        d_rad = two_pi * out.d[r]
        i_wiped = (out.prompt[r] * bits[r]).real  # wiped with the true bits: an idealisation
        o = iw.iw_windows(i_wiped, d_rad, loop, iw.IWConfig(window=N_WIN, gate_z=5.0))
        zt = stats.t.ppf(0.975, o.nu)
        win = idx // N_WIN
        ee = e[idx]
        e_all.append(ee)
        ib = i_wiped[: nb * N_WIN].reshape(nb, N_WIN)
        hb = loop.filter((ib / ib.mean(axis=1, keepdims=True) - 1.0).ravel()).reshape(nb, N_WIN)
        q95 = np.quantile(np.abs(hb - hb.mean(axis=1, keepdims=True)) / np.sqrt(factor), 0.95, axis=1) / two_pi
        c = 10 ** (out.cn0_dbhz[r, idx] / 10)
        db = d_rad[: nb * N_WIN].reshape(nb, N_WIN).var(axis=1)
        s2 = {
            "iw_gate5": o.var[win] / two_pi**2,
            "iw_pospart": (o.noise + np.maximum(o.dyn_raw, 0.0))[win] / two_pi**2,
            "b3": b / c * (1 + 1 / (2 * T * c)) / two_pi**2,
            "b5": (2 * b * T / (1 + 2 * b * T) * db)[win] / two_pi**2,
        }
        for mth, v in s2.items():
            nu = o.nu if mth.startswith("iw") else None
            scores[mth].append(float(np.mean(log_score(ee, v, nu))))
            z = zt if nu is not None else stats.norm.ppf(0.975)
            cover[mth].append(float(np.mean(np.abs(ee) <= z * np.sqrt(v))))
        cover["p10"].append(float(np.mean(np.abs(ee) <= q95[win])))
        ratio_iw.append(float(np.mean(s2["iw_gate5"]) / np.mean(ee**2)))
        cover["oracle_cond"].append(float(np.mean(np.abs(ee) <= stats.norm.ppf(0.975) * np.sqrt(np.mean(ee**2)))))
    pooled = np.concatenate(e_all)
    marg = float(np.mean(np.abs(pooled) <= stats.norm.ppf(0.975) * np.sqrt(np.mean(pooled**2))))
    paired = {}
    for base in ("b3", "b5"):
        for iwm in ("iw_gate5", "iw_pospart"):
            dif = np.array(scores[iwm]) - np.array(scores[base])
            mean, se = float(dif.mean()), float(dif.std(ddof=1) / np.sqrt(len(locked)))
            paired[f"{iwm}-{base}"] = {"mean": mean, "se": se, "iw_better_ci95": mean - 1.96 * se > 0,
                                       "iw_worse_ci95": mean + 1.96 * se < 0}  # fmt: skip
    realised = scored_share(out.phi[locked], idx, thermal_cyc2)
    return head | {
        "scored": True,
        "realised_share": realised,
        "mean_log_score": {m: float(np.mean(v)) for m, v in scores.items()},
        "paired": paired,
        "coverage95": {m: float(np.mean(v)) for m, v in cover.items()} | {"oracle_marg": marg},
        "coverage95_iw_gate5_channel_sd": float(np.std(cover["iw_gate5"], ddof=1)),
        "iw_over_true_variance": float(np.mean(ratio_iw)),
    }  # fmt: skip


def predicted_coverage_tone(share: float, phi: float, z: float) -> float:
    """Coverage of +-z sqrt(1 + phi share) for e = g + A sin U, g ~ N(0, 1), A^2 / 2 = share, U uniform: the error of a
    tone of the given share over unit thermal, predicted by an IW that recovers the fraction phi of the tone."""
    u = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    a = np.sqrt(2 * share) * np.sin(u)
    h = z * np.sqrt(1 + phi * share)
    return float(np.mean(stats.norm.cdf(h - a) - stats.norm.cdf(-h - a)))


# ------------------------------------------------------------------------------------------------ the study
def read_inputs() -> dict[str, Any]:
    s38 = pinned_json(S38_JSON, S38_SHA256, "s38 result")
    thermal = {k: v["thermal_cyc2"] for k, v in s38["q1_thermal"]["ghosts"].items()}
    return {"thermal_cyc2": float(np.mean(list(thermal.values()))), "thermal_by_ghost": thermal,
            "mixing": s38["q2_shares"]["e4_mixing"], "n_channels": int(s38["q3_channels"]["n"])}  # fmt: skip


def forecast_cells(mixing: Mapping[str, Any]) -> list[Cell]:
    """The forecast cells at run 3's mode A shares (s38). E4's CW has no run 3 share, so the 7 Hz tone takes noise's;
    the chirp's 100 kHz-spaced lines all alias to one 500 Hz line; the slow class is a dataless ghost with a CW at a
    0.2 or 2 Hz beat, share 1 (assumed)."""
    cells = []
    for lv in ("60.0", "65.0", "70.0"):
        cells.append(Cell(f"noise-{lv[:2]}", "noise", mixing["noise"][lv]["mean"], True))
        cells.append(Cell(f"swept_cw-{lv[:2]}", "swept", mixing["swept_cw"][lv]["mean"], True, 0.0))
        cells.append(Cell(f"cw7Hz-{lv[:2]} (noise share assumed)", "tone", mixing["noise"][lv]["mean"], True, 7.0))
    cells.append(Cell("swept_cw-70 centre +50 Hz", "swept", mixing["swept_cw"]["70.0"]["mean"], True, 50.0))
    cells.append(Cell("chirp-70 (500 Hz line)", "tone", mixing["chirp"]["70.0"]["mean"], True, 500.0))
    cells.append(Cell("clean", "noise", 0.0, True))
    cells.append(Cell("slow dataless CW 0.2 Hz (share 1 assumed)", "tone", 1.0, False, 0.2))
    cells.append(Cell("slow dataless CW 2 Hz (share 1 assumed)", "tone", 1.0, False, 2.0))
    return cells


def main() -> None:
    t0 = time.time()
    inp = read_inputs()
    loop, loop5 = default_loop(), CarrierLoop.gnsssdr(5.0, T)
    sn = 1 / (2 * cn0_for_thermal(inp["thermal_cyc2"], loop.bn_eff_hz()))  # thermal two-sided PSD, rad^2/Hz

    # 1. constants
    constants = {"35Hz": loop_constants(loop, WINDOWS_S), "5Hz": loop_constants(loop5, WINDOWS_S)}

    # 2. the stop rule
    ka_nu = window_moments_mc(loop, W_S, n_windows=2500, rng=np.random.default_rng(SEED))
    cases: tuple[IdentityCase, ...] = (
        "white_noise_only", "white_noise_inband_dynamics", "coloured_noise_random_walk", "inband_dynamics_only"
    )  # fmt: skip
    identity = {
        c: identity_check(loop, c, n=4_000_000, rng=np.random.default_rng(SEED + i)) for i, c in enumerate(cases)
    }
    identity_5hz = {
        c: identity_check(loop5, c, n=4_000_000, rng=np.random.default_rng(SEED + i)) for i, c in enumerate(cases)
    }

    def z_scores(runs: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
        return {c: {"rel_error": r["estimate"] / r["truth"] - 1, "bias_pred_rel": r["bias_pred"] / r["truth"],
                    "z_uncorrected": (r["estimate"] / r["truth"] - 1) / r["rel_se"],
                    "z_corrected": ((r["estimate"] - r["bias_pred"]) / r["truth"] - 1) / r["rel_se"]}
                for c, r in runs.items()}  # fmt: skip

    exact = constants["35Hz"]["windows"]["2.0"]
    z_id = z_scores(identity)
    stop = {
        "ka_nu_factor_z": (ka_nu["factor"] - exact["factor"]) / ka_nu["factor_se"],
        "ka_nu_nu_z": (ka_nu["nu"] - exact["nu"]) / ka_nu["nu_se"],
        "identity_rel_error": {c: v["rel_error"] for c, v in z_id.items()},
        "identity_z": z_id,
        "identity_5Hz": {"runs": identity_5hz, "z": z_scores(identity_5hz)},
        "identity_rule": f"P2' with the block-average term beta (docs/14 section 5.1) within {IDENTITY_Z} Monte Carlo "
        "SE in every case at 35 Hz. Corrected 29 Oct 2026: the first rule (3 % or 4 SE) passed the in-band case at "
        "z = -5.2 without beta",
    }
    stop["identity_fails"] = {c: bool(abs(v["z_corrected"]) > IDENTITY_Z) for c, v in z_id.items()}
    stop["passed"] = bool(abs(stop["ka_nu_factor_z"]) < 4 and abs(stop["ka_nu_nu_z"]) < 4
                          and not any(stop["identity_fails"].values()))  # fmt: skip
    if not stop["passed"]:
        raise SystemExit(f"STOP RULE: the window moments or the two-transfer identity fail at 35 Hz: {stop}")

    with ProcessPoolExecutor(max_workers=18) as ex:
        # 3. phi_pred, Monte Carlo
        mc_jobs = [(fc, w, SEED + 100 + i) for i, (fc, w) in enumerate((fc, w) for w in (1.0, 2.0, 5.0)
                                                                     for fc in (10.0, 3.0, 2.0 / w, 0.3, 0.1))]  # fmt: skip
        phi_rows = list(ex.map(phi_mc, mc_jobs))
        # 5. Lambda MC checks
        lam_jobs: list[tuple[Literal["phase", "amplitude"], float, float, float, int, int]] = [
            ("phase", 0.6, 3.0, sn, 400, SEED + 200), ("phase", 0.6, 10.0, sn, 400, SEED + 201),
            ("amplitude", 0.05, 30.0, sn, 400, SEED + 202)]  # fmt: skip
        lam_futs = [ex.submit(lambda_mc, j) for j in lam_jobs]
        # 6. the gate against the positive part
        gate_jobs = [(dyn, fa, SEED + 300 + i) for i, (dyn, fa) in enumerate(
            (dyn, fa) for dyn in ("none", "inband_x1", "inband_x3", "inband_x20") for fa in (None, 5.0, 20.0))]  # fmt: skip
        gate_futs = [ex.submit(gate_cell, j) for j in gate_jobs]
        # 7. G4 forecast
        cells = forecast_cells(inp["mixing"])
        fc_futs = [ex.submit(forecast_cell, (c, inp["thermal_cyc2"], 22, 64.0, SEED + 400 + i))
                   for i, c in enumerate(cells)]  # fmt: skip
        null = f16(BN_DEFAULT_HZ)
        lam_rows = [f.result() for f in lam_futs]
        gate_rows = [f.result() for f in gate_futs]
        forecast = [f.result() for f in fc_futs]

    p5 = {name: {f"{w:.1f}": {"corner_2_over_W": phi_pred(lp, ar1_psd(2.0 / w), w, bits=False)} for w in (1.0, 2.0, 5.0)}
          for name, lp in (("35Hz", loop), ("5Hz", loop5))}  # fmt: skip
    corners = (10.0, 3.0, 1.0, 0.3, 0.1, 0.03)
    p5_table = {f"{fc:g}": {"no_bits": phi_pred(loop, ar1_psd(fc), W_S, bits=False),
                            "bits": phi_pred(loop, ar1_psd(fc), W_S, bits=True)} for fc in corners}  # fmt: skip
    beats = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0)
    tone_table = {f"{fb:g}": {"no_bits": phi_pred(loop, tone_psd(fb), W_S, bits=False),
                              "bits": phi_pred(loop, tone_psd(fb), W_S, bits=True)} for fb in beats}  # fmt: skip

    # 4. common mode
    n_ch = inp["n_channels"]
    cm: dict[str, Any] = {"n_channels_segment_A": n_ch}
    for n in sorted({2, n_ch, 16, 64}):
        row: dict[str, Any] = {"asymptote_2_over_pi_n": -2 / (np.pi * n)}
        for mode in ("self", "loo"):
            bias, se = cm_removal_bias(n, mode, n_windows=1000 if n <= 16 else 300, seed=SEED + n)  # type: ignore[arg-type]
            row[mode] = {"mc": bias, "mc_se": se, "theory": cm_removal_theory(n, mode, N_WIN)}  # type: ignore[arg-type]
        cm[str(n)] = row

    # 5. Lambda: E5 power at the default loop and, for contrast, at 5 Hz
    null_sd = float(np.sqrt(null["null_var"]))
    e5: dict[str, Any] = {"null": null, "null_sd": null_sd, "sn_rad2_per_hz": sn, "band_35Hz": lambda_band(loop, W_S),
                          "band_5Hz": lambda_band(loop5, W_S), "rows": [], "mc_checks": lam_rows}  # fmt: skip
    for sigma in (0.1, 0.6):
        for fc in (0.1, 1.0, 3.0, 10.0, 30.0):
            rel = phase_screen_psd(sigma, fc, 2.5, sn)
            f = np.fft.fftfreq(1 << 20, T)
            dvar_d = float(np.sum(np.abs(loop.freq_response(_w(f, loop), "disc")) ** 2 * rel(f) * sn) / (len(f) * T))
            for name, lp in (("35Hz", loop), ("5Hz", loop5)):
                s = lambda_shift(lp, Process("phase", rel), W_S)
                e5["rows"].append({"process": "phase screen p=2.5", "sigma_rad": sigma, "fc_hz": fc, "loop": name,
                                   "shift": s, "auc_window": auc(s, null_sd), "auc_unit_30w": auc(s, null_sd, 30),
                                   "delta_var_d_rad2": dvar_d if name == "35Hz" else None,
                                   "delta_var_d_over_thermal": dvar_d / (inp["thermal_cyc2"] * (2 * np.pi) ** 2)
                                   if name == "35Hz" else None})  # fmt: skip
    for rms in (0.01, 0.02, 0.05):
        for fc in (1.0, 10.0, 30.0):
            for name, lp in (("35Hz", loop), ("5Hz", loop5)):
                s = lambda_shift(lp, Process("amplitude", amplitude_psd(rms, fc, sn)), W_S)
                e5["rows"].append({"process": "amplitude AR(1)", "rms": rms, "fc_hz": fc, "loop": name, "shift": s,
                                   "auc_window": auc(s, null_sd), "auc_unit_30w": auc(s, null_sd, 30),
                                   "delta_var_d_rad2": 0.0})  # fmt: skip

    # 7. slow class: phi_pred's coverage prediction for a dataless tone, and the realizations needed to see the deficit
    z = float(stats.t.ppf(0.975, exact["nu"]))
    slow = {}
    for fb in beats:
        phi = tone_table[f"{fb:g}"]["no_bits"]
        slow[f"{fb:g}"] = {"phi_pred": phi, "coverage_pred": {f"{s:g}": predicted_coverage_tone(s, phi, z)
                                                              for s in (0.3, 1.0, 3.0, 10.0)}}  # fmt: skip
    for row in forecast:
        if row["cell"].startswith("slow"):
            deficit = 0.95 - row["coverage95"]["iw_gate5"]
            sd = row["coverage95_iw_gate5_channel_sd"]
            row["realizations_for_2se"] = float((2 * sd / deficit) ** 2) if deficit > 0 else None

    for name, c in constants.items():
        w2 = c["windows"]["2.0"]
        print(f"{name}: B {c['bn_eff_hz']:.3f}, crossover single-H {c['crossover_single_h_hz']:.3f} two-transfer "
              f"{c['crossover_two_transfer_hz']:.3f}, W=2 nu {w2['nu']:.2f} factor {w2['factor']:.5f}, band "
              f"{w2['lambda_band_hz']} ({w2['lambda_bins']}), B5 factor {c['b5_factor_docs4']:.4f} vs "
              f"{c['b5_factor_white_exact']:.4f}")  # fmt: skip
    print(f"window moments MC: {ka_nu}; stop {stop}")
    print(f"phi_pred(2/W): {p5}")
    for r in phi_rows:
        print(
            f"phi MC {r['corner_hz']:.3g} Hz W {r['W_s']}: {r['phi_mc']:.3f} +- {r['phi_mc_se']:.3f}, "
            f"pred {r['phi_pred']:.3f}"
        )
    print(f"common mode: {cm}")
    for r in lam_rows:
        print(f"Lambda MC {r}")
    for r in gate_rows:
        print(r["dynamics"], r["amp_band_hz"], {k: v for k, v in r.items() if isinstance(v, dict)})
    for r in forecast:
        print(f"{r['cell']}: share {r['share']:.3f} (realised {r['realised_share']:.3f}), LS {r['mean_log_score']}, "
              f"cov {r['coverage95']}, paired "
              + ", ".join(f"{k} {v['mean']:+.3f}+-{v['se']:.3f}" for k, v in r["paired"].items()))  # fmt: skip

    save(
        "s37_iw_default_loop",
        {
            "label": "exploratory, before any E4 data (29 Oct 2026); the G4 forecast is a forecast from simulation, not "
            "a result; conditional, exploratory; front-end premise unresolved (R-5, R-P3-0)",
            "decides": "nothing; inputs to P3 task 7's rules",
            "inputs": {"s38": {"path": str(S38_JSON), "sha256": S38_SHA256}, **inp},
            "q1_constants": constants,
            "q2_stop_rule": {"ka_nu_mc": ka_nu, "identity": identity, **stop},
            "q3_p5": {"corner_2_over_W": p5, "ar1_W2": p5_table, "tone_W2": tone_table, "mc_35Hz": phi_rows},
            "q4_common_mode": cm,
            "q5_lambda_e5": e5,
            "q6_gate_vs_pospart_kappa_half": gate_rows,
            "q7_g4_forecast": {
                "cells": forecast,
                "slow_class_prediction": slow,
                "z_t95": z,
                "design": "22 channels (11 realizations x 2 ghosts), 64 s, first 4 s dropped; scored "
                "every 20th record; IW harness (uq/iw.py) with true-bit wipe; B3 smoothed M2M4; B5 "
                "docs/4 factor",
            },  # fmt: skip
            "run_time_s": round(time.time() - t0, 1),
        },
    )


if __name__ == "__main__":
    main()
