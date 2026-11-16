"""Circularity diagnostic Lambda.

Under A2 and A3 (the phase process is independent of the additive disturbance; the disturbance's in-phase and quadrature
spectra are equal, S_m = S_n), the ratio R(w) = S_d / (|H_d|^2 S_m) is 1 for an additive circular disturbance, above 1
for a phase-only process and below 1 for an amplitude-only one. Lambda is the mean, per window, of
log(S_d_hat / (|H_d|^2 S_m_hat)) over the multitaper bins where |H_d|^2 >= 1/2 and f <= 50 Hz: 15.5 to 50 Hz (70 bins)
at W = 2 s and GNSS-SDR's default loop (configured 35 Hz), 2.5 to 50 Hz (96 bins) at a configured 5 Hz. It is
`review/s10_statistics.py`'s `lambda_stat` with each window's mean removed before tapering: the seventh DPSS taper
(NW = 4) leaks a window mean into the 2.5 Hz bin at -19 dB relative to the first taper's DC gain.

Neighbouring multitaper bins are correlated, so Var(Lambda) is about 7 times the nominal 2 psi'(L) / n_bins and the
nominal two-sided 0.05 test has size about 0.45. `NullCalibration` therefore fits the null's mean and variance on clean
twins' windows, and `verdict` tests on that scale, with the cross-channel coherence of `low_band` by default. Units: d
is the discriminator in radians, m the normalised in-phase residual I / A_hat - 1 (dimensionless, radians at A = 1); a d
in cycles shifts Lambda by -log(4 pi^2) = -3.68.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from functools import cache
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special, stats
from scipy.signal import windows

from gnssaudit.uq.baselines import Flag
from gnssaudit.uq.loop import CarrierLoop

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

F_MAX_HZ = 50.0  # the Lambda band's upper edge
HALF_POWER = 0.5  # the Lambda band: |H_d|^2 >= 1/2
NW_DEFAULT = 4.0
COH_HIGH = 0.5  # "high" cross-channel coherence, a chosen threshold (independent channels give 1/L = 0.14 at NW = 4)
_CHUNK = 256  # windows per FFT batch (bounds memory at 256 x L x N complex values)


# ------------------------------------------------------------------------------------------------ band and tapers
@dataclass(frozen=True)
class Band:
    """The Lambda band on the window's frequency grid (`np.fft.rfftfreq(n_window, T)`)."""

    lo_hz: float
    hi_hz: float
    n_bins: int
    mask: NDArray[np.bool_]  # over the rfft bins of one window
    hd2: FloatArray  # |H_d|^2 at the band's bins


def window_samples(loop: CarrierLoop, window_s: float) -> int:
    n = round(window_s / loop.t_s)
    if n < 1 or abs(n * loop.t_s - window_s) > 1e-9 * window_s:
        raise ValueError(f"the window {window_s} s is not a whole number of integrations of {loop.t_s} s")
    return n


def _grid(loop: CarrierLoop, window_s: float) -> tuple[FloatArray, FloatArray]:
    """The window's rfft frequencies and |H_d|^2 on them."""
    f = np.fft.rfftfreq(window_samples(loop, window_s), loop.t_s)
    return f, np.abs(loop.freq_response(2 * np.pi * f * loop.t_s, "disc")) ** 2


def _band(f: FloatArray, hd2: FloatArray, mask: NDArray[np.bool_], what: str) -> Band:
    idx = np.flatnonzero(mask)
    if idx.size == 0 or idx[-1] - idx[0] + 1 != idx.size:
        raise ValueError(f"{what} is empty or not contiguous")
    return Band(float(f[idx[0]]), float(f[idx[-1]]), int(idx.size), mask, hd2[mask])


def lambda_band(loop: CarrierLoop, window_s: float, f_max_hz: float = F_MAX_HZ) -> Band:
    """The Lambda band from the loop's discriminator transfer: |H_d|^2 >= 1/2 and f <= f_max_hz."""
    f, hd2 = _grid(loop, window_s)
    return _band(f, hd2, (hd2 >= HALF_POWER) & (f <= f_max_hz), f"the Lambda band of {loop.name} at W = {window_s} s")


def low_band(loop: CarrierLoop, window_s: float, nw: float = NW_DEFAULT) -> Band:
    """The coherence band, where `verdict` reads the coherence of d at low frequency.

    The bins inside the loop's tracking band, where |H_d|^2 < 1/2 (just below the Lambda band), that the window
    resolves from DC: f >= 2 NW / W, so that no bin's DPSS main lobe (+-NW/W) overlaps the main lobe of DC. The band
    must hold at least 2 NW bins (one DPSS resolution bandwidth, 2 NW / W). At the default loop (configured 35 Hz) it
    is 4.0 to 15.0 Hz (23 bins) at W = 2 s, 8.0 to 15.0 Hz (8 bins) at W = 1 s and 1.6 to 15.0 Hz (68 bins) at
    W = 5 s. A configured 5 Hz loop tracks below 2.1 Hz, which windows of 2 s or less do not resolve: refused.
    """
    f, hd2 = _grid(loop, window_s)
    k_lo = math.ceil(2 * nw - 1e-9)  # f_k = k / W >= 2 NW / W
    mask = (np.arange(f.size) >= k_lo) & (hd2 < HALF_POWER)
    band = _band(f, hd2, mask, f"the low band of {loop.name} at W = {window_s} s and NW = {nw}")
    if band.n_bins < 2 * nw:
        raise ValueError(
            f"the low band of {loop.name} at W = {window_s} s holds {band.n_bins} bins, fewer than 2 NW = {2 * nw:g}: "
            "use a longer window or band='lambda'"
        )
    return band


def n_tapers(nw: float) -> int:
    """L = 2 NW - 1 DPSS tapers."""
    n = int(2 * nw - 1)
    if n < 1:
        raise ValueError(f"NW = {nw} gives no taper")
    return n


@cache
def _tapers(n: int, nw: float) -> FloatArray:
    tapers = np.asarray(windows.dpss(n, nw, n_tapers(nw)), dtype=np.float64)
    tapers.setflags(write=False)
    return tapers


def nominal_variance(n_bins: int, n_taper: int) -> float:
    """2 psi'(L) / n_bins: Var(Lambda) if the bins were independent, which they are not (module docstring)."""
    return float(2 * special.polygamma(1, n_taper) / n_bins)


def _eigencoefficients(x: FloatArray, n: int, nw: float, mask: NDArray[np.bool_]) -> ComplexArray:
    """(..., windows, L, band bins): multitaper eigencoefficients of consecutive windows, each less its mean.

    The windows start at sample 0 of the last axis; a trailing partial window is dropped.
    """
    n_win = x.shape[-1] // n
    blocks = x[..., : n_win * n].reshape(*x.shape[:-1], n_win, n)
    flat = blocks.reshape(-1, n)
    tapers = _tapers(n, nw)
    out = np.empty((flat.shape[0], tapers.shape[0], int(mask.sum())), dtype=np.complex128)
    for s in range(0, flat.shape[0], _CHUNK):
        b = flat[s : s + _CHUNK]
        b = b - b.mean(axis=-1, keepdims=True)
        out[s : s + _CHUNK] = np.fft.rfft(b[:, None, :] * tapers, axis=-1)[..., mask]
    return out.reshape(*x.shape[:-1], n_win, tapers.shape[0], -1)


def _pair(d: ArrayLike, m: ArrayLike) -> tuple[FloatArray, FloatArray]:
    da = np.asarray(d, dtype=np.float64)
    ma = np.asarray(m, dtype=np.float64)
    if da.shape != ma.shape or da.ndim < 1:
        raise ValueError(f"d and m must have the same shape with time last, got {da.shape} and {ma.shape}")
    return da, ma


# ------------------------------------------------------------------------------------------------ the statistic
def lambda_windows(
    d: ArrayLike, m: ArrayLike, loop: CarrierLoop, *, window_s: float, nw: float = NW_DEFAULT
) -> FloatArray:
    """Lambda per non-overlapping window: mean over the band's bins of log(S_d_hat / (|H_d|^2 S_m_hat)).

    d (radians) and m (normalised in-phase residual) have time on the last axis; leading axes (channels) are kept.
    Returns shape (..., n_windows), the windows starting at sample 0. S_hat is the mean over the L = 2 NW - 1 DPSS
    tapers of |FFT(taper * window)|^2.
    """
    da, ma = _pair(d, m)
    band = lambda_band(loop, window_s)
    n = window_samples(loop, window_s)
    sd = np.mean(np.abs(_eigencoefficients(da, n, nw, band.mask)) ** 2, axis=-2)
    sm = np.mean(np.abs(_eigencoefficients(ma, n, nw, band.mask)) ** 2, axis=-2)
    return np.asarray(np.mean(np.log(sd / (band.hd2 * sm)), axis=-1), dtype=np.float64)


# ------------------------------------------------------------------------------------------------ calibration
@dataclass(frozen=True)
class NullCalibration:
    """Lambda's null mean and variance, fitted on clean windows (clean twins of the same loop and window).

    Fit at the operating C/N0. Through the nonlinear discriminator the clean mean is not 0 but grows as C/N0 falls:
    +0.034 at 45 dB-Hz and +0.159 at 35 dB-Hz for Costas at the default loop (`tests/unit/test_circularity.py`,
    152 windows each), while the variance stays about 7 times nominal.
    """

    mean: float
    var: float
    n_windows: int

    @classmethod
    def fit(cls, lam_clean: ArrayLike) -> NullCalibration:
        x = np.asarray(lam_clean, dtype=np.float64).ravel()
        if not np.all(np.isfinite(x)):
            raise ValueError("the clean Lambda values must be finite")
        if x.size < 2:
            raise ValueError("a null calibration needs at least two clean windows")
        if np.ptp(x) == 0:
            raise ValueError("the clean Lambda values have no spread")
        return cls(mean=float(np.mean(x)), var=float(np.var(x, ddof=1)), n_windows=int(x.size))

    def z(self, lam: ArrayLike) -> FloatArray:
        """Lambda standardised by the calibrated null: approximately N(0, 1) on clean windows."""
        return (np.asarray(lam, dtype=np.float64) - self.mean) / np.sqrt(self.var)


# ------------------------------------------------------------------------------------------------ coherence
@dataclass(frozen=True)
class Coherence:
    """Per channel and window: the mean, over the other channels and the coherence band's bins (by default
    `low_band`), of the multitaper magnitude-squared coherence, for d (coh_d) and for m (coh_m). Shape
    (n_channels, n_windows)."""

    coh_d: FloatArray
    coh_m: FloatArray


def _channel_coherence(x: FloatArray, n: int, nw: float, mask: NDArray[np.bool_]) -> FloatArray:
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"cross-channel coherence needs two channels or more on axis 0, got shape {x.shape}")
    e = _eigencoefficients(x, n, nw, mask)  # (ch, win, L, bins)
    cross = np.einsum("iwkf,jwkf->ijwf", e, e.conj())
    auto = np.real(np.einsum("iiwf->iwf", cross))
    msc = np.abs(cross) ** 2 / (auto[:, None] * auto[None, :])  # (ch, ch, win, bins); 1 on the diagonal
    n_ch = x.shape[0]
    return np.asarray((msc.mean(axis=-1).sum(axis=1) - 1.0) / (n_ch - 1), dtype=np.float64)


def coherence(
    d: ArrayLike,
    m: ArrayLike,
    loop: CarrierLoop,
    *,
    window_s: float,
    nw: float = NW_DEFAULT,
    band: Literal["low", "lambda"] | Band = "low",
) -> Coherence:
    """Cross-channel coherence of d and of m on Lambda's windows; d and m are (n_channels, samples).

    For independent channels with spectra flat across the taper bandwidth each bin's coherence is Beta(1, L - 1), mean
    1/L (0.14 at NW = 4); a process common to all channels and dominant in the band drives it towards 1. The default
    band, `low_band`, is where a red common-mode phase (an oscillator) is strongest against thermal, and the loop
    transfer all channels share leaves coherence unchanged: a fully common 0.1 rad phase screen (corner 10 Hz) has mean
    coh_d of 0.83 there and 0.40 on the Lambda band, below `COH_HIGH`. The cost: a common low-frequency process (on
    recordings, the front-end clock) can make a per-satellite excess in the Lambda band look common. `band="lambda"` and
    a `Band` on this window's grid are the alternatives.
    """
    da, ma = _pair(d, m)
    n = window_samples(loop, window_s)
    if isinstance(band, Band):
        if band.mask.shape != (n // 2 + 1,):
            raise ValueError(f"the band's mask has {band.mask.size} bins, the window's grid {n // 2 + 1}")
        chosen = band
    elif band == "low":
        chosen = low_band(loop, window_s, nw)
    elif band == "lambda":
        chosen = lambda_band(loop, window_s)
    else:
        raise ValueError(f"unknown coherence band {band!r}")
    return Coherence(coh_d=_channel_coherence(da, n, nw, chosen.mask), coh_m=_channel_coherence(ma, n, nw, chosen.mask))


# ------------------------------------------------------------------------------------------------ verdict
class Circularity(IntEnum):
    """The rows of Lambda's interpretation table: R against 1, then the coherence of d or m."""

    ADDITIVE = 0  # R ~ 1: additive circular disturbance (thermal, interference)
    COMMON_PHASE = 1  # R >> 1, coherence of d high: oscillator, vibration
    SATELLITE_PHASE = 2  # R >> 1, coherence of d low: scintillation, LOS dynamics, multipath phase
    COMMON_AMPLITUDE = 3  # R << 1, coherence of m high: AGC, blanking
    SATELLITE_AMPLITUDE = 4  # R << 1, coherence of m low: per-satellite amplitude, or non-circular (zero-beat CW)


ACTIONS: dict[Circularity, str] = {
    Circularity.ADDITIVE: "IW valid",
    Circularity.COMMON_PHASE: "Dynamics term on; common mode belongs to the clock",
    Circularity.SATELLITE_PHASE: "Dynamics term on; confounder flagged",
    Circularity.COMMON_AMPLITUDE: "Common-mode removal; flagged",
    Circularity.SATELLITE_AMPLITUDE: "Flagged; the estimate stays conservative (P3); fallback",
}


@dataclass(frozen=True)
class Verdict:
    kind: NDArray[np.int8]  # Circularity codes
    flags: NDArray[np.uint32]  # Flag.CIRCULARITY where circularity is rejected


def verdict(
    lam: ArrayLike, coh: Coherence, null: NullCalibration, *, alpha: float = 0.05, coh_high: float = COH_HIGH
) -> Verdict:
    """The interpretation table (`Circularity`), element by element (shapes broadcast).

    Circularity is rejected when the calibrated two-sided test at level alpha rejects; Flag.CIRCULARITY is then set.
    R > 1 is read with the coherence of d (common-mode against per-satellite phase), R < 1 with the coherence of m
    (an amplitude process shows in m, not in d). Coherence is consulted only when circularity is rejected.
    """
    z = null.z(lam)
    cd = np.asarray(coh.coh_d, dtype=np.float64)
    cm = np.asarray(coh.coh_m, dtype=np.float64)
    z, cd, cm = np.broadcast_arrays(z, cd, cm)
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(cd)) and np.all(np.isfinite(cm))):
        raise ValueError("Lambda and the coherences must be finite")
    crit = float(stats.norm.ppf(1 - alpha / 2))
    kind = np.full(z.shape, Circularity.ADDITIVE, dtype=np.int8)
    kind[(z > crit) & (cd >= coh_high)] = Circularity.COMMON_PHASE
    kind[(z > crit) & (cd < coh_high)] = Circularity.SATELLITE_PHASE
    kind[(z < -crit) & (cm >= coh_high)] = Circularity.COMMON_AMPLITUDE
    kind[(z < -crit) & (cm < coh_high)] = Circularity.SATELLITE_AMPLITUDE
    flags = np.where(np.abs(z) > crit, np.uint32(Flag.CIRCULARITY), np.uint32(0)).astype(np.uint32)
    return Verdict(kind=kind, flags=flags)
