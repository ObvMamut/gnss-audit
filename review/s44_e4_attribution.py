"""s44: attribution analyses beside G4 on E4-cal. It decides nothing: G4's verdict is s40's.

G4's scope: s40's chosen configuration, realizations 11-21, B = 2 000, seed 20261029. A pair (a, b) is `s40.compare`
with a in IW's slot and b in B1's; U, the upper end of the interval of LS(a) - LS(b) (LS = -log f), is below 0 where a
wins. `main` reads E4-cal's run and s40's JSON, and writes review/results/s44_e4_attribution.json from a clean tree.
1. disc_only (V_d): for additive disturbances without phase dynamics, Var(e) = int_0^{fs/2} |H_phi / H_d|^2 S_d df,
   H_phi and H_d the default loop's transfers to the reported phase and to the discriminator, S_d Welch's density of
   d = atan(Q / I) on IW's window; ill-posed as f -> 0, so the input below f_c is taken as white (`disc_parts`).
   Gaussian predictive, sigma = sqrt(V_d) / (2 pi) cycles; it cannot see a line below about 2 Hz.
2. IWn, IW's noise term alone: the production witness at the chosen configuration with dyn = "off".
3. IW - V_d, IW - IWn and IWn - V_d; V_d and IWn in IW's slot against B1-B6; G4's two rules with V_d as a baseline.
4. The t-calibrated U_t = mean + t_{K-1, 0.975} SD_boot sqrt(K / (K - 1)), K the class's realizations, beside s40's U.
5. Each unit's receiver attempts and their Spearman association with its log-score difference (`attempts_association`).
6. Crossed-bootstrap intervals for s43's EIV slope and Jensen-corrected bias, the oracle held fixed (`oracle_block`).
7. Notes: the assessed cells beside each verdict, and NO_DIFFERENCE.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from scipy import signal, stats

from gnssaudit.eval import oracle_cal
from gnssaudit.eval.bootstrap import block_windows
from gnssaudit.eval.ghost_scoring import _PER_MODEL, WindowStats, window_of
from gnssaudit.experiments import e4
from gnssaudit.paths import results_root
from gnssaudit.uq import baselines as bl
from gnssaudit.uq import iw
from gnssaudit.uq.iw import IWConfig
from review import _common
from review import _e4_models as em
from review import _e4_run as er
from review import s40_e4_cal as s40
from review import s43_e4_beside as s43

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

STUDY = "s44_e4_attribution"
CODE_PATHS = ("review/_common.py", "review/_e4_models.py", "review/_e4_run.py", "review/s37_iw_default_loop.py",
              "review/s39_e4_k_check_null.py", "review/s40_e4_cal.py", "review/s43_e4_beside.py",
              "review/s44_e4_attribution.py", "src/gnssaudit", "pyproject.toml", "uv.lock")  # fmt: skip
S40_JSON = s43.S40_JSON
LABEL = e4.LABEL  # on every result
BESIDE = "beside (pre-data amendment, 9 Nov 2026; referee M1, M4, m6, m7, m9, m15); decides nothing"
NO_DIFFERENCE = ("no difference between two U_k values is supported, since replicates share draws only where "
                 "ceil(J / min(L, J)) matches (referee m10)")  # fmt: skip
G4_REALIZATIONS = s40.G4_REALIZATIONS
BOOT_N, SEED = s40.BOOT_N, s40.SEED
LOOP, T_S = em.LOOP, em.T_S
DISC, IWN = "disc_only", "IWn"  # the discriminator-only estimator; IW's noise term alone
DISC_LABEL = "the discriminator-only loop-aware estimator (docs/1 §8.3)"
SLOT = "B1"  # the baseline slot a pair's second model takes in s40.compare (`pair`)
M9_BLOCKS = (block_windows(1.0, 1.0), 1)  # (3, 1): READINGS["m9_blocks"]
T_LEVEL = 0.975

# ------------------------------------------------------------------------------------------------ disc_only's constants
DISC_WHITE_TOL = 0.02  # |E[disc_only] / Var(e) - 1| on white input noise
DISC_TONE_TOL = 0.25  # a tone is read when E[disc_only] / Var(e) lies in [1 / 1.25, 1.25]
DISC_SEGMENTS = tuple(range(2, 16))  # half-overlapping Hann segments in the window
DISC_TONE_LOW_HZ, DISC_TONE_STEP_HZ = 0.5, 0.05  # the tone grid, up to the loop's crossover
DISC_N_IMPULSE = 20_000  # records of H_d's impulse response for the white ACF (20 s; the loop's memory is ~0.1 s)
DISC_N_BIT_IMPULSE = 3_000  # records of H_d's and H_phi's impulse responses for the bit inputs (tail energy < 1e-14)
BIT_RECORDS = 20  # the ghosts' 50 bit/s data at T = 1 ms (inject.families: bit = chips // 20460)
BIT_PHASES = tuple(range(BIT_RECORDS))  # every bit timing relative to a window (set by the segment and code phases)
E4_CW_BEATS_HZ = (7.0, -43.0)  # E4-cal's CW beats, f_J -483 Hz: ghost 0 (PRN 32, 1510 Hz), ghost 1 (PRN 31, -2440)
DISC_CONSTANTS = {1.0: (666, 2), 2.0: (1332, 3), 5.0: (3332, 3)}  # W -> (nperseg, k_c), `disc_criterion`
DISC_CONSTANTS_FIRST = {1.0: (666, 2), 2.0: (1332, 3), 5.0: (3332, 3)}  # the criterion without the bit inputs
DISC_KAPPA_REG = {1.0: 0.00457, 2.0: 0.00363, 5.0: 0.00140}  # kappa_reg (`disc_parts`), to 3 significant figures
DISC_WHITE_SHARE = {1.0: 0.0810, 2.0: 0.0642, 5.0: 0.0248}  # the regulariser's share of Var(e) on white noise
STATED_TONES_HZ = (0.1, 1.0, 2.0, 3.0, 7.0, 16.0, 43.0, 100.0, 200.0, 300.0, 400.0, 499.0)  # disc_record's tones
SLOW_HZ = 2.0  # E4's slow CW cell (dataless ghost: a pure tone), at disc_only's band edge
M7_PERMUTATIONS = 10_000  # Monte Carlo permutations of the realization labels above 8 realizations (exact up to 8)
M9_LIMITATION = ("the oracle and the clean reference are held fixed: only IW's rows are resampled (the crossed "
                 "weights), and the oracle's own sampling error over the cell's realizations is not propagated (as "
                 "s43's PHI_LIMITATION; s44 review m4)")  # fmt: skip

READINGS = {
    "scope": "G4's: s40.assess at the chosen configuration on 11-21 (checked against s40's JSON), each assessed class "
             "on its passing cells and each control on its truth-kept cells, as s40.g4 scores them",
    "epochs": "one set of epochs for IW, IWn and disc_only: each is made valid only where all three are, the baselines "
              "unchanged. IWn and disc_only are valid where IW is (IW's window not missing), so these are G4's epochs "
              "and G4's own score is reused; where they are not, the three are restricted and G4's scored epochs lost "
              "are recorded (epochs_lost), G4's own score kept beside for g4_check",
    "pairs": "a pair (a, b) is s40.compare's comparison of a ClassScore with a in IW's slot and b in B1's (`pair`): "
             "the pooled mean of LS(a) - LS(b), its 95 % crossed percentile interval on its own L, U its upper end, "
             "D-tau; upper_class_block is then the pair's own U",
    "slot": "the discriminator-only estimator and IWn scored in IW's slot are s40.class_score with that model's "
            "predictions as 'IW'; B5 stays on IW's windows at the chosen configuration (its disc_var does not depend "
            "on the dynamics term)",
    "m9_blocks": "L = block_windows(W, W) = 3 for the EIV slope and the bias: each row's value broadcast to its "
                 "epochs is constant over a window, so its tau_int is about W (s43's PHI_L_READING); L = 1 beside",
    "m7": "Spearman's rank correlation over the class's units of the unit's attempts and its pooled mean of "
          "LS(IW) - LS(Bk) (sum over its rows of the log-score sums over the sum of n); None where either is constant. "
          "Its p treats the units as independent, but they cluster by realization (the code phase drives both the "
          "attempts and the score), so it is anti-conservative; realization_level beside: per realization the mean "
          "attempts and the mean of its units' differences, their Spearman rho, and its permutation p over the "
          "realization labels (two-sided, |rho| at least the observed; every permutation up to 8 realizations, else "
          "M7_PERMUTATIONS seeded with SEED, (1 + hits) / (1 + draws); s44 review m5)",
    "t_k": "K = the number of distinct realization labels in the class's rows, the realizations the crossed "
           "bootstrap draws",
}  # fmt: skip


def _f(x: Any) -> float | None:
    return s43._f(x)


def _block(**rec: Any) -> dict[str, Any]:
    """A record with s44's labels: BESIDE and the run's LABEL."""
    return {"beside": BESIDE, "label": LABEL, "decides": False, **rec}


# ------------------------------------------------------------------------------------------------ disc_only
def disc_nperseg(window_s: float, segments: int) -> int:
    """Welch's segment length for `segments` half-overlapping segments in a window of W / T records (even)."""
    return 2 * (round(window_s / T_S) // (segments + 1))


@cache
def _bins(nperseg: int) -> tuple[FloatArray, FloatArray]:
    """|H_phi|^2 and |H_d|^2 of the default loop at the Welch bins k fs / nperseg, k = 0 .. nperseg / 2."""
    w = 2 * np.pi * np.arange(nperseg // 2 + 1) / nperseg
    return np.abs(LOOP.freq_response(w, "phase")) ** 2, np.abs(LOOP.freq_response(w, "disc")) ** 2


@cache
def lowband_gain(f_c_hz: float) -> float:
    """C(f_c) = int_0^f_c |H_phi(e^{j 2 pi f T})|^2 df, Hz (trapezoid on 4 001 points)."""
    f = np.linspace(0.0, f_c_hz, 4001)
    return float(np.trapezoid(np.abs(LOOP.freq_response(2 * np.pi * f * T_S, "phase")) ** 2, f))


def disc_cutoff_hz(nperseg: int, k_c: int) -> float:
    """f_c, the lower edge of bin k_c."""
    return (k_c - 0.5) / (nperseg * T_S)


def disc_parts(psd: FloatArray, nperseg: int, k_c: int) -> tuple[FloatArray, FloatArray]:
    """(the bins read, the regulariser's term) of disc_only from one-sided Welch densities P_k of d (rad^2 / Hz; last
    axis the nperseg / 2 + 1 bins), rad^2:
        S_u,white = sum_{k >= k_c} P_k / sum_{k >= k_c} |H_d(f_k)|^2,
        V_d = sum_{k >= k_c} |H_phi / H_d|^2(f_k) P_k fs / nperseg + C(f_c) S_u,white,
        C(f_c) = int_0^{f_c} |H_phi|^2 df   (`lowband_gain`).
    The regulariser's term is exactly kappa_reg = C(f_c) / (sum_{k >= k_c} |H_d(f_k)|^2 fs / nperseg) times the Welch
    variance of d in the bins read."""
    hp2, hd2 = _bins(nperseg)
    p = np.asarray(psd, dtype=np.float64)[..., k_c:]
    read = (p * (hp2[k_c:] / hd2[k_c:])).sum(axis=-1) / (nperseg * T_S)
    white = p.sum(axis=-1) / hd2[k_c:].sum()
    return read, white * lowband_gain(disc_cutoff_hz(nperseg, k_c))


def disc_from_psd(psd: FloatArray, nperseg: int, k_c: int) -> FloatArray:
    """disc_only's Var(e), rad^2 (`disc_parts`)."""
    read, reg = disc_parts(psd, nperseg, k_c)
    return np.asarray(read + reg, dtype=np.float64)


def welch_psd(d: FloatArray, nperseg: int) -> FloatArray:
    """Welch's one-sided density of d along its last axis: Hann, half-overlapping, each segment's mean removed."""
    return np.asarray(signal.welch(d, fs=1.0 / T_S, window="hann", nperseg=nperseg, noverlap=nperseg // 2,
                                   detrend="constant", scaling="density", axis=-1)[1], dtype=np.float64)  # fmt: skip


def disc_variance(d: FloatArray, nperseg: int, k_c: int) -> FloatArray:
    """disc_only on discriminator series d (rad; last axis time, at least nperseg records), rad^2."""
    return disc_from_psd(welch_psd(d, nperseg), nperseg, k_c)


def disc_constants(window_s: float) -> tuple[int, int]:
    """(nperseg, k_c) at W (DISC_CONSTANTS); ValueError for a W the criterion was not run at."""
    if window_s not in DISC_CONSTANTS:
        raise ValueError(
            f"disc_only has no constants at W = {window_s} s (the criterion ran at {sorted(DISC_CONSTANTS)})"
        )
    return DISC_CONSTANTS[window_s]


# ---------------------------------------------------------------------------------- disc_only's criterion (exact, data-free)
def _welch_rows(m: int, k: IntArray) -> tuple[FloatArray, NDArray[np.complex128]]:
    """Hann window w and a_n(omega_k) = w_n e^{-j omega_k n} - (1/m) sum_l w_l e^{-j omega_k l}: a segment's mean-removed,
    windowed Fourier sum at bin k is sum_n x_n a_n(omega_k)."""
    w = np.asarray(signal.get_window("hann", m), dtype=np.float64)
    e = np.exp(-2j * np.pi * np.outer(k, np.arange(m)) / m)
    return w, np.asarray(w[None, :] * e - (e @ w)[:, None] / m, dtype=np.complex128)


def _density(q: FloatArray, m: int, w: FloatArray) -> FloatArray:
    """E|sum x a|^2 to scipy's one-sided density (DC and, m even, Nyquist not doubled)."""
    p = q / (float(np.sum(w**2)) / T_S)
    p[..., 1:] *= 2.0
    if m % 2 == 0:
        p[..., -1] /= 2.0
    return p


def expected_psd(gamma: FloatArray, m: int, chunk: int = 256) -> FloatArray:
    """The exact expected Welch density (`welch_psd`'s) of a stationary series with autocovariance gamma(0 .. m - 1):
    E[P_k] = a(omega_k)^H Gamma a(omega_k), Gamma Toeplitz, by circulant embedding."""
    c = np.zeros(2 * m)
    c[:m] = gamma[:m]
    c[m + 1 :] = gamma[1:m][::-1]
    fc = np.fft.fft(c)
    out, w = [], np.zeros(m)
    for s in range(0, m // 2 + 1, chunk):
        w, a = _welch_rows(m, np.arange(s, min(s + chunk, m // 2 + 1)))
        b = np.zeros((a.shape[0], 2 * m), dtype=np.complex128)
        b[:, :m] = np.conj(a)
        gb = np.fft.ifft(np.fft.fft(b, axis=1) * fc[None, :], axis=1)[:, :m]
        out.append(np.real(np.sum(a * gb, axis=1)))
    return _density(np.concatenate(out), m, w)


def expected_psd_tones(freqs: FloatArray, m: int, chunk: int = 256) -> FloatArray:
    """The exact expected Welch density of d for a unit tone cos(2 pi f t + psi) in the input, psi uniform: d is its
    steady loop response, of autocovariance |H_d(f)|^2 cos(2 pi f T l) / 2, so E[P_k] = |H_d|^2 (|A(omega)|^2 +
    |A(-omega)|^2) / 4, A(omega) = sum_n a_n e^{j omega n}. Rows per frequency."""
    wj = 2 * np.pi * np.asarray(freqs, dtype=np.float64) * T_S
    ep = np.exp(1j * np.outer(np.arange(m), wj))
    hd2 = np.abs(LOOP.freq_response(wj, "disc")) ** 2
    out, w = [], np.zeros(m)
    for s in range(0, m // 2 + 1, chunk):
        w, a = _welch_rows(m, np.arange(s, min(s + chunk, m // 2 + 1)))
        out.append(0.25 * hd2[None, :] * (np.abs(a @ ep) ** 2 + np.abs(a @ np.conj(ep)) ** 2))
    return _density(np.concatenate(out).T, m, w)


@cache
def _white_gamma(m: int) -> FloatArray:
    return iw.autocov_white_through(LOOP.impulse_response(DISC_N_IMPULSE, "disc"), m)


def tone_grid() -> FloatArray:
    """The criterion's tones: 0.5 Hz up to the loop's crossover, 0.05 Hz apart."""
    n = int(math.ceil((LOOP.crossover_hz() - DISC_TONE_LOW_HZ) / DISC_TONE_STEP_HZ))
    return np.asarray(np.round(DISC_TONE_LOW_HZ + DISC_TONE_STEP_HZ * np.arange(n), 6), dtype=np.float64)


def tone_ratio(freqs: FloatArray, nperseg: int, k_c: int) -> FloatArray:
    """E[disc_only] / Var(e) for unit tones at freqs (Var(e) = |H_phi(f)|^2 / 2)."""
    f = np.asarray(freqs, dtype=np.float64)
    truth = 0.5 * np.abs(LOOP.freq_response(2 * np.pi * f * T_S, "phase")) ** 2
    return np.asarray(disc_from_psd(expected_psd_tones(f, nperseg), nperseg, k_c) / truth, dtype=np.float64)


def white_ratio(nperseg: int, k_c: int) -> float:
    """E[disc_only] / Var(e) on white input noise (Var(e) = the loop's noise gain times the input variance)."""
    return float(disc_from_psd(expected_psd(_white_gamma(nperseg), nperseg), nperseg, k_c) / LOOP.noise_gain())


def _welch_starts(m: int, n_rec: int) -> IntArray:
    """The first records of Welch's segments (`welch_psd`'s: noverlap m // 2) in a window of n_rec records."""
    step = m - m // 2
    return np.asarray(step * np.arange(max((n_rec - m // 2) // step, 0)), dtype=np.int64)


@cache
def _impulse(output: str) -> FloatArray:
    return np.asarray(LOOP.impulse_response(DISC_N_BIT_IMPULSE, output), dtype=np.float64)  # type: ignore[arg-type]


def _bit_power(x: NDArray[np.complex128], bit: IntArray) -> FloatArray:
    """sum over the bits of |sum of x over the bit's records|^2 (last axis; a bit's records are contiguous)."""
    idx = np.flatnonzero(np.r_[True, np.diff(bit) != 0])
    return np.asarray((np.abs(np.add.reduceat(x, idx, axis=-1)) ** 2).sum(axis=-1), dtype=np.float64)


def expected_psd_bits(f_hz: float, m: int, n_rec: int, phases: Sequence[int] = BIT_PHASES,
                      chunk: int = 128) -> FloatArray:  # fmt: skip
    """The exact expected Welch density of d (rows per bit phase) for E4's CW on a data channel: u = D cos(2 pi f t +
    psi), D the ghost's +-1 data bits (independent, equiprobable; inject.families), BIT_RECORDS records each, a bit
    starting at every window record n = phase (mod BIT_RECORDS), psi uniform; d = H_d u in steady state; Welch's
    segments of a window of n_rec records. A segment's Fourier sum is X = sum_p G(p) u_p, G = a * reversed h_d, so
    E|X|^2 = (1/4) sum over bits b of |sum_{p in b} G(p) e^{j omega p}|^2 + |sum_{p in b} G(p) e^{-j omega p}|^2."""
    h = _impulse("disc")
    t = np.arange(-(h.size - 1), m)
    wj = 2 * np.pi * f_hz * T_S
    ep, em_ = np.exp(1j * wj * t), np.exp(-1j * wj * t)
    starts = _welch_starts(m, n_rec)
    out = np.zeros((len(phases), m // 2 + 1))
    w = np.zeros(m)
    for s0 in starts.tolist():
        bits = [np.floor((s0 + t - ph) / BIT_RECORDS).astype(np.int64) for ph in phases]
        for c0 in range(0, m // 2 + 1, chunk):
            k = np.arange(c0, min(c0 + chunk, m // 2 + 1))
            w, a = _welch_rows(m, k)
            g = np.asarray(signal.fftconvolve(a, h[::-1][None, :], axes=1), dtype=np.complex128)
            gp, gm = g * ep[None, :], g * em_[None, :]
            for i, bit in enumerate(bits):
                out[i, k] += 0.25 * (_bit_power(gp, bit) + _bit_power(gm, bit))
    return _density(out / max(starts.size, 1), m, w)


@cache
def bit_truth(f_hz: float) -> float:
    """Var(e) of e = H_phi u for `expected_psd_bits`' u (unit tone), averaged over a bit's records (a window of W, a
    whole number of bits, holds each position equally)."""
    h = _impulse("phase")
    i = np.arange(h.size)
    wj = 2 * np.pi * f_hz * T_S
    gp = np.asarray(h * np.exp(-1j * wj * i), dtype=np.complex128)
    gm = np.asarray(h * np.exp(1j * wj * i), dtype=np.complex128)
    vals = [0.25 * (_bit_power(gp, (r - i) // BIT_RECORDS) + _bit_power(gm, (r - i) // BIT_RECORDS))
            for r in range(BIT_RECORDS)]  # fmt: skip
    return float(np.mean(vals))


def bit_tone_ratio(f_hz: float, nperseg: int, k_c: int, n_rec: int, phases: Sequence[int] = BIT_PHASES) -> FloatArray:
    """E[disc_only] / Var(e) for E4's CW beat f on a data channel, per bit phase (`expected_psd_bits`)."""
    v = disc_from_psd(expected_psd_bits(f_hz, nperseg, n_rec, phases), nperseg, k_c)
    return np.asarray(v / bit_truth(f_hz), dtype=np.float64)


@cache
def _bit_ratios(f_hz: float, nperseg: int, k_c: int, n_rec: int) -> tuple[float, ...]:
    return tuple(float(x) for x in bit_tone_ratio(f_hz, nperseg, k_c, n_rec))


def bit_readings(nperseg: int, k_c: int, n_rec: int) -> dict[str, dict[str, Any]]:
    """E[disc_only] / Var(e) for each of E4's CW beats with data bits (E4_CW_BEATS_HZ): its range over the bit phases,
    their mean, and whether every phase reads within the tone tolerance."""
    out = {}
    for f in E4_CW_BEATS_HZ:
        r = np.array(_bit_ratios(f, nperseg, k_c, n_rec))
        out[f"{f:g}"] = {"min": float(r.min()), "max": float(r.max()), "mean": float(r.mean()), "phases": r.size,
                         "within_tol": bool(np.all((r >= 1 / (1 + DISC_TONE_TOL)) & (r <= 1 + DISC_TONE_TOL)))}  # fmt: skip
    return out


@cache
def iw_noise_bit_ratio(f_hz: float, n_rec: int) -> float:
    """IW's noise term's reading of `expected_psd_bits`' input over a window of n_rec records (whole bits), its input
    estimate taken as exact (Judgment): E[Var_W(e)] / f_W / Var(e), e = H_phi u, f_W the noise term's white
    mean-removal factor (iw.noise_term_moments), averaged over the bit timings. The window mean of e is sum_p c_p u_p,
    c = the window's mean filter * reversed h_phi, so E[mean^2] = (1/2) sum over bits |sum_{p in b} c_p e^{j omega p}|^2."""
    h = _impulse("phase")
    t = np.arange(-(h.size - 1), n_rec)
    c = np.asarray(signal.fftconvolve(np.full(n_rec, 1.0 / n_rec), h[::-1]), dtype=np.float64)
    z = np.asarray(c * np.exp(2j * np.pi * f_hz * T_S * t), dtype=np.complex128)
    mean2 = float(np.mean([0.5 * float(_bit_power(z, np.floor((t - ph) / BIT_RECORDS).astype(np.int64)))
                           for ph in BIT_PHASES]))  # fmt: skip
    truth = bit_truth(f_hz)
    return (truth - mean2) / iw.noise_term_moments(LOOP, n_rec)[0] / truth


@cache
def white_cv(nperseg: int, k_c: int, n_rec: int) -> float:
    """The exact coefficient of variation of disc_only on white Gaussian input noise over a window of n_rec records:
    V = sum_{s,k} c_k |X_sk|^2 with X_sk = a_k . d (segment s), so by Isserlis Var V = sum c c' (|E X X'*|^2 +
    |E X X'|^2), the covariances a Gamma a^H and a Gamma a^T on d's Toeplitz autocovariance (dense; seconds at W <= 2 s,
    a minute at 5 s)."""
    m = nperseg
    gamma = iw.autocov_white_through(_impulse("disc"), n_rec)
    starts = _welch_starts(m, n_rec)
    hp2, hd2 = _bins(m)
    k = np.arange(k_c, m // 2 + 1)
    w, a = _welch_rows(m, k)
    sc = np.full(k.size, 2.0 / (float(np.sum(w**2)) / T_S))
    if m % 2 == 0:
        sc[-1] /= 2.0
    c = (hp2[k] / hd2[k] / (m * T_S) + lowband_gain(disc_cutoff_hz(m, k_c)) / hd2[k_c:].sum()) * sc / starts.size
    idx = np.arange(m)
    var = mean = 0.0
    for s0 in starts.tolist():
        for s1 in starts.tolist():
            g = gamma[np.abs((s0 + idx)[:, None] - (s1 + idx)[None, :])]
            ag = a @ g
            b1, b2 = ag @ np.conj(a).T, ag @ a.T
            var += float(c @ (np.abs(b1) ** 2 + np.abs(b2) ** 2) @ c)
            if s0 == s1:
                mean += float(c @ np.real(np.diag(b1)))
    return math.sqrt(var) / mean


def white_offsets(cv: float, mean_ratio: float, nu_iw: float, n_nodes: int = 2000) -> dict[str, float]:
    """The expected log-score excess over the oracle on white noise (two-moment reading, Judgment: the estimate
    independent of the window's e, its ratio to the truth Gamma-distributed with the given mean and CV): disc_only's
    Gaussian predictive on a Welch variance of CV `cv`, IW's noise term's Student-t predictive on chi^2_nu / nu, and
    their difference (positive: in IW's favour)."""
    q = (np.arange(n_nodes) + 0.5) / n_nodes
    z, wz = np.polynomial.hermite_e.hermegauss(80)
    wz = wz / wz.sum()
    oracle = 0.5 * math.log(2 * math.pi) + 0.5
    nu_d = 2.0 / cv**2
    r = mean_ratio * stats.gamma.ppf(q, nu_d / 2, scale=2.0 / nu_d)
    disc = float(np.mean(0.5 * np.log(2 * np.pi * r) + 0.5 / r)) - oracle
    r_iw = stats.gamma.ppf(q, nu_iw / 2, scale=2.0 / nu_iw)
    ls = -stats.t.logpdf(z[None, :] / np.sqrt(r_iw)[:, None], nu_iw) + 0.5 * np.log(r_iw)[:, None]
    iw_ = float(np.mean(ls @ wz)) - oracle
    return {"disc_only_nats": disc, "iw_noise_nats": iw_, "net_nats": disc - iw_, "disc_only_cv": cv, "iw_nu": nu_iw}


def _white_kc(m: int) -> tuple[int | None, float | None]:
    """The criterion's k_c for nperseg m: the smallest bin, f_c below the crossover, at which the white-noise
    expectation is within DISC_WHITE_TOL; (None, None) without one."""
    pw = expected_psd(_white_gamma(m), m)
    for c in range(1, m // 2):
        if disc_cutoff_hz(m, c) >= LOOP.crossover_hz():
            break
        r = float(disc_from_psd(pw, m, c) / LOOP.noise_gain())
        if abs(r - 1.0) <= DISC_WHITE_TOL:
            return c, r
    return None, None


def disc_criterion(window_s: float) -> dict[str, Any]:
    """The data-free criterion for disc_only's (nperseg, k_c) at W, from exact expectations on synthetic inputs.

    Candidates: S = 2 to 15 half-overlapping segments, nperseg = 2 floor(N / (S + 1)). Each gets k_c, the smallest bin
    with f_c below the loop's crossover where E[V_d] / Var(e) on white input noise is within DISC_WHITE_TOL of 1, and
    band_low, the lowest tone-grid frequency above which every unit tone reads within DISC_TONE_TOL. By lowest band_low,
    then more segments, the first that also reads E4's CW beats on the ghosts' 50 bit/s data within DISC_TONE_TOL at
    every bit timing is chosen: on white noise all are nearly unbiased, and they differ in how low they read a line."""
    fx = LOOP.crossover_hz()
    tones = tone_grid()
    n_rec = round(window_s / T_S)
    rows = []
    for k in DISC_SEGMENTS:
        m = disc_nperseg(window_s, k)
        kc, r_white = _white_kc(m)
        row: dict[str, Any] = {"segments": k, "nperseg": m, "k_c": kc, "white_ratio": r_white, "band_low_hz": None}
        if kc is not None:
            rt = disc_from_psd(expected_psd_tones(tones, m), m, kc) / (
                0.5 * np.abs(LOOP.freq_response(2 * np.pi * tones * T_S, "phase")) ** 2)  # fmt: skip
            bad = np.flatnonzero(~((rt >= 1.0 / (1.0 + DISC_TONE_TOL)) & (rt <= 1.0 + DISC_TONE_TOL)))
            low = float(tones[0]) if not bad.size else (float(tones[bad[-1] + 1]) if bad[-1] + 1 < tones.size else None)
            row.update(f_c_hz=disc_cutoff_hz(m, kc), band_low_hz=low)
        rows.append(row)
    ok = sorted((r for r in rows if r["band_low_hz"] is not None), key=lambda r: (r["band_low_hz"], -r["segments"]))
    best = None
    for r in ok:
        r["bits"] = bit_readings(r["nperseg"], r["k_c"], n_rec)
        if all(b["within_tol"] for b in r["bits"].values()):
            best = r
            break
    if best is None:
        raise RuntimeError(f"no disc_only candidate meets the criterion at W = {window_s} s")
    return {"window_s": window_s, "chosen": {"nperseg": best["nperseg"], "k_c": best["k_c"]}, "candidates": rows,
            "white_tol": DISC_WHITE_TOL, "tone_tol": DISC_TONE_TOL, "crossover_hz": fx,
            "tone_grid_hz": [float(tones[0]), float(tones[-1]), DISC_TONE_STEP_HZ],
            "bit_inputs": {"beats_hz": list(E4_CW_BEATS_HZ), "bit_records": BIT_RECORDS, "phases": len(BIT_PHASES),
                           "window_records": n_rec}}  # fmt: skip


def welch_segments(n_rec: int, nperseg: int) -> int:
    """The Welch segments (`welch_psd`'s) of a window of n_rec contiguous records."""
    return int(_welch_starts(nperseg, n_rec).size)


def white_record(nperseg: int, k_c: int, n_rec: int) -> dict[str, Any]:
    """disc_only's white-noise handicap at a window of n_rec records: the exact CV and equivalent nu (`white_cv`), IW's
    noise term's nu, the two-moment log-score offsets (`white_offsets`, Judgment), and a window with one Welch segment
    (the most records that leave one)."""
    cv = white_cv(nperseg, k_c, n_rec)
    nu_iw = iw.noise_term_moments(LOOP, n_rec)[1]
    one = nperseg + nperseg // 2 - 1
    return {"cv": cv, "nu_eq": 2.0 / cv**2, "iw_nu": nu_iw, "offsets": white_offsets(cv, white_ratio(nperseg, k_c), nu_iw),
            "mechanism": "the Welch estimate's own variance (a Gaussian predictive on a variance of this CV), not the "
                         "predictive family: Gaussian against Student-t at these nu differs by about 0.00004 nats",
            "one_segment": {"below_records": nperseg + nperseg // 2, "records": one, "segments": welch_segments(one, nperseg),
                            "cv": white_cv(nperseg, k_c, one), "white_ratio": white_ratio(nperseg, k_c)}}  # fmt: skip


def slow_variant(window_s: float) -> dict[str, Any]:
    """E4's slow 2 Hz CW against one Welch segment of the whole window (k_c by the criterion's white rule): a
    sensitivity reading beside the constants; it decides nothing."""
    n = round(window_s / T_S)
    kc, white = _white_kc(n)
    return {"tone_hz": SLOW_HZ, "variant": "one segment of the window's N records (S = 1), k_c by the white rule",
            "nperseg": n, "k_c": kc, "white_ratio": white,
            "reading": float(tone_ratio(np.array([SLOW_HZ]), n, kc)[0]) if kc is not None else None, "decides": False}  # fmt: skip


def disc_record(window_s: float, *, verify: bool = True) -> dict[str, Any]:
    """disc_only's constants at W with their stated properties, and (verify) the criterion recomputed and checked."""
    m, kc = disc_constants(window_s)
    n = round(window_s / T_S)
    crit = None
    if verify:
        crit = disc_criterion(window_s)
        if (crit["chosen"]["nperseg"], crit["chosen"]["k_c"]) != (m, kc):
            raise RuntimeError(f"DISC_CONSTANTS[{window_s}] = {(m, kc)} is not the criterion's {crit['chosen']}")
    bits = bit_readings(m, kc, n)
    rec: dict[str, Any] = {
        "name": DISC_LABEL, "key": DISC,
        "window_s": window_s, "nperseg": m, "noverlap": m // 2, "segments_in_window": welch_segments(n, m),
        "window": "hann", "detrend": "constant", "k_c": kc, "f_c_hz": disc_cutoff_hz(m, kc),
        "constants_first": {"nperseg": DISC_CONSTANTS_FIRST[window_s][0], "k_c": DISC_CONSTANTS_FIRST[window_s][1],
                            "commit": "861114c", "criterion": "pure tones and white noise"},
        "constants_changed_by_fix_round_1": DISC_CONSTANTS_FIRST[window_s] != (m, kc),
        "lowband_gain_hz": lowband_gain(disc_cutoff_hz(m, kc)), "kappa_reg": DISC_KAPPA_REG[window_s],
        "white_share_of_regulariser": DISC_WHITE_SHARE[window_s], "white_ratio": white_ratio(m, kc),
        "white_noise": white_record(m, kc, n),
        "tones": {f"{f:g}": float(r) for f, r in zip(STATED_TONES_HZ, tone_ratio(np.array(STATED_TONES_HZ), m, kc),
                                                     strict=True)},
        "tones_with_bits": {
            "reading": "E[disc_only] / Var(e), exact, for E4-cal's CW beat times the ghost's 50 bit/s data bits "
                       "(i.i.d. +-1, BIT_RECORDS records each), over the 20 bit timings relative to the window; "
                       "iw_noise_term: IW's noise term on the same input (`iw_noise_bit_ratio`, Judgment)",
            "beats": {k: {**v, "iw_noise_term": iw_noise_bit_ratio(float(k), n)} for k, v in bits.items()},
        },
        "slow_variant": slow_variant(window_s),
        "predictive": "Gaussian (nu = 0), sigma = sqrt(disc_only) / (2 pi) cycles, valid where IW's window is",
        "loop": LOOP.name, "loop_bn_eff_hz": LOOP.bn_eff_hz(), "t_s": T_S,
    }  # fmt: skip
    if crit is not None:
        rec["criterion"] = crit
    return rec


def disc_caveat(cls: str, disc: Mapping[str, Any]) -> str | None:
    """The class's caveat on its disc_only block, from disc_record's exact readings."""
    w = disc["window_s"]
    if cls == "cw":
        b, t = disc["tones_with_bits"]["beats"], disc["tones"]
        return (f"E4's CW cells are data-modulated (layout data, 50 bit/s): on their beats disc_only reads "
                f"{b['7']['mean']:.2f} of the true variance at 7 Hz with bits (ghost 0; a pure 7 Hz tone reads "
                f"{t['7']:.2f}) and {b['-43']['mean']:.2f} at -43 Hz with bits (ghost 1) at W = {w:g} s, IW's noise "
                f"term {b['7']['iw_noise_term']:.2f} and {b['-43']['iw_noise_term']:.2f}: part of IW - disc_only on "
                "ghost 0's rows is the bit-spread beat's share in disc_only's unread band below f_c, a size the "
                "regulariser's constants set (exact; the log-score size, about 0.5 (ln r + 1 / r - 1) per "
                "jammer-dominated window, is Judgment)")  # fmt: skip
    if cls == "slow":
        v = disc["slow_variant"]
        return (f"E4's slow 2 Hz CW lies at disc_only's band edge: it reads {disc['tones']['2']:.2f} of the true "
                f"variance at W = {w:g} s with these constants and {v['reading']:.2f} with one {v['nperseg']}-record "
                f"segment (k_c {v['k_c']}; slow_variant, decides nothing): the slow class's IW - disc_only is about "
                "the regulariser's constants as well as the loop")  # fmt: skip
    if cls == "noise":
        o = disc["white_noise"]["offsets"]
        return (f"on white noise disc_only's Welch variance (CV {disc['white_noise']['cv']:.3f}) costs it about "
                f"{o['disc_only_nats']:.4f} nats against the oracle and IW's noise term's (nu {o['iw_nu']:.0f}) about "
                f"{o['iw_noise_nats']:.4f}, so IW - disc_only differences of about -{o['net_nats']:.4f} nats are by "
                "construction (two-moment reading, Judgment); IW's noise term omits the Costas second-order term, "
                "about 0.001 nats the other way at noise-70 (s44 review m1, Judgment)")  # fmt: skip
    return None


def disc_windows(inputs: em.UnitInputs, cfg: IWConfig, iw_table: pa.Table) -> pa.Table:
    """disc_only per window on IW's estimation windows of the unit's scored ghosts (iw_table: em.iw_windows at cfg, same
    targets): the window's records of d = atan(Q / I) (iw._prepare's, NaN as 0 as IW's dynamics term reads it), Welch
    at disc_only's constants, valid where IW's row has no MISSING_INPUT. Columns as IWModel reads them, disc_only's
    variance and each window's Welch segments (a window of fewer than 1.5 nperseg records has one)."""
    m, kc = disc_constants(cfg.window_s)
    tg = iw._targets(em.targets(inputs.unit, cfg.window_s), cfg.window_s)
    g0 = iw._g0(tg, cfg)
    var: list[FloatArray] = []
    counts: list[IntArray] = []
    segs: list[IntArray] = []
    for c in inputs.ghosts:
        ch = iw._prepare(inputs.series[c], g0, float(tg[0]), cfg, LOOP)
        d, wi = np.nan_to_num(ch.d), ch.wi  # wi is non-decreasing: the blocks' times increase (iw._prepare)
        loc = np.rint((tg - tg[0]) / cfg.window_s).astype(np.int64) - ch.w0  # iw._windows' target -> window
        v = np.full(tg.size, np.nan)
        cnt = np.zeros(tg.size, dtype=np.int64)
        seg = np.zeros(tg.size, dtype=np.int64)
        for j, li in enumerate(loc.tolist()):
            if 0 <= li < ch.count.size:
                a, b = np.searchsorted(wi, [li, li + 1])
                cnt[j], seg[j] = b - a, welch_segments(int(b - a), m)
                if b - a >= m:
                    v[j] = float(disc_variance(d[a:b], m, kc))
        var.append(v)
        counts.append(cnt)
        segs.append(seg)
    v_disc = np.concatenate(var)
    ch_col = iw_table.column("channel").to_numpy().astype(np.int64)
    t_start = iw_table.column("t_start_s").to_numpy()
    want = np.concatenate([np.full(tg.size, c) for c in inputs.ghosts])
    if not (np.array_equal(ch_col, want) and np.array_equal(t_start, np.tile(tg, len(inputs.ghosts)))):
        raise ValueError(f"{inputs.unit.name}: IW's table is not on the unit's targets and scored ghosts")
    flags = iw_table.column("flags").to_numpy().astype(np.int64)
    with np.errstate(invalid="ignore"):
        ok = ((flags & int(bl.Flag.MISSING_INPUT)) == 0) & np.isfinite(v_disc) & (v_disc > 0)
    scale = np.where(ok, np.sqrt(np.where(ok, v_disc, 1.0)) / (2 * np.pi), np.nan)
    return pa.table({
        "channel": iw_table.column("channel"), "sys": iw_table.column("sys"), "prn": iw_table.column("prn"),
        "signal": iw_table.column("signal"), "t_start_s": iw_table.column("t_start_s"),
        "t_end_s": iw_table.column("t_end_s"), "n": pa.array(np.concatenate(counts), pa.int32()),
        "disc_only_var": pa.array(v_disc, pa.float64()), "scale_cyc": pa.array(scale, pa.float64()),
        "nu": pa.array(np.zeros(v_disc.size), pa.float64()),
        "flags": pa.array(np.where(ok, 0, int(bl.Flag.MISSING_INPUT)).astype(np.uint32), pa.uint32()),
        "segments": pa.array(np.concatenate(segs), pa.int32()),
    })  # fmt: skip


# ------------------------------------------------------------------------------------------------ the unit loop
@dataclass(frozen=True, eq=False)
class UnitItem:
    """One unit of a class: its cell, its rows' inputs (stripped as s40.score_class strips them), each model's
    predictions (em.MODELS, then IWN and disc_only under their ids, each with model_id 'IW'), its rows in the stats
    (score_windows' rows: one per ghost and window holding a grid record), and the Welch segments of each of its valid
    disc_only windows."""

    cell: str
    unit: er.E4Unit
    inputs: em.UnitInputs
    preds: Mapping[str, pa.Table]
    rows: int
    disc_segments: IntArray


def _rows(inputs: em.UnitInputs, window_s: float) -> int:
    return sum(int(np.unique(window_of(inputs.t[inputs.channel == g], inputs.t0_s, window_s)).size)
               for g in inputs.ghosts)  # fmt: skip


def unit_items(
    run: er.E4Run,
    cfg: IWConfig,
    cells: Sequence[str],
    *,
    realizations: Collection[int],
    c_i: float,
    windows: Mapping[str, s40.UnitWindows] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[UnitItem]:
    """s40.score_class's units and predictions (every unit of the cells on the realizations, its whole windows of W
    from onset + 2 s, em.predict with c_i on IW's windows at cfg), plus IWn (em.iw_windows at cfg with dyn 'off') and
    disc_only (`disc_windows` on IW's windows), each under model_id 'IW' so that it can take IW's slot."""
    items = []
    for key in cells:
        for u in s40._units(run, run.cells[key], realizations):
            t = time.perf_counter()
            inputs = em.unit_inputs(run, u, span=(cfg.window_s, len(em.targets(u, cfg.window_s))))
            if not inputs.ghosts:
                continue  # no scored ghost kept: its windows are counted as flagged by the assessment
            w = windows[u.name].windows if windows is not None and u.name in windows else em.iw_windows(inputs, cfg)
            preds = dict(em.predict(inputs, windows=w, c_i=c_i))
            wn = em.iw_windows(inputs, replace(cfg, dyn="off"))
            preds[IWN] = em.predict(inputs, windows=wn, models=("IW",))["IW"]
            tab = disc_windows(inputs, cfg, w)
            p_disc = bl.IWModel(tab, model_id="IW", model_version="disc_only").predict(inputs.obs)
            valid = tab.column("flags").to_numpy() == 0
            seg = np.asarray(tab.column("segments").to_numpy(), dtype=np.int64)[valid]
            if not np.array_equal(em._floats(p_disc, "t_rx_s"), inputs.t):
                raise RuntimeError(f"{u.name}: disc_only's predictions are not in the rows' order")
            preds[DISC] = p_disc
            items.append(UnitItem(cell=key, unit=u, inputs=replace(inputs, tables={}, series={}, full_truth={}),
                                  preds=preds, rows=_rows(inputs, cfg.window_s), disc_segments=seg))  # fmt: skip
            if progress:
                progress(f"s44 {u.name}: {time.perf_counter() - t:.1f} s")
    return items


def _masked(p: pa.Table, keep: NDArray[np.bool_]) -> pa.Table:
    """A prediction table invalid outside `keep` (scale NaN, valid False)."""
    i, j = p.schema.get_field_index("scale_cyc"), p.schema.get_field_index("valid")
    s = em._floats(p, "scale_cyc")
    p = p.set_column(i, p.schema.field(i), pa.array(np.where(keep, s, np.nan), p.schema.field(i).type))
    v = em._bools(p, "valid") & keep
    return p.set_column(j, p.schema.field(j), pa.array(v, pa.bool_()))


SLOTTED = {"IW": "IW", IWN: IWN, DISC: DISC}  # the model in IW's slot -> its key in UnitItem.preds


def _slot_items(items: Sequence[UnitItem], model: str, keep: Sequence[NDArray[np.bool_]] | None
                ) -> list[tuple[em.UnitInputs, Mapping[str, pa.Table]]]:  # fmt: skip
    """s40.class_score's items with `model` in IW's slot, valid only where `keep` holds (the baselines unchanged)."""
    out = []
    for i, it in enumerate(items):
        p = it.preds[SLOTTED[model]]
        out.append((it.inputs, {**{b: it.preds[b] for b in s40.BASELINES},
                                "IW": p if keep is None else _masked(p, keep[i])}))  # fmt: skip
    return out


@dataclass(frozen=True, eq=False)
class Attribution:
    """A class (or control) scored with each of IW, IWn and disc_only in IW's slot (s40.class_score), on one set of epochs,
    and its rows' units and cells."""

    name: str
    cfg: IWConfig
    items: tuple[UnitItem, ...]
    g4: s40.ClassScore  # G4's own class score (no epoch removed), held to s40's JSON
    slots: Mapping[str, s40.ClassScore]  # "IW", IWN, disc_only -> the class score with that model in IW's slot
    epochs_lost: int  # G4's scored epochs where IWn or disc_only has no valid prediction (READINGS["epochs"])
    unit_of_row: NDArray[np.str_]
    cell_of_row: NDArray[np.str_]


def _same_rows(a: s40.ClassScore, b: s40.ClassScore) -> bool:
    if a.stats is None or b.stats is None:
        return a.stats is None and b.stats is None
    keys = ("realization", "sys", "prn", "signal", "window", "n", "n_grid")
    return all(np.array_equal(getattr(a.stats, k), getattr(b.stats, k)) for k in keys) and np.array_equal(
        a.channel, b.channel)  # fmt: skip


def attribution(name: str, cfg: IWConfig, cells: Sequence[str], items: Sequence[UnitItem]) -> Attribution:
    """The class's three slot scores on one set of epochs (READINGS["epochs"]): IW, IWn and disc_only each valid only where
    all three are, so that every pair is scored on the same epochs; G4's own score beside, unrestricted."""
    g4 = s40.class_score(name, cfg, cells, _slot_items(items, "IW", None))
    v = [{m: em.valid(it.preds[k]) for m, k in SLOTTED.items()} for it in items]
    keep = [x["IW"] & x[IWN] & x[DISC] for x in v]
    lost = sum(int((x["IW"] & it.inputs.truth_ok & ~k).sum()) for x, it, k in zip(v, items, keep, strict=True))
    moved = any(bool((x["IW"] & ~k).any()) for x, k in zip(v, keep, strict=True))
    slots = {m: g4 if (m == "IW" and not moved) else s40.class_score(name, cfg, cells, _slot_items(items, m, keep))
             for m in SLOTTED}  # fmt: skip
    for m in (IWN, DISC):
        if not _same_rows(slots["IW"], slots[m]):
            raise RuntimeError(f"{name}: {m} in IW's slot is not scored on the epochs IW is")
    rows = np.array([it.rows for it in items], dtype=np.int64)
    st = g4.stats
    if st is not None:
        if int(rows.sum()) != st.rows:
            raise RuntimeError(f"{name}: the units' rows sum to {int(rows.sum())}, the class's stats hold {st.rows}")
        reals = np.repeat([it.unit.realization for it in items], rows)
        prns = np.concatenate([np.isin(st.prn[o - r: o], [it.inputs.prn_of[g] for g in it.inputs.ghosts])
                               for it, r, o in zip(items, rows, np.cumsum(rows), strict=True)])  # fmt: skip
        if not (np.array_equal(reals, st.realization) and prns.all()):
            raise RuntimeError(f"{name}: the stats' rows are not the units' in order")
    names = np.array([it.unit.name for it in items], dtype=str)
    cells_of = np.array([it.cell for it in items], dtype=str)
    return Attribution(name=name, cfg=cfg, items=tuple(items), g4=g4, slots=slots, epochs_lost=lost,
                       unit_of_row=np.repeat(names, rows) if st is not None else np.zeros(0, str),
                       cell_of_row=np.repeat(cells_of, rows) if st is not None else np.zeros(0, str))  # fmt: skip


# ------------------------------------------------------------------------------------------------ comparisons
def _subset(st: WindowStats, names: Mapping[str, str]) -> WindowStats:
    """st's models `names.values()` under the names `names.keys()`."""
    idx = [st.models.index(m) for m in names.values()]
    return replace(st, models=tuple(names), **{f: getattr(st, f)[idx] for f in _PER_MODEL})


def pair_score(at: Attribution, a: str, b: str) -> s40.ClassScore:
    """A ClassScore with model a (IW, IWn or disc_only, or a baseline) in IW's slot and model b in B1's, on the class's epochs
    (READINGS["pairs"])."""

    def where(m: str) -> tuple[s40.ClassScore, str]:
        return (at.slots[m], "IW") if m in SLOTTED else (at.slots["IW"], m)

    (ca, ma), (cb, mb) = where(a), where(b)
    base = at.slots["IW"]
    missing = {m: "not in this pair" for m in em.MODELS if m not in ("IW", SLOT)}
    for slot, name, (c, m) in (("IW", a, (ca, ma)), (SLOT, b, (cb, mb))):
        if c.stats is None or m not in c.stats.models:
            missing[slot] = f"{name}: {c.missing.get(m, 'no valid prediction on the class epochs')}"
    if "IW" in missing or SLOT in missing:
        return replace(base, stats=None, missing=missing, ls={}, channel=np.zeros(0, dtype=np.int64))
    assert ca.stats is not None and cb.stats is not None
    st_a, st_b = _subset(ca.stats, {"IW": ma}), _subset(cb.stats, {SLOT: mb})
    st = replace(st_a, models=("IW", SLOT), **{f: np.concatenate([getattr(st_a, f), getattr(st_b, f)])
                                               for f in _PER_MODEL})  # fmt: skip
    return replace(base, stats=st, missing=missing, ls={"IW": ca.ls[ma], SLOT: cb.ls[mb]})


def t_upper(mean: float | None, se: float | None, k: int, level: float = T_LEVEL) -> float | None:
    """The t-calibrated upper end: mean + t_{K-1, level} SD_boot sqrt(K / (K - 1)); None without a finite mean and
    SD or with K < 2."""
    if mean is None or se is None or k < 2 or not (math.isfinite(mean) and math.isfinite(se)):
        return None
    return float(mean + stats.t.ppf(level, k - 1) * se * math.sqrt(k / (k - 1)))


def percentile_level(k: int) -> float:
    """The percentile interval's one-sided level when realization variance dominates: P(T_{K-1} > z_{0.975}
    sqrt((K - 1) / K))."""
    return float(stats.t.sf(stats.norm.ppf(T_LEVEL) * math.sqrt((k - 1) / k), k - 1))


def realizations_of(cs: s40.ClassScore) -> int:
    """K: the distinct realization labels of the class's rows (READINGS["t_k"])."""
    return int(np.unique(cs.stats.realization).size) if cs.stats is not None else 0


def _with_t(rec: Mapping[str, Any], k: int) -> dict[str, Any]:
    return {**rec, "upper_t": t_upper(_f(rec.get("mean")), _f(rec.get("se")), k), "k_realizations": k}


def pair(at: Attribution, a: str, b: str, *, n_boot: int = BOOT_N, seed: int = SEED) -> dict[str, Any]:
    """s40.compare's comparison of a against b on the class's epochs (READINGS["pairs"]), with its t reading."""
    cs = pair_score(at, a, b)
    rec = dict(s40.compare(cs, n_boot=n_boot, seed=seed)["comparisons"][SLOT])
    rec.pop("label", None)
    return _block(
        statistic=f"LS({a}) - LS({b}), LS = -log f: negative favours {a}",
        **_with_t(rec, realizations_of(at.slots["IW"])),
    )


def slot_record(at: Attribution, model: str, *, n_boot: int = BOOT_N, seed: int = SEED) -> dict[str, Any]:
    """model in IW's slot, scored and compared as G4 scores IW (s40.class_record of s40.compare), its comparisons
    with their t readings, and both rules' verdicts from its U table (s40.g4_verdicts)."""
    cs = at.slots[model]
    rec = s40.class_record(cs, s40.compare(cs, n_boot=n_boot, seed=seed))
    k = realizations_of(cs)
    rec["comparisons"] = {b: _with_t(r, k) for b, r in rec["comparisons"].items()}
    upper = {b: r["upper"] for b, r in rec["comparisons"].items()}
    upper_t = {b: r["upper_t"] for b, r in rec["comparisons"].items()}
    return {**_block(in_iw_slot=model, reading=READINGS["slot"]), **rec, "upper": upper, "upper_t": upper_t}


def _verdicts(upper: Mapping[str, Mapping[str, float | None]], **kw: Any) -> dict[str, Any]:
    original, amended = s40.g4_verdicts(upper, **kw)
    return _block(original=original, amended=amended, rule_label=s40.RULE_LABEL, upper_table=dict(upper))


# --------------------------------------------------------------------------------------------- receiver attempts
def attempts_table(run: er.E4Run) -> dict[str, Any]:
    """Every unit's receiver attempts (unit.json) by cell (the summary's key; clean twins under 'clean-<layout>') and
    realization, and their distribution."""
    by: dict[str, dict[str, int | None]] = {}
    for u in sorted(run.units.values(), key=lambda u: (u.cell_key or "", u.realization, u.name)):
        key = u.cell_key or f"clean-{u.layout}"
        a = u.record.get("attempts")
        by.setdefault(key, {})[str(u.realization)] = int(a) if a is not None else None
    vals = [a for d in by.values() for a in d.values() if a is not None]
    hist = {str(a): vals.count(a) for a in sorted(set(vals))}
    return _block(source="unit.json's attempts: receiver runs on the twin's bytes until the lock policy held (P3 task "
                         "9c; rx_attempts 30 on E4-cal)",
                  caveat="a unit redone after the crash of 9 Nov 2026 counts the resumed process's attempts only "
                         "(final review M-1)",
                  by_cell=by, histogram=hist, units=len(vals), missing=sum(a is None for d in by.values()
                                                                           for a in d.values()))  # fmt: skip


def attempts_association(run: er.E4Run, at: Attribution) -> dict[str, Any]:
    """Per baseline, Spearman's rho of a unit's attempts and its pooled LS(IW) - LS(Bk) (READINGS["m7"])."""
    st = at.g4.stats
    units = [it.unit for it in at.items]
    att = {u.name: u.record.get("attempts") for u in units}
    out: dict[str, Any] = {}
    for b in s40.BASELINES:
        if st is None or b not in st.models or "IW" not in st.models:
            out[b] = {"rho": None, "reason": "not scored"}
            continue
        diff = st.sum_log_score[st.models.index("IW")] - st.sum_log_score[st.models.index(b)]
        per = {}
        for u in units:
            sel = at.unit_of_row == u.name
            n, a = int(st.n[sel].sum()), att[u.name]
            if n and a is not None:
                per[u.name] = (float(a), float(diff[sel].sum() / n))
        x = np.array([v[0] for v in per.values()])
        y = np.array([v[1] for v in per.values()])
        if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
            out[b] = {"rho": None, "p_value": None, "units": int(x.size),
                      "reason": "fewer than 3 units, or attempts or differences constant"}  # fmt: skip
        else:
            res: Any = stats.spearmanr(x, y)  # scipy's stubs type the result as an unnamed tuple (as screen.py)
            out[b] = {"rho": float(res.statistic), "p_value": float(res.pvalue), "units": int(x.size)}
        out[b]["per_unit"] = {k: {"attempts": int(v[0]), "mean_diff": v[1]} for k, v in per.items()}
        real = {u.name: u.realization for u in units}
        out[b]["realization_level"] = realization_association({k: (*v, real[k]) for k, v in per.items()})
    return _block(reading=READINGS["m7"], baselines=out)


def realization_association(per: Mapping[str, tuple[float, float, int]], *, n_perm: int = M7_PERMUTATIONS,
                            seed: int = SEED) -> dict[str, Any]:  # fmt: skip
    """The association by realization (READINGS["m7"]): per realization the mean attempts and the mean of its units'
    differences (per: unit -> (attempts, mean difference, realization)), their Spearman rho, and its permutation p over
    the realization labels (two-sided; exact up to 8 realizations, else n_perm seeded draws)."""
    by: dict[int, list[tuple[float, float]]] = {}
    for a, d, r in per.values():
        by.setdefault(int(r), []).append((a, d))
    keys = sorted(by)
    x = np.array([np.mean([v[0] for v in by[r]]) for r in keys])
    y = np.array([np.mean([v[1] for v in by[r]]) for r in keys])
    rec: dict[str, Any] = {"realizations": len(keys),
                           "per_realization": {str(r): {"attempts": float(a), "mean_diff": float(d), "units": len(by[r])}
                                               for r, a, d in zip(keys, x, y, strict=True)}}  # fmt: skip
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {**rec, "rho": None, "p_permutation": None,
                "reason": "fewer than 3 realizations, or attempts or differences constant"}  # fmt: skip
    rx, ry = stats.rankdata(x) - (x.size + 1) / 2, stats.rankdata(y) - (y.size + 1) / 2
    norm = math.sqrt(float(rx @ rx) * float(ry @ ry))
    rho = float(rx @ ry) / norm
    exact = x.size <= 8
    if exact:
        perms = np.array(list(itertools.permutations(range(x.size))), dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        perms = np.array([rng.permutation(x.size) for _ in range(n_perm)], dtype=np.int64)
    hits = int((np.abs(rx[perms] @ ry / norm) >= abs(rho) - 1e-12).sum())
    p = hits / perms.shape[0] if exact else (1 + hits) / (1 + perms.shape[0])
    return {**rec, "rho": rho, "p_permutation": p, "permutations": int(perms.shape[0]), "exact": exact,
            "seed": None if exact else seed}  # fmt: skip


# ---------------------------------------------------------------------------------------- intervals on s43's rows
@dataclass(frozen=True, eq=False)
class OracleRows:
    """s43._oracle_arm's per-row arrays on a class's rows (IW's sigma-hat^2 and nu, the oracle, the clean reference,
    phi_pred) and its `valid` rows."""

    s2: FloatArray
    nu: FloatArray
    orc: FloatArray
    orcc: FloatArray
    s2c: FloatArray
    pred: FloatArray
    valid: NDArray[np.bool_]


def oracle_rows(
    run: er.E4Run,
    at: Attribution,
    k: s43.KCheck,
    clean: Callable[[str], s43.CleanRef],
    *,
    oracle_realizations: Collection[int],
) -> OracleRows | None:
    """s43._oracle_arm's arrays (s43_e4_beside.py, `_oracle_arm`), rebuilt with s43's functions on G4's class score:
    the cell's oracle over its realizations (noise-70's from the 51 on a failed K check), the layout's clean reference,
    phi_pred per (cell, ghost); valid where every one is finite and the row is scored. None without IW."""
    st = at.g4.stats
    if st is None or "IW" not in st.models:
        return None
    s2, nu = st.per_row("scale2", "IW"), st.per_row("nu", "IW")
    orc, orcc, s2c, pred = (np.full(st.rows, np.nan) for _ in range(4))
    for key in at.g4.cells:
        mask = at.cell_of_row == key
        if not mask.any():
            continue
        cell = run.cells[key]
        units = sorted((run.units[n] for n in cell.units), key=lambda u: u.realization)
        sub = st.take(mask)
        ghosts = cell.scored_ghost_ch
        if key == k.noise70 and k.record.get("reading") == "fail" and k.large is not None:
            m = k.large
        else:
            truths, _ = s43.unit_truths(run, [u for u in units if u.realization in oracle_realizations], ghosts)
            m = s43.oracle_of(truths) if truths else None
        ref = clean(cell.layout)
        if ref.t0_s is not None and ref.t0_s != units[0].first_target_s:
            raise er.RunRefused(f"{key}: its clean twins' onset + 2 s is not its own")
        orc[mask] = s43._window_oracle(m, sub)
        orcc[mask] = s43._window_oracle(ref.oracle, sub)
        s2c[mask] = [ref.s2.get((str(a), int(b), str(c), int(d)), np.nan) for a, b, c, d in
                     zip(sub.sys.tolist(), sub.prn.tolist(), sub.signal.tolist(), sub.window.tolist(), strict=True)]  # fmt: skip
        rules = {
            int(r["prn"]): r["phi_pred"] for r in (s43.phi_pred_rule(run, cell, g, at.cfg.window_s) for g in ghosts)
        }
        pred[mask] = [rules[int(p)] for p in sub.prn]
    with np.errstate(invalid="ignore"):
        base = (st.n > 0) & np.isfinite(s2) & np.isfinite(nu) & np.isfinite(s2c) & np.isfinite(orcc) & np.isfinite(pred)
    return OracleRows(s2=s2, nu=nu, orc=orc, orcc=orcc, s2c=s2c, pred=pred, valid=base & np.isfinite(orc))


def _eiv_bias(r: OracleRows, sel: NDArray[np.bool_], weights: IntArray | None = None) -> tuple[float, float]:
    with np.errstate(invalid="ignore", divide="ignore"):
        eiv = oracle_cal.eiv_slope(r.s2[sel], r.orc[sel], r.nu[sel], weights) if sel.sum() > 2 else float("nan")
        bias = oracle_cal.oracle_bias(r.s2[sel], r.orc[sel], r.nu[sel], weights)
    return float(eiv), float(bias)


def oracle_intervals(at: Attribution, r: OracleRows | None, sel: NDArray[np.bool_], *, n_boot: int, seed: int
                     ) -> dict[str, Any]:  # fmt: skip
    """On the rows sel & valid: s43's points (EIV slope, bias, phi / phi_pred as s43 pools it) and the 95 % crossed
    percentile intervals of the EIV slope and the bias at L = 3 and L = 1 (READINGS["m9_blocks"])."""
    st = at.g4.stats
    if r is None or st is None:
        return {"rows": 0, "eiv_slope": None, "bias": None, "reason": "IW has no scored epoch"}
    v = r.valid & sel
    n = int(v.sum())
    if n == 0:
        return {"rows": 0, "eiv_slope": None, "bias": None, "reason": "no valid row"}
    eiv, bias = _eiv_bias(r, v)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = float(np.sum(r.s2[v] - r.s2c[v]) / np.sum(r.pred[v] * (r.orc[v] - r.orcc[v])))
    out: dict[str, Any] = {"rows": n, "eiv_slope": _f(eiv), "bias": _f(bias), "phi_over_phi_pred": _f(ratio),
                           "intervals": {}, "limitation": M9_LIMITATION}  # fmt: skip
    sub = st.take(v)
    boot = s43.Boot(sub, n_boot, seed)
    idx = np.flatnonzero(v)
    one = np.ones(idx.size, dtype=bool)
    sub_rows = OracleRows(*(getattr(r, f)[idx] for f in ("s2", "nu", "orc", "orcc", "s2c", "pred")), valid=one)
    for length in M9_BLOCKS:
        w = boot.weights(length).astype(np.int64)
        reps = np.array([_eiv_bias(sub_rows, one, w[i]) for i in range(w.shape[0])])
        rec = {}
        for j, q in enumerate(("eiv_slope", "bias")):
            fin = np.isfinite(reps[:, j])
            lo, hi = (float(x) for x in np.quantile(reps[fin, j], [0.025, 0.975])) if fin.any() else (None, None)
            rec[q] = {"q": [lo, hi], "se": float(reps[fin, j].std(ddof=1)) if fin.sum() > 1 else None,
                      "replicates_nonfinite": int((~fin).sum())}  # fmt: skip
        out["intervals"][f"L{length}"] = {"block_windows": length, "n_boot": n_boot, "seed": seed, **rec}
    return out


def oracle_block(run: er.E4Run, at: Attribution, k: s43.KCheck, clean: Callable[[str], s43.CleanRef], *,
                 oracle_realizations: Collection[int], n_boot: int, seed: int) -> dict[str, Any]:  # fmt: skip
    r = oracle_rows(run, at, k, clean, oracle_realizations=oracle_realizations)
    every = np.ones(at.g4.stats.rows if at.g4.stats is not None else 0, dtype=bool)
    out = _block(reading=READINGS["m9_blocks"], k_check_reading=k.record.get("reading"),
                 **{"limitation": M9_LIMITATION, **oracle_intervals(at, r, every, n_boot=n_boot, seed=seed)})  # fmt: skip
    out["cells"] = {key: oracle_intervals(at, r, at.cell_of_row == key, n_boot=n_boot, seed=seed)
                    for key in at.g4.cells}  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------ the study
def provenance(out: er.E4Run | er.FailedGates) -> dict[str, Any]:
    """s40's provenance of the run, with s44's own code's commit."""
    return {**s40.provenance(out), "code": s40.git_state(CODE_PATHS), "s40_checked": False}


def g4_check(at: Attribution, s40_class: Mapping[str, Any] | None, comp: Mapping[str, Any]) -> dict[str, Any]:
    """s44's G4 class score against s40's JSON: the largest absolute difference of each recorded number."""
    if s40_class is None:
        return {"compared": False, "reason": "the class is not in s40's JSON"}
    diffs: dict[str, float] = {}
    for b in s40.BASELINES:
        ours, theirs = comp["comparisons"][b], s40_class["comparisons"][b]
        for q in ("mean", "lo", "upper", "se", "block_windows", "upper_class_block"):
            a, c = _f(ours.get(q)), _f(theirs.get(q))
            if (a is None) != (c is None):
                diffs[f"{b}.{q}"] = math.inf
            elif a is not None and c is not None:
                diffs[f"{b}.{q}"] = abs(a - c)
    worst = max(diffs.values(), default=0.0)
    return {"compared": True, "max_abs_diff": worst, "cells": list(at.g4.cells) == list(s40_class["cells"]),
            "units": list(at.g4.units) == list(s40_class["units"])}  # fmt: skip


G4_TOL = 1e-9  # s44's reproduction of s40's numbers (the same code on the same run; float summation order aside)


def t_calibration(s40_g4: Mapping[str, Any], k_of: Mapping[str, int]) -> dict[str, Any]:
    """Every comparison of s40's G4 classes with its t-calibrated upper end (module docstring, item 4), and both
    rules' verdicts from the t table, beside the percentile ones."""
    classes, upper_t = {}, {}
    for c, row in s40_g4["classes"].items():
        k = k_of.get(c, 0)
        recs = {}
        for b, r in row["comparisons"].items():
            recs[b] = {"mean": r.get("mean"), "se": r.get("se"), "upper_percentile": r.get("upper"),
                       "upper_t": t_upper(_f(r.get("mean")), _f(r.get("se")), k)}  # fmt: skip
        upper_t[c] = {b: v["upper_t"] for b, v in recs.items()}
        classes[c] = {"k_realizations": k, "t_quantile": float(stats.t.ppf(T_LEVEL, k - 1)) if k > 1 else None,
                      "factor": math.sqrt(k / (k - 1)) if k > 1 else None,
                      "percentile_one_sided_level": percentile_level(k) if k > 1 else None, "comparisons": recs}  # fmt: skip
    pct = {c: {b: _f(u) for b, u in row.items()} for c, row in s40_g4["verdicts"]["upper_table"]["classes"].items()}
    return _block(formula="U_t = mean + t_{K-1, 0.975} SD_boot sqrt(K / (K - 1)); SD_boot is s40's se (the "
                          "replicates' SD, ddof 1)",
                  sign="U is the upper end of LS(IW) - LS(Bk); IW wins below 0, noise non-inferior below 0.02 nats",
                  classes=classes, verdicts_t=_verdicts(upper_t), verdicts_percentile=_verdicts(pct),
                  reading=READINGS["t_k"])  # fmt: skip


def notes(s40_g4: Mapping[str, Any]) -> dict[str, Any]:
    """The notes: the assessed cells next to each class's verdict (s40's JSON; key m6), and NO_DIFFERENCE (m10)."""
    v = s40_g4["verdicts"]
    rows = {}
    for c, a in s40_g4["assessment"].items():
        passing, cells = a.get("passing", []), a.get("cells", {})
        if not a.get("assessed"):
            amended = original = "not assessed"
        else:
            if c == "noise":
                amended = "non-inferior" if v["amended"].get("noise_noninferior") else "not non-inferior"
            else:
                amended = "won" if v["amended"].get("structured_won", {}).get(c) else "not won"
            original = "won" if v["original"].get("classes_won", {}).get(c) else "not won"
        rows[c] = {"assessed": bool(a.get("assessed")), "cells_assessed": len(passing), "cells": len(cells),
                   "passing": list(passing), "reading": f"{len(passing)} of {len(cells)} cells assessed",
                   "amended": amended, "original": original}  # fmt: skip
    return _block(m6=rows, m6_note="a class's cells are kept by IW's own flags (R-P3-4's 5 % rule): a verdict on few of "
                                    "its cells rests on those cells alone (referee m6)",
                  m10=NO_DIFFERENCE,
                  m15="s43 computes phi / phi_pred as a ratio of pooled sums over the rows (s43_e4_beside.py "
                      "_phi_block: sum(s2 - s2_clean) / sum(phi_pred (oracle - oracle_clean)); READINGS['phi_pooled']), "
                      "the ratio of pooled means the referee asks for (m15). Nothing is computed beside it; the m9 "
                      "block recomputes it on s44's rows as the check that they are s43's")  # fmt: skip


def _scored(run: er.E4Run, name: str, cfg: IWConfig, cells: Sequence[str], *, realizations: Collection[int],
            c_i: float, windows: Mapping[str, s40.UnitWindows], progress: Callable[[str], None] | None
            ) -> Attribution:  # fmt: skip
    items = unit_items(run, cfg, cells, realizations=realizations, c_i=c_i, windows=windows, progress=progress)
    return attribution(name, cfg, cells, items)


def segment_counts(items: Sequence[UnitItem]) -> dict[str, Any]:
    """The class's valid disc_only windows and those with one Welch segment, in all and by cell."""
    by: dict[str, dict[str, int]] = {}
    for it in items:
        c = by.setdefault(it.cell, {"valid_windows": 0, "one_segment": 0})
        c["valid_windows"] += int(it.disc_segments.size)
        c["one_segment"] += int((it.disc_segments == 1).sum())
    return {"valid_windows": sum(c["valid_windows"] for c in by.values()),
            "one_segment": sum(c["one_segment"] for c in by.values()), "by_cell": by,
            "reading": "a window of fewer than 1.5 nperseg records (IW's 99 % fill accepts it) gets one Welch segment: "
                       "unbiased, its white CV as disc_only.white_noise.one_segment states; scored, counted here"}  # fmt: skip


def class_block(at: Attribution, s40_class: Mapping[str, Any] | None, *, n_boot: int, seed: int,
                disc: Mapping[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """One class's (or control's) attribution record (module docstring, items 1-3), its disc_only block with the
    class's caveat (`disc_caveat`, from disc_record's `disc`) and window counts."""
    comp = s40.compare(at.g4, n_boot=n_boot, seed=seed)
    check = g4_check(at, s40_class, comp)
    if not (check.get("compared") and check["cells"] and check["units"]):
        raise er.RunRefused(f"{at.name}: s44's G4 class is not s40's: {check}")
    if check["max_abs_diff"] > G4_TOL:
        raise er.RunRefused(f"{at.name}: s44's G4 scoring differs from s40's JSON by {check['max_abs_diff']:.3g}")
    g4_upper = {b: comp["comparisons"][b]["upper"] for b in s40.BASELINES}
    k4 = realizations_of(at.g4)
    g4_upper_t = {b: t_upper(_f(comp["comparisons"][b].get("mean")), _f(comp["comparisons"][b].get("se")), k4)
                  for b in s40.BASELINES}  # fmt: skip
    disc_vs_iw = pair(at, "IW", DISC, n_boot=n_boot, seed=seed)
    return _block(
        cells=list(at.g4.cells), units=list(at.g4.units), epochs_lost=at.epochs_lost,
        scored_epochs=int(at.slots["IW"].stats.n.sum()) if at.slots["IW"].stats is not None else 0,
        k_realizations=realizations_of(at.slots["IW"]), g4_check=check, g4_upper=g4_upper, g4_upper_t=g4_upper_t,
        disc_only={"name": DISC_LABEL, "caveat": disc_caveat(at.name, disc) if disc is not None else None,
                   "windows": segment_counts(at.items), "vs_iw": disc_vs_iw,
                   "in_iw_slot": slot_record(at, DISC, n_boot=n_boot, seed=seed)},
        iw_noise_only={"in_iw_slot": slot_record(at, IWN, n_boot=n_boot, seed=seed),
                  "iw_vs_iwn": pair(at, "IW", IWN, n_boot=n_boot, seed=seed),
                  "iwn_vs_disc_only": pair(at, IWN, DISC, n_boot=n_boot, seed=seed)},
        disc_only_upper=disc_vs_iw["upper"], disc_only_upper_t=disc_vs_iw["upper_t"],
    )  # fmt: skip


def analyse_run(
    out: er.E4Run | er.FailedGates,
    *,
    s40_result: Mapping[str, Any] | None = None,
    s39_result: Mapping[str, Any] | None = None,
    g4_realizations: Collection[int] = G4_REALIZATIONS,
    oracle_realizations: Collection[int] = s43.ORACLE_REALIZATIONS,
    clean_realizations: Collection[int] = s43.CLEAN_REALIZATIONS,
    k_small: int = s43.K_SMALL,
    k_large: int = s43.K_LARGE,
    n_boot: int = BOOT_N,
    seed: int = SEED,
    verify_disc: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """s44's payload for a loaded run and s40's JSON of it (module docstring)."""
    prov = provenance(out)
    if isinstance(out, er.FailedGates):
        return {"label": LABEL, "beside": BESIDE, "verdict": "not scored: " + ", ".join(out.failed),
                "gates": dict(out.gates), "provenance": prov}  # fmt: skip
    if s40_result is None:
        raise ValueError("s44 reads the configuration and G4's numbers from s40's JSON of this run")
    cfg = s43.chosen_from_s40(out, s40_result)  # refused unless s40's JSON scored this run
    prov["s40_checked"] = True
    s40.config_simplicity(cfg)
    s40_g4 = s40_result["g4"]
    if (n_boot, seed) != (s40_g4["n_boot"], s40_g4["seed"]):
        raise er.RunRefused(f"s44 reproduces G4 at s40's B and seed: B = {s40_g4['n_boot']}, seed {s40_g4['seed']} in "
                            f"s40's JSON, not B = {n_boot}, seed {seed}")  # fmt: skip
    s39_values, prov["s39_json"] = s43.read_s39(out, s39_result)
    prov["s39_checked"] = bool(out.started["confirmatory"])
    c_i, _ = em.fit_b1_constant(out)
    if _f(c_i) != _f(s40_result["b1"]["c_i_m2hz"]):
        raise er.RunRefused(f"B1's C_i {c_i} is not s40's {s40_result['b1']['c_i_m2hz']}")
    t0 = time.perf_counter()
    disc = disc_record(cfg.window_s, verify=verify_disc)
    cache: dict[str, s40.UnitWindows] = {}

    def windows_of(u: er.E4Unit) -> s40.UnitWindows:
        if u.name not in cache:
            cache[u.name] = s40.unit_windows_at(out, u, cfg)
        return cache[u.name]

    assessment = {n: s40.assess(out, n, cfg, g4_realizations, windows_of) for n in s40.CLASSES}
    for n, a in assessment.items():
        if a["passing"] != s40_g4["assessment"][n]["passing"]:
            raise er.RunRefused(
                f"{n}: s44's assessment passes {a['passing']}, s40's {s40_g4['assessment'][n]['passing']}"
            )
    scope: dict[str, tuple[list[str], bool]] = {n: (assessment[n]["passing"], True) for n in s40.CLASSES
                                                if assessment[n]["assessed"]}  # fmt: skip
    for n in s40.CONTROL_FAMILIES:
        kept = [c.key for c in s40.class_cells(out, n) if c.truth_kept]
        if kept:
            scope[n] = (kept, False)
    ats = {n: _scored(out, n, cfg, cells, realizations=g4_realizations, c_i=c_i, windows=cache, progress=progress)
           for n, (cells, _) in scope.items()}  # fmt: skip
    rows = {n: class_block(at, (s40_g4["classes"] if scope[n][1] else s40_g4["controls"]).get(n), n_boot=n_boot,
                           seed=seed, disc=disc) for n, at in ats.items()}  # fmt: skip
    classes = {n: r for n, r in rows.items() if scope[n][1]}
    controls = {n: {**r, "reason": s40.CONTROL_REASONS[n]} for n, r in rows.items() if not scope[n][1]}
    not_assessed = {n: str(assessment[n]["reason"]) for n in s40.CLASSES if not assessment[n]["assessed"]}
    verdicts: dict[str, Any] = {}
    for sfx, end in (("", "upper"), ("_t", "upper_t")):  # the registered percentile ends, and their t twins
        up = {n: {"g4": r[f"g4_{end}"], "disc_only": r[f"disc_only_{end}"],
                  "iwn": r["iw_noise_only"]["in_iw_slot"][end], "disc_slot": r["disc_only"]["in_iw_slot"][end]}
              for n, r in classes.items()}  # fmt: skip
        form = {"upper_form": "U_t (module docstring, item 4)" if sfx else "U, s40's percentile end"}
        verdicts[f"iw_noise_only_in_iw_slot{sfx}"] = {**_verdicts({n: u["iwn"] for n, u in up.items()}), **form}
        verdicts[f"disc_only_in_iw_slot{sfx}"] = {**_verdicts({n: u["disc_slot"] for n, u in up.items()}), **form}
        verdicts[f"g4_with_disc_only{sfx}"] = {**_verdicts({n: {**u["g4"], DISC: u["disc_only"]} for n, u in up.items()},
                                                           deployable=(*s40.DEPLOYABLE, DISC),
                                                           every=(*s40.BASELINES, DISC)), **form}  # fmt: skip
    verdicts["not_assessed"] = not_assessed
    scoring_s = time.perf_counter() - t0
    k = s43.k_check(out, cfg.window_s, s39_values, k_small=k_small, k_large=k_large)
    refs: dict[str, s43.CleanRef] = {}

    def clean(layout: str) -> s43.CleanRef:
        if layout not in refs:
            refs[layout] = s43.clean_reference(out, layout, cfg, clean_realizations)
        return refs[layout]

    oracle = {n: oracle_block(out, at, k, clean, oracle_realizations=oracle_realizations, n_boot=n_boot, seed=seed)
              for n, at in ats.items()}  # fmt: skip
    k_of = {n: realizations_of(at.g4) for n, at in ats.items()}
    return {
        "label": out.label, "beside": BESIDE, "verdict": "scored", **er.deviation_record(out), "decides": False,
        "provenance": prov,
        "readings": READINGS, "configuration": em.config_json(cfg), "realizations": sorted(g4_realizations),
        "n_boot": n_boot, "seed": seed, "disc_only": _block(**disc), "assessment": assessment, "classes": classes,
        "controls": controls, "verdicts_beside": _block(**verdicts), "t_calibration": t_calibration(s40_g4, k_of),
        "attempts": {**attempts_table(out), "association": {n: attempts_association(out, at) for n, at in ats.items()}},
        "oracle_intervals": _block(limitation=M9_LIMITATION,
                                   k_check={kk: k.record.get(kk) for kk in ("computed", "reading", "k_label", "reason")},
                                   classes={n: oracle[n] for n in classes}, controls={n: oracle[n] for n in controls}),
        "notes": notes(s40_g4), "timing_s": {"scoring": scoring_s, "total": time.perf_counter() - t0},
    }  # fmt: skip


def analyse(run_dir: Path, *, allow_dev: bool = False, **kw: Any) -> dict[str, Any]:
    """s44 on the run at run_dir (a development run only with allow_dev, which only tests pass)."""
    return analyse_run(er.load_run(Path(run_dir), allow_dev=allow_dev), **kw)


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s44_e4_attribution",
                                 description="s44, attribution analyses beside G4 (decides nothing)")  # fmt: skip
    ap.add_argument("--run-dir", type=Path, default=None, help="E4-cal's run (default: results/E4/<its run id>)")
    ap.add_argument("--s40", type=Path, default=None, help="s40's JSON (default: review/results/s40_e4_cal.json)")
    args = ap.parse_args(None if argv is None else list(argv))
    run_dir = args.run_dir or results_root() / er.CAL_EXPERIMENT / er.e4_cal_run_id()
    out = er.load_run(run_dir)
    if isinstance(out, er.FailedGates):
        return _common.save(STUDY, analyse_run(out))
    dirty = s40.git_state(CODE_PATHS)["dirty"]
    if dirty:
        raise RuntimeError(f"s44 scores E4-cal only from a commit: uncommitted changes to {dirty}")
    path = args.s40 or _common.RESULTS / S40_JSON
    raw = path.read_bytes()
    payload = analyse_run(out, s40_result=json.loads(raw), progress=lambda s: print(s, flush=True))
    payload["provenance"]["s40_json"] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    return _common.save(STUDY, payload)


if __name__ == "__main__":
    main()
