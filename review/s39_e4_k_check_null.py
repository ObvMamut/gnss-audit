"""S39: the null of E4's K check, computed before any E4 data.

E4 checks that K = 21 realizations are enough by nesting them in 51 at its oracle subset (noise at 70 dB-Hz, segment A).
The deciding statistic T_W is the median over (ghost, window) keys of |sigma-bar^2_51,W / sigma-bar^2_21,W - 1|,
sigma-bar^2_K,W the window mean of the K realizations' oracle variance; its bar, one per W in {1, 2, 5} s, is the null's
99th percentile. The per-row statistic and kappa-hat, the cross-realization excess kurtosis, are diagnostics.
The null: iid realizations of Gaussian errors, the two ghosts independent, on the scored grid 57.00 to 119.94 s,
correlated along it as H_phi's impulse-response autocorrelation (the 35 Hz default loop) at 20-record lags, drawn by
circulant embedding; its iid version must fit its exact F laws. Sensitivity and power rows vary its ACF, kurtosis or
realization-level scale. The bars hold only while E4's measured F_W (`e4_acf`) is within `acf_tolerance`: a window mean
of n_W Gaussian per-point variances has variance Var(s^2) / n_W (1 + 2 F_W), F_W = sum_{k<n_W} (1 - k / n_W) rho_k^2.

Inputs: run 3 (9650dc00e766), segment A only, each file pinned by SHA-256 and read through s38's guard; s30's JSON
(pinned); experiments/E2-v3.yaml (E4's unit layout). The result's `assumptions_for_task7` states the rules E4 adopts.
Usage: uv run python -m review.s39_e4_k_check_null (about 20 minutes on 19 cores).
"""

from __future__ import annotations

import functools
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from numpy.typing import NDArray
from scipy import optimize, stats

from gnssaudit.eval.ghost_scoring import GRID_S, RECORD_S, WindowStats, score_windows, snap_to_grid, window_of
from gnssaudit.eval.oracle_cal import ghost_oracle, window_oracle
from gnssaudit.experiments.e2 import SETTLE_S
from gnssaudit.experiments.e2_frontend import pair_on_time
from gnssaudit.io.schemas import EVENTS, PREDICTION, TRUTH_EPOCH_SAT, build
from gnssaudit.registry import load_intervals
from gnssaudit.truth.oracle import k_convergence
from gnssaudit.uq.loop import CarrierLoop
from review._common import RESULTS, save
from review.s30_k_rule_null import SourceRefused
from review.s32_g3_rerun_forecast import pinned_json
from review.s34_front_end_acceptance import RUN3_DIR, RUN3_ID, RUN3_SUMMARY_SHA256
from review.s38_e4_design_inputs import _read as s38_read

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
AnyFloatArray = NDArray[np.floating[Any]]

K_LARGE, K_SMALL, N_GHOSTS = 51, 21, 2  # the K = 51 oracle subset, nested on the main cell's K = 21
LOOP_BN_HZ, T_S = 35.0, 1e-3
GRID_RECORDS = round(GRID_S / RECORD_S)  # 20 records per grid step
H_LEN = 1 << 17  # samples of H_phi's impulse response (it is below 1e-200 of its peak there)

REPO = Path(__file__).resolve().parent.parent
E2V3_YAML = REPO / "experiments" / "E2-v3.yaml"
ONSET_S, WARMUP_S, SEGMENT_A_END_S = 55.0, 30.0, 120.0  # E2-v3's unit layout, which E4 reuses
SCORE_FROM_S = ONSET_S + SETTLE_S  # scoring starts at onset + 2 s, also the windows' t0
LAST_GRID_S = 119.94  # the last grid point with a record within half a record (run 3, segment A ghosts)
N_EPOCHS = 3148  # grid times 57.00 to 119.94 s
WINDOWS_S = (1.0, 2.0, 5.0)  # E4's candidate W; the design study picks one, and E4 uses that W's bar

SEED = 20261104
REPS, SENS_REPS = 10_000, 4_000
QUANTILES = (50.0, 90.0, 95.0, 99.0, 99.9)
BAR_PERCENTILE = 99.0
BOOT, BOOT_SEED = 2_000, SEED + 1
KURT_NULL_REPS, KURT_SEED = 2_000, SEED + 2
FLAW_REPS, FLAW_SEED = 100_000, SEED + 3  # T_W's iid null drawn from the windows' exact F laws
LAW_P_MIN = 1e-3  # the study stops if a simulated iid null fails its exact law's KS test at this level
GL_NODES = 256  # Gauss-Legendre nodes of the even-median law's integral
EVEN_TAIL = 1e-16  # the even-median law's integral leaves out x with P(X_(k) <= x) below this
ACF_REPORTED, ACF_MEASURED_LAGS = 10, 5
LOCAL_WINDOW = 250  # grid rows: 5 s, for the kurtosis within windows
STRESS_RHO = 0.55  # s30's AR(1)
KAPPA_STRESS = 0.5  # a tail stress beyond run 3's measured 0.156
SCALE_HALF_WIDTHS = (0.10, 0.20)  # the realization-level SD scale of the power rows
AR1_GRID = (0.20, 0.225, 0.25, 0.275, 0.30, 0.35)  # the ACF rows: AR(1) at these lags 1
LOOP_BN_GRID = (30.0, 25.0, 22.5, 20.0)  # and the default loop at these configured bandwidths (Hz)
SLOW_PHI = (0.99, 0.999, 0.9999)  # slow components phi^k: time constants of 2, 20 and 200 s on the 20 ms grid
SLOW_WEIGHT = (0.01, 0.02, 0.03, 0.04)  # ACF (1 - f) loop + f phi^k: the slow part's share of the variance
STRONG_ACF_RHO = 0.35  # the power row at a stronger ACF than the base: the realization scale on an AR(1) at this
SIZE_MAX = 0.02  # the ACF tolerance keeps T_W's size at or below this (a judgment: twice the nominal 1 %)
FIRST_STORED = 20
WORKERS = 19

NOISE70, CLEAN, GHOST_CHANNELS = "A-grid-noise-70-A", "A-clean-A", (7, 8)
# Every run 3 file read, relative to the run directory, with its SHA-256 (equal to its unit's done.json record).
PINS: dict[str, str] = {
    "summary.json": "f38389b07f8c025114d980d4c0cef1952f6f102b2f5d493e1eb19f717be2a88b",
    "manifest.json": "da1808ad5c142345fb18aa90834a9d8e214028609761c2d473cc3d292ed3212a",
    f"units/{CLEAN}/ghost_abs_ch7.parquet": "7781b32b9899b788141791b83bcc0f5dc0dea5ff904408cf50757505b73b3a4e",
    f"units/{CLEAN}/ghost_abs_ch8.parquet": "8253e94e0cc85eda6c6de59138f439f9e5c757a4701d1c6926fb006e8372d510",
    f"units/{NOISE70}/ghost_ch7.parquet": "94feccdbaf526da79c0252905cc7b3e55619e4955ab1db1790c69869d320c008",
    f"units/{NOISE70}/ghost_ch8.parquet": "20ca029ab1265126ea54b7873909982eed338138b7b5ae0dda4a830652c031b6",
    f"units/{NOISE70}/unit.json": "fcac2b7f232e47dbcbdd4a17eef620c4d3af659ad2af73aed49da50a0bdfdb81",
}
assert PINS["summary.json"] == RUN3_SUMMARY_SHA256
S30_JSON = RESULTS / "s30_k_rule_null.json"
S30_SHA256 = "8ea0104304f46233c63ae3f1186566564665ba5c38ecb31d9feda268d282d1ba"
RESULT_JSON = RESULTS / "s39_e4_k_check_null.json"


class EmbeddingNotPositive(ValueError):
    """The circulant embedding of an ACF has a negative eigenvalue: no stationary Gaussian draw has that ACF."""


# ------------------------------------------------------------------------------------------------ the statistics
def statistic(x: FloatArray) -> float:
    """The per-row statistic (a diagnostic): median over rows of |var_51 / var_21 - 1|, x (K_LARGE realizations,
    rows...), var the sample variance over the realizations (ddof 1) of all of them and of the first K_SMALL
    (oracle_moments, k_convergence)."""
    v_large = x.var(axis=0, ddof=1)
    v_small = x[:K_SMALL].var(axis=0, ddof=1)
    return float(np.median(np.abs(v_large / v_small - 1.0)))


def window_labels(n_epochs: int, window_s: float) -> IntArray:
    """E4's window of each of n_epochs scored grid points from onset + 2 s: eval.ghost_scoring.window_of of their grid
    times as snap_to_grid keys them (round(t / 0.02) 0.02), with t0 = onset + 2 s, the windows that
    eval.oracle_cal.window_oracle averages the oracle over."""
    grid = np.rint((SCORE_FROM_S + GRID_S * np.arange(n_epochs)) / GRID_S) * GRID_S
    return window_of(grid, SCORE_FROM_S, window_s)


def _window_median(v_large: FloatArray, v_small: FloatArray, labels: IntArray) -> float:
    """Median over (ghost, window) of |mean_window var_large / mean_window var_small - 1|; v (ghosts, epochs)."""
    if labels.shape != v_large.shape[-1:] or np.any(np.diff(labels) < 0):
        raise ValueError("labels: one non-decreasing window index per epoch")
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    counts = np.diff(np.r_[starts, labels.size])
    a = np.add.reduceat(v_large, starts, axis=-1) / counts
    b = np.add.reduceat(v_small, starts, axis=-1) / counts
    return float(np.median(np.abs(a / b - 1.0)))


def window_statistic(x: FloatArray, labels: IntArray) -> float:
    """T_W, the deciding statistic: x (K_LARGE realizations, ghosts, epochs) and each epoch's window; per ghost and
    window, the mean over the window's epochs of var_51 against that of var_21 (window_oracle's sigma-bar^2_K,W), and
    the median over (ghost, window) of |sigma-bar^2_51,W / sigma-bar^2_21,W - 1|."""
    return _window_median(x.var(axis=0, ddof=1), x[:K_SMALL].var(axis=0, ddof=1), np.asarray(labels))


# kappa-hat: the excess kurtosis of the ghost error across realizations, pooled over rows
def k_statistics(m2: Any, m4: Any, n: int) -> tuple[Any, Any]:
    """Fisher's k-statistics from a row's biased central moments m2, m4 (divided by n): k2 and k4, unbiased for the
    second and fourth cumulants for any law (scipy.stats.kstat). Plain arithmetic: arrays or exact fractions."""
    k2 = n * m2 / (n - 1)
    k4 = n * n * ((n + 1) * m4 - 3 * (n - 1) * m2 * m2) / ((n - 1) * (n - 2) * (n - 3))
    return k2, k4


def kappa2_squared_unbiased(k2: Any, k4: Any, n: int) -> Any:
    """Unbiased for kappa_2^2, for any law: E k2^2 = kappa_2^2 (n + 1) / (n - 1) + kappa_4 / n (Var s^2 = kappa_4 / n
    + 2 kappa_2^2 / (n - 1)), so (k2^2 - k4 / n)(n - 1) / (n + 1)."""
    return (k2 * k2 - k4 / n) * (n - 1) / (n + 1)


def _central_moments(x: FloatArray) -> tuple[int, FloatArray, FloatArray]:
    """n and each row's biased central moments m2, m4 over the realizations (axis 0); complete rows only."""
    if not np.all(np.isfinite(x)):
        raise ValueError("complete rows only: every realization finite in every row")
    n = x.shape[0]
    d = x - x.mean(axis=0)
    d2 = d * d
    return n, d2.mean(axis=0), (d2 * d2).mean(axis=0)


def kurtosis_hat(x: FloatArray) -> float:
    """kappa-hat, the cross-realization excess kurtosis: x (K realizations, rows...) on complete rows, sum over rows of
    k4 / sum over rows of the unbiased kappa_2^2. Numerator and denominator are unbiased for any law, so it is
    consistent as the rows grow, with each row's own variance (a sigma^4-weighted mean kappa if kappa varies)."""
    n, m2, m4 = _central_moments(x)
    k2, k4 = k_statistics(m2, m4, n)
    return float(np.sum(k4) / np.sum(kappa2_squared_unbiased(k2, k4, n)))


def kurtosis_standardised(x: FloatArray, ddof: int = 0) -> float:
    """The per-row standardised form (s30's with ddof 1): each row standardised by its own mean and SD over the
    realizations, then the pooled mean z^4 - 3. Biased: standardised_gaussian_mean for a Gaussian."""
    n, m2, m4 = _central_moments(x)
    return float(np.mean(m4 / (m2 * n / (n - ddof)) ** 2) - 3.0)


def standardised_gaussian_mean(n: int, ddof: int = 0) -> float:
    """E of kurtosis_standardised for Gaussian rows of n: E b2 = 3 (n - 1) / (n + 1), times ((n - 1) / n)^2 for SD
    ddof 1; -6 / (n + 1) with ddof 0."""
    return 3.0 * (n - 1) / (n + 1) * ((n - 1) / n) ** (2 * ddof) - 3.0


def stat_names(windows_s: Sequence[float]) -> list[str]:
    """simulate's columns: the per-row statistic, T_W for each W, kappa-hat and the standardised form (ddof 0)."""
    return ["per_row", *(f"T_{w:g}" for w in windows_s), "kappa_hat", "kappa_standardised", "acf_1", "acf_1_se",
            *(f"F_{w:g}" for w in windows_s), *(f"F_{w:g}_se" for w in windows_s)]  # fmt: skip


def statistics_of(x: FloatArray, labels: Sequence[IntArray], windows_s: Sequence[float] = WINDOWS_S) -> FloatArray:
    """stat_names' values on one replication x (K_LARGE, ghosts, epochs), one window labelling per W."""
    v_large, v_small = x.var(axis=0, ddof=1), x[:K_SMALL].var(axis=0, ddof=1)
    n, m2, m4 = _central_moments(x)
    k2, k4 = k_statistics(m2, m4, n)
    acf = e4_acf(x, windows_s)
    return np.array([float(np.median(np.abs(v_large / v_small - 1.0))),
                     *(_window_median(v_large, v_small, lab) for lab in labels),
                     float(np.sum(k4) / np.sum(kappa2_squared_unbiased(k2, k4, n))),
                     float(np.mean(m4 / (m2 * m2)) - 3.0),
                     acf["acf"][0], acf["acf_se"][0], *acf["f_w"].values(), *acf["f_w_se"].values()])  # fmt: skip


# ------------------------------------------------------------------------------------------------ the ACF condition
def window_points(window_s: float) -> int:
    """Grid points in a full window of W seconds (50, 100 and 250 at 1, 2 and 5 s)."""
    return round(window_s / GRID_S)


def f_w_weights(n: int) -> FloatArray:
    """The weights (1 - k / n) of rho_k^2 in F_W, k = 1..n - 1."""
    return 1.0 - np.arange(1, n) / n


def _acf_sums(x: FloatArray, lags: int) -> tuple[FloatArray, FloatArray, IntArray, int]:
    """Per realization, the sums over both ghosts' complete pairs of d_t d_(t+k), k = 1..lags (K, lags), and over
    their complete points of d_t^2 (K,); d is the deviation from the ensemble mean at a complete grid point (one where
    every realization is finite), zero elsewhere. With them, the complete pairs per lag and the complete points. The
    lagged sums by FFT, zero-padded past the series' length plus the largest lag, so no pair wraps around."""
    complete = np.all(np.isfinite(x), axis=0)
    xs = np.where(complete, x, 0.0)
    d = np.where(complete, xs - xs.mean(axis=0), 0.0)
    w = complete.astype(np.float64)
    nfft = 1 << (x.shape[-1] + lags).bit_length()
    num = np.fft.irfft(np.abs(np.fft.rfft(d, nfft, axis=-1)) ** 2, nfft, axis=-1)[..., 1 : lags + 1].sum(axis=1)
    pc = np.fft.irfft(np.abs(np.fft.rfft(w, nfft, axis=-1)) ** 2, nfft, axis=-1)[..., 1 : lags + 1].sum(axis=0)
    return num, np.sum(d * d, axis=(1, 2)), np.rint(pc).astype(np.int64), int(w.sum())


def e4_acf(x: FloatArray, windows_s: Sequence[float] = WINDOWS_S, max_lag: int | None = None) -> dict[str, Any]:
    """E4's measurement for the ACF condition. x (K realizations, ghosts, grid points) of the total ghost errors on the
    scored grid (e4_error_matrix), NaN where a realization holds no valid truth. Over the complete grid
    points (every realization finite), d is the deviation from the realizations' mean there (the oracle's own
    centring), and rho_k = (sum over complete pairs k apart of d_t d_(t+k) / their count) / (sum of d^2 / the complete
    points), pooled over realizations and ghosts, k = 1..max_lag (by default n_W - 1 of the longest window, or 1).
    For each W, F_W = sum_{k=1}^{n_W - 1} (1 - k / n_W) (rho_k^2 - v_k), v_k the delete-one-realization jackknife
    variance of rho_k: E rho-hat_k^2 = rho_k^2 + Var rho-hat_k, so v_k removes the noise floor (f_w_raw keeps it).
    SEs by the same jackknife, with d kept from all K (its centring moves by 1/K)."""
    n_w = {f"{w:g}": window_points(w) for w in windows_s}
    lags = max_lag if max_lag is not None else max(n_w.values(), default=2) - 1
    if any(n - 1 > lags for n in n_w.values()):
        raise ValueError(f"F_W needs lags up to n_W - 1 = {max(n_w.values()) - 1}, got {lags}")
    num, den, pairs, points = _acf_sums(x, lags)
    k = x.shape[0]
    rho = (num.sum(axis=0) / pairs) / (den.sum() / points)
    loo = ((num.sum(axis=0) - num) / pairs) / ((den.sum() - den) / points)[:, None]

    def jackknife_var(v: FloatArray) -> FloatArray:
        return (k - 1) / k * np.sum((v - v.mean(axis=0)) ** 2, axis=0)

    var = jackknife_var(loo)
    f_w, f_raw, f_se = {}, {}, {}
    for key, n in n_w.items():
        wts = f_w_weights(n)
        f_raw[key] = float(np.sum(wts * rho[: n - 1] ** 2))
        f_w[key] = float(np.sum(wts * (rho[: n - 1] ** 2 - var[: n - 1])))
        f_se[key] = float(np.sqrt(jackknife_var(np.sum(wts * loo[:, : n - 1] ** 2, axis=1))))
    return {"acf": [float(v) for v in rho], "acf_se": [float(v) for v in np.sqrt(var)], "f_w": f_w, "f_w_raw": f_raw,
            "f_w_se": f_se, "noise_floor": {key: f_raw[key] - f_w[key] for key in n_w}, "complete_points": points,
            "pairs": [int(v) for v in pairs], "realizations": k}  # fmt: skip


def e4_error_matrix(
    truths: Sequence[pa.Table], ghost_prns: Sequence[int], n_epochs: int = N_EPOCHS
) -> tuple[FloatArray, list[int]]:
    """The K realizations' total ghost errors on E4's scored grid, (K, ghosts by PRN, n_epochs grid points from
    onset + 2 s): each truth table (TRUTH_EPOCH_SAT, one realization; the same tables ghost_oracle receives) snapped to
    the 20 ms grid as ghost_oracle snaps it (snap_to_grid), NaN where the realization holds no valid, non-transient
    record at a grid point. Refused unless the tables hold exactly the scored ghost PRNs (no real satellite, no ghost
    missing) on one system and signal."""
    snapped = [snap_to_grid(t) for t in truths]
    channels = {(sy, sg) for tab in snapped for sy, sg in zip(tab.column("sys").to_pylist(),
                                                                tab.column("signal").to_pylist(), strict=True)}  # fmt: skip
    if len(channels) > 1:
        raise ValueError(f"one system and signal (the ghosts'), got {sorted(channels)}")
    prns = sorted({int(p) for tab in snapped for p in tab.column("prn").to_pylist()})
    if prns != sorted(int(p) for p in ghost_prns):
        raise ValueError(f"the truth tables hold PRNs {prns}, not exactly the scored ghost PRNs {sorted(ghost_prns)}")
    index = {p: i for i, p in enumerate(prns)}
    j0 = round(SCORE_FROM_S / GRID_S)
    out = np.full((len(truths), len(prns), n_epochs), np.nan)
    for r, tab in enumerate(snapped):
        ok = tab.column("valid").to_numpy(zero_copy_only=False) & ~tab.column("transient").to_numpy(
            zero_copy_only=False
        )
        j = np.rint(tab.column("t_rx_s").to_numpy() / GRID_S).astype(np.int64) - j0
        g = np.array([index[int(p)] for p in tab.column("prn").to_pylist()], dtype=np.int64)
        sel = ok & (j >= 0) & (j < n_epochs)
        out[r, g[sel], j[sel]] = tab.column("e_cyc").to_numpy(zero_copy_only=False)[sel]
    return out, prns


def acf_tolerance(
    rows: Sequence[tuple[str, Mapping[str, float], Mapping[str, float]]], size_max: float = SIZE_MAX
) -> dict[str, Any]:
    """Per W, from rows (name, {W: F_W}, {W: size}) sorted by their F_W at that W: the largest F_W of a row such that
    every row at or below it has size at most size_max (None if the lowest row fails), and the first row that fails
    (None if none does)."""
    out: dict[str, Any] = {}
    for w in rows[0][2]:
        last, fail = None, None
        for name, f, size in sorted(rows, key=lambda row: row[1][w]):
            if size[w] > size_max:
                fail = (name, f[w])
                break
            last = (name, f[w])
        out[w] = {"f_max": None if last is None else last[1], "row": None if last is None else last[0],
                  "first_failing_row": None if fail is None else fail[0],
                  "first_failing_f": None if fail is None else fail[1]}  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------ gnssaudit's path
def truth_table(e: FloatArray, t: FloatArray, prn: int) -> pa.Table:
    """A TRUTH_EPOCH_SAT table of one realization's ghost errors e at record times t, all valid."""
    n = len(e)
    cols = {"truth_id": ["s39"] * n, "kind": ["twin"] * n, "sys": ["G"] * n, "prn": np.full(n, prn), "signal": ["1C"] * n,
            "t_rx_s": t, "e_cyc": e, "slip_count": np.zeros(n), "arc_id": np.zeros(n),
            "transient": np.zeros(n, bool), "valid": np.ones(n, bool), "regime": np.zeros(n)}  # fmt: skip
    return build(TRUTH_EPOCH_SAT, cols, n)


def prediction_table(truth: pa.Table) -> pa.Table:
    """A valid unit-scale Gaussian PREDICTION at every record of a truth table, for score_windows' windows."""
    n = truth.num_rows
    cols = {"model_id": ["s39"] * n, "model_version": ["s39"] * n, "run_id": ["s39"] * n, "sys": truth.column("sys"),
            "prn": truth.column("prn"), "signal": truth.column("signal"), "t_rx_s": truth.column("t_rx_s"),
            "scale_cyc": np.ones(n), "nu": np.zeros(n), "p_slip": np.zeros(n), "valid": np.ones(n, bool),
            "flags": np.zeros(n)}  # fmt: skip
    return build(PREDICTION, cols, n)


def synthetic_truths(x: FloatArray) -> list[pa.Table]:
    """One truth table per realization of x (K, ghosts, epochs from onset + 2 s): ghost g as PRN 31 + g, on records
    ((r mod 9) - 4) 0.1 ms off the 20 ms grid (realization r's own code phase), all valid."""
    k, ghosts, epochs = x.shape
    grid = SCORE_FROM_S + GRID_S * np.arange(epochs)
    truths = []
    for r in range(k):
        offset = ((r % 9) - 4) * 1e-4
        truths.append(pa.concat_tables([truth_table(x[r, g], grid + offset, 31 + g) for g in range(ghosts)]))
    return truths


def check_against_project(x: FloatArray, windows_s: Sequence[float] = WINDOWS_S) -> dict[str, Any]:
    """The vectorised statistics against gnssaudit's path on x (K_LARGE, ghosts, epochs from onset + 2 s): each
    realization's ghost truth on records up to 0.4 ms off the grid (its own code phase); ghost_oracle for the 51 and
    for the first 21. Per row: k_convergence. T_W for each W: window_oracle of both on the WindowStats score_windows
    gives every realization (t0 = onset + 2 s), and the median over the distinct (ghost, window) keys. Raises unless
    each agrees to 1e-12."""
    k, _, epochs = x.shape
    no_slips = build(EVENTS, {c: [] for c in EVENTS.names}, 0)
    truths = synthetic_truths(x)
    large = ghost_oracle(truths, [no_slips] * k, config_id="s39", form="marginal")
    small = ghost_oracle(truths[:K_SMALL], [no_slips] * K_SMALL, config_id="s39", form="marginal")
    kc = k_convergence(small, large)
    mine = statistic(x)
    if not np.isclose(kc["median_rel_change"], mine, rtol=1e-12, atol=0.0):
        raise AssertionError(f"vectorised statistic {mine!r} differs from gnssaudit's {kc['median_rel_change']!r}")
    out: dict[str, Any] = {"rows": int(kc["epochs"]), "gnssaudit": kc["median_rel_change"], "vectorised": mine,
                           "T_W": {}}  # fmt: skip
    for w in windows_s:
        ws = WindowStats.concat([score_windows(prediction_table(tr), tr, onset_s=ONSET_S, settle_s=SETTLE_S,
                                               window_s=w, realization=r) for r, tr in enumerate(truths)])  # fmt: skip
        a, b = window_oracle(large, ws), window_oracle(small, ws)
        by_key: dict[tuple[int, int], set[tuple[float, float]]] = {}
        for key, va, vb in zip(zip(ws.prn.tolist(), ws.window.tolist(), strict=True), a, b, strict=True):
            by_key.setdefault(key, set()).add((float(va), float(vb)))
        if any(len(v) != 1 for v in by_key.values()):
            raise AssertionError("window_oracle gave one (ghost, window) key two values")
        project = float(np.median([abs(va / vb - 1.0) for ((va, vb),) in by_key.values()]))
        vec = window_statistic(x, window_labels(epochs, w))
        if not np.isclose(project, vec, rtol=1e-12, atol=0.0):
            raise AssertionError(f"W = {w:g} s: vectorised T_W {vec!r} differs from gnssaudit's {project!r}")
        out["T_W"][f"{w:g}"] = {"rows": len(by_key), "gnssaudit": project, "vectorised": vec}
    return out


def scored_grid_times(start_s: float, last_grid_s: float, grid_s: float = GRID_S) -> FloatArray:
    """The grid times from the first at or after start_s to last_grid_s."""
    j0, j1 = int(np.ceil(start_s / grid_s - 1e-9)), int(np.rint(last_grid_s / grid_s))
    return np.arange(j0, j1 + 1, dtype=np.float64) * grid_s


# ------------------------------------------------------------------------------------------------ the exact iid laws
ROW_A = (K_LARGE - K_SMALL) / (K_LARGE - 1)  # var_51 / var_21 - 1 = ROW_A (F - 1)
ROW_DFN, ROW_DFD = K_LARGE - K_SMALL, K_SMALL - 1


def row_cdf(m: Any, points: int = 1) -> Any:
    """P(|ratio - 1| <= m) for nested Gaussian samples, the ratio of the means over `points` independent epochs of
    var_51 and var_21 (one row: points = 1): the sums of squares add, so ratio - 1 = 0.6 (F(30 p, 20 p) - 1)."""
    u = np.asarray(m, dtype=np.float64) / ROW_A
    dfn, dfd = ROW_DFN * points, ROW_DFD * points
    lo = stats.f.cdf(np.maximum(0.0, 1.0 - u), dfn, dfd)
    return np.where(u <= 0, 0.0, stats.f.cdf(1.0 + u, dfn, dfd) - lo)


def row_pdf(m: Any, points: int = 1) -> FloatArray:
    """The density of row_cdf."""
    u = np.asarray(m, dtype=np.float64) / ROW_A
    dfn, dfd = ROW_DFN * points, ROW_DFD * points
    left = np.where(u < 1.0, stats.f.pdf(np.maximum(0.0, 1.0 - u), dfn, dfd), 0.0)
    return np.asarray((stats.f.pdf(1.0 + u, dfn, dfd) + left) / ROW_A, dtype=np.float64)


def row_median(points: int = 1) -> float:
    return float(cast(float, optimize.brentq(lambda m: float(row_cdf(m, points)) - 0.5, 1e-9, 10.0, xtol=1e-14)))


def median_cdf_odd(m: Any, n: int, points: int = 1) -> Any:
    """The CDF of the median of n (odd) independent rows: P(at least (n + 1) / 2 rows <= m)."""
    if n % 2 == 0:
        raise ValueError("median_cdf_odd is for an odd number of rows")
    return stats.binom.sf((n - 1) // 2, n, row_cdf(m, points))


@functools.cache
def _even_lower_limit(n: int, points: int) -> float:
    """x_lo with P(X_(n/2) <= x_lo) = EVEN_TAIL: below it the even-median integrand holds less mass than that."""
    k = n // 2

    def f(x: float) -> float:
        return float(stats.binom.sf(k - 1, n, row_cdf(x, points))) - EVEN_TAIL

    return float(cast(float, optimize.brentq(f, 1e-12, row_median(points), xtol=1e-15)))


@functools.cache
def _gauss_legendre(nodes: int) -> tuple[FloatArray, FloatArray]:
    """Gauss-Legendre nodes and weights on [-1, 1], computed once per node count."""
    z, w = np.polynomial.legendre.leggauss(nodes)
    return np.asarray(z, dtype=np.float64), np.asarray(w, dtype=np.float64)


def median_cdf_even(m: Any, n: int, points: int = 1, nodes: int = GL_NODES) -> FloatArray:
    """The exact CDF of numpy's median of n (even) independent rows, (X_(k) + X_(k+1)) / 2 with k = n / 2, at m (any
    shape): P(median <= m) = integral over x <= m of X_(k)'s density n Bin(k - 1; n - 1, G(x)) g(x) times
    P(X_(k+1) <= 2m - x | X_(k) = x) = 1 - ((1 - G(2m - x)) / (1 - G(x)))^(n - k) (the other n - k rows lie above x,
    independent), G = row_cdf. Gauss-Legendre with `nodes` nodes on [x_lo, m]; the mass below x_lo is under
    EVEN_TAIL."""
    if n % 2:
        raise ValueError("median_cdf_even is for an even number of rows")
    k = n // 2
    lo = _even_lower_limit(n, points)
    mm = np.asarray(m, dtype=np.float64)
    top = np.maximum(mm, lo)[..., None]
    z, w = _gauss_legendre(nodes)
    x = lo + (top - lo) * (z + 1.0) / 2.0
    g = row_cdf(x, points)
    tail = (1.0 - row_cdf(2.0 * top - x, points)) / (1.0 - g)
    dens = n * stats.binom.pmf(k - 1, n - 1, g) * row_pdf(x, points)
    out = (top[..., 0] - lo) / 2.0 * np.sum(w * dens * (1.0 - tail ** (n - k)), axis=-1)
    return np.asarray(np.where(mm <= lo, 0.0, out), dtype=np.float64)


def even_median_law(n_rows: int) -> dict[str, Any]:
    """The exact law of the per-row statistic's iid null (n_rows even): its quantiles, by root-finding on
    median_cdf_even, and the 99th percentile's order-statistic bracket [p99 of X_(k), p99 of X_(k+1)]."""
    k = n_rows // 2
    m_star = row_median()
    sd = 1.0 / (2.0 * float(row_pdf(m_star)) * np.sqrt(n_rows))
    lo, hi = m_star - 12 * sd, m_star + 12 * sd

    def quantile(cdf: Any, p: float) -> float:
        return float(cast(float, optimize.brentq(lambda m: cdf(m) - p, lo, hi, xtol=1e-12)))

    q = {f"{p:g}": quantile(lambda m: float(median_cdf_even(m, n_rows)), p / 100) for p in QUANTILES}
    bracket = [quantile(lambda m: float(stats.binom.sf(k - 1, n_rows, row_cdf(m))), BAR_PERCENTILE / 100),
               quantile(lambda m: float(stats.binom.sf(k, n_rows, row_cdf(m))), BAR_PERCENTILE / 100)]  # fmt: skip
    return {"quantiles": q, "p99_order_statistic_bracket": bracket, "n_rows": n_rows, "nodes": GL_NODES,
            "law": "median = (X_(k) + X_(k+1)) / 2, k = n / 2; median_cdf_even"}  # fmt: skip


def asymptotic_iid_law(n_rows: int) -> dict[str, Any]:
    """The row law's median m* and the sample median's asymptotic SD over n_rows independent rows, 1 / (2 g(m*)
    sqrt n), with its normal quantiles (asymptotic, not exact)."""
    m_star = row_median()
    sd = 1.0 / (2.0 * float(row_pdf(m_star)) * np.sqrt(n_rows))
    q = {f"{p:g}": m_star + float(stats.norm.ppf(p / 100)) * sd for p in QUANTILES}
    return {"row_median": m_star, "median_sd": sd, "quantiles": q, "n_rows": n_rows,
            "law": f"|R - 1| = {ROW_A:g} |F({ROW_DFN}, {ROW_DFD}) - 1| per row; the median asymptotically normal"}  # fmt: skip


def window_sizes(n_epochs: int, window_s: float) -> IntArray:
    """Epochs per window (window_labels), the last one partial."""
    return np.bincount(window_labels(n_epochs, window_s)).astype(np.int64)


def f_law_window_null(sizes: Sequence[int], ghosts: int, reps: int, seed: int) -> FloatArray:
    """T_W's iid null drawn from its exact per-window laws: each (ghost, window) of n epochs independently
    0.6 |F(30 n, 20 n) - 1| (row_cdf with points = n), then the median; a reference independent of the generator."""
    rng = np.random.default_rng(seed)
    n = np.tile(np.asarray(sizes, dtype=np.int64), ghosts)[:, None]
    u = np.abs(ROW_A * (rng.f(ROW_DFN * n, ROW_DFD * n, size=(n.size, reps)) - 1.0))
    return np.median(u, axis=0)


# ------------------------------------------------------------------------------------------------ the generator
def default_loop() -> CarrierLoop:
    return CarrierLoop.gnsssdr(LOOP_BN_HZ, T_S)


def loop_acf(loop: CarrierLoop, n_lags: int, step: int = GRID_RECORDS) -> FloatArray:
    """The autocorrelation of H_phi's impulse response ("phase" output) at lags 0, step, ..., (n_lags - 1) step."""
    h = loop.impulse_response(H_LEN, "phase")
    if abs(h[-1]) > 1e-12 * np.max(np.abs(h)):
        raise ValueError("H_LEN is too short for the impulse response to decay")
    nf = 1 << (h.size + step * n_lags).bit_length()
    r = np.fft.irfft(np.abs(np.fft.rfft(h, nf)) ** 2, nf)
    return np.asarray(r[: step * n_lags : step] / r[0], dtype=np.float64)


def embed_size(n: int) -> int:
    """The smallest power of two at least 2 (n - 1)."""
    return 1 << max(1, (2 * (n - 1) - 1).bit_length())


def embedding(acf: AnyFloatArray, n: int) -> tuple[FloatArray, int]:
    """sqrt of the circulant embedding's eigenvalues (rfft half) for n epochs, the ACF zero beyond its length."""
    m = embed_size(n)
    c = np.zeros(m // 2 + 1)
    a = np.asarray(acf, dtype=np.float64)[: m // 2 + 1]
    c[: a.size] = a
    lam = np.fft.rfft(np.concatenate([c, c[-2:0:-1]])).real
    if lam.min() < -1e-10 * lam.max():
        raise EmbeddingNotPositive(f"circulant embedding of size {m}: eigenvalue {lam.min():.3g}")
    return np.sqrt(np.clip(lam, 0.0, None)), m


def kurtosis_gain(sqrt_lam: FloatArray, m: int) -> float:
    """sum c^4 / (sum c^2)^2 of the circular filter c = irfft(sqrt lambda): a linear process of innovations with
    excess kurtosis k has marginal excess kurtosis k times this."""
    c = np.fft.irfft(sqrt_lam, m)
    return float(np.sum(c**4) / np.sum(c**2) ** 2)


def innovations(rng: np.random.Generator, shape: tuple[int, ...], kurtosis: float) -> FloatArray:
    """Unit-variance innovations with the given excess kurtosis; standard normals are drawn first in every case.
    Positive: sqrt(V) Z, V ~ Gamma(3/k, k/3) (excess 3 Var V = k). Negative: sqrt(1 - b^2) Z + b B, B = +-1 with
    b^4 = -k/2 (excess -2 b^4)."""
    z = rng.standard_normal(shape)
    if kurtosis == 0.0:
        return z
    if kurtosis > 0.0:
        a = 3.0 / kurtosis
        return np.sqrt(rng.gamma(a, 1.0 / a, size=shape)) * z
    if kurtosis < -2.0:
        raise ValueError("a unit-variance symmetric law has excess kurtosis at least -2")
    b = (-kurtosis / 2.0) ** 0.25
    return np.sqrt(1.0 - b * b) * z + b * (2.0 * rng.integers(0, 2, size=shape) - 1.0)


@dataclass(frozen=True, eq=False)
class Design:
    """One null: the ACF on the 20 ms grid from lag 0 (None: independent epochs), the marginal excess kurtosis, a
    per-realization scale uniform on [1 - w, 1 + w] on the error's SD ("sd") or variance ("var"), and the window
    lengths of T_W."""

    name: str
    acf: AnyFloatArray | None = None
    kurtosis: float = 0.0
    scale: Literal["sd", "var"] | None = None
    scale_half_width: float = 0.0
    ghosts: int = N_GHOSTS
    n_epochs: int = N_EPOCHS
    k: int = K_LARGE
    windows_s: tuple[float, ...] = WINDOWS_S

    def describe(self) -> dict[str, Any]:
        return {"acf": None if self.acf is None else [float(v) for v in self.acf[: ACF_REPORTED + 1]],
                "kurtosis": self.kurtosis, "scale": self.scale, "scale_half_width": self.scale_half_width,
                "ghosts": self.ghosts, "n_epochs": self.n_epochs, "k": self.k,
                "windows_s": list(self.windows_s)}  # fmt: skip


def replicate_rng(seed: int, i: int) -> np.random.Generator:
    """Replication i's generator: SeedSequence(seed).spawn's child i, built directly so any replication runs alone."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i,)))


def draw(design: Design, rng: np.random.Generator) -> FloatArray:
    """One replication's errors, (k realizations, ghosts, epochs): innovations of length embed_size(n_epochs) per
    (realization, ghost), filtered by the embedding (or taken as they are), then the realization scale."""
    n = design.n_epochs
    m = embed_size(n)
    shape = (design.k, design.ghosts, m)
    if design.acf is None:
        x = innovations(rng, shape, design.kurtosis)[..., :n]
    else:
        sqrt_lam, m = embedding(design.acf, n)
        kurt = design.kurtosis / kurtosis_gain(sqrt_lam, m) if design.kurtosis else 0.0
        eps = innovations(rng, shape, kurt)
        x = np.fft.irfft(np.fft.rfft(eps, axis=-1) * sqrt_lam, m, axis=-1)[..., :n]
    if design.scale is not None:
        u = rng.uniform(1.0 - design.scale_half_width, 1.0 + design.scale_half_width, size=design.k)
        f = u if design.scale == "sd" else np.sqrt(u)
        x = x * f[:, None, None]
    return x


def _chunk(args: tuple[Design, int, int, int]) -> FloatArray:
    design, seed, lo, hi = args
    labels = [window_labels(design.n_epochs, w) for w in design.windows_s]
    out = [statistics_of(draw(design, replicate_rng(seed, i)), labels, design.windows_s) for i in range(lo, hi)]
    return np.asarray(out, dtype=np.float64).reshape(hi - lo, len(stat_names(design.windows_s)))


def simulate(design: Design, *, reps: int, seed: int, workers: int | None = WORKERS) -> FloatArray:
    """stat_names' values (columns) over replications 0..reps-1 (rows); the same values in any number of workers
    (None: WORKERS)."""
    if workers == 1:
        return _chunk((design, seed, 0, reps))
    n = workers or WORKERS
    bounds = np.linspace(0, reps, min(reps, 4 * n) + 1).astype(int)
    jobs = [(design, seed, int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:], strict=True) if b > a]
    with ProcessPoolExecutor(max_workers=n) as ex:
        return np.concatenate(list(ex.map(_chunk, jobs)), axis=0)


def base_design() -> Design:
    return Design("correlated", acf=loop_acf(default_loop(), embed_size(N_EPOCHS) // 2 + 1))


def iid_design() -> Design:
    return Design("iid")


# ------------------------------------------------------------------------------------------------ summaries
def bootstrap(values: Sequence[FloatArray], fn: Any, boots: int, seed: int) -> FloatArray:
    """fn over `boots` paired resamples (one index draw for every array) of equal-length arrays."""
    rng = np.random.default_rng(seed)
    n = values[0].size
    out = []
    for _ in range(boots):
        idx = rng.integers(0, n, n)
        out.append(fn(*(v[idx] for v in values)))
    return np.asarray(out, dtype=np.float64)


def order_statistic_ci(v: FloatArray, p: float, level: float = 0.95) -> dict[str, Any]:
    """A distribution-free interval for the p-quantile: order statistics (l, u) with P(l <= Bin(n, p) < u) >= level."""
    n = v.size
    lo = int(stats.binom.ppf((1 - level) / 2, n, p))
    hi = int(stats.binom.ppf(1 - (1 - level) / 2, n, p)) + 1
    s = np.sort(v)
    cover = float(stats.binom.cdf(hi - 1, n, p) - stats.binom.cdf(lo - 1, n, p))
    return {"interval": [float(s[lo - 1]), float(s[hi - 1])], "order_statistics": [lo, hi], "coverage": cover}


def summarise(v: FloatArray, bar: float | None = None) -> dict[str, Any]:
    v = np.ascontiguousarray(v, dtype=np.float64)
    out: dict[str, Any] = {
        "quantiles": {f"{q:g}": float(np.percentile(v, q)) for q in QUANTILES},
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)),
        "min": float(v.min()),
        "max": float(v.max()),
        "reps": int(v.size),
        "first_replicates": [float(a) for a in v[:FIRST_STORED]],
        "sha256_float64": hashlib.sha256(v.tobytes()).hexdigest(),
    }
    if bar is not None:
        share = float(np.mean(v > bar))
        out["share_above_bar"] = share
        out["share_above_bar_se"] = float(np.sqrt(share * (1 - share) / v.size))
    return out


def kappa_summary(v: FloatArray) -> dict[str, Any]:
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "se_of_mean": float(v.std(ddof=1) / np.sqrt(v.size)),
            "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)), "reps": int(v.size)}  # fmt: skip


def excess_kurtosis(series: Sequence[FloatArray]) -> float:
    """Pooled excess kurtosis: each series standardised by its own mean and SD (ddof 0), then mean z^4 - 3."""
    z = np.concatenate([(s - s.mean()) / s.std() for s in series])
    return float(np.mean(z**4) - 3.0)


def s30_debiased_kurtosis(s30: Mapping[str, Any]) -> dict[str, Any]:
    """s30's excess kurtosis after the onset less its estimator's Gaussian expectation with E2K's validity pattern
    (the median over s30's own 400 Gaussian replications): s30 standardises each row by its own mean and SD (ddof 1),
    which biases a Gaussian's to about -0.12 at K = 101. SE: those replications' SD."""
    k = s30["e2k"]["realized_pattern"]["excess_kurtosis_post_onset"]
    ref = k["gaussian_same_pattern_reps"]
    return {"value": float(k["observed"]) - float(ref["median"]), "se": float(ref["sd"]),
            "observed": float(k["observed"]), "gaussian_median": float(ref["median"]), "gaussian_reps": ref["reps"],
            "label": "cross-realization, E2K at 60 dB-Hz, K = 101 (its six satellites from onset + 2 s)",
            "source": "s30 e2k.realized_pattern.excess_kurtosis_post_onset: observed - gaussian_same_pattern_reps.median"}  # fmt: skip


# ------------------------------------------------------------------------------------------------ run 3 (segment A)
def run3_file(run_dir: Path, rel: str, pins: Mapping[str, str]) -> bytes:
    """A pinned run file by its run-relative path, refused unless it is one this study pins; then s38's reader:
    run-level files by name, unit files only through s38's segment_a_file (a segment B unit is refused before
    anything is opened), each checked against its SHA-256."""
    if rel not in pins:
        raise SourceRefused(f"{rel}: not a file this study reads")
    return s38_read(run_dir, rel, pins[rel])


def _table(run_dir: Path, rel: str) -> pa.Table:
    return pq.read_table(pa.BufferReader(run3_file(run_dir, rel, PINS)))


def total_error(run_dir: Path, ch: int, prn: int) -> dict[str, Any]:
    """The noise-70 realization's total ghost error e_c + dPhi on identical record times (valid, non-transient in
    both), at the records and on the grid rows from SCORE_FROM_S (snap_to_grid, keyed by grid time)."""
    series = []
    for rel in (f"units/{CLEAN}/ghost_abs_ch{ch}.parquet", f"units/{NOISE70}/ghost_ch{ch}.parquet"):
        tab = _table(run_dir, rel)
        ok = tab.column("valid").to_numpy(zero_copy_only=False) & ~tab.column("transient").to_numpy(
            zero_copy_only=False
        )
        series.append((tab.column("t_rx_s").to_numpy()[ok], tab.column("e_cyc").to_numpy()[ok]))
    t, (ec, dphi), dropped = pair_on_time(*series)
    e = ec + dphi
    snapped = snap_to_grid(truth_table(e, t, prn))
    tg = snapped.column("t_rx_s").to_numpy()
    keep = tg >= SCORE_FROM_S - 1e-9
    rec = t >= SCORE_FROM_S
    return {"grid_index": np.rint(tg[keep] / GRID_S).astype(np.int64), "e": snapped.column("e_cyc").to_numpy()[keep],
            "t_records": t[rec], "e_records": e[rec], "dropped_unpaired": dropped}  # fmt: skip


def grid_acf(idx: NDArray[np.int64], e: FloatArray, lags: int) -> FloatArray:
    """Sample ACF (lags 1..lags) of a grid series with possible gaps: sum over pairs k grid steps apart / sum x^2."""
    x = e - e.mean()
    full = np.full(int(idx.max() - idx.min()) + 1, np.nan)
    full[idx - idx.min()] = x
    den = np.nansum(full**2)
    return np.array([np.nansum(full[:-k] * full[k:]) / den for k in range(1, lags + 1)])


def lag1_records(t: FloatArray, e: FloatArray) -> float:
    """Lag-1 ACF of the record series over consecutive records (spacing under 1.5 records)."""
    x = e - e.mean()
    pair = np.diff(t) < 1.5 * RECORD_S
    return float(np.sum(x[:-1][pair] * x[1:][pair]) / np.sum(x**2))


def local_excess_kurtosis(series: Sequence[FloatArray], window: int = LOCAL_WINDOW) -> float:
    """Pooled excess kurtosis of each series standardised within consecutive windows of `window` rows (a remainder
    shorter than a window is left out): a slow change of variance along the series, which the per-row variance across
    realizations never sees, drops out. The windows' own moments bias it down, so it is read against a Gaussian's."""
    z = []
    for s in series:
        w = s[: (s.size // window) * window].reshape(-1, window)
        z.append(((w - w.mean(axis=1, keepdims=True)) / w.std(axis=1, keepdims=True)).ravel())
    zz = np.concatenate(z)
    return float(np.mean(zz**4) - 3.0)


def kurtosis_gaussian_null(acf: AnyFloatArray, lengths: Sequence[int]) -> dict[str, FloatArray]:
    """Both kurtosis estimators (pooled; pooled within LOCAL_WINDOW) on Gaussian series with the given ACF and
    lengths."""
    out: dict[str, list[float]] = {"pooled": [], "local": []}
    for i in range(KURT_NULL_REPS):
        rng = replicate_rng(KURT_SEED, i)
        series = []
        for n in lengths:
            sqrt_lam, m = embedding(acf, n)
            series.append(np.fft.irfft(np.fft.rfft(rng.standard_normal(m)) * sqrt_lam, m)[:n])
        out["pooled"].append(excess_kurtosis(series))
        out["local"].append(local_excess_kurtosis(series))
    return {k: np.asarray(v) for k, v in out.items()}


def against_gaussian(value: float, null: FloatArray) -> dict[str, Any]:
    return {"measured": value, "gaussian_median": float(np.median(null)), "gaussian_p05": float(np.percentile(null, 5)),
            "gaussian_p95": float(np.percentile(null, 95)), "gaussian_p99": float(np.percentile(null, 99)),
            "share_at_or_above_measured": float(np.mean(null >= value)), "reps": int(null.size)}  # fmt: skip


def run3_noise70(run_dir: Path, model_acf: AnyFloatArray) -> dict[str, Any]:
    """Run 3's segment A noise-70 ghost error on the scored rows: rows, ACF, 1 ms lag 1, cross-ghost correlation and
    excess kurtosis, against the loop model and a Gaussian with its ACF."""
    summary = json.loads(run3_file(run_dir, "summary.json", PINS))
    manifest = json.loads(run3_file(run_dir, "manifest.json", PINS))
    unit = json.loads(run3_file(run_dir, f"units/{NOISE70}/unit.json", PINS))
    meta = unit["unit"]
    want = {"family": "noise", "level": 70.0, "mode": "A", "segment": "A", "clean": CLEAN}
    if {k: meta[k] for k in want} != want:
        raise SourceRefused(f"{NOISE70}: unit.json records {meta}, not {want}")
    if float(manifest["spec"]["onset_s"]) != ONSET_S:
        raise SourceRefused(f"run 3's onset is {manifest['spec']['onset_s']}, not E2-v3's {ONSET_S}")
    seg = summary["segments"]["A"]
    ghosts: dict[str, Any] = {}
    data = {}
    for ch in GHOST_CHANNELS:
        prn = int(seg["channels"][str(ch)][2])
        if prn not in seg["ghost_prn"]:
            raise SourceRefused(f"channel {ch} is PRN {prn}, not a ghost {seg['ghost_prn']}")
        d = total_error(run_dir, ch, prn)
        data[ch] = d
        times = d["grid_index"] * GRID_S
        expected = scored_grid_times(SCORE_FROM_S, LAST_GRID_S)
        if d["grid_index"].size != N_EPOCHS or not np.allclose(times, expected, rtol=0, atol=1e-9):
            raise SourceRefused(f"channel {ch}: {d['grid_index'].size} grid rows from {times[0]:.2f} to {times[-1]:.2f} s,"
                                f" not E4's planned {N_EPOCHS} from {SCORE_FROM_S:.2f} to {LAST_GRID_S:.2f} s")  # fmt: skip
        ghosts[f"ghost{prn:02d}"] = {
            "channel": ch,
            "prn": prn,
            "grid_rows": int(d["grid_index"].size),
            "first_grid_s": float(times[0]),
            "last_grid_s": float(times[-1]),
            "last_record_s": float(d["t_records"][-1]),
            "records_dropped_unpaired": d["dropped_unpaired"],
            "var_cyc2": float(np.var(d["e"])),
            "acf_grid": grid_acf(d["grid_index"], d["e"], ACF_REPORTED).tolist(),
            "lag1_1ms": lag1_records(d["t_records"], d["e_records"]),
            "excess_kurtosis": excess_kurtosis([d["e"]]),
        }
    a, b = (data[ch] for ch in GHOST_CHANNELS)
    common, ia, ib = np.intersect1d(a["grid_index"], b["grid_index"], return_indices=True)
    xa, xb = a["e"][ia] - a["e"].mean(), b["e"][ib] - b["e"].mean()
    cross = float(np.sum(xa * xb) / np.sqrt(np.sum(xa**2) * np.sum(xb**2)))
    pooled_acf = np.mean([g["acf_grid"] for g in ghosts.values()], axis=0)
    kurt = excess_kurtosis([d["e"] for d in data.values()])
    local = local_excess_kurtosis([d["e"] for d in data.values()])
    knull = kurtosis_gaussian_null(model_acf, [d["e"].size for d in data.values()])
    return {
        "unit": NOISE70,
        "clean": CLEAN,
        "ghosts": ghosts,
        "acf_grid_pooled": pooled_acf.tolist(),
        "acf_grid_model": [float(v) for v in model_acf[1 : ACF_REPORTED + 1]],
        "acf_se_white": 1.0 / np.sqrt(N_EPOCHS),
        "lag1_1ms_model": float(loop_acf(default_loop(), 2, step=1)[1]),
        "cross_ghost": {"corr_lag0": cross, "rows": int(common.size), "se_if_independent": 1.0 / np.sqrt(common.size)},
        "excess_kurtosis_pooled": kurt,
        "excess_kurtosis": {
            "pooled": against_gaussian(kurt, knull["pooled"]),
            f"within_{LOCAL_WINDOW}_rows": against_gaussian(local, knull["local"]),
            "gaussian": f"the same estimators on Gaussian series with the loop's ACF, seed {KURT_SEED}",
        },
    }


def e2v3_layout() -> dict[str, Any]:
    """E2-v3's unit layout, which E4 reuses: onset, warm-up and segment A's interval; refused unless as planned."""
    raw = E2V3_YAML.read_bytes()
    spec = yaml.safe_load(raw)
    seg = spec["segments"]["A"]
    iv = load_intervals()[seg["interval"]]
    start = int(iv["sample_start"]) / float(seg["fs_hz"])
    end = int(iv["sample_end"]) / float(seg["fs_hz"])
    got = (float(spec["onset_s"]), float(spec["warmup_s"]), start, end)
    if got != (ONSET_S, WARMUP_S, 0.0, SEGMENT_A_END_S):
        raise SourceRefused(f"E2-v3's layout (onset, warm-up, segment A start, end) is {got}, not as planned")
    return {"path": str(E2V3_YAML.relative_to(REPO)), "sha256": hashlib.sha256(raw).hexdigest(),
            "onset_s": got[0], "warmup_s": got[1], "segment_a_interval": seg["interval"], "segment_a_start_s": start,
            "segment_a_end_s": end, "t_int_s": T_S}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the study
def slow_acf(loop: AnyFloatArray, f: float, phi: float) -> FloatArray:
    """(1 - f) loop + f phi^k: the default loop's error plus an independent slow component (an AR(1) of time constant
    1 / (1 - phi) grid steps) holding the share f of the variance, different in every realization."""
    return np.asarray((1.0 - f) * np.asarray(loop) + f * phi ** np.arange(len(loop)), dtype=np.float64)


def designs(measured_acf: FloatArray, kurt_run3: float, kurt_s30: float) -> list[tuple[Design, int]]:
    base = base_design()
    assert base.acf is not None
    acf_run3 = np.zeros_like(base.acf)
    acf_run3[0] = 1.0
    acf_run3[1 : ACF_MEASURED_LAGS + 1] = measured_acf[:ACF_MEASURED_LAGS]
    sd10, sd20 = SCALE_HALF_WIDTHS
    return [
        (iid_design(), REPS),
        (base, REPS),
        (Design("acf_run3", acf=acf_run3), SENS_REPS),
        *((Design(f"ar1_{rho:g}", acf=rho ** np.arange(base.acf.size)), SENS_REPS) for rho in AR1_GRID),
        *(
            (Design(f"loop_{bn:g}hz", acf=loop_acf(CarrierLoop.gnsssdr(bn, T_S), base.acf.size)), SENS_REPS)
            for bn in LOOP_BN_GRID
        ),
        *(
            (Design(f"slow_{phi:g}_{f:g}", acf=slow_acf(base.acf, f, phi)), SENS_REPS)
            for phi in SLOW_PHI
            for f in SLOW_WEIGHT
        ),
        (Design("ar1_stress", acf=STRESS_RHO ** np.arange(base.acf.size)), SENS_REPS),
        (Design("kurtosis_run3", acf=base.acf, kurtosis=kurt_run3), SENS_REPS),
        (Design("kurtosis_s30_debiased", acf=base.acf, kurtosis=kurt_s30), SENS_REPS),
        (Design("kurtosis_stress", acf=base.acf, kurtosis=KAPPA_STRESS), SENS_REPS),
        (Design("scale_sd_10pct", acf=base.acf, scale="sd", scale_half_width=sd10), SENS_REPS),
        (Design("scale_sd_20pct", acf=base.acf, scale="sd", scale_half_width=sd20), SENS_REPS),
        (Design("scale_var_10pct", acf=base.acf, scale="var", scale_half_width=sd10), SENS_REPS),
        (
            Design(
                f"scale_sd_10pct_ar1_{STRONG_ACF_RHO:g}",
                acf=STRONG_ACF_RHO ** np.arange(base.acf.size),
                scale="sd",
                scale_half_width=sd10,
            ),
            SENS_REPS,
        ),  # fmt: skip
    ]


def fast_acf_rows() -> list[str]:
    """The designs that differ from the base null by a fast ACF alone (Gaussian, no scale, no slow component)."""
    return ["iid", "correlated", "acf_run3", *(f"ar1_{rho:g}" for rho in AR1_GRID),
            *(f"loop_{bn:g}hz" for bn in LOOP_BN_GRID), "ar1_stress"]  # fmt: skip


def slow_acf_rows() -> list[str]:
    return [f"slow_{phi:g}_{f:g}" for phi in SLOW_PHI for f in SLOW_WEIGHT]


def acf_rows() -> list[str]:
    """The ACF condition's rows: every design that differs from the base null by its ACF alone."""
    return fast_acf_rows() + slow_acf_rows()


def design_fw(design: Design, windows_s: Sequence[float] = WINDOWS_S) -> tuple[float, dict[str, float]]:
    """(lag 1, {W: F_W}) of a design's ACF on the 20 ms grid, F_W = sum_{k=1}^{n_W - 1} (1 - k / n_W) rho_k^2; zeros for
    independent epochs."""
    if design.acf is None:
        return 0.0, {f"{w:g}": 0.0 for w in windows_s}
    a = np.asarray(design.acf, dtype=np.float64)
    n_w = {f"{w:g}": window_points(w) for w in windows_s}
    return float(a[1]), {key: float(np.sum(f_w_weights(n) * a[1:n] ** 2)) for key, n in n_w.items()}


def assumptions(bars: Mapping[str, float], per_row_bar: float, acf: Mapping[str, Any]) -> list[str]:
    """The rules E4's design adopts verbatim (assumptions_for_task7); acf is the study's acf_tolerance block."""
    windows = ", ".join(f"{int(window_sizes(N_EPOCHS, w).size)} at W = {w:g} s (the last of "
                        f"{int(window_sizes(N_EPOCHS, w)[-1])} points)" for w in WINDOWS_S)  # fmt: skip
    bar_text = "; ".join(f"W = {w} s: {v:.4f}" for w, v in bars.items())
    tol_text = "; ".join(
        f"W = {w} s: {t['f_max']:.6f}, row {t['row']}" if t["f_max"] is not None else f"W = {w} s: none"
        for w, t in acf["at"].items()
    )
    ref = acf["reference"]
    base_f = "/".join(f"{v:.4f}" for v in ref["default_loop_f_w"].values())
    run3_f = "/".join(f"{v:.4f}" for v in ref["run3_noise70_f_w_lags_1_to_5"].values())
    est = acf["estimator"]["correlated"]
    power = acf["power_at_stronger_acf"]
    power_text = (
        "/".join(f"{100 * power[w][0]:.2f}" for w in bars)
        + " % against "
        + "/".join(f"{100 * power[w][1]:.2f}" for w in bars)
        + " %"
    )
    pass_clause = (
        f" (at an AR(1) of {STRONG_ACF_RHO:g}, beyond every tolerance, T_W's power against a +-10 % SD realization "
        f"scale at W = {'/'.join(bars)} s is {power_text} at the default loop: at that row (AR(1) "
        f"{STRONG_ACF_RHO:g}, +-10 % SD) a stronger ACF makes a pass no easier)"
        if acf["pass_backed_by_power"]
        else " (not backed: at a stronger ACF the power against a realization scale was not found at least as high)"
    )
    rows = {row["name"]: row for row in acf["rows"]}
    edge, fast_edge = acf["at"]["1"], acf["at_fast_families_only"]["1"]

    def size_text(name: str) -> str:
        return f"{100 * rows[name]['size']['1']:.2f} +- {100 * rows[name]['size_se']['1']:.2f} %"

    fragile = (
        f"At W = 1 s the tolerance rests on {edge['row']} at {size_text(edge['row'])}, and without the slow rows it "
        f"would be {fast_edge['f_max']:.6f} ({fast_edge['row']}), set by {fast_edge['first_failing_row']} at "
        f"{size_text(fast_edge['first_failing_row'])}: both within one binomial SE of the 2 % criterion."
    )
    slow_se = "/".join(f"{v:.4f}" for v in acf["estimator"]["slow_0.999_0.04"]["f_w_se_mean"].values())
    return [
        "Statistic (deciding): T_W, the median over the distinct (ghost, window) keys of |sigma-bar^2_51,W / "
        "sigma-bar^2_21,W - 1|. sigma-bar^2_K,W is eval.oracle_cal.window_oracle(m_K, stats): the mean over the "
        "window's grid points of oracle_moments' var_cyc2 (numpy var, ddof 1, over the realizations' valid, "
        "non-transient total ghost errors at one 20 ms grid point, about their mean there), m_K being "
        "eval.oracle_cal.ghost_oracle of the K realizations' ghost truth, and stats E4's eval.ghost_scoring."
        "score_windows rows (t0 = onset + 2 s, W; a grid point counts in the window its grid time falls in). The 21 "
        "are the first 21 of the 51 in realization order: the main noise-70 cell's own 21 truth tables, not re-runs, "
        "so the 21 are nested in the 51.",
        f"Windows: W is the design study's (R-P3-3), and its bar is the one used. Under E2-v3's layout (warm-up "
        f"{WARMUP_S:g} s, onset {ONSET_S:g} s, segment A's interval 0 to {SEGMENT_A_END_S:g} s, T = 1 ms) the scored "
        f"grid points run from {SCORE_FROM_S:.2f} to {LAST_GRID_S:.2f} s, {N_EPOCHS} per ghost, in windows aligned to "
        f"onset + 2 s; every window counts, the last partial one included: per ghost {windows}.",
        "Complete rows: both oracle tables are restricted, before window_oracle, to the grid points from onset + 2 s "
        "at which all 51 realizations hold valid truth (n_valid = 51 in the 51's table, and so 21 in the 21's). E4 "
        "reports the number of complete grid points and of (ghost, window) keys beside T_W.",
        "Realizations: independent and identically distributed under the null (decision 6: each has its own ghost "
        "code phase and its own jammer seed); the two ghosts of a realization share its draws and are modelled as "
        "uncorrelated within it.",
        "Serial correlation (a condition): the bars hold if E4's measured F_W, for its W, is at most s39's JSON "
        f"acf_tolerance.f_max[W] (the JSON value governs; {tol_text}). F_W = sum over k = 1 .. n_W - 1 of "
        "(1 - k / n_W) rho_k^2, with n_W = 50, 100 or 250 grid points at W = 1, 2 or 5 s: for Gaussian errors a "
        "window mean of the per-point oracle variances has variance Var(s^2) / n_W times (1 + 2 F_W). rho_k is the "
        "pooled 20 ms ACF at lag k of the 51 realizations' total ghost errors about their mean at each grid point, "
        "over both ghosts' complete scored grid points, from the same ghost truth tables ghost_oracle receives "
        "(assumption 1): s39.e4_acf on s39.e4_error_matrix(truths, the scored ghost PRNs), which subtracts each "
        "lag's jackknife variance from rho_k^2 (the noise floor) and gives F_W's jackknife SE (about "
        f"{'/'.join(f'{v:.5f}' for v in est['f_w_se_mean'].values())} at W = {'/'.join(bars)} s in s39's base "
        f"null, and {slow_se} with slow_0.999_0.04). The tolerance is the "
        "largest F_W among s39's Gaussian ACF rows "
        f"({acf['families']}) such that every row at or below it keeps the share of null replications above the W's "
        f"bar at or below {100 * SIZE_MAX:g} % (a Judgment: twice the nominal 1 %). {fragile} The slow rows are "
        "among the tolerance's rows, so it includes their own sizes: a slow component also correlates the windows with "
        "each other, which F_W (lags inside a window) does not measure, and the tolerance covers any widening of "
        "T_W's null this causes at the slow rows' time constants and no others. The default loop has F_W "
        f"{base_f}, and run 3's noise-70 unit {run3_f} from its lags 1 to 5 alone (one realization, pooled over "
        "time). Beyond the tolerance, a T_W above the bar is not interpretable as a test (ACF outside s39's validated "
        "range), and R-P3-5's fail consequence applies: K unverified, with that reason (ruling of 6 Nov 2026); a T_W "
        "at or below the bar still passes"
        f"{pass_clause}. Not covered: correlation between windows at other time constants or shapes (F_W does not "
        "measure lags of n_W and more), ACFs outside the families, and non-Gaussian dependence such as a variance "
        "that changes slowly within a realization.",
        f"Code phases: the {K_LARGE} realizations' ghost code offsets are drawn as one set by "
        "gnssaudit.inject.families.ghost_code_offsets_chips (every two at least 2 chips apart), so their projections "
        "of the recording's common thermal noise correlate at most at the C/A sidelobes; offsets drawn one by one can "
        "fall within a chip of each other, where the bar's independence does not hold.",
        f"The bars (the JSON values govern): {bar_text}; each the 99th percentile (numpy, linear) of s39's base null of T_W (Gaussian, the "
        "loop's ACF on the 20 ms grid), at s39's JSON bars.T_W[W].value. The K check flags K = 21 when E4's T_W "
        "exceeds the bar of its W.",
        f"Diagnostics, deciding nothing: the per-row statistic (truth.oracle.k_convergence(small = the 21, large = the "
        f"51) on the same complete rows from onset + 2 s, the median over (ghost, grid point) of |sigma^2_51 / "
        f"sigma^2_21 - 1|) against its Gaussian bar {per_row_bar:.4f} (bars.per_row.value), k_convergence's "
        "converged, and kappa-hat (s39's kurtosis_hat on the 51 realizations' total ghost errors over the same "
        "complete rows).",
    ]


def main() -> None:
    t0 = time.time()
    layout = e2v3_layout()
    rows = scored_grid_times(SCORE_FROM_S, LAST_GRID_S)
    if rows.size != N_EPOCHS:
        raise SourceRefused(f"{rows.size} grid times from {SCORE_FROM_S} to {LAST_GRID_S}, not {N_EPOCHS}")
    check = check_against_project(np.random.default_rng(SEED).standard_normal((K_LARGE, N_GHOSTS, 300)))
    print(f"check: per row gnssaudit {check['gnssaudit']!r} = vectorised {check['vectorised']!r} ({check['rows']} rows);"
          + "".join(f" T_{w} {c['gnssaudit']:.12f} ({c['rows']} keys)" for w, c in check["T_W"].items()))  # fmt: skip
    s30 = pinned_json(S30_JSON, S30_SHA256, "s30 result")
    kurt_s30 = s30_debiased_kurtosis(s30)
    base = base_design()
    assert base.acf is not None
    measured = run3_noise70(RUN3_DIR, base.acf)
    print(f"run 3 noise 70: ACF on the grid {np.round(measured['acf_grid_pooled'][:3], 4)} (model "
          f"{np.round(measured['acf_grid_model'][:3], 4)}); cross-ghost {measured['cross_ghost']['corr_lag0']:.4f}; "
          f"excess kurtosis {measured['excess_kurtosis_pooled']:.4f} (Gaussian 95th "
          f"{measured['excess_kurtosis']['pooled']['gaussian_p95']:.4f}); s30 debiased {kurt_s30['value']:.5f}")  # fmt: skip

    names = stat_names(WINDOWS_S)
    col = {name: j for j, name in enumerate(names)}
    tw = {f"{w:g}": col[f"T_{w:g}"] for w in WINDOWS_S}
    runs = designs(np.asarray(measured["acf_grid_pooled"]), measured["excess_kurtosis_pooled"], kurt_s30["value"])
    values: dict[str, FloatArray] = {}
    for d, reps in runs:
        values[d.name] = simulate(d, reps=reps, seed=SEED)
        v = values[d.name]
        print(f"{d.name:22s} {reps:6d} reps: per row p99 {np.percentile(v[:, 0], 99):.5f}; "
              + "; ".join(f"T_{w} p99 {np.percentile(v[:, j], 99):.5f}" for w, j in tw.items())
              + f"; kappa-hat {v[:, col['kappa_hat']].mean():.4f} ({time.time() - t0:.0f} s)")  # fmt: skip
    iid, cor = values["iid"], values["correlated"]

    def p99(v: FloatArray) -> float:
        return float(np.percentile(v, BAR_PERCENTILE))

    # the per-row statistic's iid null against its laws (asymptotic, exact); T_W's against the windows' F laws
    n_rows = N_GHOSTS * N_EPOCHS
    law = asymptotic_iid_law(n_rows)
    iid_row = iid[:, 0]
    z_med = (float(np.median(iid_row)) - law["row_median"]) / (
        np.sqrt(np.pi / 2) * law["median_sd"] / np.sqrt(iid_row.size)
    )
    z_sd = (float(iid_row.std(ddof=1)) / law["median_sd"] - 1.0) * np.sqrt(2.0 * (iid_row.size - 1))
    exact = even_median_law(n_rows)
    ks_exact = float(stats.kstest(iid_row, lambda m: median_cdf_even(m, n_rows)).pvalue)
    if abs(z_med) > 4 or abs(z_sd) > 4 or ks_exact < LAW_P_MIN:
        raise AssertionError(f"the simulated iid null departs from its law: z {z_med:.2f} (median), {z_sd:.2f} (SD); "
                             f"KS p {ks_exact:.2g} against the exact law")  # fmt: skip
    f_law: dict[str, Any] = {}
    for j, w in enumerate(WINDOWS_S):
        sizes = window_sizes(N_EPOCHS, w)
        ref = f_law_window_null(sizes.tolist(), N_GHOSTS, FLAW_REPS, FLAW_SEED + j)
        sim = iid[:, tw[f"{w:g}"]]
        p = float(cast(Any, stats.ks_2samp(sim, ref)).pvalue)
        if p < LAW_P_MIN:
            raise AssertionError(f"W = {w:g} s: the simulated iid T_W departs from the F-law reference (KS p {p:.2g})")
        f_law[f"{w:g}"] = {"windows_per_ghost": int(sizes.size), "points_per_window": int(sizes[0]),
                           "last_window_points": int(sizes[-1]), "reference_reps": FLAW_REPS, "reference_seed": FLAW_SEED + j,
                           "reference_median": float(np.median(ref)), "reference_p99": p99(ref),
                           "simulated_median": float(np.median(sim)), "simulated_p99": p99(sim), "ks_2samp_p": p}  # fmt: skip
    print(f"iid per row: z {z_med:.2f}, {z_sd:.2f}; exact p99 {exact['quantiles']['99']:.6f} (KS p {ks_exact:.3f}); "
          + "; ".join(f"T_{w} F-law KS p {c['ks_2samp_p']:.3f}" for w, c in f_law.items()))  # fmt: skip

    # the bars, their MC SEs, iid against correlated
    bars_tw: dict[str, Any] = {}
    iid_vs_cor: dict[str, Any] = {}
    for key, j in (("per_row", 0), *((f"T_{w}", c) for w, c in tw.items())):
        a, b = iid[:, j], cor[:, j]
        d_p99 = bootstrap([a, b], lambda u, v: p99(v) - p99(u), BOOT, BOOT_SEED)
        d_sd = bootstrap([a, b], lambda u, v: float(v.std(ddof=1) - u.std(ddof=1)), BOOT, BOOT_SEED)
        iid_vs_cor[key] = {"p99_difference": p99(b) - p99(a), "p99_difference_se": float(d_p99.std(ddof=1)),
                           "sd_difference": float(b.std(ddof=1) - a.std(ddof=1)),
                           "sd_difference_se": float(d_sd.std(ddof=1)), "sd_ratio": float(b.std(ddof=1) / a.std(ddof=1))}  # fmt: skip

    def bar_block(j: int) -> dict[str, Any]:
        v = cor[:, j]
        return {"value": p99(v), "percentile": BAR_PERCENTILE, "null": "correlated (the base null)",
                "percentile_method": "numpy percentile, linear",
                "bootstrap_se": float(bootstrap([v], p99, BOOT, BOOT_SEED).std(ddof=1)),
                "order_statistic_ci95": order_statistic_ci(v, BAR_PERCENTILE / 100), "iid_p99": p99(iid[:, j])}  # fmt: skip

    for w, j in tw.items():
        bars_tw[w] = {**bar_block(j), "f_law_iid_p99": f_law[w]["reference_p99"]}
    per_row_bar = {**bar_block(0), "iid_p99_asymptotic": law["quantiles"]["99"], "iid_p99_exact": exact["quantiles"]["99"],
                   "decides": "nothing: a diagnostic (ruling of 5 Nov 2026); E4 reports it beside T_W"}  # fmt: skip
    bar_values = {w: b["value"] for w, b in bars_tw.items()}

    nulls: dict[str, Any] = {}
    power: dict[str, Any] = {}
    gauss = standardised_gaussian_mean(K_LARGE, 0)
    base_row_sd = float(cor[:, 0].std(ddof=1))
    for d, _ in runs:
        v = values[d.name]
        row = summarise(v[:, 0], per_row_bar["value"])
        row["median_minus_base_in_base_sd"] = float((np.median(v[:, 0]) - np.median(cor[:, 0])) / base_row_sd)
        nulls[d.name] = {"design": d.describe(), "per_row": row,
                         "T_W": {w: summarise(v[:, j], bar_values[w]) for w, j in tw.items()},
                         "kappa_hat": kappa_summary(v[:, col["kappa_hat"]]),
                         "kappa_standardised_debiased": kappa_summary(v[:, col["kappa_standardised"]] - gauss)}  # fmt: skip
        power[d.name] = {"per_row": [row["share_above_bar"], row["share_above_bar_se"]],
                         **{f"T_{w}": [nulls[d.name]["T_W"][w]["share_above_bar"],
                                       nulls[d.name]["T_W"][w]["share_above_bar_se"]] for w in tw}}  # fmt: skip
        print(f"  {d.name:22s} share above the bars: per row {row['share_above_bar']:.4f}; "
              + "; ".join(f"T_{w} {power[d.name][f'T_{w}'][0]:.4f}" for w in tw)
              + f"; kappa-hat {nulls[d.name]['kappa_hat']['mean']:.4f}, standardised + 6/52 "
              f"{nulls[d.name]['kappa_standardised_debiased']['mean']:.4f}")  # fmt: skip

    # the ACF condition: the tolerance per W on F_W, and E4's estimator
    designs_by_name = {d.name: d for d, _ in runs}
    tol_rows, acf_table = [], []
    for name in acf_rows():
        lag1, f_w = design_fw(designs_by_name[name])
        sizes = {w: nulls[name]["T_W"][w]["share_above_bar"] for w in tw}
        tol_rows.append((name, f_w, sizes))
        acf_table.append({"name": name, "family": "slow" if name.startswith("slow_") else "fast", "lag1": lag1,
                          "f_w": f_w, "size": sizes,
                          "size_se": {w: nulls[name]["T_W"][w]["share_above_bar_se"] for w in tw}})  # fmt: skip
    at = acf_tolerance(tol_rows, SIZE_MAX)
    at_fast = acf_tolerance([row for row in tol_rows if not row[0].startswith("slow_")], SIZE_MAX)
    base_f = design_fw(base)[1]
    below_nominal = [[row["name"], w, row["size"][w], row["size_se"][w]] for row in acf_table for w in tw
                     if row["f_w"][w] > base_f[w] and row["size"][w] < 0.01]  # fmt: skip
    estimator: dict[str, Any] = {}
    for name in ("correlated", "loop_20hz", f"ar1_{STRONG_ACF_RHO:g}", "slow_0.999_0.04"):
        v = values[name]
        lag1, f_true = design_fw(designs_by_name[name])
        estimator[name] = {"lag1_true": lag1, "acf_1_mean": float(v[:, col["acf_1"]].mean()),
                           "acf_1_sd": float(v[:, col["acf_1"]].std(ddof=1)),
                           "acf_1_se_mean": float(v[:, col["acf_1_se"]].mean()), "f_w_true": f_true,
                           "f_w_mean": {w: float(v[:, col[f"F_{w}"]].mean()) for w in tw},
                           "f_w_sd": {w: float(v[:, col[f"F_{w}"]].std(ddof=1)) for w in tw},
                           "f_w_se_mean": {w: float(v[:, col[f"F_{w}_se"]].mean()) for w in tw},
                           "reps": int(v.shape[0])}  # fmt: skip
    strong = f"scale_sd_10pct_ar1_{STRONG_ACF_RHO:g}"
    power_strong = {w: [power[strong][f"T_{w}"][0], power["scale_sd_10pct"][f"T_{w}"][0]] for w in tw}
    pass_backed = all(a >= b for a, b in power_strong.values())
    families = (f"AR(1) at lag 1 {', '.join(f'{r:g}' for r in AR1_GRID)} and {STRESS_RHO:g}; the default loop at "
                f"{LOOP_BN_HZ:g}, {', '.join(f'{b:g}' for b in LOOP_BN_GRID[:-1])} and {LOOP_BN_GRID[-1]:g} Hz; the "
                f"default loop plus a slow component, ACF (1 - f) loop + f phi^k with f = "
                f"{', '.join(f'{x:g}' for x in SLOW_WEIGHT)} and phi = {', '.join(f'{x:g}' for x in SLOW_PHI)} (time "
                f"constants {', '.join(f'{GRID_S / (1 - x):g}' for x in SLOW_PHI)} s); run 3's measured lags 1 to "
                f"{ACF_MEASURED_LAGS}; independent epochs")  # fmt: skip
    coverage = ("Covered: Gaussian errors whose 20 ms ACF lies among or between these families, at or below the "
                "tolerance. F_W measures the lags inside a window (1 to n_W - 1); correlation between windows (lags of "
                "n_W and more) is not measured and enters only through the slow rows' own sizes in the tolerance's "
                "set, so any widening of T_W's null it causes is covered at their time constants and no others. Not "
                "covered: slow components of other time constants or shapes, ACFs outside the families, and "
                "non-Gaussian dependence such as a variance that changes slowly within a realization.")  # fmt: skip
    acf_block = {
        "measure": "F_W = sum_{k=1}^{n_W - 1} (1 - k / n_W) rho_k^2 per W (n_W = 50, 100, 250 grid points), rho_k the "
        "pooled 20 ms ACF at lag k of the K = 51 realizations' total ghost errors about their mean at each grid point, "
        "over both ghosts' complete scored grid points (e4_acf on e4_error_matrix), each rho_k^2 less its jackknife "
        "variance (the noise floor); jackknife SE over realizations",
        "why_f_w": "for Gaussian errors the variances across realizations at two epochs correlate at rho^2, so the "
        "variance of a window mean of n_W per-point oracle variances is Var(s^2) / n_W (1 + 2 F_W) (both tested); "
        "S5 (round 2) left out the lags 6 to n_W - 1, which a slow component fills",
        "noise_floor": "E rho-hat_k^2 = rho_k^2 + Var rho-hat_k: about 1 / (50 x 2 x 3 148) per lag, sum about 4e-4 at "
        "W = 5 s; e4_acf subtracts each lag's jackknife variance (checked: estimator, and the tests)",
        "size_max": SIZE_MAX,
        "criterion": "per W, the largest F_W among the ACF rows (fast and slow) such that every ACF row with F_W at or "
        "below it has a share of null replications above the W's bar at or below size_max (point estimates, 4 000 or "
        "10 000 replications)",
        "f_max": {w: t["f_max"] for w, t in at.items()},
        "at": at,
        "at_fast_families_only": {
            "note": "a diagnostic, deciding nothing: the same criterion without the slow rows",
            **at_fast,
        },  # fmt: skip
        "families": families,
        "coverage": coverage,
        "rows": sorted(acf_table, key=lambda row: row["f_w"]["5"]),
        "reference": {
            "default_loop_lag1": design_fw(base)[0],
            "default_loop_f_w": base_f,
            "run3_noise70_lag1": float(measured["acf_grid_pooled"][0]),
            "run3_noise70_f_w_lags_1_to_5": design_fw(designs_by_name["acf_run3"])[1],
            "run3_note": "its lags 1-5 only, pooled over time about each ghost's own mean, one realization: "
            "its SE of about 0.018 per lag cannot resolve the longer lags",
        },  # fmt: skip
        "rows_above_the_default_loops_f_w_with_size_below_1pct": {
            "note": "[row, W, size, its binomial SE]: near the default loop's F_W the sizes scatter about 1 % by MC "
            "error, so the size alone does not show that a stronger ACF makes a pass harder; power_at_stronger_acf does",
            "rows": below_nominal,
        },
        "pass_backed_by_power": pass_backed,
        "power_at_stronger_acf": {
            "note": f"+-10 % SD realization scale on an AR(1) at {STRONG_ACF_RHO:g} against the "
            "same scale at the default loop: [share above the bar there, here]",
            **power_strong,
        },  # fmt: skip
        "estimator": estimator,
        "reading": "E4 computes F_W for its W on the K = 51 subset; at or below f_max[W] its T_W reads against the bar; "
        "above, a T_W above the bar is not interpretable as a test (ACF outside s39's validated range), and R-P3-5's "
        "fail consequence applies (K unverified, with that reason; ruling of 6 Nov 2026); a T_W at or below the bar "
        "passes",
    }
    for w, t in at.items():
        print(f"ACF tolerance W = {w} s: F_W <= {t['f_max']} (row {t['row']}; first failing {t['first_failing_row']} "
              f"at {t['first_failing_f']}); fast families only: {at_fast[w]['f_max']}")  # fmt: skip
    e = estimator["correlated"]
    print(f"E4's estimator, base: rho_1 {e['acf_1_mean']:.4f} (true {e['lag1_true']:.4f}), SD {e['acf_1_sd']:.5f} "
          f"against jackknife {e['acf_1_se_mean']:.5f}; "
          + "; ".join(f"F_{w} {e['f_w_mean'][w]:.5f} (true {e['f_w_true'][w]:.5f}), SD {e['f_w_sd'][w]:.5f} against "
                      f"{e['f_w_se_mean'][w]:.5f}" for w in tw))  # fmt: skip
    scale_rows = {k: v for k, v in power.items() if k.startswith("scale_")}
    sensitivity_rows = {k: v for k, v in power.items() if not k.startswith("scale_")}

    save(
        "s39_e4_k_check_null",
        {
            "label": "the null of E4's K check (R-P3-5), computed before any E4 data; run 3's numbers are conditional, "
            "exploratory; front-end premise unresolved (R-5, R-P3-0)",
            "decides": "the bars of R-P3-5 (T_W, one per W) and the ACF tolerance under which they hold (one per W); "
            "the per-row statistic, kappa-hat and the sensitivity and power rows decide nothing",
            "held_out": "segment A only: every run file through run3_file (pinned files only, then s38's reader, unit "
            "paths through s38's segment_a_file); segment B is never listed or opened (R-P3-9)",
            "statistic": {
                "deciding": "T_W",
                "T_W": {
                    "definition": "median over the (ghost, window) keys of |sigma-bar^2_51,W / sigma-bar^2_21,W - 1|, "
                    "sigma-bar^2_K,W the mean over the window's grid points of the K realizations' total-variance "
                    "oracle (eval.oracle_cal.window_oracle); windows aligned to onset + 2 s on the 20 ms grid; the 21 "
                    "the first 21 of the 51 (the main noise-70 cell's own truth tables)",
                    "sources": {
                        "window_oracle": "src/gnssaudit/eval/oracle_cal.py:153-167 (the mean of the finite var_cyc2 of "
                        "the row's channel over its window, keyed by grid time)",
                        "windows": "src/gnssaudit/eval/ghost_scoring.py:123-125 window_of, floor((t - t0) / W + 1e-9); "
                        "t0 = onset + settle (score_windows, line 282)",
                        "ghost_oracle": "src/gnssaudit/eval/oracle_cal.py:149-150 (snap_to_grid, then oracle_moments)",
                    },
                    "windows": {
                        w: {k: f_law[w][k] for k in ("windows_per_ghost", "points_per_window", "last_window_points")}
                        for w in f_law
                    },  # fmt: skip
                },
                "per_row": {
                    "definition": "median over the scored (epoch, ghost) rows of |sigma^2_oracle,51 / sigma^2_oracle,21 "
                    "- 1| (truth.oracle.k_convergence); a diagnostic",
                    "sources": {
                        "variance": "src/gnssaudit/truth/oracle.py:72 v.var(ddof=1); mean :71",
                        "median": "src/gnssaudit/truth/oracle.py:88 k_convergence",
                    },
                },
                "kappa_hat": {
                    "definition": "sum over complete rows of k4 / sum of (k2^2 - k4 / n)(n - 1) / (n + 1), k2 and k4 "
                    "Fisher's k-statistics of the n = 51 realizations' errors at one grid point (kurtosis_hat)",
                    "why_not_the_standardised_form": "each row standardised by its own mean and SD has Gaussian mean "
                    "-6 / (K + 1) (ddof 0), and with that added back it still understates a non-Gaussian kappa "
                    "(nulls.*.kappa_standardised_debiased against nulls.*.kappa_hat)",
                },
                "sigma2_oracle": "total variance across realizations (decision 6), per 20 ms grid point, about the "
                "realizations' mean there",
            },
            "rows": {
                "from_s": SCORE_FROM_S,
                "to_s": LAST_GRID_S,
                "per_ghost": N_EPOCHS,
                "ghosts": N_GHOSTS,
                "n_rows": n_rows,
                "layout": "inputs.e2_v3",
            },  # fmt: skip
            "inputs": {
                "run3": {"run_id": RUN3_ID, "run_dir": str(RUN3_DIR), "pins": PINS},
                "s30": {"path": str(S30_JSON.relative_to(REPO)), "sha256": S30_SHA256, "kurtosis": kurt_s30},
                "e2_v3": layout,
            },
            "design": {
                "k_large": K_LARGE,
                "k_small": K_SMALL,
                "windows_s": list(WINDOWS_S),
                "reps": REPS,
                "sens_reps": SENS_REPS,
                "seed": SEED,
                "rng": "replication i: default_rng(SeedSequence(seed, spawn_key=(i,))); Gaussian innovations first",
                "columns": names,
                "loop": {
                    "bn_configured_hz": LOOP_BN_HZ,
                    "t_s": T_S,
                    "kappa": 0.5,
                    "output": "phase",
                    "bn_eff_hz": default_loop().bn_eff_hz(),
                },  # fmt: skip
                "acf_source": "loop model: ACF of H_phi's impulse response at lags of 20 records",
                "acf_head": [float(v) for v in base.acf[: ACF_REPORTED + 1]],
                "embed_size": embed_size(N_EPOCHS),
                "generator": "circulant embedding x = irfft(rfft(eps) sqrt(lambda))[:n]; kurtosis by gamma scale "
                "mixture (positive) innovations, pre-divided by the filter's sum c^4 / (sum c^2)^2; realization scale "
                "uniform on [1 - w, 1 + w] on SD or variance, one per realization (both ghosts, every epoch)",
                "boot": BOOT,
                "boot_seed": BOOT_SEED,
            },
            "checks": {
                "project": check,
                "iid_per_row_asymptotic_law": {
                    **law,
                    "simulated_median": float(np.median(iid_row)),
                    "simulated_sd": float(iid_row.std(ddof=1)),
                    "z_median": z_med,
                    "z_sd": z_sd,
                    "stop_if_abs_z_above": 4,
                },  # fmt: skip
                "iid_per_row_exact_law": {
                    **exact,
                    "simulated_p99": p99(iid_row),
                    "ks_p": ks_exact,
                    "stop_if_ks_p_below": LAW_P_MIN,
                },  # fmt: skip
                "iid_T_W_f_law": {**f_law, "stop_if_ks_p_below": LAW_P_MIN},
            },
            "run3_noise70": measured,
            "bars": {
                "deciding": "T_W: bars.T_W[W].value for E4's W (R-P3-5 as ruled 5 Nov 2026); bars.per_row is a "
                "diagnostic",
                "T_W": bars_tw,
                "per_row": per_row_bar,
            },
            "nulls": nulls,
            "power": {
                "note": "the alternatives only: share of replications above each bar (with its binomial SE) when a "
                "realization-level SD factor, uniform on [1 - w, 1 + w] (or on the variance) and shared by both ghosts "
                "and every epoch, scales each realization, the effect a too-small K exposes when realizations differ. "
                "It is the power against that one alternative; no other way in which K = 21 is too small was simulated",
                "rows": scale_rows,
            },
            "sensitivity": {
                "note": "not power: the size of each bar (share of replications above it, with its binomial SE) "
                "under the null's definition (independent, identically distributed realizations) when the errors "
                "depart from the base in one respect (ACF, tails); iid and correlated are the nulls themselves. The "
                "study treats these departures as a nuisance for the bar's calibration; a slow component that differs "
                "between realizations is also a realization-level variance component, like the power rows' scale, "
                "which meets the null's definition too",
                "rows": sensitivity_rows,
            },
            "acf_tolerance": acf_block,
            "iid_vs_correlated": {
                **iid_vs_cor,
                "paired": "common random numbers: the same innovations, filtered or "
                "not; bootstrap SE over replications, paired",
            },  # fmt: skip
            "assumptions_for_task7": assumptions(bar_values, per_row_bar["value"], acf_block),
            "run_time_s": round(time.time() - t0, 1),
        },
    )


if __name__ == "__main__":
    main()
