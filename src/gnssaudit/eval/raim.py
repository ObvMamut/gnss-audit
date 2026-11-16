"""TDCP-RAIM: the weighted least-squares residual test, with one FDE step.

Over an epoch pair (t, t + Delta) a satellite's measurement is y_s = -e_s^T dp + c ddt + deps_s (metres): e_s the unit
line of sight, dp the displacement, c ddt the clock increment. With weights R^-1, R = diag(r_s), the weighted residual
square sum T is chi-square under H0 with d = n - rank degrees of freedom, rank that of the weighted design matrix (dp,
plus the clock increment when a row has a clock term), and the test alarms when T > chi2_d(1 - alpha). Where the
matrix is rank-deficient dp is not fully identified, and dp_m is NaN. A ghost has no observables: it is a row with
zero line of sight and no clock term, its y its error increment from its own truth (the receiver clock cancels).

FDE excludes the row with the largest normalised residual u_i / sqrt(1 - h_ii) (u the whitened residual, h_ii the
leverage; N(0, 1) under H0, undefined at 1 - h_ii = 0) and re-tests once, only when that residual is separable: no
other row has residual correlation |P_ij| / sqrt(P_ii P_jj) = 1, P the residual projector. At d = 1 no row is; when
the real satellites alone keep one redundancy (5 of them at any ghost count: ghost rows are uncoupled), no real row
is. The alarm then stands without an exclusion or a re-test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

MIN_REDUNDANCY = 1e-9  # 1 - h_ii below this: the row has no redundancy and no normalised residual
EPS = float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class Rows:
    """One epoch pair's rows: y (m), the unit line of sight (n x 3, zero for a ghost), the clock term (1 for a real
    satellite, 0 for a ghost), the predicted variance of the row's increment (m^2) and a distinct id per row."""

    y_m: FloatArray
    los: FloatArray
    clock: FloatArray
    r_m2: FloatArray
    sat: IntArray


@dataclass(frozen=True)
class Test:
    """One test: t, d, alarm and dp_m are the fit on the rows tested. For the detection test that is every row, so d is
    the degrees of freedom before any exclusion and `alarm` the alarm the false-alarm and missed-detection rates read.
    After an alarm whose largest normalised residual is separable, `excluded` is the sat id FDE removed and `retest`
    the one re-test on the rows left, itself without exclusion; otherwise both are None."""

    __test__ = False  # a result, not a pytest test class

    t: float
    d: int
    alarm: bool
    excluded: int | None
    dp_m: FloatArray
    retest: Test | None = None


def _checked(rows: Rows) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, IntArray]:
    y = np.asarray(rows.y_m, dtype=np.float64)
    los = np.asarray(rows.los, dtype=np.float64)
    clock = np.asarray(rows.clock, dtype=np.float64)
    r = np.asarray(rows.r_m2, dtype=np.float64)
    sat = np.asarray(rows.sat)
    n = y.shape[0] if y.ndim == 1 else -1
    shapes = {"y_m": y.shape, "los": los.shape[:1], "clock": clock.shape, "r_m2": r.shape, "sat": sat.shape}
    if n < 1 or any(s != (n,) for s in shapes.values()):
        raise ValueError(f"every field needs the same number of rows, at least one; got first dimensions {shapes}")
    if los.shape != (n, 3):
        raise ValueError(f"los must be n x 3, got {los.shape}")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(los)) and np.all(np.isfinite(r))):
        raise ValueError("y_m, los and r_m2 must be finite")
    if np.any(r <= 0.0):
        raise ValueError("every r_m2 must be positive")
    if not np.all((clock == 0.0) | (clock == 1.0)):
        raise ValueError("clock must be 1 (a real satellite) or 0 (a ghost)")
    if not np.issubdtype(sat.dtype, np.integer) or np.unique(sat).size != n:
        raise ValueError("sat must hold one distinct integer id per row")
    return y, los, clock, r, sat.astype(np.int64)


def _whitened(los: FloatArray, clock: FloatArray, r: FloatArray) -> FloatArray:
    """The design matrix [-los, clock] whitened by R^-1/2, its clock column only when some row has a clock term."""
    h = np.hstack([-los, clock[:, None]]) if np.any(clock) else -los
    return h / np.sqrt(r)[:, None]


def _fit(y: FloatArray, los: FloatArray, clock: FloatArray, r: FloatArray) -> tuple[float, int, FloatArray, FloatArray]:
    """T, d = n - rank, the displacement (NaN if not identified) and the normalised residuals (NaN if no redundancy)."""
    a, z = _whitened(los, clock, r), y / np.sqrt(r)
    u_a, s, vt = np.linalg.svd(a, full_matrices=False)
    rank = int(np.sum(s > s.max(initial=0.0) * max(a.shape) * np.finfo(np.float64).eps))
    d = y.size - rank
    if d < 1:
        raise ValueError(f"the test needs at least one degree of freedom: {y.size} rows and {rank} unknowns")
    basis = u_a[:, :rank]

    def solve(b: FloatArray) -> FloatArray:  # the minimum-norm least-squares solution of a x = b
        return vt[:rank].T @ ((basis.T @ b) / s[:rank])

    # y is metres of clock and displacement against millimetre residuals: one refinement step keeps T to about 1e-11
    x = solve(z)
    x = x + solve(z - a @ x)
    u = z - a @ x  # the whitened residual
    dp = x[:3] if rank == a.shape[1] else np.full(3, np.nan)
    redundancy = 1.0 - np.sum(basis**2, axis=1)  # 1 - h_ii, the residual projector's diagonal
    ok = redundancy > MIN_REDUNDANCY
    w = np.full(y.size, np.nan)
    w[ok] = u[ok] / np.sqrt(redundancy[ok])
    return float(u @ u), d, dp, w


def _separable(a: FloatArray, d: int, w: FloatArray, i: int) -> bool:
    """Whether no other row j with a normalised residual has |P_ij| / sqrt(P_ii P_jj) = 1 to rounding, P the residual
    projector of the whitened design matrix a. The correlation is the cosine of rows g_i and g_j of an orthonormal basis
    of the residual space, within an ulp of 1 at a tie (I - basis basis^T would leave it up to about 1e6 ulps off). The
    bar is 4 times that cosine's rounding bound: (d + 3) eps (Higham's gamma_d) plus half the square of the SVD's tilt
    of two parallel rows, n eps kappa (1/|g_i| + 1/|g_j|), kappa the condition number of a."""
    n = a.shape[0]
    rank = n - d
    u_full, s, _ = np.linalg.svd(a, full_matrices=True)
    g = u_full[:, rank:]
    norm = np.sqrt(np.sum(g**2, axis=1))
    others = np.isfinite(w) & (np.arange(n) != i)
    cos = np.abs(g[others] @ g[i]) / (norm[others] * norm[i])
    kappa = s[0] / s[rank - 1] if rank else 1.0
    tilt = n * EPS * kappa * (1.0 / norm[others] + 1.0 / norm[i])
    return bool(np.all(cos < 1.0 - 4.0 * ((d + 3) * EPS + tilt**2 / 2.0)))


def raim(rows: Rows, alpha: float) -> Test:
    """The test at false-alarm probability alpha on one epoch pair's rows, and FDE's one exclusion and re-test."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    y, los, clock, r, sat = _checked(rows)
    t, d, dp, w = _fit(y, los, clock, r)
    alarm = bool(t > stats.chi2.isf(alpha, d))
    if not alarm or d < 2:  # at d = 1 no row is separable, and an exclusion would leave no degree of freedom
        return Test(t=t, d=d, alarm=alarm, excluded=None, dp_m=dp)
    i = int(np.nanargmax(np.abs(w)))
    if not _separable(_whitened(los, clock, r), d, w, i):
        return Test(t=t, d=d, alarm=True, excluded=None, dp_m=dp)
    keep = np.arange(y.size) != i
    t2, d2, dp2, _ = _fit(y[keep], los[keep], clock[keep], r[keep])
    retest = Test(t=t2, d=d2, alarm=bool(t2 > stats.chi2.isf(alpha, d2)), excluded=None, dp_m=dp2)
    return Test(t=t, d=d, alarm=True, excluded=int(sat[i]), dp_m=dp, retest=retest)
