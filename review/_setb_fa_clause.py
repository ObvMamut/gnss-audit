"""H5a's false-alarm clause on set B.

The clause is a condition H5a needs, not a component, and enters no p-value. It counts IW's false alarms n_FA over the
N epoch pairs without a slip of the jammed units that R_FA reads, and tests them against H3.1's calibration band edge
rather than against exact calibration.

The alarm is `eval.raim`'s: the weighted residual square sum T is chi-square with d = n - 4 degrees of freedom under
H0, and the test alarms when T exceeds its upper 1 - alpha_FA quantile. With every predicted variance
low by k = exp(-0.157), the weighted least-squares solution is unchanged and the statistic is T / k, so, exactly and
whatever the geometry,

    rho(d) = P(chi2_d > k * chi2_d(1 - alpha)) / alpha.

Each epoch pair enters at its own d_e = n_e - 4 (n_e the satellites in its solution before any exclusion, the same for
every weighting). The null is "rate <= mean(rho(d_e)) * alpha", so lambda0 = alpha * sum_e rho(d_e) and
p = P(X >= n_FA), X ~ Poisson(lambda0); the clause holds if p > 0.025. The exact-calibration null, lambda = alpha * N,
is returned beside as `p_exact_null` and decides nothing. alpha = 1e-3 decides; 1e-2 is reported beside."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

IntArray = NDArray[np.int64]

BAND_EDGE = -0.157  # H3.1's lower band edge on log(sigma_hat^2 / sigma^2)
K_EDGE = math.exp(BAND_EDGE)
ALPHA_FA = 1e-3  # decides; 1e-2 is reported beside
P_FAIL = 0.025  # the clause fails at p <= P_FAIL


@dataclass(frozen=True)
class Clause:
    """The clause on one weighting's count: `p` against lambda0 decides, `p_exact_null` against alpha * N is beside."""

    n_fa: int
    n_pairs: int
    lambda0: float
    p: float
    holds: bool
    p_exact_null: float


def _alpha(alpha: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return alpha


def rho(d: int, alpha: float, k: float = K_EDGE) -> float:
    """P(chi2_d > k * chi2_d(1 - alpha)) / alpha: the false-alarm inflation of the d-dof test when every variance is low by k."""
    if d < 1:
        raise ValueError(f"d must be at least 1, got {d!r}")
    a = _alpha(alpha)
    return float(stats.chi2.sf(k * stats.chi2.isf(a, d), d) / a)


def _counts(d_e: IntArray) -> tuple[IntArray, IntArray]:
    arr = np.asarray(d_e)
    if arr.ndim != 1 or arr.size == 0 or not np.issubdtype(arr.dtype, np.integer) or int(arr.min()) < 1:
        raise ValueError("d_e must be a non-empty 1-D array of integers, each at least 1 (d = n - 4 with n > 4)")
    values, counts = np.unique(arr, return_counts=True)
    return values, counts


def lambda0(d_e: IntArray, alpha: float) -> float:
    """alpha * sum_e rho(d_e): the Poisson mean of the false alarms at H3.1's band edge, each pair at its own d."""
    values, counts = _counts(d_e)
    return float(alpha * sum(int(c) * rho(int(v), alpha) for v, c in zip(values, counts, strict=True)))


def clause(n_fa: int, d_e: IntArray, alpha: float = ALPHA_FA) -> Clause:
    """The exact one-sided Poisson test of n_FA against lambda0; it holds if p > 0.025."""
    if n_fa < 0:
        raise ValueError(f"n_fa must be non-negative, got {n_fa!r}")
    lam0 = lambda0(d_e, alpha)
    n = int(np.asarray(d_e).size)
    p = float(stats.poisson.sf(n_fa - 1, lam0))
    return Clause(
        n_fa=int(n_fa),
        n_pairs=n,
        lambda0=lam0,
        p=p,
        holds=p > P_FAIL,
        p_exact_null=float(stats.poisson.sf(n_fa - 1, alpha * n)),
    )
