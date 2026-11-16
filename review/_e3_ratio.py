"""E3's mismatch ratio and ridge readings.

Where each realization has its own thermal error, r = sigma_oracle^2 / sigma_th^2(reported C/N0, B_n,eff, T). Per cell
and receiver configuration:
  - sigma_oracle^2 is the variance of the ghost-truth error across realizations at each analysis epoch, over pairs
    of distinct realizations (`_setb_oracle.weighted_var`, ddof 1 at unit counts),
    averaged over the epochs that hold at least two realizations;
  - sigma_th^2 is B3's thermal variance (`uq.baselines.b3_sigma_rad`) at each record's reported C/N0, with the
    configuration's own B_n,eff and T, averaged over the same realizations' records.
The ridge height is the 95th percentile of log10 r over the grid (numpy's linear method) and the ridge's existence
is read on the maximum. An intervention's effect is the ratio of heights, after over before.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gnssaudit.uq.baselines import b3_sigma_rad
from review._setb_oracle import weighted_var

FloatArray = NDArray[np.float64]


def log10_r(err_rad: ArrayLike, cn0_rep_dbhz: ArrayLike, bn_eff_hz: float, t_s: float,
            counts: ArrayLike | None = None) -> FloatArray:  # fmt: skip
    """log10 r of one (cell, configuration). err_rad and cn0_rep_dbhz are K realizations x T analysis epochs, NaN
    where a realization holds no valid record. counts None reads every realization once; integer counts of shape
    (K,) or (B, K) are a bootstrap's frequency weights, giving one value or B. NaN where no epoch holds two drawn
    realizations."""
    e = np.asarray(err_rad, dtype=np.float64)
    cn0 = np.asarray(cn0_rep_dbhz, dtype=np.float64)
    if e.ndim != 2 or cn0.shape != e.shape:
        raise ValueError(f"errors and C/N0 must be the same K x T matrices, got {e.shape} and {cn0.shape}")
    c = np.ones(e.shape[0], dtype=np.int64) if counts is None else np.asarray(counts)
    held = np.isfinite(e) & np.isfinite(cn0)
    var = np.atleast_2d(weighted_var(np.where(held, e, np.nan), c))  # B x T
    th2 = np.where(held, b3_sigma_rad(np.where(held, cn0, 1.0), bn_eff_hz, t_s) ** 2, 0.0)
    cf = np.atleast_2d(c).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        fin = np.isfinite(var)  # the epochs that hold at least two drawn realizations
        oracle = np.where(fin, var, 0.0).sum(axis=1) / fin.sum(axis=1)
        thermal = (cf @ th2.sum(axis=1)) / (cf @ held.sum(axis=1))
        out = np.log10(oracle / thermal)
    return out[0] if c.ndim == 1 else out


def ridge_height(log10_rs: Sequence[float] | FloatArray) -> float:
    """The 95th percentile of log10 r over the grid's cells."""
    return float(np.percentile(np.asarray(log10_rs, dtype=np.float64), 95, method="linear"))


def ridge_max(log10_rs: Sequence[float] | FloatArray) -> float:
    """The grid's maximum of log10 r, which H2's support clause reads."""
    return float(np.max(np.asarray(log10_rs, dtype=np.float64)))


def ratio(after: float, before: float) -> float:
    """An intervention's effect: the ridge height after it over the height before."""
    return float(np.float64(after) / np.float64(before))
