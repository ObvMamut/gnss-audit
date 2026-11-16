"""Oracle-referenced calibration and the identifiable fraction.

Per window, sigma-hat^2 (one realization's prediction; for IW the window's constant scale squared) is set against
sigma^2_oracle, the window's mean of the ensemble variance of the realizations' errors on the 20 ms grid.
- A calibrated estimator with nu degrees of freedom has sigma-hat^2 = sigma^2 chi^2_nu / nu, so l = log(sigma-hat^2 /
  sigma^2_oracle) has mean psi(nu/2) - log(nu/2) (the Jensen offset, negative) and noise variance psi'(nu/2).
- bias = mean l - Jensen offset; positive means conservative.
- slope: errors-in-variables regression of log sigma^2_oracle on log sigma-hat^2, the regressor's known noise variance
  removed from its variance (OLS is attenuated by it); ideal 1.
- phi = sum (sigma-hat^2_jam - sigma-hat^2_clean) / sum (sigma^2_oracle - sigma^2_oracle,clean). Each realization
  draws its own thermal noise, so the oracle is the total variance and the clean twins' oracle is required.
- phi / phi_pred against the cell's predicted phi (review/s37_iw_default_loop.py): its interval should contain 1.

Every function takes optional integer frequency weights, so a bootstrap replicate is the same rows repeated.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pyarrow as pa
from numpy.typing import ArrayLike, NDArray
from scipy import special

from gnssaudit.eval.ghost_scoring import GRID_S, RECORD_S, WindowStats, snap_to_grid, window_of
from gnssaudit.io.schemas import ORACLE_MOMENTS, validate
from gnssaudit.truth.oracle import oracle_moments

FloatArray = NDArray[np.float64]


def log_chi2_moments(nu: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Mean psi(nu/2) - log(nu/2) and variance psi'(nu/2) of log(chi^2_nu / nu)."""
    h = np.asarray(nu, dtype=np.float64) / 2
    return special.digamma(h) - np.log(h), special.polygamma(1, h)


def _weights(n: int, weights: ArrayLike | None) -> NDArray[np.int64]:
    if weights is None:
        return np.ones(n, dtype=np.int64)
    w = np.asarray(weights)
    if w.shape != (n,) or not np.issubdtype(w.dtype, np.integer):
        raise ValueError(f"weights must be {n} integer frequencies")
    return w.astype(np.int64)


def _wmean(x: FloatArray, w: NDArray[np.int64]) -> float:
    return float(np.sum(w * x) / np.sum(w))


def jensen_offset(nu: ArrayLike, weights: ArrayLike | None = None) -> float:
    """E log(chi^2_nu / nu) = psi(nu/2) - log(nu/2), averaged over windows when nu varies (Satterthwaite nu)."""
    mean, _ = log_chi2_moments(np.atleast_1d(np.asarray(nu, dtype=np.float64)))
    return _wmean(mean, _weights(mean.size, weights))


def _log_pairs(
    sigma2_hat: ArrayLike, sigma2_oracle: ArrayLike, nu: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    x = np.log(np.asarray(sigma2_hat, dtype=np.float64))
    y = np.log(np.asarray(sigma2_oracle, dtype=np.float64))
    v = np.broadcast_to(np.asarray(nu, dtype=np.float64), x.shape)
    if x.shape != y.shape:
        raise ValueError("sigma2_hat and sigma2_oracle need one value per window")
    return x, y, v


def eiv_slope(
    sigma2_hat: ArrayLike, sigma2_oracle: ArrayLike, nu: ArrayLike, weights: ArrayLike | None = None
) -> float:
    """Slope of log sigma^2_oracle on log sigma-hat^2 with the regressor's noise variance psi'(nu/2) removed:
    cov(x, y) / (var(x) - mean psi'(nu/2)), sample (co)variances with ddof 1 (s09's form). NaN when the noise accounts
    for all of var(x): the windows then carry no spread of the true variance to regress on."""
    x, y, v = _log_pairs(sigma2_hat, sigma2_oracle, nu)
    w = _weights(x.size, weights)
    c = np.cov(x, y, fweights=w)
    noise = _wmean(log_chi2_moments(v)[1], w)
    den = float(c[0, 0]) - noise
    return float(c[0, 1]) / den if den > 0 else float("nan")


def oracle_bias(
    sigma2_hat: ArrayLike, sigma2_oracle: ArrayLike, nu: ArrayLike, weights: ArrayLike | None = None
) -> float:
    """Mean log(sigma-hat^2 / sigma^2_oracle) minus the Jensen offset; positive means conservative."""
    x, y, v = _log_pairs(sigma2_hat, sigma2_oracle, nu)
    w = _weights(x.size, weights)
    return _wmean(x - y, w) - _wmean(log_chi2_moments(v)[0], w)


def identifiable_fraction(
    sigma2_hat_jam: ArrayLike,
    sigma2_hat_clean: ArrayLike,
    sigma2_oracle: ArrayLike,
    sigma2_oracle_clean: ArrayLike,
    weights: ArrayLike | None = None,
) -> float:
    """phi = sum (sigma-hat^2_jam - sigma-hat^2_clean) / sum (sigma^2_oracle - sigma^2_oracle,clean), one value per
    window in each of the four inputs (the oracle is the total variance, so the clean twins' oracle is required;
    nothing is broadcast)."""
    inputs = (sigma2_hat_jam, sigma2_hat_clean, sigma2_oracle, sigma2_oracle_clean)
    jam, clean, orc, orc_clean = (np.asarray(a, dtype=np.float64) for a in inputs)
    if len({a.shape for a in (jam, clean, orc, orc_clean)}) != 1 or jam.ndim != 1:
        raise ValueError("phi needs one value per window in each of its four inputs")
    w = _weights(jam.size, weights)
    return float(np.sum(w * (jam - clean)) / np.sum(w * (orc - orc_clean)))


def phi_ratio(
    sigma2_hat_jam: ArrayLike,
    sigma2_hat_clean: ArrayLike,
    sigma2_oracle: ArrayLike,
    phi_pred: float,
    *,
    sigma2_oracle_clean: ArrayLike,
    weights: ArrayLike | None = None,
) -> float:
    """phi / phi_pred, H3.3's endpoint for a disturbance slower than a window resolves (corner frequency below 2/W,
    W the window in s)."""
    return (
        identifiable_fraction(sigma2_hat_jam, sigma2_hat_clean, sigma2_oracle, sigma2_oracle_clean, weights) / phi_pred
    )


def ghost_oracle(
    truths: Sequence[pa.Table],
    slips: Sequence[pa.Table],
    *,
    config_id: str,
    form: Literal["conditional", "marginal"],
    grid_s: float = GRID_S,
    record_s: float = RECORD_S,
    slip_window_s: float = 1.0,
) -> pa.Table:
    """ORACLE_MOMENTS of the ghosts: each realization's ghost truth (TRUTH_EPOCH_SAT, any number of ghosts) on the
    20 ms grid (eval.ghost_scoring.snap_to_grid), then oracle_moments. Realizations with their own code phase have
    records fractions of a millisecond apart and share keys only there; a grid point a realization holds no record at
    lowers that key's n_valid, and no record of one realization stands in for another's."""
    snapped = [snap_to_grid(t, grid_s, record_s) for t in truths]
    return oracle_moments(snapped, slips, config_id=config_id, form=form, slip_window_s=slip_window_s)


def window_oracle(moments: pa.Table, stats: WindowStats) -> FloatArray:
    """sigma^2_oracle per row of `stats`: the mean of the finite oracle variances of the row's channel over its
    window, on the windows `stats` was scored with (t0, W). The oracle's keys are grid times (ghost_oracle), so a
    grid point on a window boundary counts in the window its grid time falls in, whatever a realization's code phase
    put its record on. NaN where the window has none."""
    moments = validate(moments, ORACLE_MOMENTS)
    var = moments.column("var_cyc2").to_numpy(zero_copy_only=False).astype(np.float64)
    win = window_of(moments.column("t_rx_s").to_numpy(), stats.t0_s, stats.window_s)
    acc: dict[tuple[str, int, str, int], list[float]] = {}
    keys = zip(*(moments.column(c).to_pylist() for c in ("sys", "prn", "signal")), win.tolist(), strict=True)
    for key, v in zip(keys, var, strict=True):
        if np.isfinite(v):
            acc.setdefault(key, []).append(float(v))
    rows = zip(stats.sys.tolist(), stats.prn.tolist(), stats.signal.tolist(), stats.window.tolist(), strict=True)
    return np.array([np.mean(acc[k]) if k in acc else np.nan for k in rows], dtype=np.float64)
