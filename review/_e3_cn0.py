"""M2's two offline C/N0 estimates from the logged prompts.

M2 replaces the reported, smoothed moments C/N0 by (1) the same moments estimator without its smoother and (2) a
non-moments estimator, the narrowband/wideband power ratio. Both are computed offline from the prompts the patched
receiver logs at every integration; the receiver's own run is not changed.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from gnssaudit.sim.correlator import m2m4_cn0_dbhz

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def m2m4_unsmoothed_dbhz(prompts: ComplexArray, n: int, t_s: float) -> FloatArray:
    """GNSS-SDR's moments estimator on the last n prompts at every integration, as the receiver computes it before
    its smoother. NaN for the first n - 1 integrations."""
    p = np.asarray(prompts, dtype=np.complex128)
    if p.ndim != 1 or n < 2:
        raise ValueError("prompts must be one series and n at least 2")
    out = np.full(p.size, np.nan)
    if p.size >= n:
        out[n - 1 :] = m2m4_cn0_dbhz(sliding_window_view(p, n), t_s)
    return out


def nwpr_dbhz(prompts: ComplexArray, m: int, t_s: float, blocks: int = 50) -> FloatArray:
    """The narrowband/wideband power ratio estimate: per block of m prompts, NP = |sum P|^2 / sum |P|^2; with mu the
    mean of NP over `blocks` blocks, C/N0 = (mu - 1) / (m - mu) / T. One value per `blocks` blocks (1 s at m = 20,
    T = 1 ms); NaN where mu leaves (1, m). The m prompts of a block must share one data bit, so the caller aligns
    the series to the bit edges, or wipes the bits first."""
    p = np.asarray(prompts, dtype=np.complex128)
    if p.ndim != 1 or m < 2 or blocks < 1:
        raise ValueError("prompts must be one series, m at least 2 and blocks at least 1")
    n = p.size // (m * blocks)
    b = p[: n * m * blocks].reshape(n, blocks, m)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = (np.abs(b.sum(axis=2)) ** 2 / (np.abs(b) ** 2).sum(axis=2)).mean(axis=1)
        snr = np.where((mu > 1.0) & (mu < m), (mu - 1.0) / (m - mu), np.nan)
        return 10 * np.log10(snr / t_s)
