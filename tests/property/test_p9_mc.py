"""Monte Carlo check of P9, the differenced in-phase witness (uq.p9), through the production path: s03 part B's check
at one AR(1) corner with W = 5 s and Delta = 1 s, and one cell at W = Delta = 1 s.

Model (s03 part B's). The witness m and the quadrature disturbance q are independent draws of one AR(1) process of SD
0.05 rad and corner f_c, so they share a law (circularity). The error is e = H_phi q, so

    Var(delta e) = 0.05^2 (1/pi) int_0^pi |H_phi|^2 S(w) 2 (1 - cos w Delta) dw,

with S the unit AR(1) spectrum (1 - a^2) / |1 - a e^-jw|^2, a = exp(-2 pi f_c T); the exact quadratic form b' R b of
the increment's weights b on the AR(1) covariance R agrees with it within 1e-6. The prompts A (1 + m)(1 + j tan d),
d = H_d q, go through IW's steps inside `p9.p9_windows`.

Control variate. P9 is noisy at a slow corner (relative SD 0.49 per 5 s window at 0.1 Hz, s03), so the ratio is read
as 1 + mean(P9_W - c_W) / Var(delta e), with c_W the mean of (H_phi m (t + Delta) - H_phi m (t))^2 over the same pairs,
from the same m without the normalisation. E[c_W] = Var(delta e) exactly, because m and q share a law, so the ratio
estimates E[P9] / Var(delta e) without the noise P9 and c_W share.
"""

import numpy as np
import pytest
from scipy import signal

from gnssaudit.uq import iw, p9
from gnssaudit.uq.loop import CarrierLoop
from tests.unit.iw_synth import T, series

pytestmark = pytest.mark.slow

LOOP = CarrierLoop.gnsssdr(35.0, T)
SIG = 0.05  # rad, s03 part B's disturbance SD


def ar1(rng: np.random.Generator, k: int, fc: float) -> np.ndarray:
    """A stationary unit-variance AR(1) of corner fc (s03's filter, started from its stationary law)."""
    a = float(np.exp(-2 * np.pi * fc * T))
    x0 = a * rng.standard_normal()
    return np.asarray(signal.lfilter([np.sqrt(1 - a * a)], [1, -a], rng.standard_normal(k), zi=[x0])[0])


def var_delta_e(fc: float, lag: int) -> tuple[float, float]:
    """Var(e(t + lag) - e(t)) for e = H_phi (SIG x unit AR(1)): (the spectral integral, the exact quadratic form)."""
    a = float(np.exp(-2 * np.pi * fc * T))
    w = np.concatenate([np.geomspace(1e-9, 1e-3, 400_000), np.linspace(1e-3, np.pi, 2_000_001)[1:]])
    s = (1 - a * a) / np.abs(1 - a * np.exp(-1j * w)) ** 2
    h2 = np.abs(LOOP.freq_response(w)) ** 2
    spectral = SIG**2 * float(np.trapezoid(h2 * s * 2 * (1 - np.cos(w * lag)), w) / np.pi)
    g = LOOP.impulse_response(8_000)  # below 1e-12 of its peak after 5 250 records
    b = np.r_[g, np.zeros(lag)] - np.r_[np.zeros(lag), g]  # weights of h(t + lag) - h(t) on m(t + lag - i)
    fwd = signal.lfilter([1.0], [1.0, -a], b)
    bwd = signal.lfilter([1.0], [1.0, -a], b[::-1])[::-1]
    return spectral, SIG**2 * float(b @ (fwd + bwd - b))


def corner_run(seed: int, fc: float, w_s: float, n_ch: int, n_win: int, lag_s: float = 1.0) -> dict[str, float]:
    """n_ch independent channels of n_win scored windows of W = w_s, each after a first window holding the warm-up.
    Returns the control-variate ratio and its SE (batches of 5 consecutive windows), the plain ratio mean(P9) /
    Var(delta e) and its SE, and the truth."""
    rng = np.random.default_rng(seed)
    n, lag = round(w_s / T), round(lag_s / T)
    k = (n_win + 1) * n + lag
    truth = var_delta_e(fc, lag)[1]
    cfg = iw.IWConfig(window_s=w_s, dyn="off")
    targets = w_s * np.arange(1, n_win + 1)
    diff, plain = [], []
    for _ in range(n_ch):
        m, q = SIG * ar1(rng, k, fc), SIG * ar1(rng, k, fc)
        s = series(m, LOOP.filter(q, "disc"))
        tab = p9.p9_windows({0: s}, targets, LOOP, cfg, lag_s=lag_s)
        assert not np.any(tab.column("flags").to_numpy() & iw.Flag.MISSING_INPUT)
        assert tab.column("n_pairs").to_numpy().tolist() == [n] * n_win
        h_raw = LOOP.filter(m)  # the same m, not normalised: E of its squared increment is Var(delta e)
        i = np.arange(n, (n_win + 1) * n)  # one record per t, on one arc; window j + 1 holds records (j + 1) n ..
        c = np.bincount(i // n - 1, (h_raw[i + lag] - h_raw[i]) ** 2) / n
        got = tab.column("p9_rad2").to_numpy()
        diff.append((got - c) / truth)
        plain.append(got / truth)

    def mean_se(x: list[np.ndarray]) -> tuple[float, float]:
        batches = np.stack(x).reshape(n_ch, n_win // 5, 5).mean(axis=2).ravel()
        return float(batches.mean()), float(np.std(batches, ddof=1) / np.sqrt(batches.size))

    d_mean, d_se = mean_se(diff)
    p_mean, p_se = mean_se(plain)
    return {"ratio": 1.0 + d_mean, "se": d_se, "plain": p_mean, "plain_se": p_se, "truth": truth}


def test_the_truth_is_the_spectral_integral() -> None:
    spectral, exact = var_delta_e(0.1, 1_000)
    assert spectral == pytest.approx(exact, rel=1e-6)


# (seed, corner f_c in Hz, W in s, channels, windows); one seed per cell, fixed before it ran.
#
# W = 5 s, f_c = 0.1 Hz: both ends of a pair are under the normalisation of the window holding t, so to first order
# the window mean cancels in every difference and E[P9] / Var(delta e) = 1 (within 5e-6). The second-order term, the
# scale 1 / (1 + mbar_j)^2 with mbar_j correlated with the increment, is positive, about 3 Var(mbar_j) (1 + 2 rho^2)
# for a Gaussian m: +0.0035 at this corner at SD 0.05 (at most +0.008 over the corners and W of 1, 2 and 5 s). The
# corner, 0.1 Hz at GNSS-SDR's default loop, is one of s03's slow corners, at which the naive 2 sigma^2 leaves the
# band (1.142 in s03).
#
# W = Delta = 1 s, f_c = 0.3 Hz: every pair's second end lies in the next window. With both ends under window j's
# normalisation E[P9] / Var(delta e) is 1.0058 with the second-order term; with each end under its own window's
# normalisation it would be 0.567, so this cell, unlike the 5 s one (1.018 under that reading), tells the two apart.
CORNERS = {"w_5_s_corner_0p1_hz": (20261111, 0.1, 5.0, 8, 100), "w_1_s_corner_0p3_hz": (20261112, 0.3, 1.0, 2, 250)}


@pytest.mark.parametrize("cell", CORNERS.values(), ids=CORNERS.keys())
def test_p9_predicts_var_delta_e_within_0_97_1_07(cell: tuple[int, float, float, int, int]) -> None:
    """Delta = 1 s. The bar is the band itself with the SE at most 0.0075, so that each end lies at least 4 SE from
    any expectation from 1.000 to 1.040 (error rate below 1e-4)."""
    r = corner_run(*cell)
    assert r["se"] <= 0.0075, r
    assert 0.97 <= r["ratio"] <= 1.07, r
