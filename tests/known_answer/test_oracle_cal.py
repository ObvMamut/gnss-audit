"""Oracle-referenced calibration: the errors-in-variables slope against s09, the log chi-square moments behind it, the
identifiable fraction against P5 at the default loop, and the ghosts' oracle per window."""

import json

import numpy as np
import pytest
from scipy import special

from gnssaudit.eval.bootstrap import Crossed, crossed_bootstrap
from gnssaudit.eval.ghost_scoring import score_windows
from gnssaudit.eval.oracle_cal import (
    eiv_slope,
    ghost_oracle,
    identifiable_fraction,
    jensen_offset,
    log_chi2_moments,
    oracle_bias,
    phi_ratio,
    window_oracle,
)
from gnssaudit.uq import iw
from gnssaudit.uq.loop import CarrierLoop
from review._common import RESULTS
from review.s02_window_and_p5 import ar1
from review.s37_iw_default_loop import ar1_psd, phi_pred
from tests.helpers import no_slips
from tests.unit.ghost_tables import pred_table, truth_table

T = 1e-3


# ------------------------------------------------------------------------------------------------ s09
def s09_conditional(period_s: float) -> tuple[np.ndarray, np.ndarray, float]:
    """s09's conditional rows, as review/s09_oracle_and_slope.py computes them: per W = 2 s window, IW's noise term
    (sigma-hat^2) on one realization and the mean over the window of the 51-member conditional oracle."""
    loop = CarrierLoop.gnsssdr(5.0, T)
    n_win, n, burn = 2000, 400_000, 10
    rng = np.random.default_rng(11)
    t = np.arange(n) * T
    tau_eval = rng.uniform(0, period_s)
    env = np.sqrt(1 + 0.9 * np.sin(2 * np.pi * (t + tau_eval) / period_s))
    m = env * rng.standard_normal(n)
    out = iw.iw_windows(1.0 + 0.01 * m, np.zeros(n), loop, iw.IWConfig(window=n_win, gated=False))
    sig_hat = out.noise[burn:] / 0.01**2
    _, nu = iw.noise_term_moments(loop, n_win)
    rng2 = np.random.default_rng(5)
    orc = np.stack([loop.filter(env * rng2.standard_normal(n)) for _ in range(51)]).var(axis=0, ddof=1)
    nb = sig_hat.size + burn
    return sig_hat, orc[: nb * n_win].reshape(nb, n_win).mean(axis=1)[burn:], float(nu)


@pytest.mark.parametrize(("period_s", "slope_2dp"), [(4.0, 1.02), (16.0, 0.99), (64.0, 1.03)])
def test_eiv_slope_reproduces_s09(period_s: float, slope_2dp: float) -> None:
    rows = json.loads((RESULTS / "s09_oracle_and_slope.json").read_text())["rows"]
    ref = next(r for r in rows if r["period_s"] == period_s)["conditional"]
    sig_hat, orc_w, nu = s09_conditional(period_s)
    slope = eiv_slope(sig_hat, orc_w, nu)
    assert slope == pytest.approx(ref["slope_errors_in_variables"], rel=1e-12)
    assert round(slope, 2) == slope_2dp  # s09's slopes to two decimals
    # the raw mean log-ratio is s09's; the bias removes the Jensen offset of a calibrated estimator
    raw = ref["bias_mean_log_ratio"]
    assert oracle_bias(sig_hat, orc_w, nu) == pytest.approx(raw - jensen_offset(nu), rel=1e-10)
    assert abs(oracle_bias(sig_hat, orc_w, nu)) < abs(raw)


def test_eiv_slope_is_undefined_without_signal_variance() -> None:
    x = np.full(50, 2.0)
    assert np.isnan(eiv_slope(x, x * np.linspace(0.9, 1.1, 50), 27.0))


# ------------------------------------------------------------------------------------------------ log chi-square
@pytest.mark.parametrize("nu", [10.9, 27.03, 190.58])
def test_log_chi2_moments_against_monte_carlo(nu: float) -> None:
    rng = np.random.default_rng(int(nu * 100))
    x = np.log(rng.chisquare(nu, 2_000_000) / nu)
    mean, var = log_chi2_moments(nu)
    assert mean == pytest.approx(x.mean(), abs=4 * x.std() / np.sqrt(x.size))
    assert var == pytest.approx(x.var(), rel=4 * np.sqrt(2 / x.size) * 1.5)  # log chi^2 is skewed: 1.5x the normal SE


def test_log_chi2_moments_at_the_default_loop_are_s37s() -> None:
    w2 = json.loads((RESULTS / "s37_iw_default_loop.json").read_text())["q1_constants"]["35Hz"]["windows"]["2.0"]
    mean, var = log_chi2_moments(w2["nu"])
    assert var == pytest.approx(w2["eiv_noise_var"], rel=1e-12)  # about 0.0106
    assert mean == pytest.approx(w2["jensen_offset"], rel=1e-12)  # about -0.0053
    assert jensen_offset(np.array([w2["nu"], w2["nu"]])) == pytest.approx(mean, rel=1e-12)
    assert special.polygamma(1, w2["nu"] / 2) == pytest.approx(var, rel=1e-12)


def test_frequency_weights_equal_repeated_rows() -> None:
    rng = np.random.default_rng(1)
    x = np.exp(rng.standard_normal(40))
    y = x * np.exp(0.1 * rng.standard_normal(40))
    nu = rng.uniform(20, 200, 40)
    w = rng.integers(0, 4, 40)
    rep = np.repeat(np.arange(40), w)
    assert eiv_slope(x, y, nu, weights=w) == pytest.approx(eiv_slope(x[rep], y[rep], nu[rep]), rel=1e-12)
    assert oracle_bias(x, y, nu, weights=w) == pytest.approx(oracle_bias(x[rep], y[rep], nu[rep]), rel=1e-12)
    c, yc = 0.5 * x, 0.2 * y
    assert identifiable_fraction(x, c, y, yc, weights=w) == pytest.approx(
        identifiable_fraction(x[rep], c[rep], y[rep], yc[rep]), rel=1e-12
    )


def test_phi_needs_the_clean_oracle_window_by_window() -> None:
    # the oracle is the total, so the clean oracle is required and is never broadcast from a scalar
    x = np.linspace(1.0, 2.0, 10)
    with pytest.raises(TypeError):
        identifiable_fraction(x, 0.5 * x, 2 * x)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        phi_ratio(x, 0.5 * x, 2 * x, 0.9)  # type: ignore[call-arg]
    for bad in (0.0, np.zeros(9), np.zeros((10, 1))):
        with pytest.raises(ValueError, match="four inputs"):
            identifiable_fraction(x, 0.5 * x, 2 * x, bad)
        with pytest.raises(ValueError, match="four inputs"):
            phi_ratio(x, 0.5 * x, 2 * x, 0.9, sigma2_oracle_clean=bad)
    assert identifiable_fraction(x, 0.5 * x, 2 * x, x) == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------------ phi against P5
def test_identifiable_fraction_against_p5_at_the_default_loop() -> None:
    """Each realization draws its own thermal noise, so the oracle measures the total variance and the clean twins'
    oracle (the thermal part) comes off the denominator, as their sigma-hat^2 comes off the numerator. Harness noise
    term, ungated; the additive AR(1) disturbance (1 Hz corner) has the thermal error variance (E2 run 3's share of
    about 1 at 65 dB-Hz); s37's phi_pred is 0.868. Criteria fixed before the run: phi / phi_pred within +-15 % and its
    crossed-bootstrap 95 % interval holds 1."""
    loop = CarrierLoop.gnsssdr(35.0, T)
    n_win, windows, burn, k = 2000, 100, 10, 10
    f = np.fft.fftfreq(1 << 20, T)
    h2 = np.abs(loop.freq_response(2 * np.pi * f * T)) ** 2
    gain_i = float(np.mean(h2 * ar1_psd(1.0)(f)))  # Var(H_phi iota) per unit input variance
    s_th = 0.05
    s_i = s_th * np.sqrt(loop.noise_gain() / gain_i)
    var_th, var_i = s_th**2 * loop.noise_gain(), s_i**2 * gain_i
    rng = np.random.default_rng(20261029)
    jam, clean, real = [], [], []
    n = (windows + burn) * n_win
    for r in range(k):
        m_th = s_th * rng.standard_normal(n)
        m_i = s_i * ar1(rng, n, 1.0)
        cfg = iw.IWConfig(window=n_win, gated=False)
        jam.append(iw.iw_windows(1.0 + m_th + m_i, np.zeros(n), loop, cfg).noise[burn:])
        clean.append(iw.iw_windows(1.0 + m_th, np.zeros(n), loop, cfg).noise[burn:])
        real.append(np.full(windows, r))
    sj, sc = np.concatenate(jam), np.concatenate(clean)
    total, thermal = np.full(sj.size, var_th + var_i), np.full(sj.size, var_th)
    pred = phi_pred(loop, ar1_psd(1.0), 2.0, bits=False)
    phi = identifiable_fraction(sj, sc, total, thermal)
    design = Crossed(realization=np.concatenate(real), window=np.tile(np.arange(windows), k), block_windows=1)
    ci = crossed_bootstrap(lambda w: phi_ratio(sj, sc, total, pred, sigma2_oracle_clean=thermal, weights=w), design,
                           n_boot=2000, seed=3)  # fmt: skip
    print(f"phi = {phi:.4f}, phi_pred = {pred:.4f}, ratio {ci.estimate:.4f} [{ci.lo:.4f}, {ci.hi:.4f}]")
    assert ci.estimate == pytest.approx(phi / pred)
    assert abs(ci.estimate - 1) <= 0.15
    assert ci.lo <= 1.0 <= ci.hi
    # the form with an interference-only oracle reads the total oracle as the disturbance and misses by far
    assert identifiable_fraction(sj, sc, total, np.zeros_like(total)) / pred < 0.6


# ------------------------------------------------------------------------------------------------ the ghosts' oracle


def test_ghost_oracle_per_window() -> None:
    """Three realizations whose records sit at different code phases share keys only on the 20 ms grid; the window's
    oracle is the mean over its grid points of the ensemble variance (ddof 1)."""
    rng = np.random.default_rng(2)
    offsets = (0.0002, 0.0007, 0.0004)
    truths, grid_e = [], []
    for off in offsets:
        t = off + 1e-3 * np.arange(8000)
        e = 0.01 * rng.standard_normal(t.size)
        truths.append(truth_table(t, e, prn=31))
        k = np.rint(t / 0.02)
        near = np.abs(t - k * 0.02) <= 0.0005
        grid_e.append(dict(zip(np.round(k[near] * 0.02, 6), e[near], strict=True)))
    moments = ghost_oracle(truths, [no_slips()] * 3, config_id="test", form="conditional")
    tg = moments.column("t_rx_s").to_numpy()
    np.testing.assert_allclose(tg, np.rint(tg / 0.02) * 0.02, atol=1e-12)
    t0 = truths[0].column("t_rx_s").to_numpy()
    stats = score_windows(pred_table(t0, np.full(t0.size, 0.01), 0.0, prn=31), truths[0], onset_s=1.0, settle_s=2.0,
                          window_s=2.0, realization=0)  # fmt: skip
    got = window_oracle(moments, stats)
    for row, j in enumerate(stats.window):
        keys = [g for g in grid_e[0] if 3.0 + 2.0 * j - 1e-9 <= g < 3.0 + 2.0 * (j + 1) - 1e-9]
        keys = [g for g in keys if all(g in d for d in grid_e)]
        expect = np.mean([np.var([d[g] for d in grid_e], ddof=1) for g in keys])
        assert got[row] == pytest.approx(expect, rel=1e-12)
