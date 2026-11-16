"""Monte Carlo properties of the production in-phase witness: the long-run identity, nu, the dynamics gate, the
common-mode step and the amplitude covariate.

Every expected value below is derived before the run, in the test's docstring, and the bar is 2.5 Monte Carlo SE. The
loop is GNSS-SDR's default C/A loop with its own timing (kappa = 1/2, two transfers H_phi and H_d).
"""

import numpy as np
import pytest
from scipy import integrate, signal, stats

from gnssaudit.sim.correlator import TrackingConfig, thermal_noise, track
from gnssaudit.uq import iw, prompts
from gnssaudit.uq.loop import CarrierLoop
from review import s37_iw_default_loop as s37
from review.s08_gate_bias import bandpass
from tests.unit.iw_synth import T, dump_from_track, epl, gnsssdr_code_err, random_bits, series, thermal

pytestmark = pytest.mark.slow

LOOP = CarrierLoop.gnsssdr(35.0, T)
N = 2000
Z = 2.5
K45 = iw.window_constants(LOOP, N, 4.0)


def z_of(x: np.ndarray, target: float = 0.0) -> float:
    return float((np.mean(x) - target) / (np.std(x, ddof=1) / np.sqrt(x.size)))


def jackknife(values: np.ndarray, stat, groups: int = 50) -> float:  # noqa: ANN001
    parts = np.array_split(np.arange(values.size), groups)
    loo = np.array([stat(np.delete(values, p)) for p in parts])
    return float(np.sqrt((groups - 1) / groups * np.sum((loo - loo.mean()) ** 2)))


def windows(chan: iw.BlockSeries, cfg: iw.IWConfig, n_win: int) -> dict[str, np.ndarray]:
    """One channel's windows 1 .. n_win - 1 (window 0 holds the warm-up)."""
    tab = iw.iw_windows_multi({0: chan}, 2.0 * np.arange(1, n_win), LOOP, cfg)
    assert not np.any(tab.column("flags").to_numpy() & iw.Flag.MISSING_INPUT)
    return {c: tab.column(c).to_numpy() for c in tab.column_names if c not in ("sys", "signal")}


# ------------------------------------------------------------------------------------------------ the long-run identity
def tracked_channels(seed: int, *, cn0_dbhz: float | None, dyn_x: float, r: int = 200, k: int = 24_000,
                     skip: int = 4_000) -> list[dict[str, float]]:  # fmt: skip
    """track() (Costas, kappa = 1/2) on r channels with 50 bit/s data: block-start phase theta_k (s08's in-band
    dynamics at 1.5 B_n,eff, scaled to dyn_x times the thermal error variance; trapezoid block average), thermal noise
    at cn0_dbhz (None: none). Each channel goes through GNSS-SDR's dump layout, block_series and wipe_bits; m~ is the
    wiped in-phase prompt over its long-run mean, minus 1. Per channel (rad^2, after skip): the long-run identity
    Var(d) - Var(H_d m~) + Var(H_phi m~), Var(d), the truth Var(e) with e = phi - theta_k, Var(H_phi m~), Var(m~), and
    beta_pred = (beta / Var(e_dyn)) x the realised Var(e_dyn) (trapezoid A, `iw.block_average_term`)."""
    rng = np.random.default_rng(seed)
    two_pi = 2 * np.pi
    sig2 = 0.0 if cn0_dbhz is None else 0.5 / (10 ** (cn0_dbhz / 10) * T)
    ratio = iw.block_average_term(LOOP, s37.inband_psd(LOOP), block="trapezoid")["ratio"]
    theta = np.zeros((r, k + 1))
    dyn_var = np.zeros(r)
    if dyn_x > 0:
        th_ref = (0.5 / (10**4.5 * T) if cn0_dbhz is None else sig2) * LOOP.noise_gain()  # a thermal error variance
        for i in range(r):
            x = bandpass(rng, k + 1, 1.5 * LOOP.bn_eff_hz(), 1.0)
            e_dyn = LOOP.filter(0.5 * (x[:-1] + x[1:])) - x[:-1]
            x *= np.sqrt(dyn_x * th_ref / np.var(e_dyn[skip:])) / two_pi  # cycles
            theta[i] = x
            dyn_var[i] = np.var((two_pi * (LOOP.filter(0.5 * (x[:-1] + x[1:])) - x[:-1]))[skip:])
    eta = np.zeros((r, k), dtype=complex) if cn0_dbhz is None else thermal_noise(rng, (r, k), 10 ** (cn0_dbhz / 10), T)
    bits = np.stack([random_bits(rng, k, int(rng.integers(20))) for _ in range(r)])
    out = track(TrackingConfig(bn_hz=35.0, t_s=T, pilot=False), 0.5 * (theta[:, :-1] + theta[:, 1:]), eta, bits=bits)
    rows = []
    sl = slice(skip, None)
    for i in range(r):
        bs = prompts.block_series(dump_from_track(out, i))
        wiped = prompts.wipe_bits(bs.prompt, bs.rec).prompt
        mt = wiped.real / wiped.real[sl].mean() - 1.0
        d = np.arctan(bs.prompt.imag / bs.prompt.real)
        e = two_pi * (out.phi[i] - theta[i, :-1])
        h = LOOP.filter(mt)
        rows.append({"est": float(np.var(d[sl]) - np.var(LOOP.filter(mt, "disc")[sl]) + np.var(h[sl])),
                     "var_d": float(np.var(d[sl])), "truth": float(np.var(e[sl])), "noise": float(np.var(h[sl])),
                     "var_m": float(np.var(mt[sl])), "beta_pred": ratio * dyn_var[i]})  # fmt: skip
    return rows


def col(rows: list[dict[str, float]], name: str) -> np.ndarray:
    return np.array([r[name] for r in rows])


def test_corrected_identity_at_kappa_half_with_track() -> None:
    """P2' with the block-average term: Var(d) - Var(H_d m) + Var(H_phi m) = Var(e) + beta, on track()'s nonlinear
    Costas loop at 70 dB-Hz, where its second-order term is below 0.01 % of Var(e) (next test). White noise (beta = 0);
    white noise plus in-band dynamics at 20x the thermal error variance, where beta = -2.19 % x 20/21 of Var(e) and the
    per-channel spread gives an SE near 0.3 %, so the uncorrected form must fail; dynamics alone (eta = 0: the estimate
    is Var(d)), where the uncorrected deviation is beta to many SE."""
    white = tracked_channels(1, cn0_dbhz=70.0, dyn_x=0.0)
    assert abs(z_of(col(white, "est") - col(white, "truth"))) <= Z
    mixed = tracked_channels(2, cn0_dbhz=70.0, dyn_x=20.0)
    d_corr = col(mixed, "est") - col(mixed, "beta_pred") - col(mixed, "truth")
    assert abs(z_of(d_corr)) <= Z
    assert z_of(col(mixed, "est") - col(mixed, "truth")) < -Z
    dyn = tracked_channels(3, cn0_dbhz=None, dyn_x=20.0)
    assert abs(z_of(col(dyn, "var_d") - col(dyn, "beta_pred") - col(dyn, "truth"))) <= Z
    assert z_of(col(dyn, "var_d") - col(dyn, "truth")) < -20


def test_the_discriminator_second_order_term_at_45_dbhz() -> None:
    """atan(Q/I) = n - n m + O(sigma^3) at zero error (I = 1 + m, Q = n, sigma^2 = Var(m) per record): the term -n m
    is white, uncorrelated with n and of variance sigma^4, and enters d (so the equivalent input, and e) while m~ lacks
    it. For white noise: Var(e) = g_phi (sigma^2 + sigma^4), the noise term Var(H_phi m~) = g_phi sigma^2 = Var(e) /
    (1 + sigma^2) (B3's squaring loss, 1.6 % at 45 dB-Hz), and the long-run identity form exceeds Var(e) by
    (g_d - g_phi) sigma^4 (+26 % at 45 dB-Hz, g_d / g_phi = 17.7)."""
    rows = tracked_channels(4, cn0_dbhz=45.0, dyn_x=0.0)
    s4 = col(rows, "var_m") ** 2
    g_phi, g_d = LOOP.noise_gain(), LOOP.discriminator_gain()
    assert abs(z_of(col(rows, "est") - col(rows, "truth") - (g_d - g_phi) * s4)) <= Z
    assert abs(z_of(col(rows, "noise") * (1 + col(rows, "var_m")) - col(rows, "truth"))) <= Z
    assert z_of(col(rows, "noise") - col(rows, "truth")) < -Z  # the deficit is resolved, not noise


def test_the_second_order_term_shifts_the_dynamics_null() -> None:
    """The same term in the dynamics path: on track()'s Costas loop at 45 dB-Hz with no phase dynamics, Var_W(G d)
    holds the white -n m term that Var_W(G s) lacks, so E[D] = f_g Var(G H_d w) sigma^4 > 0 (0.2 SE of D) where the
    exactly linear null of test_gate_size_under_the_null has E[D] = 0: the gate fires above 1 - Phi(z_g) and the
    positive part adds more than its linear-null mean."""
    rng = np.random.default_rng(40)
    r, k = 60, 66_000
    eta = thermal_noise(rng, (r, k), 10**4.5, T)
    bits = np.stack([random_bits(rng, k, int(rng.integers(20))) for _ in range(r)])
    out = track(TrackingConfig(bn_hz=35.0, t_s=T, pilot=False), np.zeros((r, k)), eta, bits=bits)
    raw = []
    for i in range(r):
        bs = prompts.block_series(dump_from_track(out, i))
        tab = iw.iw_windows_multi({0: bs}, bs.t[0] + 2.0 * np.arange(1, 32), LOOP, iw.IWConfig(dyn="pospart"))
        raw.append(tab.column("dyn_raw").to_numpy())
    sig2 = 0.5 / (10**4.5 * T)
    assert abs(z_of(np.concatenate(raw), K45.factor_g * K45.g_var * sig2**2)) <= Z


# ------------------------------------------------------------------------------------------------ nu, the gate, P11
def null_channel(rng: np.random.Generator, k: int, cn0: float = 45.0, extra_phase: float = 0.0,
                 ar1_hz: float | None = None) -> tuple[iw.BlockSeries, float]:  # fmt: skip
    """Witness m and discriminator noise n white at cn0 (or plus an AR(1) part of 3x the thermal error variance);
    d = H_d (n + u) with u white of variance extra_phase x sigma^2 (a broadband phase process). Returns the series and
    sigma^2 (the thermal per-record variance)."""
    m, n = thermal(rng, k, cn0)
    sig2 = 0.5 / (10 ** (cn0 / 10) * T)
    if ar1_hz is not None:
        a = np.exp(-2 * np.pi * ar1_hz * T)
        ar = [np.asarray(signal.lfilter([np.sqrt(1 - a * a)], [1, -a], rng.standard_normal(k)), dtype=np.float64)
              for _ in range(2)]  # fmt: skip
        scale = np.sqrt(3.0 * sig2 * LOOP.noise_gain() / np.var(LOOP.filter(ar[0])[5000:]))
        m, n = m + scale * ar[0], n + scale * ar[1]
    u = np.sqrt(extra_phase * sig2) * rng.standard_normal(k)
    return series(m, LOOP.filter(n + u, "disc")), sig2


def test_ka_nu_at_35_hz_through_the_production_estimator() -> None:
    """At the default loop: E[noise] = g_phi sigma^2 (the exact factor corrects the mean removal; the normalisation's
    own projection is the same window mean) and nu_MC = 2 E^2 / Var = 190.58 (s37 q1)."""
    rng = np.random.default_rng(10)
    v = []
    for _ in range(8):
        s, sig2 = null_channel(rng, 751 * N)
        v.append(windows(s, iw.IWConfig(dyn="off"), 751)["noise"] / (LOOP.noise_gain() * sig2))
    x = np.concatenate(v)
    assert abs(z_of(x, 1.0)) <= Z

    def nu(a: np.ndarray) -> float:
        return float(2 * np.mean(a) ** 2 / np.var(a, ddof=1))

    assert abs(nu(x) - K45.nu) <= Z * jackknife(x, nu)


@pytest.fixture(scope="module")
def white_null() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    parts = [windows(null_channel(rng, 1001 * N)[0], iw.IWConfig(dyn="gate", gate_z=2.0), 1001) for _ in range(10)]
    return {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}


def test_gate_size_under_the_null(white_null: dict[str, np.ndarray]) -> None:
    """White circular null: D = Var_W(G d) - Var_W(G s) with independent, equally distributed terms, so D / SE is near
    N(0, 1) (nu_g = 531) and the gate fires at 1 - Phi(z_g): 2.28 % at z = 2, 0.135 % at z = 3 (binomial SE)."""
    raw, se = white_null["dyn_raw"], white_null["se"]
    assert np.array_equal(white_null["gate"], raw > 2.0 * se)
    for z in (2.0, 3.0):
        p0 = float(stats.norm.sf(z))
        rate = float(np.mean(raw > z * se))
        assert abs(rate - p0) <= Z * np.sqrt(p0 * (1 - p0) / raw.size), (z, rate, p0)


@pytest.mark.parametrize("corner_hz", [3.0, 0.3])
def test_gate_size_under_coloured_interference(corner_hz: float) -> None:
    """Circular AR(1) interference (3x the thermal error variance) and no phase process: at z_g = 5 the gate fires in
    at most the one-sided 95 % binomial bound of 1 - Phi(5) = 2.9e-7, which is 0 of 5 000 windows."""
    rng = np.random.default_rng(12 + int(10 * corner_hz))
    raw = []
    for _ in range(5):
        w = windows(null_channel(rng, 1001 * N, ar1_hz=corner_hz)[0], iw.IWConfig(dyn="gate", gate_z=5.0), 1001)
        raw.append(w["gate"])
    fired = int(np.sum(np.concatenate(raw)))
    bound = int(stats.binom.ppf(0.95, sum(r.size for r in raw), stats.norm.sf(5.0)))
    assert fired <= bound, (fired, bound)


def test_positive_part_null_mean(white_null: dict[str, np.ndarray]) -> None:
    """P11 under the null: V_d and V_s are iid, each sigma_g^2 chi^2_nu_g / nu_g (Satterthwaite) with sigma_g^2 =
    f_g Var(G H_d n), so E[D] = 0 and E[max(D, 0)] = E|V_d - V_s| / 2 = int F (1 - F) dx, about 0.80 sigma_g^2 /
    sqrt(nu_g)."""
    raw = white_null["dyn_raw"]
    sig2 = 0.5 / (10**4.5 * T)
    sg2 = K45.factor_g * K45.g_var * sig2
    nu = K45.nu_g

    def cdf(x: float) -> float:
        return float(stats.chi2.cdf(x * nu / sg2, nu))

    expect = integrate.quad(lambda x: cdf(x) * (1 - cdf(x)), 0, 3 * sg2, points=[sg2], limit=200)[0]
    assert abs(z_of(raw)) <= Z
    assert abs(z_of(np.maximum(raw, 0.0), expect)) <= Z
    assert np.mean(white_null["dyn"][white_null["gate"]]) > 0  # the gated term is only ever added when positive


def test_satterthwaite_combination() -> None:
    """With the dynamics term on and a broadband phase process u (variance 3 sigma^2) in d, D > 0 in every window and
    V_d is sigma_d^2 chi^2_nu_g / nu_g exactly in the white reading. Var(V_W + V_d - V_s) = 2 E_W^2 / nu_W +
    2 (E_d^2 + E_s^2) / nu_g - 2 kappa E_W E_s (V_d independent of the witness terms, kappa from the cross moments):
    the Monte Carlo variance and nu = 2 E^2 / Var within 2.5 jackknife SE of it."""
    rng = np.random.default_rng(13)
    parts = [windows(null_channel(rng, 801 * N, extra_phase=3.0)[0], iw.IWConfig(dyn="pospart"), 801)
             for _ in range(10)]  # fmt: skip
    noise, vd_minus_vs = (np.concatenate([p[c] for p in parts]) for c in ("noise", "dyn_raw"))
    assert np.all(vd_minus_vs > 0)
    total = noise + vd_minus_vs
    se = np.concatenate([p["se"] for p in parts])
    # the two G-filtered variances from D and its SE: SE^2 nu_g / 2 = V_d^2 + V_s^2
    sumsq = se**2 * K45.nu_g / 2
    vd = 0.5 * (vd_minus_vs + np.sqrt(2 * sumsq - vd_minus_vs**2))
    vs = vd - vd_minus_vs
    e_w, e_d, e_s = noise.mean(), vd.mean(), vs.mean()
    var_pred = 2 * e_w**2 / K45.nu + 2 * (e_d**2 + e_s**2) / K45.nu_g - 2 * K45.kappa * e_w * e_s
    assert abs(np.var(total, ddof=1) - var_pred) <= Z * jackknife(total, lambda a: float(np.var(a, ddof=1)))
    nu_pred = 2 * total.mean() ** 2 / var_pred
    assert abs(2 * total.mean() ** 2 / np.var(total, ddof=1) - nu_pred) <= Z * jackknife(
        total, lambda a: float(2 * np.mean(a) ** 2 / np.var(a, ddof=1)))  # fmt: skip
    nu_col = np.concatenate([p["nu"] for p in parts])
    assert np.allclose(nu_col, iw.satterthwaite_nu(noise, vd, vs, K45.nu, K45.nu_g, K45.kappa), rtol=1e-9)


def test_kappa_at_the_default_loop() -> None:
    """kappa = Cov(V_W, V_s) / (E V_W E V_s) of the windowed variances of H_phi w and G H_d w (white w; W = 2 s,
    f_G = 4 B_n,eff) from `window_cross_moments`, 0.00211, against a Monte Carlo of 10 000 independent windows within
    2.5 jackknife SE (about 6e-5), which also resolves kappa from 0."""
    rng = np.random.default_rng(14)
    vw, vs = [], []
    for _ in range(20):
        w = rng.standard_normal(500 * N + 20_000)
        h = LOOP.filter(w)[20_000:]
        gs = np.asarray(signal.sosfilt(K45.sos, LOOP.filter(w, "disc")), dtype=np.float64)[20_000:]
        vw.append(h.reshape(-1, N).var(axis=1))
        vs.append(gs.reshape(-1, N).var(axis=1))
    pair = np.stack([np.concatenate(vw), np.concatenate(vs)], axis=1)

    def kappa(x: np.ndarray) -> float:
        return float(np.cov(x[:, 0], x[:, 1])[0, 1] / (x[:, 0].mean() * x[:, 1].mean()))

    parts = np.array_split(np.arange(pair.shape[0]), 50)
    loo = np.array([kappa(np.delete(pair, p, axis=0)) for p in parts])
    se = float(np.sqrt(49 / 50 * np.sum((loo - loo.mean()) ** 2)))
    assert abs(kappa(pair) - K45.kappa) <= Z * se
    assert kappa(pair) > Z * se


# ------------------------------------------------------------------------------------------------ common mode
def cm_channels(rng: np.random.Generator, n_ch: int, k: int, a: np.ndarray | None) -> dict[int, iw.BlockSeries]:
    """n_ch white channels at 45 dB-Hz with data bits and records offset by 0.11 ms x channel; a (if given) an
    additive common-mode amplitude process in every channel's in-phase prompt, record for record."""
    out = {}
    for c in range(n_ch):
        m, q = thermal(rng, k, 45.0)
        mm = m if a is None else m + a
        out[c] = series(mm, LOOP.filter(q, "disc"), channel=c, t0=c * 1.1e-4,
                        bits=random_bits(rng, k, int(rng.integers(20))))  # fmt: skip
    return out


def multi(chans: dict[int, iw.BlockSeries], cfg: iw.IWConfig, n_win: int) -> dict[str, np.ndarray]:
    tab = iw.iw_windows_multi(chans, 2.0 * np.arange(1, n_win), LOOP, cfg)
    assert not np.any(tab.column("flags").to_numpy() & iw.Flag.MISSING_INPUT)
    return {c: tab.column(c).to_numpy() for c in ("noise", "cm_share", "cm_beta", "amp_share", "channel")}


def test_leave_one_out_common_mode_is_unbiased_without_a_common_mode() -> None:
    """Segment A's common grid has n = 8 channels. With no common mode the leave-one-out median is independent of the
    channel, so the fit removes one degree of freedom: E[cm_share] = 1 / N and the noise term changes by -1 / N
    (0.05 %; s37 q4: the self-included median would remove 9.33 %)."""
    rng = np.random.default_rng(20)
    chans = cm_channels(rng, 8, 301 * N, None)
    off = multi(chans, iw.IWConfig(dyn="off"), 301)
    loo = multi(chans, iw.IWConfig(dyn="off", common_mode="loo"), 301)
    assert abs(z_of(loo["noise"] / off["noise"] - 1, -1 / N)) <= Z
    assert abs(z_of(loo["cm_share"], 1 / N)) <= Z


def test_a_common_mode_amplitude_process_is_removed_as_the_regression_predicts() -> None:
    """An additive common-mode amplitude process a (AR(1), corner 3 Hz, RMS 10 %) in all 8 channels. Per window the
    leave-one-out median is a + mn, mn the median of 7 channels' noise (white, Var = Var(med_7) sigma^2, s37), so the
    fit is beta_w = A_w / (A_w + Var(mn)) with A_w = Var_W(a), and the noise term keeps (1 - beta_w)^2 Var_W(H_phi a)
    / f_W + beta_w^2 g_phi Var(mn) of excess over the channel's own witness (errors in variables). The Monte Carlo
    excess must equal it, and be under 15 % of the excess without the step (predicted 7 %)."""
    rng = np.random.default_rng(21)
    k, n_win = 301 * N, 301
    pole = np.exp(-2 * np.pi * 3.0 * T)
    a = np.asarray(signal.lfilter([1.0], [1, -pole], rng.standard_normal(k)), dtype=np.float64)
    a *= 0.10 / a.std()
    seed = int(rng.integers(1 << 31))
    clean = multi(cm_channels(np.random.default_rng(seed), 8, k, None), iw.IWConfig(dyn="off"), n_win)
    with_a = cm_channels(np.random.default_rng(seed), 8, k, a)  # the same thermal draws and bits, plus a
    off = multi(with_a, iw.IWConfig(dyn="off"), n_win)
    loo = multi(with_a, iw.IWConfig(dyn="off", common_mode="loo"), n_win)
    sig2 = 0.5 / (10**4.5 * T)
    v_mn = s37.median_variance(7) * sig2
    ab = a[N : n_win * N].reshape(-1, N)
    a_w = ab.var(axis=1)
    ha = LOOP.filter(a)[N : n_win * N].reshape(-1, N).var(axis=1) / K45.factor
    beta = a_w / (a_w + v_mn)
    pred = np.tile((1 - beta) ** 2 * ha + beta**2 * LOOP.noise_gain() * v_mn, 8)
    excess = loo["noise"] - clean["noise"]
    assert abs(z_of(excess - pred)) <= Z
    assert np.mean(excess) < 0.15 * np.mean(off["noise"] - clean["noise"])
    assert np.mean(loo["cm_beta"]) == pytest.approx(np.mean(beta), abs=0.02)


# ------------------------------------------------------------------------------------------------ amplitude covariate
def amp_channel(rng: np.random.Generator, k: int, *, independent: bool) -> iw.BlockSeries:
    """E, P, L at 45 dB-Hz with the triangle's noise correlations; code_err as GNSS-SDR computes it, from this draw's
    E and L, or (independent) from another draw's."""
    c = epl(rng, k, 45.0)
    src = epl(rng, k, 45.0) if independent else c
    ce = gnsssdr_code_err(src["E"], src["L"])
    p = c["P"]
    return series(p.real - 1.0, np.arctan(p.imag / p.real), fields={"code_err_chips": ce})


def test_the_regression_on_an_independent_covariate_leaves_the_witness_intact() -> None:
    """A covariate independent of the in-phase noise: the per-window regression removes only its fitted slope, a
    share 1 / N of the witness (0.05 %)."""
    rng = np.random.default_rng(30)
    off, on = [], []
    for _ in range(8):
        s = amp_channel(rng, 301 * N, independent=True)
        off.append(windows(s, iw.IWConfig(dyn="off"), 301)["noise"])
        on.append(windows(s, iw.IWConfig(dyn="off", amp="code_err"), 301))
    removed = 1 - np.concatenate([o["noise"] for o in on]) / np.concatenate(off)
    assert abs(z_of(removed, 1 / N)) <= Z
    assert abs(z_of(np.concatenate([o["amp_share"] for o in on]), 1 / N)) <= Z


def test_gnss_sdr_code_err_leaks_the_witness() -> None:
    """GNSS-SDR's code_err is (1 - spc)(|E| - |L|) / (|E| + |L|): |E| + |L| carries E_I + L_I, whose noise has
    covariance sigma^2 with the prompt's in-phase noise, so |code_err| is correlated with m~ (as el_asym is through
    |P|). With m~ and |code_err| white and correlated rho at lag 0 only, the regression removes rho^2 + (1 - rho^2) / N
    of the noise term, with rho measured on the same records, and that is material (rho^2 > 1 % at 45 dB-Hz; s37's real
    segment A ghosts at 43 dB-Hz measure 4.3 %)."""
    rng = np.random.default_rng(31)
    removed, rho2 = [], []
    for _ in range(8):
        s = amp_channel(rng, 301 * N, independent=False)
        off = windows(s, iw.IWConfig(dyn="off"), 301)["noise"]
        on = windows(s, iw.IWConfig(dyn="off", amp="code_err"), 301)["noise"]
        ce = s.field("code_err_chips")
        assert ce is not None
        sl = slice(N, 301 * N)
        r = np.corrcoef(np.abs(ce[sl]), s.prompt.real[sl])[0, 1]
        removed.append(1 - on / off)
        rho2.append(np.full(off.size, r * r))
    x, r2 = np.concatenate(removed), np.concatenate(rho2)
    assert np.mean(r2) > 0.01
    assert abs(z_of(x - (r2 + (1 - r2) / N))) <= Z
