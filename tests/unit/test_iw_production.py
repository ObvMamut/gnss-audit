"""The production in-phase witness (uq.iw.iw_windows_multi): exact moments, configuration, the causal variant,
flags, and the model classes. The Monte Carlo properties are in tests/property/test_iw_production_mc.py."""

import warnings

import numpy as np
import pyarrow as pa
import pytest
from scipy import signal

from gnssaudit.io.schemas import OBS_EPOCH_SAT, PREDICTION, build, validate
from gnssaudit.uq import iw
from gnssaudit.uq.baselines import B0, B5, Flag, IWModel, b5_sigma_rad, prediction_table
from gnssaudit.uq.loop import CarrierLoop
from review import s37_iw_default_loop as s37
from tests.unit.iw_synth import T, random_bits, series, thermal

LOOP = CarrierLoop.gnsssdr(35.0, T)
N = 2000


# ------------------------------------------------------------------------------------------------ exact moments
def _gam(a: np.ndarray, b: np.ndarray, tau: int) -> float:
    return float(sum(a[k] * b[k + tau] for k in range(a.size) if 0 <= k + tau < b.size))


def test_window_cross_moments_match_the_quadratic_forms() -> None:
    """Brute force: Sigma_xy(i, j) = sum_a hx_a hy_(a+j-i), E[s^2] = tr(Q Sigma) / n, Cov = 2 tr(Q Sxy Q Syx) / n^2;
    and a Monte Carlo of the covariance of two window variances."""
    rng = np.random.default_rng(0)
    hx, hy, n = rng.standard_normal(7), rng.standard_normal(5), 40
    lag = np.arange(n)[None, :] - np.arange(n)[:, None]
    sxy = np.vectorize(lambda t: _gam(hx, hy, int(t)))(lag)
    sxx = np.vectorize(lambda t: _gam(hx, hx, int(t)))(lag)
    syy = np.vectorize(lambda t: _gam(hy, hy, int(t)))(lag)
    q = np.eye(n) - 1.0 / n
    want = (np.trace(q @ sxx) / n, np.trace(q @ syy) / n, 2 * np.trace(q @ sxy @ q @ sxy.T) / n**2)
    assert iw.window_cross_moments(hx, hy, n) == pytest.approx(want, rel=1e-10)
    ex, _, var = iw.window_cross_moments(hx, hx, n)
    # autocov_white_through's FFT is circular over 2^ceil(log2(2 len h)): pad h so that n lags do not wrap
    factor, nu = iw.window_variance_moments(iw.autocov_white_through(np.r_[hx, np.zeros(2 * n)], n), n)
    assert ex == pytest.approx(factor * float(hx @ hx), rel=1e-12) and 2 * ex**2 / var == pytest.approx(nu, rel=1e-10)
    w = rng.standard_normal((200_000, n + 10))
    x = np.asarray(signal.lfilter(hx, 1.0, w, axis=1), dtype=np.float64)[:, 10:].var(axis=1)
    y = np.asarray(signal.lfilter(hy, 1.0, w, axis=1), dtype=np.float64)[:, 10:].var(axis=1)
    prod = (x - x.mean()) * (y - y.mean())
    assert abs(prod.mean() - want[2]) < 4 * prod.std() / np.sqrt(prod.size)


def test_block_average_term_is_s37s() -> None:
    for block, ratio in (("trapezoid", -0.02187), ("continuous", -0.00284)):
        ours = iw.block_average_term(LOOP, s37.inband_psd(LOOP), block=block)  # type: ignore[arg-type]
        ref = s37.block_average_term(LOOP, s37.inband_psd(LOOP), block=block)  # type: ignore[arg-type]
        assert ours == pytest.approx(ref, rel=1e-12)
        assert ours["ratio"] == pytest.approx(ratio, abs=5e-5)


def test_window_constants_at_the_default_loop() -> None:
    """s37 q1: nu 190.58 and factor 0.99169 at W = 2 s; the gate's nu 530.8 at f_G = 4 B_n,eff."""
    k = iw.window_constants(LOOP, N, 4.0)
    assert (k.nu, k.factor, k.nu_g) == pytest.approx((190.582, 0.991690, 530.81), rel=2e-4)
    assert k.fg_hz == pytest.approx(4 * 30.256, rel=1e-4)
    assert 0 < k.kappa < 2 / np.sqrt(k.nu * k.nu_g)  # Cauchy-Schwarz on Cov(V_W, V_s)


def test_satterthwaite_without_the_dynamics_term_is_the_noise_nu() -> None:
    assert iw.satterthwaite_nu(2.0, 0.0, 0.0, 190.0, 530.0, 0.01) == pytest.approx(190.0)
    v, a, b, nw, ng, kap = 1.0, 3.5, 3.0, 190.0, 530.0, 0.002
    var = 2 * v**2 / nw + 2 * (a**2 + b**2) / ng - 2 * kap * v * b
    assert iw.satterthwaite_nu(v, a, b, nw, ng, kap) == pytest.approx(2 * (v + a - b) ** 2 / var)


def test_loo_median_against_brute_force() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((7, 400))
    x[rng.random(x.shape) < 0.2] = np.nan
    x[:, 0] = np.nan  # nobody
    x[1:, 1] = np.nan  # only channel 0: the others' median is its value, its own is NaN
    x[2:, 2] = np.nan  # two channels
    got = iw.loo_median(x)
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        want = np.stack([np.nanmedian(np.delete(x, i, axis=0), axis=0) for i in range(7)])
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=0, atol=1e-15)


# ------------------------------------------------------------------------------------------------ configuration
def white_channels(rng: np.random.Generator, n_ch: int, k: int, *, cn0: float = 45.0, bits: bool = True,
                   offset_s: float = 0.0, lock: float | None = None) -> dict[int, iw.BlockSeries]:  # fmt: skip
    """Channels with white thermal witness and discriminator noise, 50 bit/s data and a code error, records offset by
    offset_s x channel."""
    out = {}
    for c in range(n_ch):
        m, q = thermal(rng, k, cn0)
        d = LOOP.filter(q, "disc")
        fields = {"code_err_chips": rng.normal(0, 0.05, k)}
        if lock is not None:
            fields["lock_test"] = np.full(k, lock)
        b = random_bits(rng, k, int(rng.integers(20))) if bits else None
        out[c] = series(m, d, channel=c, t0=c * offset_s, bits=b, fields=fields)
    return out


def test_configuration() -> None:
    cfg = iw.IWConfig()
    assert (cfg.window_s, cfg.dyn, cfg.gate_z, cfg.fg_mult, cfg.amp, cfg.common_mode, cfg.causal) == (
        2.0, "gate", 5.0, 4.0, "off", "off", False)  # fmt: skip
    chans = white_channels(np.random.default_rng(2), 1, 8000)
    with pytest.raises(ValueError, match="harness"):
        iw.iw_windows_multi(chans, [2.0], LOOP, iw.IWConfig(window=2000))
    with pytest.raises(ValueError, match="window"):
        iw.iw_windows(np.ones(4000), np.zeros(4000), LOOP, iw.IWConfig())
    for bad in ({"dyn": "gated"}, {"amp": "el_asym"}, {"common_mode": "self"}, {"window_s": 0.0}):
        with pytest.raises(ValueError):
            iw.IWConfig(**bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grid"):
        iw.iw_windows_multi(chans, [2.0, 4.5], LOOP, iw.IWConfig())
    with pytest.raises(ValueError, match="C/A"):
        iw.iw_windows_multi({0: iw.BlockSeries(**{**chans[0].__dict__, "signal": "5Q"})}, [2.0], LOOP, iw.IWConfig())


def test_the_production_form_equals_the_harness_on_one_channel() -> None:
    """With the steps the harness has (normalisation, both shadow filters, the gate at 4 B_n,eff), on windows that are
    the harness's blocks, the production noise term, D and its SE are the harness's (review/ s08, s12, s37 ran it)."""
    rng = np.random.default_rng(3)
    k = 40 * N
    m, q = thermal(rng, k, 45.0)
    band = signal.butter(2, [0.06, 0.1], btype="band", output="sos")  # 30 to 50 Hz phase dynamics
    theta = np.asarray(signal.sosfilt(band, rng.standard_normal(k)))
    theta *= 0.05 / theta.std()
    d = LOOP.filter(theta + q, "disc")
    a = 0.02 * np.asarray(signal.lfilter([0.01], [1, -0.99], rng.standard_normal(k)))  # an amplitude process
    s = series((1 + a) * (1 + m) - 1, d)
    tab = iw.iw_windows_multi({0: s}, 2.0 * np.arange(40), LOOP, iw.IWConfig(dyn="gate", warmup_s=0.0))
    ref = iw.iw_windows((1 + a) * (1 + m), d, LOOP, iw.IWConfig(window=N, gate_z=5.0))
    for col, want in (("noise", ref.noise), ("dyn_raw", ref.dyn_raw), ("se", ref.dyn_se)):
        assert tab.column(col).to_numpy() == pytest.approx(want, rel=1e-9), col
    assert tab.column("gate").to_pylist() == ref.gate.tolist()
    assert np.all(tab.column("nu").to_numpy()[~ref.gate] == iw.window_constants(LOOP, N, 4.0).nu)
    assert tab.column("n").to_pylist() == [N] * 40


CAUSAL_COLS = ("noise", "dyn_raw", "se", "var", "nu", "scale_cyc", "disc_var", "cm_beta", "cm_share", "amp_share",
               "p10_q95_cyc", "p10_q99_cyc", "flags", "gate")  # fmt: skip


def replaced_after(chans: dict[int, iw.BlockSeries], late: dict[int, iw.BlockSeries], t_star: float) -> dict:
    """Every record at or after t* (each channel's own times) from `late`: prompt, code error and lock statistic."""
    out = {}
    for c, s in chans.items():
        keep = s.t < t_star
        out[c] = iw.BlockSeries(
            **{**s.__dict__, "prompt": np.where(keep, s.prompt, late[c].prompt),
               "fields": {n: np.where(keep, v, late[c].fields[n]) for n, v in s.fields.items()}})  # fmt: skip
    return out


@pytest.mark.parametrize("offset_s", [0.00031, 0.00097])
@pytest.mark.parametrize("t_star", [12.0, 12.0005, 11.9995])
def test_the_causal_variant_uses_only_the_past(offset_s: float, t_star: float) -> None:
    """Replace every record at or after t* (on a window boundary, or half a record either side of it; prompt, code
    error and lock statistic) by other data: the causal estimate of every target starting at or before t* is unchanged
    to the bit in every column, with every step on and both dynamics modes; the next target's changes."""
    rng = np.random.default_rng(4)
    k = 30_000
    chans = white_channels(rng, 4, k, offset_s=offset_s, lock=0.9)
    mixed = replaced_after(chans, white_channels(rng, 4, k, offset_s=offset_s, lock=0.2), t_star)
    targets = 2.0 + 2.0 * np.arange(13)
    for dyn in ("pospart", "gate"):
        cfg = iw.IWConfig(dyn=dyn, amp="code_err", common_mode="loo", causal=True)  # type: ignore[arg-type]
        a = iw.iw_windows_multi(chans, targets, LOOP, cfg)
        b = iw.iw_windows_multi(mixed, targets, LOOP, cfg)
        start = a.column("t_start_s").to_numpy()
        past = start <= t_star + 1e-12
        for col in CAUSAL_COLS:
            x, y = a.column(col).to_numpy(), b.column(col).to_numpy()
            assert np.array_equal(x[past], y[past], equal_nan=True), (dyn, col)
        nxt = (start > t_star) & (start - 2.0 <= t_star)
        assert not np.array_equal(a.column("noise").to_numpy()[nxt], b.column("noise").to_numpy()[nxt])


def test_the_look_ahead_form_reads_its_own_window() -> None:
    rng = np.random.default_rng(4)
    chans = white_channels(rng, 4, 30_000, offset_s=0.00031)
    mixed = replaced_after(chans, white_channels(rng, 4, 30_000, offset_s=0.00031), 13.3)
    targets = 2.0 + 2.0 * np.arange(13)
    cfg = iw.IWConfig(dyn="pospart", amp="code_err", common_mode="loo")
    a, b = (iw.iw_windows_multi(x, targets, LOOP, cfg) for x in (chans, mixed))
    start = a.column("t_start_s").to_numpy()
    holding = (start <= 13.3) & (13.3 < start + 2.0)
    assert not np.array_equal(a.column("noise").to_numpy()[holding], b.column("noise").to_numpy()[holding])
    causal_tab = iw.iw_windows_multi(chans, targets, LOOP, iw.IWConfig(causal=True))
    assert causal_tab.column("est_start_s").to_numpy() == pytest.approx(np.tile(targets - 2.0, 4))


def test_a_causal_data_channel_starting_at_its_first_target_is_flagged() -> None:
    """A data channel whose records start at the first causal target has no record to fit its bit edge on: every window
    is BITWIPE (wiped as dataless on phase 0, sigma^2 would be up to 22 times too large). With 0.5 s of records before
    the first target the edge is found and the windows equal, to rounding, those wiped with the true bits."""
    rng = np.random.default_rng(8)
    k = 14_000
    cfg = iw.IWConfig(causal=True, warmup_s=0.0, dyn="off")
    for edge in (2, 5, 10, 15):
        m, q = thermal(rng, k, 45.0)
        bits = random_bits(rng, k, edge)
        whole = series(m, LOOP.filter(q, "disc"), bits=bits)
        idx = np.flatnonzero(whole.t >= 2.0)

        def tail(s: iw.BlockSeries, prompt: np.ndarray, idx: np.ndarray = idx) -> iw.BlockSeries:
            return iw.BlockSeries(**{**s.__dict__, **{f: getattr(s, f)[idx] for f in ("sample_count", "t", "rec")},
                                     "prompt": prompt[idx]})  # fmt: skip

        late = tail(whole, whole.prompt)
        flags = iw.iw_windows_multi({0: late}, 2.0 + 2.0 * np.arange(5), LOOP, cfg).column("flags").to_numpy()
        assert np.all(flags & Flag.BITWIPE), edge
        tg = 2.5 + 2.0 * np.arange(1, 5)  # the edge is fitted on [2.0, 2.5)
        got = iw.iw_windows_multi({0: late}, tg, LOOP, cfg)
        ref = iw.iw_windows_multi({0: tail(whole, whole.prompt * bits)}, tg, LOOP, cfg)  # wiped with the truth
        assert got.column("flags").to_pylist() == [0] * 4, edge
        assert got.column("noise").to_numpy() == pytest.approx(ref.column("noise").to_numpy(), rel=1e-12)


def test_the_nu_policies_of_the_positive_part_and_the_gate() -> None:
    """The positive part's sigma^2 = V_W + max(D, 0) always carries D's sampling variance, so its nu is the
    Satterthwaite combination in every window, about 24.5 where D <= 0 on white noise at W = 2 s and f_G = 4 B_n,eff;
    the gate's is nu_W where it does not fire and the combination where it does."""
    rng = np.random.default_rng(9)
    chans = white_channels(rng, 3, 60_000)
    targets = 2.0 + 2.0 * np.arange(28)
    k = iw.window_constants(LOOP, N, 4.0)
    pos = iw.iw_windows_multi(chans, targets, LOOP, iw.IWConfig(dyn="pospart"))
    raw, se, noise = (pos.column(c).to_numpy() for c in ("dyn_raw", "se", "noise"))
    sumsq = se**2 * k.nu_g / 2  # V_d^2 + V_s^2 from the SE
    vd = 0.5 * (raw + np.sqrt(2 * sumsq - raw**2))
    want = iw.satterthwaite_nu(noise, vd, vd - raw, k.nu, k.nu_g, k.kappa, total=noise + np.maximum(raw, 0))
    nu = pos.column("nu").to_numpy()
    assert nu == pytest.approx(want, rel=1e-9)
    neg = raw <= 0
    assert 0.2 < neg.mean() < 0.8 and np.all(nu[neg] < 40) and np.median(nu[neg]) == pytest.approx(24.5, rel=0.1)
    gate = iw.iw_windows_multi(chans, targets, LOOP, iw.IWConfig(dyn="gate", gate_z=1.0))
    fired = gate.column("gate").to_numpy()
    assert 0 < fired.sum() < fired.size
    g_nu = gate.column("nu").to_numpy()
    assert np.all(g_nu[~fired] == k.nu)
    assert g_nu[fired] == pytest.approx(want[fired], rel=1e-9)


def test_flags_and_missing_windows() -> None:
    rng = np.random.default_rng(5)
    k = 12_000
    base = white_channels(rng, 1, k)[0]
    short = iw.BlockSeries(**{**base.__dict__, **{f: getattr(base, f)[:7_000] for f in ("sample_count", "t", "rec",
                                                                                         "prompt")},
                              "fields": {n: v[:7_000] for n, v in base.fields.items()}})  # fmt: skip
    targets = 2.0 * np.arange(6)
    tab = iw.iw_windows_multi({0: short}, targets, LOOP, iw.IWConfig())
    flags = tab.column("flags").to_numpy()
    missing = (flags & Flag.MISSING_INPUT) > 0
    # [0, 2) holds the 0.5 s warm-up, [6, 8) has 1 000 records, [8, 12) none
    assert missing.tolist() == [True, False, False, True, True, True]
    assert np.isnan(tab.column("scale_cyc").to_numpy()[missing]).all()
    assert tab.column("valid").to_pylist() == (~missing).tolist()
    # ASSUMPTION: a lock statistic below 0.7, and sigma above 15 degrees (a strong in-band phase tone in d)
    low_lock = white_channels(rng, 1, k, lock=0.5)
    f = iw.iw_windows_multi(low_lock, targets[1:4], LOOP, iw.IWConfig()).column("flags").to_numpy()
    assert np.all(f & Flag.ASSUMPTION)
    m, q = thermal(rng, k, 45.0)
    d = LOOP.filter(q + 0.6 * np.sin(2 * np.pi * 50 * T * np.arange(k)), "disc")
    big = iw.iw_windows_multi({0: series(m, d)}, targets[1:4], LOOP, iw.IWConfig())
    assert np.all(big.column("scale_cyc").to_numpy() > np.radians(15) / (2 * np.pi))
    assert np.all(big.column("flags").to_numpy() & Flag.ASSUMPTION)
    # BITWIPE: two bit-edge phases (a channel whose bit sync moved)
    b = np.r_[random_bits(rng, k // 2, 3), random_bits(rng, k // 2, 13)]
    amb = iw.iw_windows_multi({0: series(m, LOOP.filter(q, "disc"), bits=b)}, targets[1:4], LOOP, iw.IWConfig())
    assert np.all(amb.column("flags").to_numpy() & Flag.BITWIPE)
    ok = iw.iw_windows_multi(white_channels(rng, 1, k), targets[1:4], LOOP, iw.IWConfig())
    assert ok.column("flags").to_pylist() == [0, 0, 0]


def test_a_one_record_window_raises_no_warning() -> None:
    """The last record alone in its window (zero variance there) warns in no step; that window is MISSING_INPUT."""
    chans = white_channels(np.random.default_rng(10), 3, 4001)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for causal, targets in ((False, [0.0, 2.0, 4.0]), (True, [2.0, 4.0, 6.0])):  # [4, 6) holds one record
            cfg = iw.IWConfig(dyn="pospart", amp="code_err", common_mode="loo", causal=causal)
            flags = iw.iw_windows_multi(chans, targets, LOOP, cfg).column("flags").to_numpy()
            assert np.all(flags[2::3] & Flag.MISSING_INPUT) and not np.any(flags[1::3] & Flag.MISSING_INPUT), causal


def test_the_steps_report_what_they_removed() -> None:
    rng = np.random.default_rng(6)
    chans = white_channels(rng, 3, 12_000)
    off = iw.iw_windows_multi(chans, [2.0, 4.0], LOOP, iw.IWConfig(dyn="off"))
    for col in ("cm_beta", "cm_share", "amp_share", "dyn_raw", "se"):
        assert np.isnan(off.column(col).to_numpy()).all(), col
    assert off.column("dyn").to_pylist() == [0.0] * 6 and not any(off.column("gate").to_pylist())
    on = iw.iw_windows_multi(chans, [2.0, 4.0], LOOP, iw.IWConfig(amp="code_err", common_mode="loo"))
    for col in ("cm_share", "amp_share"):
        share = on.column(col).to_numpy()
        assert np.all((share > 0) & (share < 0.05)), col
    p10 = on.column("p10_q99_cyc").to_numpy()
    assert np.all(p10 > on.column("p10_q95_cyc").to_numpy())
    validate(on, iw.IW_WINDOWS)


def test_the_noise_term_alone_is_the_noise_column_with_its_nu() -> None:
    """With dyn 'off' sigma^2 is the noise column and nu the noise term's (window_constants), on the same windows and
    flags as the default configuration; scale_cyc = sqrt(sigma^2) / (2 pi) (rad to cycles)."""
    chans = white_channels(np.random.default_rng(6), 3, 12_000)
    off = iw.iw_windows_multi(chans, [2.0, 4.0], LOOP, iw.IWConfig(dyn="off"))
    ref = iw.iw_windows_multi(chans, [2.0, 4.0], LOOP, iw.IWConfig())

    def col(t: pa.Table, c: str) -> np.ndarray:
        return np.asarray(t.column(c).to_numpy(zero_copy_only=False), dtype=float)

    for c in ("noise", "n", "t_start_s", "channel"):
        assert np.array_equal(col(off, c), col(ref, c), equal_nan=True), c
    ok = np.isfinite(col(off, "noise"))
    assert ok.any() and np.array_equal(col(off, "var")[ok], col(off, "noise")[ok])
    assert np.allclose(col(off, "nu")[ok], iw.window_constants(LOOP, N, 4.0).nu)
    fin = np.isfinite(col(off, "scale_cyc"))
    assert fin.any() and np.allclose(col(off, "scale_cyc")[fin], np.sqrt(col(off, "noise")[fin]) / (2 * np.pi))


# ------------------------------------------------------------------------------------------------ models
def obs_rows(keys: list[tuple[int, float]]) -> pa.Table:
    n = len(keys)
    return build(
        OBS_EPOCH_SAT,
        {
            "source_id": ["s"] * n,
            "receiver_id": ["r"] * n,
            "t_gps_s": [t for _, t in keys],
            "sys": ["G"] * n,
            "prn": [p for p, _ in keys],
            "signal": ["1C"] * n,
            "pr_m": None,
            "cp_cyc": None,
            "dop_hz": None,
            "cn0_dbhz": None,
            "lock_time_s": None,
            "lli": None,
            "trk_stat": None,
            "cp_std_code": None,
            "cp_std_cyc": None,
            "censored": None,
            "pr_std_m": None,
            "elev_deg": None,
            "azim_deg": None,
            "valid": np.ones(n, dtype=bool),
        },  # fmt: skip
        n,
    )


def test_iw_model_and_b5_broadcast_each_window_to_its_records() -> None:
    rng = np.random.default_rng(7)
    chans = white_channels(rng, 2, 9_000)  # PRNs 1 and 2
    tab = iw.iw_windows_multi(chans, [0.0, 2.0, 4.0, 6.0], LOOP, iw.IWConfig(dyn="pospart"))
    obs = obs_rows([(1, 0.1), (1, 2.0), (1, 3.999), (2, 4.0), (2, 7.5), (2, 8.0), (3, 2.5)])
    pred = validate(IWModel(tab).predict(obs), PREDICTION)
    rows = tab.to_pylist()

    def window(prn: int, start: float) -> dict[str, object]:
        return next(r for r in rows if r["prn"] == prn and r["t_start_s"] == start)

    got = pred.to_pylist()
    for row, (prn, start) in zip(got[1:5], [(1, 2.0), (1, 2.0), (2, 4.0), (2, 6.0)], strict=True):
        w = window(prn, start)
        assert row["scale_cyc"] == pytest.approx(w["scale_cyc"]) and row["nu"] == pytest.approx(w["nu"], rel=1e-6)
        assert row["flags"] == w["flags"] and row["valid"]
    for row in (got[0], got[5], got[6]):  # the warm-up window, after the last window, another satellite
        assert row["scale_cyc"] is None and not row["valid"] and row["flags"] & Flag.MISSING_INPUT and row["nu"] == 0
    assert pred.column("model_id")[0].as_py() == "IW"
    b5 = B5(tab, bn_eff_hz=LOOP.bn_eff_hz(), t_s=T).predict(obs).to_pylist()
    w = window(1, 2.0)
    assert b5[1]["scale_cyc"] == pytest.approx(b5_sigma_rad(np.array([w["disc_var"]]), LOOP.bn_eff_hz(), T)[0]
                                               / (2 * np.pi))  # fmt: skip
    assert b5[1]["nu"] == 0 and b5[0]["scale_cyc"] is None and b5[0]["flags"] == Flag.MISSING_INPUT


def test_prediction_table_nu_defaults_to_the_gaussian() -> None:
    obs = obs_rows([(1, 0.0), (2, 1.0)])
    base = prediction_table(obs, "X", "1", np.array([0.1, 0.2]), np.zeros(2, dtype=np.uint32))
    assert base.column("nu").to_pylist() == [0.0, 0.0]
    t = prediction_table(obs, "X", "1", np.array([0.1, 0.2]), np.zeros(2, dtype=np.uint32), nu=np.array([5.0, 190.5]))
    assert t.column("nu").to_pylist() == [5.0, 190.5]
    assert t.drop_columns(["nu"]).equals(base.drop_columns(["nu"]))
    elev = obs_rows([(1, 0.0)]).set_column(OBS_EPOCH_SAT.get_field_index("elev_deg"), "elev_deg",
                                           pa.array([45.0], pa.float32()))  # fmt: skip
    assert B0().predict(elev).column("nu").to_pylist() == [0.0]
