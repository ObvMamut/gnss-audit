"""P9, the differenced in-phase witness (uq.p9): both ends of a pair under the normalisation of the window holding t,
with IW's own per-window constants; the pairs and their windows, arc breaks, M, the gate beside, and the white-noise
closed form. The Monte Carlo check at an AR(1) corner is in tests/property/test_p9_mc.py."""

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from gnssaudit.uq import iw, p9
from gnssaudit.uq.baselines import Flag
from gnssaudit.uq.loop import CarrierLoop
from tests.unit.iw_synth import T, random_bits, series, thermal

LOOP = CarrierLoop.gnsssdr(35.0, T)


def channels(rng: np.random.Generator, n_ch: int, k: int, *, offset_s: float = 0.0, bits: bool = True,
             drop: dict[int, int] | None = None, tone: dict[int, tuple[float, float]] | None = None,
             common_sd: float = 0.0, ce_from_m: float = 0.0) -> dict[int, iw.BlockSeries]:  # fmt: skip
    """White thermal witness and discriminator at 45 dB-Hz, data bits, a code error and a lock statistic; records
    offset by offset_s x channel; `drop` = {channel: record} removes one record (a lost record: a new arc); `tone` =
    {channel: (t_lo, t_hi)} adds a 20 Hz phase tone of 0.3 rad on [t_lo, t_hi) to the discriminator's input, in-band
    dynamics the witness does not see (D about 0.028 rad^2, several times the gate's 5 SE). `common_sd` adds to every
    channel's witness one slow amplitude process of that SD (a 0.4 s moving average: work for the common mode), and
    `ce_from_m` adds that multiple of the witness to the code error (work for the amplitude covariate)."""
    out = {}
    common = np.zeros(k)
    if common_sd > 0:
        common = common_sd * np.convolve(rng.standard_normal(k + 399), np.ones(400) / 20.0, "valid")
    for c in range(n_ch):
        m, q = thermal(rng, k, 45.0)
        m = m + common
        fields = {"code_err_chips": rng.normal(0, 0.05, k) + ce_from_m * m, "lock_test": np.full(k, 0.9)}
        b = random_bits(rng, k, int(rng.integers(20))) if bits else None
        if tone is not None and c in tone:
            t = np.arange(k) * T
            q = q + np.where((t >= tone[c][0]) & (t < tone[c][1]), 0.3 * np.sin(2 * np.pi * 20.0 * t), 0.0)
        s = series(m, LOOP.filter(q, "disc"), channel=c, t0=c * offset_s, bits=b, fields=fields)
        if drop is not None and c in drop:
            keep = np.arange(k) != drop[c]
            s = iw.BlockSeries(**{**s.__dict__, **{f: getattr(s, f)[keep] for f in ("sample_count", "t", "rec",
                                                                                     "prompt")},
                                  "fields": {n: v[keep] for n, v in s.fields.items()}})  # fmt: skip
        out[c] = s
    return out


def brute_p9(
    chans: dict[int, iw.BlockSeries], c: int, t0: float, w_s: float, lag: int, *, loo: bool = False, amp: bool = False
) -> tuple[float, int]:
    """P9 of channel c's window [t0, t0 + W) rebuilt from the raw prompts of dataless channels (every sign kept, so
    the wiped in-phase prompt is Re P). Over the span, the records from M before the window's first to lag after its
    last, every record is under window j's constants:
      - step 2: m~ = Re P / A^_c - 1, A^_k the mean of channel k's Re P over its records in window j;
      - step 3 (`loo`): minus beta_j times the median, at the record's T-column, of the other channels' Re P / A^_k - 1
        (channels without a record in window j, or at that column, left out; 0 where none is left), beta_j the fit
        through the origin on window j's records;
      - step 3b (`amp`): minus coef_j (|code_err| - mean_j |code_err|), coef_j and the mean fitted on window j's
        records (a non-finite code error counts as the mean).
    h = H_phi m~ on each run of consecutive records from zero state; P9 the mean of (h(t + lag T) - h(t))^2 over the
    window's records whose partner, lag records later, is on their arc, by an explicit loop."""
    eps, mem = iw.EDGE_EPS_S, p9._memory(LOOP)

    def inside(s: iw.BlockSeries) -> np.ndarray:
        return np.flatnonzero((s.t >= t0 - eps) & (s.t < t0 + w_s - eps))

    def column(s: iw.BlockSeries) -> np.ndarray:  # the T-bin; channel offsets are below T
        return np.floor(s.t / T + 1e-6).astype(np.int64)

    a_hat = {k: float(np.mean(s.prompt.real[inside(s)])) if inside(s).size else float("nan") for k, s in chans.items()}
    s = chans[c]
    own = inside(s)
    if own.size == 0:
        return float("nan"), 0
    lo, hi = max(int(own[0]) - mem, 0), min(int(own[-1]) + lag, s.t.size - 1) + 1
    x = s.prompt.real[lo:hi] / a_hat[c] - 1.0
    inw = np.zeros(hi - lo, dtype=bool)
    inw[own - lo] = True
    if loo:
        want = column(s)[lo:hi]
        others = []
        for k, sk in chans.items():
            if k == c or not np.isfinite(a_hat[k]):
                continue
            ck = column(sk)
            pos = np.clip(np.searchsorted(ck, want), 0, ck.size - 1)
            others.append(np.where(ck[pos] == want, sk.prompt.real[pos] / a_hat[k] - 1.0, np.nan))
        med = np.zeros(hi - lo)
        if others:
            srt = np.sort(np.array(others), axis=0)  # NaN last
            cnt, r = np.isfinite(srt).sum(axis=0), np.arange(hi - lo)
            mid = 0.5 * (srt[np.maximum(cnt - 1, 0) // 2, r] + srt[np.minimum(cnt // 2, len(others) - 1), r])
            med = np.where(cnt > 0, mid, 0.0)
        den = float(np.sum(med[inw] ** 2))
        x = x - (float(np.sum(x[inw] * med[inw])) / den if den > 0 else 0.0) * med
    if amp:
        ce = np.abs(s.fields["code_err_chips"][lo:hi])
        ok = np.isfinite(ce)
        cc = np.where(ok, ce - float(np.mean(ce[inw & ok])), 0.0)
        den = float(np.sum(cc[inw] ** 2))
        x = x - (float(np.sum(x[inw] * cc[inw])) / den if den > 0 else 0.0) * cc
    cut = np.r_[0, np.flatnonzero(np.diff(s.rec[lo:hi]) != 1) + 1, x.size]
    h = np.concatenate([LOOP.filter(x[a:b], "phase") for a, b in zip(cut[:-1], cut[1:], strict=True)])
    total, n = 0.0, 0
    for i in own:
        j = i + lag
        if j < hi and s.rec[j] - s.rec[i] == lag:  # lag records later, none lost between
            total += float((h[j - lo] - h[i - lo]) ** 2)
            n += 1
    return (total / n if n else float("nan")), n


def col(tab: pa.Table, name: str) -> np.ndarray:
    return tab.column(name).to_numpy()


# ------------------------------------------------------------------------------------------------ IW's own constants
def test_the_window_holding_t_normalises_with_iws_own_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Window j's witness m~_j spans [t_j - M, t_j + W + Delta) under window j's own constants for every record: A^_j,
    the common-mode beta_j (the leave-one-out median with every channel under its window-j normalisation) and the
    amplitude covariate's fit. On window j's own records it is, bit for bit, the m~ IW's `_windows` reads; outside
    them it is not (IW applies another window's constants there). P9's gate and flags are IW's."""
    rng = np.random.default_rng(20261109)
    chans = channels(rng, 3, 13_000, offset_s=0.00031, drop={1: 6_400}, tone={0: (4.0, 6.0)})
    targets = 2.0 * np.arange(1, 6)
    cfg = iw.IWConfig(common_mode="loo", amp="code_err", dyn="gate", gate_z=5.0)
    captured: dict[int, np.ndarray] = {}
    real = iw._windows

    def record(ch: iw._Channel, *args: object) -> dict[str, object]:
        captured[ch.s.channel] = ch.mt.copy()
        return real(ch, *args)  # type: ignore[arg-type]

    with monkeypatch.context() as mp:
        mp.setattr(iw, "_windows", record)
        ref = iw.iw_windows_multi(chans, targets, LOOP, cfg)
    assert sorted(captured) == [0, 1, 2]
    prep = p9._prepared(chans, targets, LOOP, cfg, None)
    lag = 1_000
    for c in prep.out_keys:
        ch = prep.chans[c]
        for jg in np.rint((targets - targets[0]) / cfg.window_s).astype(np.int64):
            lo, hi, mt_j = p9._span_witness(prep, c, int(jg), lag)
            start, end = np.searchsorted(ch.win, [jg, jg + 1])
            assert lo == max(start - prep.mem, 0) and hi == min(end - 1 + lag, ch.mt.size - 1) + 1, (c, jg)
            assert np.array_equal(mt_j[start - lo : end - lo], captured[c][start:end]), (c, jg)
            assert not np.allclose(mt_j[end - lo :], captured[c][end:hi], rtol=0, atol=1e-6), (c, jg)
    tab = p9.p9_windows(chans, targets, LOOP, cfg)
    assert col(tab, "gate").tolist() == col(ref, "gate").tolist()
    assert col(tab, "gate").tolist() == [False, True] + [False] * 13  # the tone's window [4, 6) on channel 0 only
    assert col(tab, "flags").tolist() == col(ref, "flags").tolist()
    assert tab.schema == p9.P9_WINDOWS


@pytest.mark.parametrize("w_s", [1.0, 2.0])
def test_steps_3_and_3b_apply_window_js_constants_over_its_whole_span(w_s: float) -> None:
    """Over window j's whole span, not only its own records, the common mode subtracts beta_j times the median of the
    other channels, each under its own window-j constant, and the amplitude covariate subtracts window j's fit: P9 and
    its pair counts equal `brute_p9`. At W = 1 s every pair's second end lies outside window j."""
    rng = np.random.default_rng(20261113)
    chans = channels(rng, 3, 13_000, offset_s=0.00031, bits=False, drop={1: 6_400}, common_sd=0.03, ce_from_m=0.4)
    targets = w_s * np.arange(1, int(11 // w_s))
    cfg = iw.IWConfig(window_s=w_s, common_mode="loo", amp="code_err", dyn="off")
    tab = p9.p9_windows(chans, targets, LOOP, cfg)
    plain = col(p9.p9_windows(chans, targets, LOOP, iw.IWConfig(window_s=w_s, dyn="off")), "p9_rad2")
    got, n_got = col(tab, "p9_rad2"), col(tab, "n_pairs")
    row = 0
    for c in chans:
        for t0 in targets:
            want, n = brute_p9(chans, c, float(t0), w_s, 1_000, loo=True, amp=True)
            assert n_got[row] == n, (c, t0)
            assert got[row] == pytest.approx(want, rel=1e-10), (c, t0)
            row += 1
    assert n_got.min() < round(w_s / T) == n_got.max()  # the arc break drops pairs
    assert float(np.median(np.abs(got / plain - 1.0))) > 0.01  # the two steps do work


def test_m_is_the_lag_past_which_h_phi_keeps_1e_6_of_its_l1_norm() -> None:
    """H_phi's impulse response; M is 2 770 records at GNSS-SDR's default loop."""
    a = np.abs(LOOP.impulse_response(200_000))
    tail = np.cumsum(a[::-1])[::-1]  # tail[l] = sum of |g_k| over k >= l
    m = p9._memory(LOOP)
    assert m == 2_770
    assert tail[m] <= 1e-6 * tail[0] < tail[m - 1]


# ------------------------------------------------------------------------------------------------ pairs and windows
@pytest.mark.parametrize(("w_s", "lag_s"), [(1.0, 1.0), (2.0, 1.0), (5.0, 1.0), (2.0, 0.02)])
def test_a_pair_takes_the_window_that_holds_t(w_s: float, lag_s: float) -> None:
    """A pair (t, t + Delta) counts in the window holding t wherever t + Delta falls (at W = Delta every pair spans two
    windows), both ends under that window's normalisation; P9 is the mean of squared differences, no mean removed."""
    rng = np.random.default_rng(7)
    k = 13_000
    chans = channels(rng, 2, k, offset_s=0.00031, bits=False)
    targets = w_s * np.arange(1, int(10 // w_s))
    cfg = iw.IWConfig(window_s=w_s, dyn="off")
    tab = p9.p9_windows(chans, targets, LOOP, cfg, lag_s=lag_s)
    lag = round(lag_s / T)
    got, n_got = col(tab, "p9_rad2"), col(tab, "n_pairs")
    row = 0
    for c in chans:
        for t0 in targets:
            want, n = brute_p9(chans, c, float(t0), w_s, lag)
            assert n_got[row] == n == round(w_s / T), (c, t0)
            assert got[row] == pytest.approx(want, rel=1e-10), (c, t0)
            row += 1
    assert col(tab, "lag_s").tolist() == [lag_s] * row and col(tab, "window_s").tolist() == [w_s] * row
    assert col(tab, "t0_s").tolist() == np.tile(targets, 2).tolist()


def test_pairs_across_an_arc_break_are_dropped() -> None:
    """A lost record at 7.5 s starts a new arc. W = 5 s, Delta = 1 s, records 0 to 15.499 s: [5, 10) loses the lost
    record and the 1 000 pairs with t in [6.5, 7.5), whose t + Delta lies past the break, and keeps 3 999; [10, 15)
    keeps the 4 500 whose partner exists (t < 14.5); [0, 5) keeps all 5 000. With the 0.5 s warm-up IW flags [0, 5) and
    [5, 10) MISSING_INPUT (each arc's start), and P9 carries it."""
    rng = np.random.default_rng(11)
    k, lost = 15_500, 7_500
    chans = channels(rng, 1, k, bits=False, drop={0: lost})
    targets = np.array([0.0, 5.0, 10.0])
    cfg = iw.IWConfig(window_s=5.0, dyn="off", warmup_s=0.0)
    tab = p9.p9_windows(chans, targets, LOOP, cfg)
    assert col(tab, "n_pairs").tolist() == [5_000, 3_999, 4_500]
    for t0, got in zip(targets, col(tab, "p9_rad2"), strict=True):
        assert got == pytest.approx(brute_p9(chans, 0, float(t0), 5.0, 1_000)[0], rel=1e-10)
    flags = col(tab, "flags")
    warm = p9.p9_windows(chans, targets, LOOP, replace(cfg, warmup_s=0.5))
    assert (col(warm, "flags") & Flag.MISSING_INPUT).astype(bool).tolist() == [True, True, False]
    assert not np.any(flags & Flag.MISSING_INPUT)  # no warm-up, every window filled: nothing missing
    # a window with no pair at all is MISSING_INPUT, with NaN
    none = p9.p9_windows(chans, np.array([15.0]), LOOP, cfg)
    assert col(none, "n_pairs").tolist() == [0] and np.isnan(col(none, "p9_rad2")).all()
    assert col(none, "flags")[0] & Flag.MISSING_INPUT


def test_a_window_with_no_pair_is_flagged_by_p9_itself() -> None:
    """A window IW fills and leaves unflagged can hold no pair: at W = Delta = 1 s, the data's last window [4, 5) has
    1 000 records and no partner 1 s later."""
    chans = channels(np.random.default_rng(14), 1, 5_000, bits=False)
    targets = np.arange(5.0)
    cfg = iw.IWConfig(window_s=1.0, dyn="off", warmup_s=0.0)
    tab = p9.p9_windows(chans, targets, LOOP, cfg)
    ref = iw.iw_windows_multi(chans, targets, LOOP, cfg)
    assert col(tab, "n_pairs").tolist() == [1_000] * 4 + [0]
    assert np.isnan(col(tab, "p9_rad2")).tolist() == [False] * 4 + [True]
    assert not np.any(col(ref, "flags") & Flag.MISSING_INPUT)
    assert (col(tab, "flags") & Flag.MISSING_INPUT).astype(bool).tolist() == [False] * 4 + [True]


# ------------------------------------------------------------------------------------------------ the gate, beside
def test_the_gate_is_flagged_beside_and_never_added() -> None:
    """P9 is the noise-term form only. The value and count do not depend on IW's dynamics setting; `gate` is IW's own
    (the gate firing, or D > 0 under the positive part) and decides nothing."""
    rng = np.random.default_rng(12)
    chans = channels(rng, 3, 30_000, tone={0: (8.0, 12.0)})
    targets = 2.0 + 2.0 * np.arange(13)
    base = p9.p9_windows(chans, targets, LOOP, iw.IWConfig(dyn="off"))
    assert not col(base, "gate").any()
    for cfg in (iw.IWConfig(dyn="gate", gate_z=5.0), iw.IWConfig(dyn="pospart")):
        tab = p9.p9_windows(chans, targets, LOOP, cfg)
        assert np.array_equal(col(tab, "p9_rad2"), col(base, "p9_rad2")), cfg.dyn
        assert np.array_equal(col(tab, "n_pairs"), col(base, "n_pairs")), cfg.dyn
        fired = col(tab, "gate")
        assert fired.tolist() == col(iw.iw_windows_multi(chans, targets, LOOP, cfg), "gate").tolist()
        assert fired[3] and fired[4] and 0 < fired.sum() < fired.size, cfg.dyn  # the tone's [8, 12) on channel 0


def test_configuration() -> None:
    chans = channels(np.random.default_rng(13), 1, 8_000)
    with pytest.raises(ValueError, match="causal"):
        p9.p9_windows(chans, [2.0], LOOP, iw.IWConfig(causal=True))
    with pytest.raises(ValueError, match="harness"):
        p9.p9_windows(chans, [2.0], LOOP, iw.IWConfig(window=2000))
    for bad in (0.0, -1.0, 0.0015):
        with pytest.raises(ValueError, match="lag"):
            p9.p9_windows(chans, [2.0], LOOP, iw.IWConfig(), lag_s=bad)
    with pytest.raises(ValueError, match="grid"):
        p9.p9_windows(chans, [2.0, 4.5], LOOP, iw.IWConfig())
    with pytest.raises(ValueError, match="outputs"):
        p9.p9_windows(chans, [2.0], LOOP, iw.IWConfig(), outputs=[4])


# ------------------------------------------------------------------------------------------------ white noise
@pytest.mark.parametrize("lag_s", [0.01, 1.0])
def test_white_noise_p9_is_twice_var_h_times_one_minus_rho_lag(lag_s: float) -> None:
    """White witness noise of per-record variance sigma^2 (45 dB-Hz thermal, no data): h = H_phi m is stationary with
    autocovariance sigma^2 gamma(l), gamma from the loop's impulse response (`iw.autocov_white_through`), so
    E[(h(t + Delta) - h(t))^2] = 2 Var(h) (1 - rho_h(Delta)) = 2 sigma^2 (gamma(0) - gamma(Delta)). rho_h is 0.383 at
    Delta = 10 ms and -4.1e-4 at 1 s.

    Both ends of a pair are normalised by the one window mean, a constant that differencing removes once the filter's
    step response from the span's start has settled (M records back). The bar is 4 Monte Carlo SE (two-sided error
    rate 6e-5), the SE from batches of 5 consecutive windows (adjacent windows share the h of crossing pairs). At
    Delta = 1 s a window has relative SD 0.09 (review/ s03 part B), so over 4 x 60 windows the SE is about 0.006."""
    rng = np.random.default_rng(20261110)
    n_win, w_s = 60, 5.0
    k = (n_win + 1) * round(w_s / T) + round(lag_s / T)
    chans = channels(rng, 4, k, bits=False)
    sig2 = 0.5 / (10**4.5 * T)
    lag = round(lag_s / T)
    gamma = iw.autocov_white_through(LOOP.impulse_response(20_000), lag + 1)
    rho = gamma[lag] / gamma[0]
    assert (0.3 < rho < 0.5) if lag_s < 0.1 else (abs(rho) < 1e-3)
    closed = 2.0 * sig2 * (gamma[0] - gamma[lag])
    targets = w_s * np.arange(1, n_win + 1)  # window [0, 5) holds the warm-up
    tab = p9.p9_windows(chans, targets, LOOP, iw.IWConfig(window_s=w_s, dyn="off"), lag_s=lag_s)
    assert not np.any(col(tab, "flags"))
    x = col(tab, "p9_rad2").reshape(4, n_win) / closed
    batches = x.reshape(4, n_win // 5, 5).mean(axis=2).ravel()
    se = float(np.std(batches, ddof=1) / np.sqrt(batches.size))
    assert se < 0.0075, se  # the run is the size stated
    assert abs(float(x.mean()) - 1.0) <= 4 * se, (float(x.mean()), se)
