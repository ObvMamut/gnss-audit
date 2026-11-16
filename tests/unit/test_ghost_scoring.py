"""Scoring against ghost truth per window on the 20 ms grid, and the known-answer coverage check with a Student-t
predictive whose scale is constant within each window."""

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest
from scipy import integrate, stats

from gnssaudit.eval import scores
from gnssaudit.eval.bootstrap import crossed_bootstrap
from gnssaudit.eval.ghost_scoring import (
    COVERAGE_LEVELS,
    PIT_BINS,
    WindowStats,
    grid_records,
    pit_histogram,
    reliability,
    score_windows,
)
from tests.unit.ghost_tables import pred_table, truth_table


# ------------------------------------------------------------------------------------------------ the 20 ms grid
def test_grid_record_is_the_nearest_within_half_a_record() -> None:
    after = 0.0004 + 1e-3 * np.arange(100)  # 0.4 ms after each millisecond: the record just after each grid point
    assert np.flatnonzero(grid_records(after)).tolist() == [0, 20, 40, 60, 80]
    before = 0.0006 + 1e-3 * np.arange(100)  # 0.4 ms before the next millisecond: the record just before
    assert np.flatnonzero(grid_records(before)).tolist() == [19, 39, 59, 79, 99]


def test_a_grid_point_without_a_record_keeps_none() -> None:
    t = np.delete(0.0006 + 1e-3 * np.arange(100), [18, 19, 20])  # no record within 0.5 ms of 0.02 s
    picked = t[grid_records(t)]
    np.testing.assert_allclose(picked, [0.0396, 0.0596, 0.0796, 0.0996])


# ------------------------------------------------------------------------------------------------ join and windows
T0 = 2.0  # onset 1 s + settle 1 s


def scenario() -> tuple[pa.Table, pa.Table, np.ndarray]:
    """Records every ms, 0.3 ms before each grid point (the grid record of grid time g is g - 0.3 ms), to 4.99 s."""
    t = 0.0007 + 1e-3 * np.arange(4991)
    e = 0.01 * np.cos(np.arange(t.size))
    return truth_table(t, e, prn=31), pred_table(t, np.full(t.size, 0.01), 0.0, prn=31), t


def at(t: np.ndarray, grid_time: float) -> int:
    return int(np.argmin(np.abs(t - (grid_time - 0.0003))))


def test_windows_follow_the_record_time_from_onset_plus_settle() -> None:
    truth, pred, _ = scenario()
    s = score_windows(pred, truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)
    # the grid record of 2.00 s is at 1.9997 s, before t0: not scored. Window 0 holds the records of grid times 2.02 to
    # 3.00 (record times 2.0197 to 2.9997), window 1 those of 3.02 to 4.00, window 2 those of 4.02 to 4.98
    assert s.window.tolist() == [0, 1, 2]
    assert s.n_grid.tolist() == [50, 50, 49]
    assert s.n.tolist() == [50, 50, 49]
    assert s.t0_s == T0 and s.window_s == 1.0 and s.grid_s == 0.02


def test_exclusions_are_shared_by_every_model_and_the_join_is_exact() -> None:
    truth, pred, t = scenario()
    valid = np.ones(t.size, bool)
    valid[at(t, 2.10)] = False
    transient = np.zeros(t.size, bool)
    transient[at(t, 3.50)] = True
    truth = truth_table(t, truth.column("e_cyc").to_numpy(), prn=31, valid=valid, transient=transient)
    b_valid = np.ones(t.size, bool)
    b_valid[at(t, 4.20)] = False
    shifted = t.copy()
    shifted[at(t, 4.40)] += 1e-9  # no interpolation: a prediction a nanosecond off is not this record's
    pred = pa.concat_tables([
        pred_table(shifted, np.full(t.size, 0.01), 0.0, prn=31, model="A"),
        pred_table(t, np.full(t.size, 0.02), 30.0, prn=31, model="B", valid=b_valid),
    ])  # fmt: skip
    s = score_windows(pred, truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)
    assert s.models == ("A", "B")
    assert s.n_grid.tolist() == [50, 50, 49]
    assert s.n.tolist() == [49, 49, 47]
    assert s.excluded_fraction() == pytest.approx(4 / 149)


def test_sufficient_statistics_equal_the_epoch_scores() -> None:
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 1e-3) + 1e-3 * np.arange(20_000)
    e = 0.02 * rng.standard_normal(t.size)
    s_a = 0.02 * np.exp(0.3 * rng.standard_normal(t.size))
    s_b = 0.02 * np.exp(0.3 * rng.standard_normal(t.size))
    truth = truth_table(t, e, prn=31)
    pred = pa.concat_tables([pred_table(t, s_a, 5.0, prn=31, model="t5"), pred_table(t, s_b, 0.0, prn=31, model="g")])
    w = score_windows(pred, truth, onset_s=3.0, settle_s=2.0, window_s=2.0, realization=0)
    keep = grid_records(t) & (t >= 5.0)
    assert w.n.sum() == keep.sum() == w.n_grid.sum()
    ek = e[keep]
    assert w.sum_e2.sum() == pytest.approx(np.sum(ek**2), rel=1e-12)
    for model, sc, nu in (("t5", s_a[keep], 5.0), ("g", s_b[keep], 0.0)):
        nus = np.full(ek.size, nu)
        np.testing.assert_allclose(w.coverage(model), scores.coverage(ek, sc, nus, COVERAGE_LEVELS), rtol=1e-12)
        assert w.mean("log_score", model) == pytest.approx(scores.log_score(ek, sc, nus).mean(), rel=1e-12)
        assert w.mean("crps", model) == pytest.approx(scores.crps(ek, sc, nus).mean(), rel=1e-12)
        assert w.mean("w2", model) == pytest.approx(np.mean((ek / sc) ** 2), rel=1e-12)
        assert w.mean("scale", model) == pytest.approx(sc.mean(), rel=1e-12)
        assert w.mean("scale2", model) == pytest.approx(np.mean(sc**2), rel=1e-12)
        assert w.mean("nu", model) == pytest.approx(nu)
        hist, _ = np.histogram(scores.pit(ek, sc, nus), bins=PIT_BINS, range=(0.0, 1.0))
        np.testing.assert_allclose(w.pit_frequency(model), hist / ek.size, rtol=1e-12)
    paired = scores.log_score(ek, s_a[keep], np.full(ek.size, 5.0)) - scores.log_score(ek, s_b[keep], np.zeros(ek.size))
    assert w.paired("log_score", "t5", "g") == pytest.approx(paired.mean(), rel=1e-12)
    assert np.array_equal(w.n_crps, w.n) and not w.crps_undefined.any()  # nu > 1 and nu = 0: every CRPS defined


def test_a_crps_undefined_below_one_degree_of_freedom_is_left_out_and_counted() -> None:
    """Where a Student-t predictive has nu <= 1 the CRPS is undefined: that record leaves every model's CRPS (so it
    stays paired) and is counted per model and window; every other score keeps it."""
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 1e-3) + 1e-3 * np.arange(20_000)
    e = 0.02 * rng.standard_normal(t.size)
    s_a = 0.02 * np.exp(0.3 * rng.standard_normal(t.size))
    s_b = 0.02 * np.exp(0.3 * rng.standard_normal(t.size))
    nu_a = np.full(t.size, 5.0)
    low = (t >= 8.0) & (t < 9.0)  # one 2 s window, half of it at nu 0.724 (s40's case) and nu 1
    nu_a[low] = np.where(np.arange(t.size)[low] % 2 == 0, 0.724, 1.0)
    truth = truth_table(t, e, prn=31)
    pred = pa.concat_tables([pred_table(t, s_a, nu_a, prn=31, model="iw"), pred_table(t, s_b, 0.0, prn=31, model="g")])
    w = score_windows(pred, truth, onset_s=3.0, settle_s=2.0, window_s=2.0, realization=0)
    keep = grid_records(t) & (t >= 5.0)
    gone = keep & low
    assert gone.sum() > 0
    win = np.floor((t[keep] - 5.0) / 2.0 + 1e-9).astype(int)
    by_window = np.bincount(win[low[keep]], minlength=w.rows)
    assert w.crps_undefined[w.models.index("iw")].tolist() == by_window.tolist()
    assert not w.crps_undefined[w.models.index("g")].any()
    assert np.array_equal(w.n_crps, w.n - by_window) and w.n.sum() == keep.sum()
    ek, d = e[keep], ~low[keep]
    for model, sc, nu in (("iw", s_a[keep], nu_a[keep]), ("g", s_b[keep], np.zeros(ek.size))):
        assert w.mean("log_score", model) == pytest.approx(scores.log_score(ek, sc, nu).mean(), rel=1e-12)
        assert w.mean("crps", model) == pytest.approx(scores.crps(ek[d], sc[d], nu[d]).mean(), rel=1e-12)
        np.testing.assert_allclose(w.coverage(model), scores.coverage(ek, sc, nu, COVERAGE_LEVELS), rtol=1e-12)
    paired = scores.crps(ek[d], s_a[keep][d], nu_a[keep][d]) - scores.crps(ek[d], s_b[keep][d], np.zeros(d.sum()))
    assert w.paired("crps", "iw", "g") == pytest.approx(paired.mean(), rel=1e-12)
    j = int(np.flatnonzero(by_window)[0])
    assert w.per_row("crps", "g")[j] == pytest.approx(w.sum_crps[1, j] / w.n_crps[j], rel=1e-12)
    # the models scored apart: g's CRPS is then on every record, iw's on its own defined ones
    alone = score_windows(pred_table(t, s_b, 0.0, prn=31, model="g"), truth, onset_s=3.0, settle_s=2.0, window_s=2.0,
                          realization=0)  # fmt: skip
    assert np.array_equal(alone.n_crps, alone.n)
    assert alone.mean("crps", "g") == pytest.approx(scores.crps(ek, s_b[keep], np.zeros(ek.size)).mean(), rel=1e-12)
    joined = WindowStats.concat([w, replace(w, realization=np.ones(w.rows, dtype=np.int64))])
    assert np.array_equal(joined.crps_undefined, np.concatenate([w.crps_undefined] * 2, axis=1))
    assert np.array_equal(joined.take(np.arange(w.rows)).n_crps, w.n_crps)


def test_weights_scale_the_sums() -> None:
    truth, pred, _ = scenario()
    s = score_windows(pred, truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)
    w = np.array([2, 0, 1])
    expect = (2 * s.sum_log_score[0, 0] + s.sum_log_score[0, 2]) / (2 * s.n[0] + s.n[2])
    assert s.mean("log_score", "IW", w) == pytest.approx(expect, rel=1e-12)


def test_slip_probabilities_are_refused() -> None:
    truth, _, t = scenario()
    pred = pred_table(t, np.full(t.size, 0.01), 0.0, prn=31, p_slip=np.full(t.size, 0.01))
    with pytest.raises(ValueError, match="p_slip"):
        score_windows(pred, truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)


def test_duplicate_prediction_records_are_refused() -> None:
    truth, pred, _ = scenario()
    with pytest.raises(ValueError, match="duplicate"):
        score_windows(pa.concat_tables([pred, pred]), truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)


def test_predictions_from_another_dump_are_refused() -> None:
    # every stamp time a nanosecond off: not one record joins, which is a key mismatch, not a model without output
    truth, _, t = scenario()
    pred = pred_table(t + 1e-9, np.full(t.size, 0.01), 0.0, prn=31)
    with pytest.raises(ValueError, match="one tracking dump"):
        score_windows(pred, truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)


def test_a_model_missing_from_a_truth_channel_is_refused() -> None:
    truth, pred, t = scenario()
    other = truth_table(t, np.zeros(t.size), prn=32)
    with pytest.raises(ValueError, match="no prediction in truth channel"):
        score_windows(pred, pa.concat_tables([truth, other]), onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)


def test_realization_is_required() -> None:
    truth, pred, _ = scenario()
    with pytest.raises(TypeError):
        score_windows(pred, truth, onset_s=1.0, settle_s=1.0, window_s=1.0)  # type: ignore[call-arg]


def test_truth_of_two_realizations_in_one_call_is_refused() -> None:
    truth, pred, t = scenario()
    other = truth_table(t, np.zeros(t.size), prn=32, truth_id="r1")
    pred2 = pa.concat_tables([pred, pred_table(t, np.full(t.size, 0.01), 0.0, prn=32)])
    with pytest.raises(ValueError, match="truth_ids"):
        score_windows(pred2, pa.concat_tables([truth, other]), onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)


def test_a_model_without_a_valid_prediction_in_a_channel_is_refused() -> None:
    # scored with A, an all-invalid B would empty the channel for A too
    truth, pred, t = scenario()
    dead = pred_table(t, np.full(t.size, 0.01), 0.0, prn=31, model="B", valid=np.zeros(t.size, bool))
    with pytest.raises(ValueError, match="no valid prediction"):
        score_windows(pa.concat_tables([pred, dead]), truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)
    nan_scale = pred_table(t, np.full(t.size, np.nan), 0.0, prn=31, model="B", valid=np.ones(t.size, bool))
    with pytest.raises(ValueError, match="no valid prediction"):
        score_windows(pa.concat_tables([pred, nan_scale]), truth, onset_s=1.0, settle_s=1.0, window_s=1.0,
                      realization=0)  # fmt: skip


def test_concat_refuses_a_realization_twice() -> None:
    truth, pred, _ = scenario()
    s = score_windows(pred, truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=0)
    with pytest.raises(ValueError, match="duplicate"):
        WindowStats.concat([s, s])


def test_concat_take_and_design() -> None:
    truth, pred, _ = scenario()
    parts = [score_windows(pred, truth, onset_s=1.0, settle_s=1.0, window_s=1.0, realization=r) for r in range(3)]
    s = WindowStats.concat(parts)
    assert s.realization.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert s.take(s.realization == 1).n.tolist() == [50, 50, 49]
    d = s.design(block_windows=2)
    assert d.realization.tolist() == s.realization.tolist() and d.window.tolist() == s.window.tolist()
    other = score_windows(pred, truth, onset_s=1.0, settle_s=1.5, window_s=1.0, realization=0)
    with pytest.raises(ValueError, match="windows"):
        WindowStats.concat([parts[0], other])


# ------------------------------------------------------------------------------------------------ known-answer coverage
ONSET, SETTLE, W, NU = 2.0, 2.0, 2.0, 10.0


def kacov_stats(
    rng: np.random.Generator, ctrl: np.random.Generator, k: int = 21, ghosts: int = 2, span_s: float = 34.0
) -> WindowStats:
    """K realizations of two ghosts. The error variance follows a profile over the windows that every realization
    shares (the jammer design on one recording). In each realization, ghost and window, sigma-hat^2 is the window's
    variance times chi^2_nu / nu, drawn independently of the errors and broadcast to the window's records, as IW's is
    (so e / sigma-hat ~ t_nu). Model 't' is that Student-t predictive; model 'gauss' is the same scale read as
    Gaussian. Model 't_rec' is the control: sigma-hat drawn the same way but per record (from `ctrl`, so the other
    models' draws do not move), whose epochs are independent. Records every ms at a code phase of their own."""
    t0 = ONSET + SETTLE
    parts = []
    for r in range(k):
        preds, truths = [], []
        for g in range(ghosts):
            t = rng.uniform(0, 1e-3) + 1e-3 * np.arange(round(span_s / 1e-3))
            j = np.floor((t - t0) / W).astype(int)  # IW's window of each record, on record time
            uj, inv = np.unique(j, return_inverse=True)
            var_j = 0.02**2 * (2.0 + np.sin(2 * np.pi * uj / 7.0))
            s_hat = np.sqrt(var_j * rng.chisquare(NU, uj.size) / NU)[inv]
            e = np.sqrt(var_j)[inv] * rng.standard_normal(t.size)
            truths.append(truth_table(t, e, prn=10 + g, truth_id=f"r{r}"))
            s_rec = np.sqrt(var_j[inv] * ctrl.chisquare(NU, t.size) / NU)
            preds += [pred_table(t, s_hat, NU, prn=10 + g, model="t", run_id=f"r{r}"),
                      pred_table(t, s_hat, 0.0, prn=10 + g, model="gauss", run_id=f"r{r}"),
                      pred_table(t, s_rec, NU, prn=10 + g, model="t_rec", run_id=f"r{r}")]  # fmt: skip
        parts.append(score_windows(pa.concat_tables(preds), pa.concat_tables(truths), onset_s=ONSET,
                                   settle_s=SETTLE, window_s=W, realization=r))  # fmt: skip
    return WindowStats.concat(parts)


@pytest.fixture(scope="module")
def kacov() -> WindowStats:
    return kacov_stats(np.random.default_rng(20261029), np.random.default_rng(20261103))


def test_ka_cov_student_t_with_a_window_constant_scale(kacov: WindowStats) -> None:
    """c(p) within 3 bootstrap SE of p at 0.68, 0.95 and 0.99; c(0.95)'s crossed-bootstrap 95 % interval holds 0.95."""
    d = kacov.design(block_windows=1)
    lv = list(COVERAGE_LEVELS)
    for p in (0.68, 0.95, 0.99):
        i = lv.index(p)
        ci = crossed_bootstrap(lambda w, i=i: float(kacov.coverage("t", w)[i]), d, n_boot=2000, seed=1)
        print(f"t: c({p}) = {ci.estimate:.4f} [{ci.lo:.4f}, {ci.hi:.4f}], se {ci.se:.4f}")
        assert abs(ci.estimate - p) <= 3 * ci.se
        if p == 0.95:
            assert ci.lo <= 0.95 <= ci.hi


def test_the_gaussian_reading_of_the_same_scale_is_overconfident(kacov: WindowStats) -> None:
    # P(|t_10| <= 1.96) = 0.9216: the Gaussian interval ignores sigma-hat's own sampling noise
    i = list(COVERAGE_LEVELS).index(0.95)
    ci = crossed_bootstrap(lambda w: float(kacov.coverage("gauss", w)[i]), kacov.design(1), n_boot=2000, seed=1)
    expect = float(stats.t.cdf(stats.norm.ppf(0.975), NU) * 2 - 1)
    print(f"gauss: c(0.95) = {ci.estimate:.4f} [{ci.lo:.4f}, {ci.hi:.4f}] against {expect:.4f}")
    assert ci.hi < 0.95
    assert abs(ci.estimate - expect) <= 3 * ci.se


def test_epochs_sharing_a_window_scale_are_not_independent(kacov: WindowStats) -> None:
    """Why the bootstrap resamples windows. Every epoch of a window shares sigma-hat's error, so its coverage
    indicators are correlated. Given R = sigma-hat / sigma (R^2 ~ chi^2_nu / nu), P(covered | R) = 2 Phi(q R) - 1 with
    q = t_nu^-1(0.975), so the intra-window correlation is rho = Var(2 Phi(q R) - 1) / (p (1 - p)): 0.0642 at nu = 10
    and p = 0.95 (quadrature below). With n = 100 grid records per window the design effect is 1 + (n - 1) rho = 7.35,
    and the SE against independent epochs grows by sqrt(7.35) = 2.71. The control 't_rec' (sigma-hat per record) has
    independent epochs and the same marginal law e / sigma-hat ~ t_nu; the crossed bootstrap's own inflation (3x the
    variance of a window-level term) is common to both, so the ratio of their crossed SEs estimates sqrt(7.35). The
    bar, fixed from the derivation with margin for Monte Carlo noise: the ratio exceeds 2."""
    q = stats.t.ppf(0.975, NU)
    g1, g2 = (integrate.quad(lambda x, k=k: (2 * stats.norm.cdf(q * np.sqrt(x / NU)) - 1) ** k * stats.chi2.pdf(x, NU),
                             0, np.inf)[0] for k in (1, 2))  # fmt: skip
    rho = (g2 - g1**2) / (0.95 * 0.05)
    assert g1 == pytest.approx(0.95, abs=1e-9)
    assert rho == pytest.approx(0.0642, abs=5e-4)
    i = list(COVERAGE_LEVELS).index(0.95)
    d = kacov.design(1)
    se_w = crossed_bootstrap(lambda w: float(kacov.coverage("t", w)[i]), d, n_boot=2000, seed=1).se
    se_c = crossed_bootstrap(lambda w: float(kacov.coverage("t_rec", w)[i]), d, n_boot=2000, seed=1).se
    print(f"SE window {se_w:.5f}, control {se_c:.5f}, ratio {se_w / se_c:.2f} against sqrt(1 + 99 rho) "
          f"= {np.sqrt(1 + 99 * rho):.2f}")  # fmt: skip
    assert se_w / se_c > 2


def test_reliability_and_pit_data(kacov: WindowStats) -> None:
    d = kacov.design(block_windows=1)
    rel = reliability(kacov, "t", d, n_boot=400, seed=2)
    np.testing.assert_allclose(rel.x, COVERAGE_LEVELS)
    np.testing.assert_allclose(rel.estimate, kacov.coverage("t"))
    assert np.all(rel.lo <= rel.estimate) and np.all(rel.estimate <= rel.hi)
    pit = pit_histogram(kacov, "t", d, n_boot=400, seed=2)
    np.testing.assert_allclose(pit.x, np.arange(PIT_BINS) / PIT_BINS)
    assert pit.estimate.sum() == pytest.approx(1.0)
    assert np.all(pit.lo <= pit.estimate) and np.all(pit.estimate <= pit.hi)
    # a calibrated predictive: every PIT bin's band holds 1/10 at this sample size
    assert np.mean((pit.lo <= 0.1) & (0.1 <= pit.hi)) >= 0.8
