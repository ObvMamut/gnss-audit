"""The crossed realization x window-block bootstrap.

K realizations share the recording and the jammer design, so window j of every realization sees the same slow
structure. The crossed design draws realizations and window-blocks independently and keeps every ghost (fixed strata).
"""

import numpy as np
import pytest

from gnssaudit.eval.bootstrap import (
    Crossed,
    Hierarchy,
    block_windows,
    bootstrap_ci,
    crossed_bootstrap,
    crossed_replicates,
    crossed_weights,
)


def grid_design(k: int, j: int, ghosts: int, block: int, stratum: np.ndarray | None = None) -> Crossed:
    """Rows ordered (ghost, realization, window)."""
    g, r, w = np.meshgrid(np.arange(ghosts), np.arange(k), np.arange(j), indexing="ij")
    strata = None if stratum is None else stratum[r.ravel()]
    return Crossed(realization=r.ravel(), window=w.ravel(), block_windows=block, stratum=strata)


def test_every_ghost_gets_the_same_draws() -> None:
    k, j = 5, 12
    d = grid_design(k, j, ghosts=2, block=3)
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = crossed_weights(d, rng).reshape(2, k, j)
        np.testing.assert_array_equal(w[0], w[1])


def test_weights_are_realization_counts_times_window_counts() -> None:
    k, j = 7, 13
    d = grid_design(k, j, ghosts=1, block=4)
    rng = np.random.default_rng(1)
    for _ in range(200):
        w = crossed_weights(d, rng).reshape(k, j)
        # a rank-one table c m^T with sum c = K and sum m = J
        r_any = int(np.flatnonzero(w.sum(axis=1))[0])
        j_any = int(np.flatnonzero(w.sum(axis=0))[0])
        m = w[r_any] / w[r_any, j_any] if w[r_any, j_any] else None
        assert m is not None
        c = w[:, j_any] / m[j_any]
        np.testing.assert_allclose(np.outer(c, m), w)
        assert c.sum() * m.sum() == pytest.approx(k * j)
        assert w.sum() == k * j


def test_window_blocks_are_contiguous_runs() -> None:
    # 20 windows in 4 moving blocks of 5: every run of drawn windows is a union of whole blocks
    d = Crossed(realization=np.zeros(20, dtype=np.int64), window=np.arange(20), block_windows=5)
    rng = np.random.default_rng(2)
    for _ in range(200):
        m = crossed_weights(d, rng)
        assert m.sum() == 20
        on = (m > 0).astype(int)
        starts = np.flatnonzero(np.diff(np.r_[0, on]) == 1)
        ends = np.flatnonzero(np.diff(np.r_[on, 0]) == -1)
        assert all(e - s + 1 >= 5 for s, e in zip(starts, ends, strict=True))


def test_realizations_are_drawn_within_their_stratum() -> None:
    stratum = np.array([0, 0, 0, 1, 1])
    d = grid_design(5, 4, ghosts=1, block=1, stratum=stratum)
    rng = np.random.default_rng(3)
    for _ in range(100):
        w = crossed_weights(d, rng).reshape(5, 4)
        per_real = w.sum(axis=1) / 4  # sum m = J = 4
        assert per_real[:3].sum() == 3 and per_real[3:].sum() == 2


def test_a_realization_in_two_strata_is_refused() -> None:
    with pytest.raises(ValueError, match="stratum"):
        Crossed(realization=np.array([0, 0, 1]), window=np.array([0, 1, 0]), block_windows=1,
                stratum=np.array([0, 1, 1]))  # fmt: skip


def test_block_windows_rule() -> None:
    # blocks of at least one window (W) and at least 3 tau_int
    assert block_windows(0.001, 2.0) == 1
    assert block_windows(0.5, 2.0) == 1
    assert block_windows(1.0, 2.0) == 2
    assert block_windows(3.0, 2.0) == 5


def test_same_seed_same_resamples_so_differences_are_paired() -> None:
    rng = np.random.default_rng(4)
    d = grid_design(21, 30, ghosts=2, block=2)
    a, b = rng.standard_normal(d.realization.size), rng.standard_normal(d.realization.size)

    def mean(x: np.ndarray):
        return lambda w: float(np.sum(w * x) / np.sum(w))

    ra = crossed_replicates(mean(a), d, n_boot=300, seed=9)
    rb = crossed_replicates(mean(b), d, n_boot=300, seed=9)
    rd = crossed_replicates(mean(a - b), d, n_boot=300, seed=9)
    np.testing.assert_allclose(rd, ra - rb, atol=1e-12)
    pair = crossed_replicates(lambda w: np.array([mean(a)(w), mean(b)(w)]), d, n_boot=300, seed=9)
    assert pair.shape == (300, 2)
    np.testing.assert_allclose(pair[:, 0], ra)


def test_interval_estimate_and_se() -> None:
    rng = np.random.default_rng(5)
    d = grid_design(21, 30, ghosts=1, block=1)
    y = rng.standard_normal(d.realization.size)
    ci = crossed_bootstrap(lambda w: float(np.sum(w * y) / np.sum(w)), d, n_boot=500, seed=1)
    assert ci.estimate == pytest.approx(y.mean())
    assert ci.lo < ci.estimate < ci.hi
    reps = crossed_replicates(lambda w: float(np.sum(w * y) / np.sum(w)), d, n_boot=500, seed=1)
    assert ci.se == pytest.approx(reps.std(ddof=1))


def test_pigeonhole_variance_matches_its_exact_expectation() -> None:
    # Owen (2007), the pigeonhole bootstrap: for the mean of an R x C table with Y = Ybar + alpha_i + beta_j + gamma_ij
    # (two-way decomposition), one-window blocks give Var* = mean(alpha^2)/R + mean(beta^2)/C + mean(gamma^2)/(R C)
    # exactly (multinomial counts, sum alpha = sum beta = 0, rows and columns of gamma summing to 0).
    rng = np.random.default_rng(6)
    r, c = 21, 30
    y = 0.5 * rng.standard_normal((r, 1)) + rng.standard_normal((1, c)) + 2.0 * rng.standard_normal((r, c))
    alpha = y.mean(axis=1) - y.mean()
    beta = y.mean(axis=0) - y.mean()
    gamma = y - y.mean(axis=1, keepdims=True) - y.mean(axis=0, keepdims=True) + y.mean()
    exact = np.mean(alpha**2) / r + np.mean(beta**2) / c + np.mean(gamma**2) / (r * c)
    d = grid_design(r, c, ghosts=1, block=1)
    flat = y.ravel()
    reps = crossed_replicates(lambda w: float(np.sum(w * flat) / np.sum(w)), d, n_boot=8000, seed=2)
    # relative SE of a variance from 8000 near-normal replicates: sqrt(2 / 8000) = 1.6 %
    assert reps.var(ddof=1) == pytest.approx(exact, rel=4 * np.sqrt(2 / 8000))


def crossed_table(rng: np.random.Generator, k: int, j: int, ghosts: int, sa: float, sb: float, se: float) -> np.ndarray:
    """y[g, r, j] = a_r + b_j + e_grj: a realization effect, a time effect every realization shares (the jammer design
    on one recording) and a ghost-level noise. The true mean is 0."""
    a = sa * rng.standard_normal((1, k, 1))
    b = sb * rng.standard_normal((1, 1, j))
    return a + b + se * rng.standard_normal((ghosts, k, j))


@pytest.mark.slow
def test_crossed_covers_and_nested_under_covers_with_shared_structure() -> None:
    """The crossed 95 % interval covers the true mean of a crossed design; the nested Hierarchy (realization, then ghost
    arc, then moving blocks) under-covers (both bars fixed before the run). Large-sample expectations: Var(mean) =
    sa^2/K + sb^2/J + se^2/(G K J) = 0.0484. The crossed bootstrap gives sa^2/K + sb^2/J + 3 se^2/(G K J) = 0.0547
    (conservative: Owen 2007), about 0.96 coverage. The nested one resamples windows inside each realization
    independently, so it never sees the shared b_j: about 0.0206, about 0.80 coverage."""
    k, j, ghosts = 21, 30, 2
    rng = np.random.default_rng(20261029)
    d = grid_design(k, j, ghosts, block=1)
    order = np.lexsort((d.window, np.repeat(np.arange(ghosts), k * j), d.realization))  # realization, ghost, window
    nested = Hierarchy(levels=[d.realization[order], np.repeat(np.arange(ghosts), k * j)[order]], block_len=1)
    hits_crossed = hits_nested = 0
    n_rep, n_boot = 500, 400
    for rep in range(n_rep):
        y = crossed_table(rng, k, j, ghosts, sa=0.5, sb=1.0, se=2.0).ravel()
        ci = crossed_bootstrap(lambda w, y=y: float(np.sum(w * y) / np.sum(w)), d, n_boot=n_boot, seed=rep)
        hits_crossed += ci.lo <= 0.0 <= ci.hi
        yo = y[order]
        cn = bootstrap_ci(lambda idx, yo=yo: float(yo[idx].mean()), nested, n_boot=n_boot, seed=rep)
        hits_nested += cn.lo <= 0.0 <= cn.hi
    print(f"crossed {hits_crossed / n_rep:.3f}, nested {hits_nested / n_rep:.3f}")
    assert 0.93 <= hits_crossed / n_rep <= 0.97
    assert hits_nested / n_rep <= 0.90


@pytest.mark.slow
def test_crossed_under_covers_when_the_shared_structure_outlasts_the_blocks() -> None:
    """A documented limit, not a property: the shared time effect b_j is AR(1) across windows (rho = 0.6, tau_int
    = 4 windows), with 30 windows, as one 60 s cell of W = 2 s. Its long-run variance dominates the pooled mean's, and
    30 windows cannot resolve it: a scan (seed 7) gave coverage 0.79 / 0.85 / 0.85 / 0.74 with blocks of 1 / 3 / 6 / 12
    windows, and 0.90 at 90 windows with blocks of 12. The bound comes from that scan; these are fresh draws."""
    k, j, ghosts, rho = 21, 30, 2, 0.6
    rng = np.random.default_rng(20261030)
    d = grid_design(k, j, ghosts, block=3)
    hits, n_rep = 0, 400
    for rep in range(n_rep):
        b = np.empty(j)
        b[0] = rng.standard_normal()
        for i in range(1, j):
            b[i] = rho * b[i - 1] + np.sqrt(1 - rho**2) * rng.standard_normal()
        y = (0.5 * rng.standard_normal((1, k, 1)) + b.reshape(1, 1, j)
             + 2.0 * rng.standard_normal((ghosts, k, j))).ravel()  # fmt: skip
        ci = crossed_bootstrap(lambda w, y=y: float(np.sum(w * y) / np.sum(w)), d, n_boot=400, seed=rep)
        hits += ci.lo <= 0.0 <= ci.hi
    print(f"crossed with AR(1) shared structure: {hits / n_rep:.3f}")
    assert hits / n_rep <= 0.90


def replicate_weights(design: Crossed, n_boot: int, seed: int) -> np.ndarray:
    """n_boot successive crossed_weights draws from one generator seeded with `seed`, one row per replicate."""
    rng = np.random.default_rng(seed)
    return np.array([crossed_weights(design, rng) for _ in range(n_boot)], dtype=np.int64)


def test_the_replicates_two_comparisons_share_follow_their_block_count() -> None:
    """With K = 11 realizations, 2 ghosts, J = 31 windows and B = 2 000 replicates from one seed, a replicate consumes
    the generator by its block count n = ceil(J / min(L, J)), not by L. The same min(L, J) shares every replicate; the
    same n shares every realization draw; a different n shares only the first replicate's realization draw."""
    k, j, n_boot = 11, 31, 2000
    design = {L: Crossed(realization=np.repeat(np.arange(11, 22), 2 * j), window=np.tile(np.arange(j), 2 * k),
                         block_windows=L) for L in (1, 2, 3, 8, 10, 11, 15, 16, 17, 20, 30, 31, 40)}  # fmt: skip
    w = {L: replicate_weights(d, n_boot, 20261029) for L, d in design.items()}

    def picks(x: np.ndarray) -> np.ndarray:  # each realization's multiplicity: its rows of one ghost sum to c_k J
        return x.reshape(n_boot, k, 2, j)[:, :, 0, :].sum(axis=2) // j

    def shared(a: int, b: int) -> tuple[int, int]:
        return int((picks(w[a]) == picks(w[b])).all(axis=1).sum()), int((w[a] == w[b]).all(axis=1).sum())

    assert shared(31, 40) == (2000, 2000)
    assert [shared(16, 17), shared(16, 20), shared(16, 30), shared(11, 15), shared(8, 10)] == [
        (2000, 37), (2000, 5), (2000, 5), (2000, 0), (2000, 0)]  # fmt: skip
    for a, b in ((1, 2), (1, 3), (1, 31), (2, 3)):
        assert shared(a, b) == (1, 0), (a, b)
        assert (picks(w[a])[0] == picks(w[b])[0]).all()  # the one shared draw is the first replicate's


def test_the_stratified_draw_replays_by_hand_from_the_same_stream() -> None:
    """Realizations 1-10 are one stratum and 11-21 another, crossed with moving blocks of 2 of 8 windows. Replicate by
    replicate the weights equal a hand draw from the same stream: 10 picks over 1-10, then 11 over 11-21, then the
    block starts; a row's weight is c_r m_j whatever its cell, so every cell and ghost at one (r, window) share it, and
    each stratum holds exactly 10 and 11 drawn realizations in every replicate."""
    # rows as set B lays them out: five cells at realizations 1-10 on ghosts 3 and 4, N60's two cells at 1-21
    # (the first on both ghosts, the second on ghost 3 only), windows 0-7
    r_parts, w_parts = [], []
    for n_real, n_ghost in ((10, 2),) * 5 + ((21, 2), (21, 1)):
        r_parts.append(np.repeat(np.arange(1, n_real + 1), n_ghost * 8))
        w_parts.append(np.tile(np.arange(8), n_real * n_ghost))
    realization, window = np.concatenate(r_parts), np.concatenate(w_parts)
    design = Crossed(realization=realization, window=window, block_windows=2,
                     stratum=(realization > 10).astype(np.int64))  # fmt: skip
    rng, hand = np.random.default_rng(5), np.random.default_rng(5)
    for _ in range(300):
        w = crossed_weights(design, rng)
        c = np.zeros(22, dtype=np.int64)
        c[1:11] = np.bincount(hand.integers(0, 10, 10), minlength=10)
        c[11:22] = np.bincount(hand.integers(0, 11, 11), minlength=11)
        starts = hand.integers(0, 8 - 2 + 1, 4)
        mult = np.bincount((starts[:, None] + np.arange(2)).ravel()[:8], minlength=8)
        assert np.array_equal(w, c[realization] * mult[window])
        assert c[1:11].sum() == 10 and c[11:].sum() == 11
