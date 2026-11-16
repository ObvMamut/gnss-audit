"""The TDCP-RAIM evaluator of set B (eval.raim): the weighted least-squares fit and its statistic, the degrees of
freedom from the design matrix's rank (a ghost row, zero line of sight and no clock term, adds one: 11 real satellites
and 2 ghosts give d = 9), the chi-square test's alarm rate under H0 and under variances low by k (rho(d) of
review._setb_fa_clause), and one FDE step (it excludes an injected fault, and none where the largest normalised
residual is not separable: 5 real satellites beside ghosts).

Monte Carlo: one seeded set of 20 000 simulated epochs (10 000 all-real at d = 4, 10 000 mixed at d = 9), random
geometry and unequal variances, shared by the H0 tests. Each pass bar comes from its own stated error rate: a KS
p-value is uniform under H0, so p > 1e-3 fails by chance with probability 1e-3; a 3-SE bar on a binomial count fails by
chance with probability about 0.0027 (normal approximation, 79 or more expected alarms). T against a second solve is
held to the rounding bound of the two solves (_t_rel_bound), not to a margin found by trial."""

import ast
import inspect
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

import gnssaudit.eval.raim as raim_module
from gnssaudit.eval.raim import Rows, raim
from review._setb_fa_clause import K_EDGE, lambda0, rho

SEED = 20261109
EPS = float(np.finfo(np.float64).eps)
N_EPOCHS = 10_000  # per configuration, 20 000 in all
CONFIGS = {"all_real": (8, 0, 4), "mixed": (11, 2, 9)}  # n_real, n_ghost, d
LAMBDA_L1_M = 299_792_458.0 / 1_575.42e6  # one L1 cycle, about 0.19 m


def _unit_los(az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.column_stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])


def _rows(rng: np.random.Generator, n_real: int, n_ghost: int) -> tuple[Rows, np.ndarray]:
    """One epoch pair under H0: random sky above 10 degrees, unequal variances, a random displacement and clock."""
    n = n_real + n_ghost
    los = np.zeros((n, 3))
    los[:n_real] = _unit_los(
        rng.uniform(0.0, 360.0, n_real), np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(10.0)), 1.0, n_real)))
    )
    clock = np.r_[np.ones(n_real), np.zeros(n_ghost)]
    r = (0.003 * np.exp(rng.normal(0.0, 0.5, n))) ** 2
    dp = rng.normal(0.0, 1.0, 3)
    y = -los @ dp + clock * rng.normal(0.0, 100.0) + np.sqrt(r) * rng.standard_normal(n)
    return Rows(y_m=y, los=los, clock=clock, r_m2=r, sat=np.arange(1, n + 1, dtype=np.int64)), dp


def _take(rows: Rows, keep: np.ndarray) -> Rows:
    return Rows(rows.y_m[keep], rows.los[keep], rows.clock[keep], rows.r_m2[keep], rows.sat[keep])


def _design(rows: Rows) -> np.ndarray:
    return np.column_stack([-rows.los, rows.clock])


@pytest.fixture(scope="module")
def h0() -> dict[str, list[Rows]]:
    rng = np.random.default_rng(SEED)
    return {name: [_rows(rng, nr, ng)[0] for _ in range(N_EPOCHS)] for name, (nr, ng, _) in CONFIGS.items()}


@pytest.fixture(scope="module")
def h0_tests(h0: dict[str, list[Rows]]) -> dict[str, list]:
    return {name: [raim(r, 1e-2) for r in rows] for name, rows in h0.items()}


def test_wls_matches_the_normal_equations() -> None:
    # weights R^-1: x = (H^T W H)^-1 H^T W y, v = y - H x, T = v^T W v; d = n - 4
    rows, _ = _rows(np.random.default_rng(SEED + 1), 9, 0)
    h, w = _design(rows), np.diag(1.0 / rows.r_m2)
    x = np.linalg.solve(h.T @ w @ h, h.T @ w @ rows.y_m)
    v = rows.y_m - h @ x
    out = raim(rows, 1e-3)
    assert out.d == 5
    assert out.t == pytest.approx(float(v @ w @ v), rel=1e-9)
    np.testing.assert_allclose(out.dp_m, x[:3], rtol=0, atol=1e-9)


def test_the_alarm_is_t_above_the_chi2_quantile() -> None:
    # one ghost row alone: no unknown, d = 1 and T = y^2 / r, so the threshold chi2_1(1 - alpha) is hit exactly
    thr = float(stats.chi2.isf(1e-3, 1))
    for scale, alarm in ((1.0 + 1e-9, True), (1.0 - 1e-9, False)):
        y = np.sqrt(thr * 4.0e-6) * scale
        rows = Rows(np.array([y]), np.zeros((1, 3)), np.zeros(1), np.array([4.0e-6]), np.array([7]))
        out = raim(rows, 1e-3)
        assert (out.d, out.alarm) == (1, alarm)
        assert out.t == pytest.approx(y**2 / 4.0e-6, rel=1e-12)


def test_a_ghost_row_adds_one_degree_of_freedom() -> None:
    # d = n_real - 4 + n_ghost, so d = 9 at 11 satellites and 2 ghosts
    rows, _ = _rows(np.random.default_rng(SEED + 2), 11, 2)
    real, one, full = (raim(_take(rows, np.arange(n)), 1e-3) for n in (11, 12, 13))
    assert (real.d, one.d, full.d) == (7, 8, 9)
    # the ghost residuals enter T directly, unabsorbed by any unknown, and leave the solution as it was
    assert full.t == pytest.approx(real.t + float(np.sum(rows.y_m[11:] ** 2 / rows.r_m2[11:])), rel=1e-10)
    np.testing.assert_allclose(full.dp_m, real.dp_m, rtol=0, atol=1e-12)


def test_the_unknowns_follow_the_design_matrix_rank() -> None:
    rng = np.random.default_rng(SEED + 3)
    rows, dp = _rows(rng, 8, 0)
    noise = np.sqrt(rows.r_m2) * rng.standard_normal(8)
    # no row with a clock term: the unknowns are the 3 position components, d = n - 3
    no_clock = replace(rows, y_m=-rows.los @ dp + noise, clock=np.zeros(8))
    h, w = -rows.los, np.diag(1.0 / rows.r_m2)
    x = np.linalg.solve(h.T @ w @ h, h.T @ w @ no_clock.y_m)
    v = no_clock.y_m - h @ x
    out = raim(no_clock, 1e-3)
    assert out.d == 5 and out.t == pytest.approx(float(v @ w @ v), rel=1e-9)
    np.testing.assert_allclose(out.dp_m, x, rtol=0, atol=1e-9)
    # ghosts only: no unknown, d = n and T the plain weighted square sum; the displacement is not identified
    out = raim(Rows(noise, np.zeros((8, 3)), np.zeros(8), rows.r_m2, rows.sat), 1e-3)
    assert out.d == 8 and out.t == pytest.approx(float(np.sum(noise**2 / rows.r_m2)), rel=1e-12)
    assert np.all(np.isnan(out.dp_m))
    # every line of sight horizontal: the vertical is not identified, rank 3, d = n - 3, the displacement NaN
    flat = replace(rows, los=_unit_los(np.linspace(0.0, 315.0, 8), np.zeros(8)))
    out = raim(flat, 1e-3)
    assert out.d == 5 and np.all(np.isnan(out.dp_m))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_t_is_chi2_d_under_h0(h0_tests: dict[str, list], name: str) -> None:
    d = CONFIGS[name][2]
    t = np.array([x.t for x in h0_tests[name]])
    assert {x.d for x in h0_tests[name]} == {d}
    assert stats.kstest(t, stats.chi2(d).cdf).pvalue > 1e-3  # fails by chance with probability 1e-3
    # power: a degree of freedom miscounted either way (a ghost dropped or a clock kept) is rejected outright
    assert stats.kstest(t, stats.chi2(d - 1).cdf).pvalue < 1e-6
    assert stats.kstest(t, stats.chi2(d + 1).cdf).pvalue < 1e-6


def test_false_alarm_rate_is_alpha_under_h0(h0_tests: dict[str, list]) -> None:
    alarms = np.array([x.alarm for tests in h0_tests.values() for x in tests])
    n, alpha = alarms.size, 1e-2
    se = np.sqrt(alpha * (1 - alpha) / n)
    assert abs(alarms.mean() - alpha) <= 3 * se  # 200 expected alarms; fails by chance with probability about 0.0027


def test_fde_runs_only_after_an_alarm(h0_tests: dict[str, list]) -> None:
    # every alarm on these skies (8 real satellites; 11 real and 2 ghosts) has a separable largest residual
    tests = [x for name in CONFIGS for x in h0_tests[name]]
    assert all(x.excluded is None and x.retest is None for x in tests if not x.alarm)
    for x in (x for x in tests if x.alarm):
        assert x.excluded is not None and x.retest is not None
        assert x.retest.d == x.d - 1 and x.retest.excluded is None and x.retest.retest is None


def test_variances_low_by_k_inflate_alarms_by_rho(h0: dict[str, list[Rows]], h0_tests: dict[str, list]) -> None:
    # every predicted variance low by k = exp(-0.157): the solution is unchanged and the statistic is T / k, exact but
    # for the rounding of the two solves (_t_rel_bound, unchanged by k: |z| / sqrt(T) and kappa are scale-free)
    for name in CONFIGS:
        for r, a in zip(h0[name][:200], h0_tests[name][:200], strict=True):
            b = raim(replace(r, r_m2=K_EDGE * r.r_m2), 1e-3)
            sd = np.sqrt(r.r_m2)
            bar = 2 * float(_t_rel_bound(_design(r) / sd[:, None], r.y_m / sd, np.asarray(a.t)))
            assert b.d == a.d and b.t == pytest.approx(a.t / K_EDGE, rel=bar)
            assert b.alarm == bool(b.t > stats.chi2.isf(1e-3, b.d))
            np.testing.assert_allclose(b.dp_m, a.dp_m, rtol=0, atol=1e-9)
    # so a pair alarms at alpha when T / k > chi2_d(1 - alpha): the rate is rho(d) alpha and the count's mean lambda0
    # over the pairs (both from review._setb_fa_clause), counted from the H0 fixture's T by the identity just checked
    d_e = np.array([x.d for name in CONFIGS for x in h0_tests[name]], dtype=np.int64)
    t_low = np.array([x.t for name in CONFIGS for x in h0_tests[name]]) / K_EDGE
    for alpha in (1e-3, 1e-2):
        n_fa = int(np.sum(t_low > stats.chi2.isf(alpha, d_e)))
        rho_d = {d: rho(d, alpha) for d in set(d_e.tolist())}
        p_e = alpha * np.array([rho_d[d] for d in d_e.tolist()])
        lam0, se = lambda0(d_e, alpha), float(np.sqrt(np.sum(p_e * (1 - p_e))))
        assert lam0 == pytest.approx(float(p_e.sum()), rel=1e-12)
        assert lam0 - alpha * d_e.size > 6 * se  # the bar separates rho from exact calibration
        assert abs(n_fa - lam0) <= 3 * se  # fails by chance with probability about 0.0027 at each alpha


def _fixed_rows(rng: np.random.Generator) -> tuple[Rows, np.ndarray]:
    """11 real satellites on a fixed sky and 2 ghosts, fixed unequal variances, seeded noise."""
    az = np.array([10.0, 45.0, 80.0, 130.0, 170.0, 200.0, 235.0, 270.0, 300.0, 330.0, 355.0])
    el = np.array([75.0, 20.0, 50.0, 35.0, 15.0, 60.0, 25.0, 45.0, 30.0, 12.0, 55.0])
    los = np.vstack([_unit_los(az, el), np.zeros((2, 3))])
    clock = np.r_[np.ones(11), np.zeros(2)]
    r = (0.003 * np.linspace(0.7, 1.6, 13)) ** 2
    dp = np.array([0.4, -0.3, 0.2])
    y = -los @ dp + clock * 12.5 + np.sqrt(r) * rng.standard_normal(13)
    return Rows(y, los, clock, r, np.arange(101, 114, dtype=np.int64)), dp


@pytest.mark.parametrize("row", [3, 11], ids=["real", "ghost"])
def test_fde_excludes_the_injected_fault(row: int) -> None:
    rows, dp = _fixed_rows(np.random.default_rng(SEED + 4 + row))
    # precondition on the geometry: the fault's normalised residual leads every other mean by more than 12, so an
    # identification error needs a noise difference (standard deviation at most 2) beyond 6 sigma: below 1e-8
    a = _design(rows) / np.sqrt(rows.r_m2)[:, None]
    p = np.eye(13) - a @ np.linalg.pinv(a)
    others = np.abs(np.delete(p[row], row)) / np.sqrt(np.delete(np.diag(p), row))
    lead = LAMBDA_L1_M / np.sqrt(rows.r_m2[row]) * (np.sqrt(p[row, row]) - np.max(others))
    assert lead > 12
    faulty = replace(rows, y_m=rows.y_m + LAMBDA_L1_M * (np.arange(13) == row))  # a one-cycle slip
    out = raim(faulty, 1e-3)
    assert out.alarm and out.d == 9 and out.excluded == rows.sat[row]
    # the re-test is the plain test on the rows left, once: no second exclusion
    left = raim(_take(faulty, np.arange(13) != row), 1e-3)
    assert out.retest is not None and out.retest.d == 8
    assert out.retest.t == pytest.approx(left.t, rel=1e-12) and out.retest.alarm == left.alarm
    np.testing.assert_allclose(out.retest.dp_m, left.dp_m, rtol=0, atol=1e-12)
    assert out.retest.excluded is None and out.retest.retest is None
    assert not out.retest.alarm  # H0 holds on the rows left: fails by chance with probability 1e-3
    # the displacement after exclusion lies within its covariance (fails by chance with probability 1e-4)
    keep = np.arange(13) != row
    h = _design(rows)[keep]
    cov = np.linalg.inv(h.T @ np.diag(1.0 / rows.r_m2[keep]) @ h)[:3, :3]
    err = out.retest.dp_m - dp
    assert float(err @ np.linalg.solve(cov, err)) < stats.chi2.isf(1e-4, 3)
    if row >= 11:  # a ghost row leaves the solution as it was
        np.testing.assert_allclose(out.dp_m, out.retest.dp_m, rtol=0, atol=1e-12)


def test_fde_ranks_rows_by_the_normalised_residual() -> None:
    # Baarda's w-test from the normal equations: v = y - H x, Q_v = R - H (H^T W H)^-1 H^T, w_i = v_i / sqrt(Q_v,ii).
    # 7 real satellites of the fixed sky with unequal variances, no noise and a one-cycle slip on row 0: row 0 leads in
    # |w| by a third, while the whitened |u| (w without its sqrt(1 - h_ii)) and the raw |v| lead elsewhere by a third or
    # more. So FDE excludes row 0 only if it ranks by the normalised residual.
    az = np.array([10.0, 45.0, 170.0, 270.0, 300.0, 330.0, 355.0])
    el = np.array([75.0, 20.0, 15.0, 45.0, 30.0, 12.0, 55.0])
    los, r = _unit_los(az, el), (0.003 * np.linspace(0.7, 1.6, 7)) ** 2
    y = -los @ np.array([0.4, -0.3, 0.2]) + 12.5 + LAMBDA_L1_M * (np.arange(7) == 0)
    rows = Rows(y, los, np.ones(7), r, np.arange(201, 208, dtype=np.int64))
    h, w = _design(rows), np.diag(1.0 / r)
    n_inv = np.linalg.inv(h.T @ w @ h)
    v = y - h @ (n_inv @ h.T @ w @ y)
    w_baarda = v / np.sqrt(np.diag(np.diag(r) - h @ n_inv @ h.T))
    assert int(np.argmax(np.abs(w_baarda))) == 0
    assert int(np.argmax(np.abs(v / np.sqrt(r)))) != 0 and int(np.argmax(np.abs(v))) != 0  # the rankings disagree
    out = raim(rows, 1e-3)
    assert out.alarm and out.excluded == 201


def test_fde_needs_two_degrees_of_freedom() -> None:
    # at d = 1 every normalised residual has the same magnitude, so none can be singled out: the alarm stands
    rows, _ = _fixed_rows(np.random.default_rng(SEED + 5))
    five = _take(rows, np.arange(5))
    out = raim(replace(five, y_m=five.y_m + 10 * LAMBDA_L1_M * (np.arange(5) == 2)), 1e-3)
    assert out.d == 1 and out.alarm and out.excluded is None and out.retest is None


def _five_real(n_ghost: int, seed: int) -> Rows:
    """5 real satellites of the fixed sky and n_ghost ghosts: the real rows alone have one redundancy."""
    rows, _ = _fixed_rows(np.random.default_rng(seed))
    return _take(rows, np.r_[np.arange(5), 11 + np.arange(n_ghost)])


def _normal_equations_t(rows: Rows) -> float:
    h, w = _design(rows), np.diag(1.0 / rows.r_m2)
    v = rows.y_m - h @ np.linalg.solve(h.T @ w @ h, h.T @ w @ rows.y_m)
    return float(v @ w @ v)


@pytest.mark.parametrize("n_ghost", [1, 2])
def test_fde_does_not_exclude_a_residual_it_cannot_separate(n_ghost: int) -> None:
    # a ghost row is uncoupled from the real ones, so 5 real satellites keep one redundancy of their own: their five
    # normalised residuals are equal in magnitude whatever the data (|P_ij| = sqrt(P_ii P_jj)). The total d is >= 2, yet
    # a fault on a real row cannot be laid on one satellite: the alarm stands with no exclusion and no re-test
    rows = _five_real(n_ghost, SEED + 6)
    faulty = replace(rows, y_m=rows.y_m + 10 * LAMBDA_L1_M * (np.arange(rows.sat.size) == 2))
    out = raim(faulty, 1e-3)
    assert out.d == 1 + n_ghost and out.alarm
    assert out.excluded is None and out.retest is None
    # the detection test H5a reads is the plain test on every row
    assert out.t == pytest.approx(_normal_equations_t(faulty), rel=1e-9) and out.t > stats.chi2.isf(1e-3, out.d)


def test_fde_excludes_a_ghost_beside_real_rows_it_cannot_separate() -> None:
    # the same 5 real satellites and 2 ghosts, the fault on a ghost: its row is uncorrelated with every other, so the
    # largest normalised residual is separable and FDE excludes it
    rows = _five_real(2, SEED + 8)
    faulty = replace(rows, y_m=rows.y_m + 10 * LAMBDA_L1_M * (np.arange(7) == 6))
    out = raim(faulty, 1e-3)
    assert out.d == 3 and out.alarm and out.excluded == rows.sat[6]
    assert out.t == pytest.approx(_normal_equations_t(faulty), rel=1e-9)
    assert out.retest is not None and out.retest.d == 2
    assert not out.retest.alarm  # H0 holds on the rows left: fails by chance with probability 1e-3


def _t_rel_bound(a: np.ndarray, z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A first-order bound on the relative rounding error of T = |u|^2 from a backward-stable least-squares solve of
    a x = z (Householder QR, or the SVD): the computed u is the exact residual of a problem perturbed by
    gamma = m n eps per column (normwise sqrt(n) gamma, taking c = 2 in Higham's gamma-tilde), and the residual
    moves by at most (1 + 2 kappa) sqrt(n) gamma |z| (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
    Theorems 20.1 and 20.3). So |dT| / T <= 2 |du| / sqrt(T). Batched over leading axes."""
    m, n = a.shape[-2:]
    du = (1 + 2 * np.linalg.cond(a)) * np.sqrt(n) * m * n * EPS * np.linalg.norm(z, axis=-1)
    return 2 * du / np.sqrt(t)


def test_the_outer_test_is_the_detection_test_on_every_row(
    h0: dict[str, list[Rows]], h0_tests: dict[str, list]
) -> None:
    # what H5a reads (d_e before any exclusion, the alarm against chi2_d(1 - alpha)) is the test on every row, whatever
    # FDE does after it: checked on every H0 epoch against an independent batched reduced QR of the whitened system
    for name, (n_real, n_ghost, d) in CONFIGS.items():
        sd = np.sqrt(np.array([r.r_m2 for r in h0[name]]))
        a = np.stack([_design(r) for r in h0[name]]) / sd[:, :, None]
        z = np.array([r.y_m for r in h0[name]]) / sd
        q = np.linalg.qr(a)[0]
        u = z - np.einsum("eij,ej->ei", q, np.einsum("eij,ei->ej", q, z))
        t_ref = np.sum(u**2, axis=1)
        tol = 2 * _t_rel_bound(a, z, t_ref)
        t = np.array([x.t for x in h0_tests[name]])
        assert np.all(np.abs(t - t_ref) <= tol * t_ref)
        assert {x.d for x in h0_tests[name]} == {n_real + n_ghost - 4} == {d}
        thr = stats.chi2.isf(1e-2, d)
        assert np.all(np.abs(t_ref - thr) > tol * t_ref)  # no epoch within rounding of the threshold
        np.testing.assert_array_equal([x.alarm for x in h0_tests[name]], t_ref > thr)


BAD_LOS = np.vstack([_unit_los(np.linspace(0.0, 300.0, 5), np.array([20.0, 40.0, 60.0, 30.0, 80.0])), np.zeros((1, 3))])


@pytest.mark.parametrize(
    ("kw", "alpha", "match"),
    [
        ({"y_m": np.zeros(5)}, 1e-3, "rows"),
        ({"los": np.zeros((6, 2))}, 1e-3, "los"),
        ({"r_m2": np.r_[np.full(5, 1e-5), 0.0]}, 1e-3, "r_m2"),
        ({"y_m": np.r_[np.zeros(5), np.nan]}, 1e-3, "finite"),
        ({"clock": np.r_[np.ones(5), 0.5]}, 1e-3, "clock"),
        ({"sat": np.r_[np.arange(5), 4]}, 1e-3, "sat"),
        ({}, 0.0, "alpha"),
        ({}, 1.0, "alpha"),
        ({"y_m": np.zeros(4), "los": BAD_LOS[:4], "clock": np.ones(4), "r_m2": np.full(4, 1e-5), "sat": np.arange(4)},
         1e-3, "degree"),
    ],
    ids=["length", "los-shape", "variance", "nan", "clock", "duplicate-sat", "alpha-0", "alpha-1", "no-redundancy"],
)  # fmt: skip
def test_inputs_are_checked(kw: dict[str, np.ndarray], alpha: float, match: str) -> None:
    base = {"y_m": np.zeros(6), "los": BAD_LOS, "clock": np.r_[np.ones(5), 0.0], "r_m2": np.full(6, 1e-5)}
    base["sat"] = np.arange(6)
    with pytest.raises(ValueError, match=match):
        raim(Rows(**(base | kw)), alpha)


ALLOWED_IMPORTS = {"__future__", "dataclasses", "numpy", "scipy"}


def test_the_evaluator_imports_no_review_code() -> None:
    # src/ never imports review/: every import in the syntax tree at any depth, a lazy one inside a function included,
    # is in the allowed set; a relative import, importlib or a call to __import__ falls outside it
    found: set[str] = set()
    for node in ast.walk(ast.parse(inspect.getsource(raim_module))):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add("." * node.level + (node.module or "").split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
            found.add("__import__")
    assert {"numpy", "scipy"} <= found  # the walk sees the module's own imports
    assert found <= ALLOWED_IMPORTS, f"imports outside the allowed set: {sorted(found - ALLOWED_IMPORTS)}"
