"""Oracle moments over K jammed twins of one recording and configuration: per epoch and satellite the mean and
variance of the twin error and the slip probability, in a conditional (jammer timing fixed) or marginal (timing drawn)
form; and the K check."""

from fractions import Fraction

import numpy as np
import pyarrow as pa
import pytest

from gnssaudit.io.schemas import EVENTS, TRUTH_EPOCH_SAT, build
from gnssaudit.truth.oracle import NoCommonEpochs, k_convergence, oracle_moments

T = np.arange(0.0, 1.0, 0.02)


def truth(
    e: np.ndarray, *, prn: int = 5, valid: np.ndarray | None = None, transient: np.ndarray | None = None
) -> pa.Table:
    n = e.size
    return build(TRUTH_EPOCH_SAT, {
        "truth_id": ["r"] * n, "kind": ["twin"] * n, "sys": ["G"] * n, "prn": np.full(n, prn, np.int16),
        "signal": ["1C"] * n, "t_rx_s": np.arange(n) * 0.02, "e_cyc": e, "slip_count": np.zeros(n, np.int16),
        "arc_id": np.zeros(n, np.int32), "transient": np.zeros(n, bool) if transient is None else transient,
        "valid": np.ones(n, bool) if valid is None else valid, "regime": np.zeros(n, np.uint8)}, n)  # fmt: skip


def slips(times: list[float], prn: int = 5) -> pa.Table:
    m = len(times)
    return build(EVENTS, {
        "event_id": [f"s{i}" for i in range(m)], "source_id": ["r"] * m, "kind": ["slip"] * m, "sys": ["G"] * m,
        "prn": np.full(m, prn, np.int16), "signal": ["1C"] * m, "t_start_s": times, "t_end_s": times,
        "size_cyc": np.full(m, 0.5, np.float32), "confidence": np.ones(m, np.float32),
        "origin": ["truth"] * m}, m)  # fmt: skip


def test_identical_realizations_have_no_variance() -> None:
    e = np.sin(T)
    m = oracle_moments([truth(e)] * 4, [slips([])] * 4, config_id="c", form="conditional", slip_window_s=0.1)
    assert m.num_rows == T.size and set(m.column("K").to_pylist()) == {4}
    np.testing.assert_allclose(m.column("var_cyc2").to_numpy(), 0.0, atol=1e-15)
    np.testing.assert_allclose(m.column("mu_cyc").to_numpy(), e)
    assert set(m.column("form").to_pylist()) == {"conditional"} and set(m.column("config_id").to_pylist()) == {"c"}


def test_known_moments_come_back() -> None:
    rng = np.random.default_rng(1)
    k = 400
    draws = [0.3 + 0.1 * rng.standard_normal(T.size) for _ in range(k)]
    m = oracle_moments([truth(d) for d in draws], [slips([])] * k, config_id="c", form="marginal", slip_window_s=0.1)
    assert np.median(m.column("mu_cyc").to_numpy()) == pytest.approx(0.3, abs=0.01)
    assert np.median(m.column("var_cyc2").to_numpy()) == pytest.approx(0.01, rel=0.1)


def test_invalid_and_transient_epochs_leave_the_ensemble() -> None:
    v = np.ones(T.size, bool)
    v[3] = False
    tr = np.zeros(T.size, bool)
    tr[4] = True
    m = oracle_moments([truth(np.zeros(T.size), valid=v, transient=tr), truth(np.ones(T.size)), truth(np.ones(T.size))],
                       [slips([])] * 3, config_id="c", form="conditional", slip_window_s=0.1)  # fmt: skip
    n_valid = dict(zip(m.column("t_rx_s").to_pylist(), m.column("n_valid").to_pylist(), strict=True))
    assert n_valid[T[3]] == 2 and n_valid[T[4]] == 2 and n_valid[T[5]] == 3


def test_slip_probability_counts_realizations_slipping_within_the_window() -> None:
    sl = [slips([0.5]), slips([]), slips([0.55]), slips([0.9])]
    m = oracle_moments([truth(np.zeros(T.size))] * 4, sl, config_id="c", form="conditional", slip_window_s=0.1)
    p = dict(zip(np.round(m.column("t_rx_s").to_numpy(), 2), m.column("p_slip").to_numpy(), strict=True))
    assert p[0.46] == pytest.approx(0.5)  # [0.46, 0.56) holds 0.5 and 0.55: two of four
    assert p[0.5] == pytest.approx(0.5) and p[0.56] == 0.0 and p[0.82] == pytest.approx(0.25)
    np.testing.assert_allclose(m.column("slip_window_s").to_numpy(), 0.1, rtol=1e-6)


def test_doubling_k_is_judged_against_the_standard_error() -> None:
    rng = np.random.default_rng(2)
    small = oracle_moments([truth(rng.standard_normal(T.size)) for _ in range(51)], [slips([])] * 51,
                           config_id="c", form="conditional", slip_window_s=0.1)  # fmt: skip
    large = oracle_moments([truth(rng.standard_normal(T.size)) for _ in range(101)], [slips([])] * 101,
                           config_id="c", form="conditional", slip_window_s=0.1)  # fmt: skip
    ok = k_convergence(small, large)
    assert ok["se"] == pytest.approx(np.sqrt(2 / 50)) and ok["converged"]
    doubled = oracle_moments([truth(2 * rng.standard_normal(T.size)) for _ in range(101)], [slips([])] * 101,
                             config_id="c", form="conditional", slip_window_s=0.1)  # fmt: skip
    assert not k_convergence(small, doubled)["converged"]


def hand_built() -> np.ndarray:
    """(51 realizations, 3 epochs). Epoch 0: x_r = (-1)^r for r = 1..51. Epoch 1: the same first 21, then 3 (-1)^r.
    Epoch 2: the same first 21, then 30 zeros. The first 21 sum to -1 with sum of squares 21, so in every epoch
    var_21 = (21 - 1/21) / 20 = 22/21. var_51: epoch 0 (51 - 1/51) / 50 = 52/51, so |ratio - 1| = |(52/51)(21/22) - 1|
    = 5/187; epoch 1 (21 + 270 - 1/51) / 50 = 1484/255, so 4259/935; epoch 2 (21 - 1/51) / 50 = 107/255, so 1121/1870.
    The median of the three is 1121/1870."""
    r = np.arange(1, 52)
    alt = (-1.0) ** r
    x = np.stack([alt, alt.copy(), alt.copy()], axis=1)
    x[21:, 1] = 3.0 * alt[21:]
    x[21:, 2] = 0.0
    return x


def test_k_convergence_on_a_hand_built_3_epoch_example() -> None:
    """The median over epochs of |var_51 / var_21 - 1| is 1121/1870 (derivation in hand_built)."""
    x = hand_built()
    small, large = (
        oracle_moments([truth(e) for e in x[:k]], [slips([])] * k, config_id="c", form="marginal", slip_window_s=1.0)
        for k in (21, 51)
    )
    kc = k_convergence(small, large)
    assert kc["median_rel_change"] == pytest.approx(float(Fraction(1121, 1870)), rel=1e-12)
    assert kc["epochs"] == 3.0


@pytest.mark.parametrize("seed", [1, 2])
def test_k_convergence_is_the_median_relative_change_of_the_sample_variances(seed: int) -> None:
    """For K = 51 and 101 realizations, nested and independent, the statistic is median |var_a / var_b - 1| with
    var the ddof = 1 variance over realizations."""
    rng = np.random.default_rng(seed)
    x, y = rng.standard_normal((101, 120)), rng.standard_normal((51, 120))

    def moments(e: np.ndarray) -> pa.Table:
        return oracle_moments([truth(r) for r in e], [slips([])] * len(e), config_id="c", form="marginal",
                              slip_window_s=1.0)  # fmt: skip

    large, small, other = moments(x), moments(x[:51]), moments(y)
    v101, v51, w51 = (a.var(axis=0, ddof=1) for a in (x, x[:51], y))
    for a, b, va, vb in ((small, large, v101, v51), (other, large, v101, w51), (small, other, w51, v51)):
        expected = np.median(np.abs(va / vb - 1.0))
        assert k_convergence(a, b)["median_rel_change"] == pytest.approx(expected, rel=1e-12)


def test_ensembles_without_a_common_epoch_raise_their_own_error() -> None:
    """Its own ValueError subclass, so a caller can record the comparison as not computed and catch no other refusal."""
    rng = np.random.default_rng(3)
    a = oracle_moments([truth(rng.standard_normal(10)) for _ in range(3)], [slips([])] * 3, config_id="a",
                       form="conditional", slip_window_s=0.1)  # fmt: skip
    b = oracle_moments([truth(rng.standard_normal(20)).slice(10) for _ in range(3)], [slips([])] * 3, config_id="b",
                       form="conditional", slip_window_s=0.1)  # fmt: skip
    with pytest.raises(NoCommonEpochs, match="no epoch with a variance in both ensembles"):
        k_convergence(a, b)
    assert issubclass(NoCommonEpochs, ValueError)
