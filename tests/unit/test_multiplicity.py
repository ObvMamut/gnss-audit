"""Holm and Benjamini-Hochberg on textbook vectors, and Holm against an independent step-down on seeded random
p-vectors (statsmodels is not in the environment)."""

import math

import numpy as np
import pytest
from scipy import stats

from gnssaudit.eval.multiplicity import bh, holm

# Benjamini and Hochberg (1995), section 4: the 15 p-values of Neuhaus et al. (1992), sorted
BH95 = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240, 0.4262, 0.5719, 0.6528,
        0.7590, 1.000]  # fmt: skip

ALPHA = 0.05  # the familywise level
M = 7  # the family's size, whatever is tested
FIRST_RANK = ALPHA / M  # the first-ranked hypothesis's bar: 0.0071428...


def test_bh_on_the_1995_example() -> None:
    # step-up: p_(4) = 0.0095 <= 4 (0.05) / 15 = 0.0133, and no larger i has p_(i) <= i (0.05) / 15
    out = bh(BH95, q=0.05)
    assert out.reject.tolist() == [True] * 4 + [False] * 11
    np.testing.assert_allclose(out.p_adjusted, stats.false_discovery_control(BH95, method="bh"), rtol=1e-12)


def test_bh_default_q_is_ten_percent() -> None:
    # q = 0.10: p_(9) = 0.0459 <= 9 (0.10) / 15 = 0.06, p_(10) = 0.324 > 0.0667
    assert bh(BH95).reject.tolist() == [True] * 9 + [False] * 6


def test_holm_on_the_1995_example() -> None:
    # step-down: p_(4) = 0.0095 > 0.05 / 12 stops it after three
    assert holm(BH95, alpha=0.05).reject.tolist() == [True] * 3 + [False] * 12


def test_holm_on_the_four_hypothesis_example() -> None:
    # Holm (1979) as usually worked: p = (0.01, 0.04, 0.03, 0.005) at alpha = 0.05 rejects H1 and H4.
    # Adjusted p: sorted 0.005 x 4, 0.01 x 3, 0.03 x 2, 0.04 x 1 = 0.02, 0.03, 0.06, 0.04, made monotone: 0.06 for both
    out = holm([0.01, 0.04, 0.03, 0.005])
    assert out.reject.tolist() == [True, False, False, True]
    np.testing.assert_allclose(out.p_adjusted, [0.03, 0.06, 0.06, 0.02], rtol=1e-12)


def test_input_order_is_kept_and_adjusted_p_is_capped_at_one() -> None:
    p = np.array(BH95)[::-1]
    np.testing.assert_allclose(holm(p).p_adjusted, holm(BH95).p_adjusted[::-1], rtol=1e-12)
    np.testing.assert_allclose(bh(p).p_adjusted, bh(BH95).p_adjusted[::-1], rtol=1e-12)
    assert holm(BH95).p_adjusted.max() == 1.0
    assert bh(BH95).p_adjusted.max() == 1.0


def test_empty_family() -> None:
    assert holm([]).reject.size == 0
    assert bh([]).p_adjusted.size == 0


@pytest.mark.parametrize("bad", [[0.1, float("nan")], [0.1, 1.2], [-0.01]])
def test_invalid_p_values_are_refused(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="p-values"):
        holm(bad)
    with pytest.raises(ValueError, match="p-values"):
        bh(bad)


def _step_down(p: list[float], level: float) -> list[bool]:
    """Holm's step-down at level, written from the procedure, independently of eval.multiplicity: order the p's
    ascending; reject the i-th smallest (i = 1..m) while p_(i) <= level / (m - i + 1); stop at the first that is not."""
    m = len(p)
    ranked = sorted(range(m), key=lambda i: p[i])
    reject = [False] * m
    for i, j in enumerate(ranked):
        if p[j] > level / (m - i):
            break
        reject[j] = True
    return reject


def _adjusted(p: list[float]) -> list[float]:
    """Holm's adjusted p's by definition: the i-th smallest takes max over j <= i of min(1, (m - j + 1) p_(j))."""
    m = len(p)
    ranked = sorted(range(m), key=lambda i: p[i])
    out = [0.0] * m
    running = 0.0
    for i, j in enumerate(ranked):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def _random_p(rng: np.random.Generator, m: int) -> list[float]:
    """p-vectors of every kind: uniform, small (down to 1e-5), tied (two decimals), exactly 0 or 1, at FIRST_RANK."""
    kind = int(rng.integers(0, 4))
    if kind == 0:
        p = rng.uniform(0.0, 1.0, m)
    elif kind == 1:
        p = 10.0 ** -rng.uniform(0.0, 5.0, m)
    elif kind == 2:
        p = np.round(rng.uniform(0.0, 0.1, m), 2)
    else:
        p = rng.choice([0.0, FIRST_RANK, ALPHA / 6, 0.01, 0.5, 1.0], m)
    return [float(x) for x in p]


def test_holm_matches_an_independent_step_down_on_random_p_vectors():
    """2 000 seeded vectors, half at m = 7 and half at m = 1 to 9: holm's adjusted p's equal _adjusted's to binary64
    rounding, and its rejections at 0.05 and at a random level equal the step-down's except by rounding (p_(i) <=
    level / (m - i + 1) against (m - i + 1) p_(i) <= level): there the adjusted p must equal the level to 1e-14."""
    rng = np.random.default_rng(20261109)
    for n in range(2000):
        m = M if n % 2 else int(rng.integers(1, 10))
        p = _random_p(rng, m)
        want = _adjusted(p)
        assert np.allclose(holm(p, ALPHA).p_adjusted, want, rtol=1e-15, atol=0.0)
        for level in (ALPHA, float(rng.uniform(0.001, 0.2))):
            sd = _step_down(p, level)
            ours = [bool(x) for x in holm(p, level).reject]
            assert all(math.isclose(want[i], level, rel_tol=1e-14) for i in range(m) if ours[i] != sd[i])
