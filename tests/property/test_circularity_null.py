"""Lambda's null on s10's configuration.

s10 (`review/s10_statistics.py`, its `f16` rows) drew d = H_d q and an independent m, both unit white, through
GNSS-SDR's loop at a configured 5 and 35 Hz, with W = 2 s, NW = 4 and 7 tapers. Its variance was 6.67 and 7.09 times the
nominal 2 psi'(L) / n_bins, so the nominal 0.05 test had size 0.44 and 0.46. Here the production statistic
(`uq.circularity.lambda_windows`) reproduces that inflation and the nominal size on fresh draws, and the calibrated null
(`NullCalibration`, fitted on one set of windows) has size within 1 point of alpha on an independent set.

Draws: 20 000 windows to fit and 20 000 to test, per loop. The size's Monte Carlo SE is then about 0.0019 (binomial
0.0015, plus 0.0012 from the fitted variance), so the +-0.01 check sits about 5 SE out. s10 had 4 000 windows, and its
SE dominates the inflation comparison (about 2.2 % of the variance).
"""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from gnssaudit.uq import circularity as circ
from gnssaudit.uq.loop import CarrierLoop

T = 1e-3
W_S = 2.0
N_WIN = 2000
NW = 4.0
ALPHA = 0.05
N_FIT = N_TEST = 20_000
S10_REPS = 4000  # s10's windows per loop
WINDOWS_PER_ROW = 50
ROWS_PER_BATCH = 10
BURN = 20_000  # s10's burn-in, in samples
S10_JSON = Path(__file__).resolve().parents[2] / "review" / "results" / "s10_statistics.json"


def s10_f16(bn_hz: float) -> dict[str, float]:
    rows = json.loads(S10_JSON.read_text())["f16"]
    return next(r for r in rows if r["bn_cfg_hz"] == bn_hz)


def null_lambda(loop: CarrierLoop, n_windows: int, seed: int) -> np.ndarray:
    """s10's null, n_windows windows of W = 2 s. Each row is one series after s10's burn-in, cut into consecutive
    windows: the loop's memory is a few tens of milliseconds, so windows 2 s apart are independent up to its tail."""
    rng = np.random.default_rng(seed)
    rows = n_windows // WINDOWS_PER_ROW
    out = []
    for start in range(0, rows, ROWS_PER_BATCH):
        nr = min(ROWS_PER_BATCH, rows - start)
        q = rng.standard_normal((nr, BURN + WINDOWS_PER_ROW * N_WIN))
        d = loop.filter(q, "disc")[:, BURN:]
        m = rng.standard_normal((nr, WINDOWS_PER_ROW * N_WIN))
        out.append(circ.lambda_windows(d, m, loop, window_s=W_S, nw=NW).ravel())
    return np.concatenate(out)


def p_circ_null(bn_hz: float, seed: int) -> dict[str, float]:
    """Everything this file measures at one loop."""
    loop = CarrierLoop.gnsssdr(bn_hz, T)
    band = circ.lambda_band(loop, W_S)
    nominal = circ.nominal_variance(band.n_bins, circ.n_tapers(NW))
    fit = null_lambda(loop, N_FIT, seed)
    test = null_lambda(loop, N_TEST, seed + 1)
    cal = circ.NullCalibration.fit(fit)
    kurt = float(stats.kurtosis(fit, fisher=False))
    crit = float(stats.norm.ppf(1 - ALPHA / 2))
    return {
        "n_bins": band.n_bins,
        "nominal_var": nominal,
        "null_mean": cal.mean,
        "null_mean_se": float(np.sqrt(cal.var / cal.n_windows)),
        "null_sd": float(np.sqrt(cal.var)),
        "inflation": cal.var / nominal,
        "inflation_rel_se": float(np.sqrt((kurt - 1) / cal.n_windows)),  # Var(s^2) / sigma^4 = (kurt - 1) / n
        "kurtosis": kurt,
        "size_nominal": float(np.mean(np.abs(test / np.sqrt(nominal)) > crit)),
        "size_calibrated": float(np.mean(np.abs(cal.z(test)) > crit)),
    }


# each loop takes about 12 s; the 5 Hz loop (s10's contrast case) runs only in the full suite
@pytest.fixture(
    scope="module", params=[pytest.param(5.0, id="5Hz", marks=pytest.mark.slow), pytest.param(35.0, id="35Hz")]
)
def measured(request: pytest.FixtureRequest) -> tuple[dict[str, float], dict[str, float]]:
    bn = float(request.param)
    return p_circ_null(bn, seed=20261029 + int(bn)), s10_f16(bn)


def test_band_and_nominal_variance_are_s10s(measured: tuple[dict[str, float], dict[str, float]]) -> None:
    mine, s10 = measured
    assert mine["n_bins"] == s10["n_bins"]
    assert mine["nominal_var"] == pytest.approx(s10["docs_var_2psi1_over_nbins"], rel=1e-12)


def test_null_variance_inflation_reproduces_s10(measured: tuple[dict[str, float], dict[str, float]]) -> None:
    # within 3 SE of the difference (both estimates' SE)
    mine, s10 = measured
    ref = s10["variance_inflation"]
    se = np.hypot(mine["inflation"] * mine["inflation_rel_se"], ref * np.sqrt((mine["kurtosis"] - 1) / S10_REPS))
    assert abs(mine["inflation"] - ref) <= 3 * se
    assert mine["inflation"] > 5.0  # the nominal variance is far too small: the reason Lambda is calibrated


def test_null_mean_reproduces_s10(measured: tuple[dict[str, float], dict[str, float]]) -> None:
    mine, s10 = measured
    se = np.hypot(mine["null_mean_se"], mine["null_sd"] / np.sqrt(S10_REPS))
    assert abs(mine["null_mean"] - s10["null_mean"]) <= 3 * se


def test_nominal_size_reproduces_s10(measured: tuple[dict[str, float], dict[str, float]]) -> None:
    mine, s10 = measured
    ref = s10["size_at_nominal_0.05_docs_variance"]
    se = np.sqrt(ref * (1 - ref) * (1 / N_TEST + 1 / S10_REPS))
    assert abs(mine["size_nominal"] - ref) <= 3 * se


def test_calibrated_size_is_within_one_point_of_alpha(measured: tuple[dict[str, float], dict[str, float]]) -> None:
    mine, _ = measured
    assert abs(mine["size_calibrated"] - ALPHA) <= 0.01
