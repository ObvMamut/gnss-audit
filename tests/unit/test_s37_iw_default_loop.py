"""s37 at GNSS-SDR's default loop: the P5 projection at 5 Hz against s02's `predictions`, the uncorrected identity's
block-average bias (s08's band-pass), and every G4 forecast cell in its committed JSON at its target share, or its
calibration saying why."""

import json
from pathlib import Path

import numpy as np
import pytest

from gnssaudit.uq.loop import CarrierLoop
from review.s02_window_and_p5 import predictions
from review.s37_iw_default_loop import BIT_SAMPLES, N_WIN, SHARE_REL_TOL, ar1_psd, identity_check, phi_pred

T = 1e-3
S37_JSON = Path(__file__).resolve().parents[2] / "review" / "results" / "s37_iw_default_loop.json"


@pytest.fixture(scope="module")
def loop5() -> CarrierLoop:
    return CarrierLoop.gnsssdr(5.0, T)


@pytest.mark.parametrize("bn_hz", [35.0, 5.0])
def test_uncorrected_identity_shows_the_block_average_bias(bn_hz: float) -> None:
    """Dynamics only (q = m = 0): the uncorrected P2' estimate is Var(d), and Var(d) / Var(e) - 1 is the block-average
    term beta / Var(e_dyn) within 2.5 Monte Carlo SE. At 35 Hz that bias is real (-2.2 %, many SE from zero); at 5 Hz
    it is below 0.1 %."""
    loop = CarrierLoop.gnsssdr(bn_hz, T)
    r = identity_check(loop, "inband_dynamics_only", n=1_000_000, rng=np.random.default_rng(7))
    rel, pred = r["estimate"] / r["truth"] - 1, r["bias_pred"] / r["truth"]
    assert abs(rel - pred) < 2.5 * r["rel_se"]
    if bn_hz == 35.0:
        assert rel < -0.02 and abs(rel) > 20 * r["rel_se"]
    else:
        assert abs(rel) < 1e-3


def test_phi_pred_reproduces_s02s_projection_at_5_hz(loop5: CarrierLoop) -> None:
    ref = predictions(loop5, 0.3, 2000)["projection_once"]
    assert phi_pred(loop5, ar1_psd(0.3), 2.0, bits=False) == pytest.approx(ref, rel=5e-3)


def test_every_forecast_cell_in_the_result_is_at_its_target_share_or_says_why() -> None:
    """The target is run 3's share (s38), within SHARE_REL_TOL = 1 %: the realised share is the calibration's own
    statistic on the same draws, so 1 % leaves room only for the bisection's stop, far inside the two ghosts' own share
    spread (6 % to 2x in s38). The clean cell has no jammer: its realised share is the thermal sampling error of mean
    e^2 over 22 channels x 3 000 scored instants, SE sqrt(2 / 66 000) = 0.0055 for Gaussian errors about 20 ms apart
    (the loop's correlation time is under 10 ms), so it must lie within 4 SE."""
    cells = json.loads(S37_JSON.read_text())["q7_g4_forecast"]["cells"]
    assert len(cells) == 14
    for r in cells:
        cal = r["calibration"]
        if r["share"] == 0.0:
            n_scored = (64_000 // N_WIN - 2) * N_WIN // BIT_SAMPLES
            assert cal["gain"] == 0.0 and abs(r["realised_share"]) <= 4 * np.sqrt(2 / (r["n_locked"] * n_scored))
        elif cal["reached"]:
            assert r["realised_share"] == pytest.approx(r["share"], rel=SHARE_REL_TOL), r["cell"]
        else:
            assert cal["reason"] and np.isfinite(r["realised_share"]), r["cell"]
