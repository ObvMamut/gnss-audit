"""s42, segment A's clean structure, against its committed JSON: the f^-3 clock fit below 4 Hz and its prediction of
the low band, also through the estimator's own smoothing; the ghosts' share of the sub-4 Hz common phase; and one entry
of the simulated coherence null, from its seed. Where run 3's files are on disk, the JSON's block is recomputed from
the pinned files."""

import json
from collections.abc import Callable

import numpy as np
import pytest
from scipy.signal import windows as sp_windows

from gnssaudit.uq import circularity as circ
from gnssaudit.uq.loop import CarrierLoop
from review import s42_segment_a_clean_structure as s42
from tests import helpers

T = 1e-3
L = circ.n_tapers(circ.NW_DEFAULT)


loop = helpers.loop35  # the fixture, registered in this module by name


# ------------------------------------------------------------------------------------------------ the clock's shape
def test_an_f3_clock_fitted_below_4_hz_predicts_the_low_band_level() -> None:
    """From the committed JSON: the real satellites' W = 5 s bins below 4 Hz, read on an assumed f^-3 clock shape at
    the bin centres, give an r that predicts the W = 2 s low band (4-15 Hz) within 1 SE and the W = 5 s bins from 4 Hz
    within 2 SE. The 10 Hz reading (1.5 SE from 0, upper 95 % 1/27.6 of the simulated r = 1 case) would predict the low
    band 3.4 SE above the measurement."""
    q1 = json.loads((s42.RESULTS / "s42_segment_a_clean_structure.json").read_text())["units"][s42.PRIMARY][
        "q1_common_phase"
    ]
    loop = CarrierLoop.gnsssdr(35.0, T)

    def shape_mean(window_s: float, lo: float, hi: float) -> tuple[float, int]:
        f = np.fft.rfftfreq(round(window_s / T), T)
        mask = circ.low_band(loop, window_s).mask & (f >= lo) & (f < hi)
        return float(np.mean(((0.1**2 + f[mask] ** 2) / (0.1**2 + 10.0**2)) ** -1.5)), int(mask.sum())

    w5 = q1["real_real_other_window_lengths"]["5"]["level"]
    below, n_below = shape_mean(5.0, 0.0, 4.0)
    above5, n_above5 = shape_mean(5.0, 4.0, np.inf)
    low2, n_low2 = shape_mean(2.0, 0.0, np.inf)
    assert (n_below, n_above5, n_low2) == (w5["low_below_4hz"]["n_bins"], w5["low_from_4hz"]["n_bins"], 23)
    assert n_below == 12 and below == pytest.approx(78.21, abs=0.01)
    assert low2 == pytest.approx(q1["task4_mapping"]["task4_clock_r1_low_band_mean_r45"], rel=1e-12)

    r = w5["low_below_4hz"]["r45"] / below
    r_se = w5["low_below_4hz"]["r45_se"] / below
    assert r == pytest.approx(0.00633, abs=5e-5) and r_se == pytest.approx(0.00101, abs=5e-5)
    low = q1["real_real"]["level"]["low"]
    assert (low["r45"], low["r45_se"]) == (pytest.approx(0.0148, abs=5e-5), pytest.approx(0.0102, abs=5e-5))
    assert r * low2 == pytest.approx(0.0183, abs=5e-4)
    assert abs(low["r45"] - r * low2) < low["r45_se"]
    from4 = w5["low_from_4hz"]
    assert abs(from4["r45"] - r * above5) < 2 * from4["r45_se"]

    r10 = q1["task4_mapping"]["equivalent_r_10hz"]
    assert r10 == pytest.approx(0.0171, abs=5e-5)
    assert r10 * low2 == pytest.approx(0.0493, abs=5e-4)
    assert (r10 * low2 - low["r45"]) / low["r45_se"] == pytest.approx(3.38, abs=0.01)
    at10 = q1["real_real"]["level"]["8_12hz"]
    assert at10["r45"] / at10["r45_se"] == pytest.approx(1.46, abs=0.01)
    r10_up = q1["task4_mapping"]["equivalent_r_10hz_upper95"]
    assert r10_up == pytest.approx(0.0363, abs=5e-5) and 1 / r10_up == pytest.approx(27.6, abs=0.05)


def _expected_reading(
    loop: CarrierLoop, window_s: float, mask: np.ndarray, shape: Callable[[np.ndarray], np.ndarray], pad: int = 16
) -> float:
    """The expectation of s42's input-referred reading (band mean over bins of the multitaper estimate of S |H_d|^2,
    over |H_d|^2 at the bin) for a common input phase of PSD shape S: E[T |E_k(f)|^2] = T int S |H_d|^2 (f') |V_k(f -
    f')|^2 df' (the window mean's removal adds -V_k(f) / N to the kernel, negligible outside DC's main lobe)."""
    n = round(window_s / T)
    m = pad * n
    tapers = np.asarray(sp_windows.dpss(n, circ.NW_DEFAULT, L), dtype=np.float64)
    v2 = np.abs(np.fft.fft(tapers, m, axis=1)) ** 2
    phi = np.fft.fftfreq(m, T)
    p_d = shape(np.abs(phi)) * np.abs(loop.freq_response(2 * np.pi * phi * T, "disc")) ** 2
    f = np.fft.rfftfreq(n, T)
    hd2 = np.abs(loop.freq_response(2 * np.pi * f * T, "disc")) ** 2
    idx = np.flatnonzero(mask)
    e = np.array([np.mean(np.sum(p_d * np.roll(v2, pad * j, axis=1), axis=1)) / m for j in idx])
    return float(np.mean(e / hd2[idx]))


def test_the_f3_fit_holds_with_the_estimators_own_smoothing(loop: CarrierLoop) -> None:
    """The f^-3 fit above, redone through the estimator's own expectation: the multitaper smooths S |H_d|^2 over
    +-NW/W, and |H_d|^2 rises as f^4.50 over 1.6-3.2 Hz. The fit still predicts 4-15 Hz within 1 SE; the 10 Hz reading
    would predict it 4.0 SE high. Of the kernel checks, a flat d spectrum reading exactly flat tests the normalisation
    only; a white input reading 1.006 on the W = 2 s low band agrees with a Monte Carlo run through the loop
    (1.020 +- 0.046), which resolves the shape dependence only to about +-0.09."""
    q1 = json.loads((s42.RESULTS / "s42_segment_a_clean_structure.json").read_text())["units"][s42.PRIMARY][
        "q1_common_phase"
    ]

    def f3(f: np.ndarray) -> np.ndarray:
        return ((0.1**2 + f**2) / (0.1**2 + 10.0**2)) ** -1.5

    def masks(window_s: float) -> dict[str, np.ndarray]:
        f = np.fft.rfftfreq(round(window_s / T), T)
        low = circ.low_band(loop, window_s).mask
        return {"low": low, "below_4": low & (f < 4.0), "8_12": (f >= 8.0) & (f <= 12.0)}

    m5, m2 = masks(5.0), masks(2.0)
    f2 = np.fft.rfftfreq(round(2.0 / T), T)
    inv_hd2 = np.abs(loop.freq_response(2 * np.pi * f2[m2["low"]] * T, "disc")) ** -2
    flat_d = _expected_reading(
        loop, 2.0, m2["low"], lambda f: np.abs(loop.freq_response(2 * np.pi * f * T, "disc")) ** -2
    )
    assert flat_d == pytest.approx(float(np.mean(inv_hd2)), rel=1e-6)
    assert _expected_reading(loop, 2.0, m2["low"], lambda f: np.ones_like(f)) == pytest.approx(1.006, abs=5e-4)
    assert _expected_reading(loop, 5.0, m5["below_4"], lambda f: np.ones_like(f)) == pytest.approx(1.269, abs=1e-3)

    def hd2(f: float) -> float:
        return float(np.abs(loop.freq_response(2 * np.pi * np.array([f]) * T, "disc"))[0] ** 2)

    assert np.log(hd2(3.2) / hd2(1.6)) / np.log(2.0) == pytest.approx(4.50, abs=0.005)
    assert np.log(hd2(4.0) / hd2(1.6)) / np.log(2.5) == pytest.approx(3.52, abs=0.005)

    below = _expected_reading(loop, 5.0, m5["below_4"], f3)
    low2 = _expected_reading(loop, 2.0, m2["low"], f3)
    at812 = _expected_reading(loop, 2.0, m2["8_12"], f3)
    assert (below, low2, at812) == (pytest.approx(86.35, abs=0.01), pytest.approx(3.395, abs=5e-4),
                                    pytest.approx(1.147, abs=5e-4))  # fmt: skip
    w5 = q1["real_real_other_window_lengths"]["5"]["level"]["low_below_4hz"]
    low = q1["real_real"]["level"]["low"]
    at10 = q1["real_real"]["level"]["8_12hz"]
    r, r_se = w5["r45"] / below, w5["r45_se"] / below
    assert (r, r_se) == (pytest.approx(0.00573, abs=5e-5), pytest.approx(0.00091, abs=5e-5))
    assert r * low2 == pytest.approx(0.0195, abs=5e-4) and abs(low["r45"] - r * low2) < low["r45_se"]
    r10 = at10["r45"] / at812
    assert r10 == pytest.approx(0.0165, abs=5e-5) and 1 / (at10["r45_upper95"] / at812) == pytest.approx(28.5, abs=0.05)
    assert (r10 * low2 - low["r45"]) / low["r45_se"] == pytest.approx(4.04, abs=0.01)


def test_the_ghosts_carry_at_most_part_of_the_sub_4hz_common_phase() -> None:
    """The committed reading at W = 5 s below 4 Hz: ghost-real r45 is 1.7 SE from 0, and the one-sided upper 95 % of
    its ratio to real-real (Fieller, real-real's SE folded in, their correlation ignored) is 0.48, just under half on
    rough 16-window SEs. From 4 Hz both are at 0."""
    q1 = json.loads((s42.RESULTS / "s42_segment_a_clean_structure.json").read_text())["units"][s42.PRIMARY][
        "q1_common_phase"
    ]
    gr = q1["ghost_real_other_window_lengths"]["5"]
    rr = q1["real_real_other_window_lengths"]["5"]["level"]
    assert gr["pairs"] == 12 and gr["n_used"] == 16
    below = gr["level"]["low_below_4hz"]
    assert (below["r45"], below["r45_se"]) == (pytest.approx(0.113, abs=5e-4), pytest.approx(0.066, abs=5e-4))
    assert below["r45"] / below["r45_se"] == pytest.approx(1.71, abs=0.01)
    assert below["r45_upper95"] == pytest.approx(0.222, abs=5e-4)
    # Fieller: the ratio rho's upper bound solves (g - rho r)^2 = z^2 (s_g^2 + rho^2 s_r^2), z one-sided 95 %
    g, s_g, r, s_r, z = below["r45"], below["r45_se"], rr["low_below_4hz"]["r45"], rr["low_below_4hz"]["r45_se"], 1.645
    a = r**2 - z**2 * s_r**2
    assert a > 0  # real-real is significant at that level, so the bound is finite
    upper = (g * r + np.sqrt((g * r) ** 2 - a * (g**2 - z**2 * s_g**2))) / a
    assert upper == pytest.approx(0.482, abs=5e-4) and upper < 0.5
    for v in (gr["level"]["low_from_4hz"], rr["low_from_4hz"]):
        assert abs(v["r45"]) < v["r45_se"], v


# ------------------------------------------------------------------------------------------------ run 3 (data)
RUN3 = s42.RUN3_DIR
needs_run3 = pytest.mark.skipif(not (RUN3 / "summary.json").is_file(), reason="run 3's files are not on this machine")


@needs_run3
def test_the_committed_json_reproduces_from_the_pinned_files() -> None:
    """A-clean-A's block of review/results/s42_segment_a_clean_structure.json, recomputed from the pinned files."""
    committed = json.loads((s42.RESULTS / "s42_segment_a_clean_structure.json").read_text())
    got = json.loads(json.dumps(s42.jsonable(s42.primary_block(committed["coherence_null"]))))
    assert _close(got, committed["units"][s42.PRIMARY])


def test_the_committed_coherence_null_reproduces_from_its_seed(loop: CarrierLoop) -> None:
    """One entry of the simulated null (W = 2 s, n = 2, the Lambda band, seed NULL_SEED + n as the study draws it)."""
    committed = json.loads((s42.RESULTS / "s42_segment_a_clean_structure.json").read_text())
    got = s42.coherence_null(2, loop, band="lambda", n_windows=s42.NULL_WINDOWS, seed=s42.NULL_SEED + 2)
    assert _close(json.loads(json.dumps(s42.jsonable(got))), committed["coherence_null"]["2"]["n2"]["lambda"])


def _close(a: object, b: object, path: str = "") -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), path
        return all(_close(a[k], b[k], f"{path}.{k}") for k in a)
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), path
        return all(_close(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b, strict=True)))
    if isinstance(a, float) and isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-15), path
        return True
    assert a == b, path
    return True
