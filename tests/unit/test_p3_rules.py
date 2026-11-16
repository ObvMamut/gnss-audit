"""Every number the E4-cal and E5-cal rules fix ahead of E4's data, recomputed and asserted.

Each computed value (a CW offset and its beats, a code line's power, a share forecast, a slow-class beat and level, a
threshold, a margin, a matched level) comes from the project's own code (gnssaudit.sim.despread, gnssaudit.uq.loop,
gnssaudit.eval) and from committed results (review/results/s37_iw_default_loop.json, s38_e4_design_inputs.json, and
s39's and s42's values, copied with their keys and SHA-256). No run directory is read: run 3's segment A survey values
are copied below with their source and SHA-256.

The functions above the tests (cw_offset_hz, beat_hz, simplicity_key, g4_passes, superior, noninferior,
g4_passes_amended, g4_verdicts, d_tau_flag, coherence_band, k_check_reading) are the rules' reference forms: the E4
runner and the analysis must agree with them. The amended G4 rule decides; the original is reported beside it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from gnssaudit.eval.bootstrap import Crossed, crossed_weights
from gnssaudit.eval.dependence import tau_int_s
from gnssaudit.sim import despread as ds
from gnssaudit.uq.baselines import b2_sigma_m
from gnssaudit.uq.circularity import Band, coherence, low_band, n_tapers, window_samples
from gnssaudit.uq.loop import CarrierLoop
from review.s37_iw_default_loop import (
    S38_SHA256,
    Process,
    auc,
    bits_spectrum,
    lambda_shift,
    phase_screen_psd,
    phi_pred,
    predicted_coverage_tone,
    tone_psd,
)

ROOT = Path(__file__).resolve().parents[2]
S37 = ROOT / "review" / "results" / "s37_iw_default_loop.json"
S38 = ROOT / "review" / "results" / "s38_e4_design_inputs.json"
T = 1e-3
LOOP = CarrierLoop.gnsssdr(35.0, T)  # the default loop, kappa = 1/2
N_GRID = 1 << 20
F = np.fft.fftfreq(N_GRID, T)
W_GRID = 2 * np.pi * F * T
HPHI2 = np.abs(LOOP.freq_response(W_GRID, "phase")) ** 2
HD2 = np.abs(LOOP.freq_response(W_GRID, "disc")) ** 2

# Run 3's segment A survey (/srv/gnss/results/E2/9650dc00e766/units/survey-A/survey.json, SHA-256
# 3804b47b5cddfbec65a9fb1dfd8820bd2cd50e3bcec5fe81931913151da989dc, equal to its done.json).
GHOSTS_A = ((32, 1510.0), (31, -2440.0))  # ghost 0, ghost 1: PRN and Doppler (Hz)
SATS_A = {4: -2002.482177734375, 6: -2779.141357421875, 7: 3458.1865234375, 9: -112.07771301269531,
          11: -176.279541015625, 16: 2406.192626953125, 26: -117.80834197998047}  # fmt: skip
GHOST_CN0_DBHZ = 45.0  # set against the floor's N0, as the jammer levels are (E2-v3.yaml ghosts.cn0_db_hz)
ALLOWED_LEVELS = (50.0, 55.0, 60.0, 65.0, 70.0)  # run 3's grid levels where ghost truth was kept
FS = 4.092e6  # 4 samples per chip for the despread checks


def wrap_hz(x: float) -> float:
    """A frequency folded onto the 1 kHz integrate-and-dump grid of a C/A prompt: [-500, 500) Hz."""
    return (x + 500.0) % 1000.0 - 500.0


def cw_offset_hz(ghost0_doppler_hz: float, beat0_hz: float) -> float:
    """The CW frequency nearest the band centre that gives ghost 0 the despread beat beat0_hz: wrap(f_g0 + beat0)."""
    return wrap_hz(ghost0_doppler_hz + beat0_hz)


def beat_hz(f_j_hz: float, doppler_hz: float) -> float:
    """The despread beat of a CW at f_J on a channel at Doppler f_D: wrap(f_J - f_D)."""
    return wrap_hz(f_j_hz - doppler_hz)


def thermal_cyc2() -> dict[int, float]:
    s38 = json.loads(S38.read_text())
    g = s38["q1_thermal"]["ghosts"]
    return {32: float(g["ghost32"]["thermal_cyc2"]), 31: float(g["ghost31"]["thermal_cyc2"])}


def kappa(s: np.ndarray) -> float:
    """The share of a spectrum's power the loop's phase transfer passes, sum |H_phi|^2 S / sum S."""
    return float(np.sum(HPHI2 * s) / np.sum(s))


def line_power(prn: int, doppler_hz: float, f_j_hz: float, code: np.ndarray | None = None) -> float:
    """E|eta|^2 of a unit-power CW at f_J despread against the ghost (sim.despread): the code line's power. Every
    line aliases onto the one beat, so |eta_k| is the same in every block, and four blocks give it."""
    d = ds.Despreader(prn=prn, fs_hz=FS, doppler_hz=doppler_hz, code=code)
    eta2 = np.abs(d.despread(ds.cw(d.ns * 4, FS, f_j_hz, 1.0))) ** 2
    assert np.ptp(eta2) <= 1e-9 * eta2.mean(), "a CW's despread power should be the same in every block"
    return float(eta2.mean())


def noise_power(
    prn: int, doppler_hz: float, rng: np.random.Generator, bw_hz: float = 2e6, n_blocks: int = 2000
) -> float:
    """E|eta|^2 of unit-power band-limited noise (E2-v3's 2 MHz) despread against the ghost."""
    d = ds.Despreader(prn=prn, fs_hz=FS, doppler_hz=doppler_hz)
    n = d.ns * n_blocks
    x = np.fft.fft((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2))
    x[np.abs(np.fft.fftfreq(n, 1 / FS)) > bw_hz / 2] = 0
    return float(np.mean(np.abs(d.despread(np.fft.ifft(x) / np.sqrt(bw_hz / FS))) ** 2))


def share(level_db_hz: float, power: float, kap: float, thermal: float) -> float:
    """The linear-loop forecast of an interference's error variance over the ghost's measured thermal variance: the
    despread phasor of power (J/C) E|eta|^2 puts half its power in quadrature, and the loop passes kappa of it."""
    jc = 10 ** ((level_db_hz - GHOST_CN0_DBHZ) / 10)
    return jc * power / 2 * kap / (thermal * (2 * np.pi) ** 2)


# ------------------------------------------------------------------------------------------------- the CW class
def test_cw_offset_puts_ghost0_at_7_hz_and_ghost1_at_minus_43_hz():
    (p0, f0), (p1, f1) = GHOSTS_A
    f_j = cw_offset_hz(f0, 7.0)
    assert f_j == pytest.approx(-483.0)
    assert beat_hz(f_j, f0) == pytest.approx(7.0)
    assert beat_hz(f_j, f1) == pytest.approx(-43.0)  # the ghosts sit 3 950 Hz apart: -50 Hz mod 1 kHz
    # both beats clear of the 500 Hz Nyquist, by at least 400 Hz
    assert min(500 - abs(beat_hz(f_j, f)) for _, f in GHOSTS_A) >= 400
    # the 50 Hz rule: no real satellite of the survey sits within 50 Hz of zero beat
    beats_real = {p: beat_hz(f_j, f) for p, f in SATS_A.items()}
    assert min(abs(b) for b in beats_real.values()) == pytest.approx(58.81, abs=0.01)  # PRN 7
    assert min(abs(b) for b in beats_real.values()) >= 50
    # discrimination: a CW at the band centre beats at 490 and 440 Hz, inside 100 Hz of the Nyquist
    assert [beat_hz(0.0, f) for _, f in GHOSTS_A] == pytest.approx([490.0, 440.0])


def test_the_cw_lines_are_typical_c_a_lines_and_move_little_with_the_code_phase():
    (p0, f0), (p1, f1) = GHOSTS_A
    f_j = cw_offset_hz(f0, 7.0)
    mean_line_db = 10 * math.log10(1 / 1023)  # -30.10 dB: a C/A line's mean power
    db = {p: 10 * math.log10(line_power(p, f, f_j)) for p, f in GHOSTS_A}
    assert db[p0] == pytest.approx(-28.79, abs=0.02)
    assert db[p1] == pytest.approx(-31.97, abs=0.02)
    # each realization has its own code phase: the line's power moves with it, because the lines next to the beat
    # alias onto it with a phase set by the code's shift (34 shifts, 31 chips apart)
    spread = {}
    for prn, f, fj in ((p0, f0, f_j), (p1, f1, f_j), (p0, f0, cw_offset_hz(f0, 0.1)), (p0, f0, cw_offset_hz(f0, 2.0))):
        v = [10 * math.log10(line_power(prn, f, fj, code=np.roll(ds.ca_code(prn), sh))) for sh in range(0, 1023, 31)]
        spread[(prn, fj)] = (min(v), max(v), float(np.mean(v)))
    lo0, hi0, m0 = spread[(p0, f_j)]
    lo1, hi1, m1 = spread[(p1, f_j)]
    assert hi0 - lo0 == pytest.approx(0.29, abs=0.02) and hi1 - lo1 == pytest.approx(2.24, abs=0.02)
    assert all(abs(m - mean_line_db) <= 3.0 for m in (m0, m1))  # typical lines on average over code phases
    for fb in (0.1, 2.0):  # the slow class's line: a beat near 0 Hz leaves almost no aliasing
        lo, hi, _ = spread[(p0, cw_offset_hz(f0, fb))]
        assert hi - lo < 0.1
    # discrimination: the k = 0 line of the same 7 Hz beat (f_J = +1517 Hz) is atypically weak for PRN 32
    assert 10 * math.log10(line_power(p0, f0, 1517.0)) < mean_line_db - 25


def test_the_linear_share_model_reads_run3_noise_low_by_8_to_25_percent():
    """Calibration of the forecast below on the one class run 3 measured: 2 MHz noise at 60, 65, 70 dB-Hz."""
    rng = np.random.default_rng(20261104)
    th = thermal_cyc2()
    mix = json.loads(S38.read_text())["q2_shares"]["e4_mixing"]["noise"]
    assert 2 * LOOP.bn_eff_hz() * T == pytest.approx(kappa(np.ones(N_GRID)), rel=1e-9)  # white: 2 B_n,eff T
    for prn, f in GHOSTS_A:
        p = noise_power(prn, f, rng)
        ratios = [share(lv, p, 2 * LOOP.bn_eff_hz() * T, th[prn]) / mix[f"{lv:.1f}"][f"ghost{prn}"]
                  for lv in (60.0, 65.0, 70.0)]  # fmt: skip
        assert all(0.74 <= r <= 0.95 for r in ratios), (prn, ratios)
        # the computed ratios (this seed and draw order), 11 to 24 % low
        expected = {32: [0.889, 0.869, 0.779], 31: [0.891, 0.890, 0.760]}[prn]
        assert ratios == pytest.approx(expected, abs=1e-3), (prn, ratios)
        assert ratios[0] > ratios[2]  # the measured share grows faster: the Costas second-order term


def test_the_cw_class_forecast_is_far_above_the_noise_shares():
    """The CW at 60, 65 and 70 dB-Hz, on typical lines, by the linear model above (low for noise by 11-24 %)."""
    th = thermal_cyc2()
    (p0, f0), (p1, f1) = GHOSTS_A
    f_j = cw_offset_hz(f0, 7.0)
    out = {}
    for prn, f in GHOSTS_A:
        b = abs(beat_hz(f_j, f))
        kb = kappa(bits_spectrum(tone_psd(b)(F)))  # the tone times the 50 bit/s data (P6')
        out[prn] = [share(lv, line_power(prn, f, f_j), kb, th[prn]) for lv in (60.0, 65.0, 70.0)]
    assert out[p0] == pytest.approx([8.90, 28.16, 89.03], rel=0.01)
    assert out[p1] == pytest.approx([1.33, 4.19, 13.26], rel=0.01)
    # A1 (sigma <= 15 degrees) on ghost 0: thermal plus the CW, in degrees
    sigma_deg = [math.degrees(math.sqrt((1 + s) * th[p0] * (2 * np.pi) ** 2)) for s in out[p0]]
    assert sigma_deg[0] < 15 and sigma_deg[2] > 15
    assert sigma_deg == pytest.approx([7.16, 12.29, 21.59], abs=0.01)


def test_the_cw_class_forecast_at_its_levels_50_55_60():
    """Same model and lines as the test above. A1 (sigma <= 15 degrees) is predicted to hold at every level on both
    ghosts, also with each share raised by 1/0.74, the largest low read of run 3's noise the calibration test allows."""
    th = thermal_cyc2()
    (p0, f0), (p1, f1) = GHOSTS_A
    f_j = cw_offset_hz(f0, 7.0)
    levels = (50.0, 55.0, 60.0)
    out = {}
    for prn, f in GHOSTS_A:
        kb = kappa(bits_spectrum(tone_psd(abs(beat_hz(f_j, f)))(F)))
        out[prn] = [share(lv, line_power(prn, f, f_j), kb, th[prn]) for lv in levels]
    assert out[p0] == pytest.approx([0.890, 2.816, 8.903], rel=0.01)
    assert out[p1] == pytest.approx([0.133, 0.419, 1.326], rel=0.01)

    def sd_deg(prn: int, s: float) -> float:
        return math.degrees(math.sqrt((1 + s) * th[prn] * (2 * np.pi) ** 2))

    assert [sd_deg(p0, s) for s in out[p0]] == pytest.approx([3.13, 4.45, 7.16], abs=0.01)
    assert [sd_deg(p1, s) for s in out[p1]] == pytest.approx([2.35, 2.63, 3.37], abs=0.01)
    worst = max(sd_deg(prn, s / 0.74) for prn in out for s in out[prn])
    assert worst == pytest.approx(8.21, abs=0.01) and worst < 15.0
    # the CW's top level is the mode B arm's CW cell: 60 dB-Hz, ghost 0 at 8.9 x thermal
    assert out[p0][-1] == pytest.approx(8.903, rel=0.01)


GHOST_DOPPLER_TOL_HZ = 1.0  # choose_ghost's grid is 10 Hz, so any real change of a ghost's Doppler is >= 10 Hz


def survey_refusals(ghosts: tuple[tuple[int, float], ...], sats: dict[int, float], f_j: float) -> list[str]:
    """Why E4's runner must refuse to start: its own segment A survey's ghosts differ from run 3's survey A (PRNs, or
    Dopplers by more than GHOST_DOPPLER_TOL_HZ), or the CW criteria fail at f_J on its survey (both ghost beats
    >= 400 Hz from the 500 Hz Nyquist; no real satellite within 50 Hz of zero beat; both ghosts' code lines within 3 dB
    of a C/A line's mean power). Empty: the run may start."""
    out = []
    if len(ghosts) != len(GHOSTS_A) or any(
        p != p0 or abs(f - f0) > GHOST_DOPPLER_TOL_HZ for (p, f), (p0, f0) in zip(ghosts, GHOSTS_A, strict=False)
    ):
        out.append("ghosts")
    if min(500 - abs(beat_hz(f_j, f)) for _, f in ghosts) < 400:
        out.append("ghost beat within 400 Hz of the Nyquist")
    if min(abs(beat_hz(f_j, f)) for f in sats.values()) < 50:
        out.append("real satellite within 50 Hz of zero beat")
    mean_db = 10 * math.log10(1 / 1023)
    if any(abs(10 * math.log10(line_power(p, f, f_j)) - mean_db) > 3.0 for p, f in ghosts):
        out.append("atypical code line")
    return out


def test_the_runner_refuses_a_survey_that_moves_the_ghosts_or_breaks_the_cw_criteria():
    """E4 runs on run 3's survey A values; the CW criteria are checked at f_J = -483 Hz."""
    f_j = cw_offset_hz(GHOSTS_A[0][1], 7.0)
    assert survey_refusals(GHOSTS_A, SATS_A, f_j) == []
    moved = ((32, 1520.0), GHOSTS_A[1])
    assert survey_refusals(moved, SATS_A, f_j) == ["ghosts"]
    near_zero = {**SATS_A, 7: f_j - 40.0}  # PRN 7 at a 40 Hz beat, inside the 50 Hz rule
    assert survey_refusals(GHOSTS_A, near_zero, f_j) == ["real satellite within 50 Hz of zero beat"]
    assert survey_refusals(GHOSTS_A, {**SATS_A, 7: SATS_A[7] + 0.4}, f_j) == []  # a re-measured Doppler is fine


# ----------------------------------------------------------------------------------------------- the slow class
def test_the_slow_class_beats_lie_inside_and_outside_ivs_band_for_every_window_of_the_design_grid():
    widths = (1.0, 2.0, 5.0)  # the design grid's W
    assert 0.1 < min(1 / w for w in widths) and 2.0 >= max(1 / w for w in widths)
    phi = {fb: [phi_pred(LOOP, tone_psd(fb), w, bits=False) for w in widths] for fb in (0.1, 2.0)}
    assert phi[0.1] == pytest.approx([0.0331, 0.1262, 0.5978], abs=2e-4)  # blind: P5 predicts a deficit at every W
    assert phi[2.0] == pytest.approx([1.0170, 1.0084, 1.0033], abs=2e-4)  # identifiable at every W
    s37 = json.loads(S37.read_text())
    assert phi[0.1][1] == pytest.approx(s37["q3_p5"]["tone_W2"]["0.1"]["no_bits"], rel=1e-9)


def test_the_slow_class_level_is_the_allowed_level_nearest_a_share_of_one():
    th = thermal_cyc2()
    (p0, f0), (p1, f1) = GHOSTS_A
    shares = {}
    for fb in (0.1, 2.0):
        f_j = cw_offset_hz(f0, fb)
        assert beat_hz(f_j, f0) == pytest.approx(fb, abs=1e-9)
        assert beat_hz(f_j, f1) == pytest.approx(fb - 50.0, abs=1e-9)
        k_tone = kappa(tone_psd(fb)(F))  # dataless: the tone itself, |H_phi(fb)|^2
        shares[fb] = {lv: share(lv, line_power(p0, f0, f_j), k_tone, th[p0]) for lv in ALLOWED_LEVELS}
    assert cw_offset_hz(f0, 0.1) == pytest.approx(-489.9) and cw_offset_hz(f0, 2.0) == pytest.approx(-488.0)
    for fb in (0.1, 2.0):
        best = min(ALLOWED_LEVELS, key=lambda lv: abs(math.log(shares[fb][lv])))
        assert best == 50.0
    assert shares[0.1][50.0] == pytest.approx(1.287, rel=0.01)
    assert shares[2.0][50.0] == pytest.approx(1.687, rel=0.01)  # |H_phi(2 Hz)|^2 = 1.30, the loop's peaking
    # P5's coverage forecast for IW's t interval on the dataless ghost at those shares (W = 2 s, nu = 190.6)
    z = float(stats.t.ppf(0.975, 190.5824771344377))
    cov = {fb: predicted_coverage_tone(shares[fb][50.0], phi_pred(LOOP, tone_psd(fb), 2.0, bits=False), z)
           for fb in (0.1, 2.0)}  # fmt: skip
    assert cov[0.1] == pytest.approx(0.836, abs=0.002) and cov[2.0] == pytest.approx(0.967, abs=0.002)


def test_slow_sizing_from_s37_counts_channels_and_one_scored_ghost_per_realization():
    """s37's realizations_for_2se is in 64 s channels. The slow class scores one ghost per realization (ghost 0), so
    channels are realizations there; G4 has 11 (realizations 11-21)."""
    s37 = json.loads(S37.read_text())
    cell = next(c for c in s37["q7_g4_forecast"]["cells"] if c["cell"].startswith("slow dataless CW 0.2"))
    deficit = 0.95 - cell["coverage95"]["iw_gate5"]
    n = (2 * cell["coverage95_iw_gate5_channel_sd"] / deficit) ** 2
    assert n == pytest.approx(cell["realizations_for_2se"], rel=1e-12)
    assert n == pytest.approx(0.0926, abs=1e-4) and 11 / n > 100


def test_the_slow_envelope_stays_inside_run3s_levels():
    """slow_noise at a mean 60 dB-Hz, env_sd_db 3: 10 log10 a^2 is normal with mean -(20/ln 10) s^2 and SD env_sd_db
    (a = exp(s x - s^2), s = env_sd_db ln 10 / 20)."""
    sd = 3.0
    s = sd * math.log(10) / 20
    mean_db = -(20 / math.log(10)) * s**2
    assert mean_db == pytest.approx(-1.036, abs=1e-3)
    x = np.random.default_rng(1).standard_normal(1_000_000)
    lvl = 10 * np.log10(np.exp(2 * (s * x - s**2)))
    assert lvl.mean() == pytest.approx(mean_db, abs=0.01) and lvl.std() == pytest.approx(sd, rel=0.005)
    p_above_70 = float(stats.norm.sf((70.0 - 60.0 - mean_db) / sd))
    assert p_above_70 == pytest.approx(1.17e-4, rel=0.02)


# ---------------------------------------------------------------------------------------------- the design grid
WINDOWS = (2.0, 1.0, 5.0)  # simplicity order: W = 2 s first (the default), then by |ln(W / 2)|
DYNS = (("gate", 5.0), ("gate", 3.0), ("gate", 8.0), ("pospart", None))  # gate before P11; z 5 (default) first
FG = (4.0, 2.0, 8.0)  # f_G / B_n,eff: 4 (the default) first
AMPS = ("off", "code_err")
CMS = ("off", "loo")


def simplicity_key(w: float, dyn: tuple[str, float | None], fg: float, amp: str, cm: str) -> tuple[int, ...]:
    """The design grid's tie-break, lexicographic: fewest options on (amp, common mode), then W, then the dynamics
    term (gate before P11), then f_G, then, with one option on, the leave-one-out common mode before the code_err
    covariate."""
    return ((amp != "off") + (cm != "off"), WINDOWS.index(w), DYNS.index(dyn), FG.index(fg), int(amp != "off"))


def test_the_design_grid_has_144_configurations_in_one_total_order():
    grid = list(itertools.product(WINDOWS, DYNS, FG, AMPS, CMS))
    assert len(grid) == 144
    keys = [simplicity_key(*c) for c in grid]
    assert len(set(keys)) == len(keys) == 144  # every tie is broken
    first = min(grid, key=lambda c: simplicity_key(*c))
    assert first == (2.0, ("gate", 5.0), 4.0, "off", "off")  # the defaults


# --------------------------------------------------------------------------------------------------- G4's count
def g4_passes(beats: dict[str, bool]) -> bool:
    """The original G4: IW beats the baselines in a majority (strictly more than half) of the classes assessed; a
    class is in `beats` only if assessed, and True only if every baseline's CI excludes 0 in IW's favour. None
    assessed: fail."""
    return bool(beats) and sum(beats.values()) > len(beats) / 2


# The amended rule (set before data, after s37's simulated forecast) decides G4; the original (g4_passes over every
# baseline and the four classes) is computed from the same table and reported beside.
DEPLOYABLE = ("B1", "B2", "B3", "B3c", "B5")  # the baselines a receiver can run; B2 at the nominal 90 degrees
BASELINES = (*DEPLOYABLE, "B6")  # the original's "every baseline": B6 (idealised) reads ghost truth increments
CLASSES = ("noise", "cw", "swept_cw", "slow")  # the classes G4 assesses; the chirp is a control outside both rules
STRUCTURED = ("cw", "swept_cw", "slow")  # slow = the 2 Hz CW and the envelope; the 0.1 Hz cell is excluded (A3)
NI_MARGIN = 0.02  # nats: a Gaussian predictive 16 % too wide (test_the_noninferiority_margin_...)


def _below(u: float | None, bound: float) -> bool:
    """A missing or non-finite interval end shows nothing: the comparison fails for IW."""
    return u is not None and math.isfinite(u) and u < bound


def superior(upper: Mapping[str, float | None], baselines: tuple[str, ...]) -> bool:
    """IW beats every baseline named. upper[b] is the 97.5th percentile of the crossed-bootstrap replicates of the
    pooled mean LS(IW) - LS(b), LS = -log f (lower is better): the upper end of the 95 % percentile interval. Below 0
    for each b: the interval excludes 0 in IW's favour, a one-sided test at level 0.025 per baseline, and over the
    baselines an intersection-union test, whose level stays 0.025 without adjustment. A baseline missing from
    `upper` (no interval in the class) fails the comparison."""
    return all(_below(upper.get(b), 0.0) for b in baselines)


def noninferior(upper: Mapping[str, float | None], baselines: tuple[str, ...], margin: float = NI_MARGIN) -> bool:
    """IW is non-inferior to every baseline named: the same upper end below the margin (one-sided level 0.025 each)."""
    return all(_below(upper.get(b), margin) for b in baselines)


def g4_passes_amended(noise: bool | None, structured: dict[str, bool]) -> bool:
    """The amended G4: the noise class non-inferior to every deployable baseline AND IW superior to every deployable
    baseline in a strict majority of the structured classes assessed. `noise` is None when the noise class is not
    assessed; `structured` holds the assessed structured classes only. Noise not assessed, or no structured class
    assessed: fail."""
    if not set(structured) <= set(STRUCTURED):
        raise ValueError(f"only {STRUCTURED} enter the structured count, got {sorted(structured)}")
    if noise is None or not structured:
        return False
    return noise and sum(structured.values()) > len(structured) / 2


def g4_verdicts(
    upper: Mapping[str, Mapping[str, float | None]],
    deployable: tuple[str, ...] = DEPLOYABLE,
    every: tuple[str, ...] = BASELINES,
) -> tuple[bool, bool]:
    """(the original rule's verdict, the amended rule's verdict) from one table upper[class][baseline], which holds
    the assessed classes only. The amended verdict decides G4; the original is reported beside it."""
    if not set(upper) <= set(CLASSES):
        raise ValueError(f"G4 assesses {CLASSES}, got {sorted(upper)}")
    original = g4_passes({c: superior(u, every) for c, u in upper.items()})
    noise = noninferior(upper["noise"], deployable) if "noise" in upper else None
    amended = g4_passes_amended(noise, {c: superior(upper[c], deployable) for c in STRUCTURED if c in upper})
    return original, amended


def test_the_g4_count_needs_a_strict_majority_and_at_least_one_class():
    assert not g4_passes({})
    assert not g4_passes({"noise": False, "cw": True, "swept_cw": False, "slow": True})  # 2 of 4
    assert g4_passes({"noise": False, "cw": True, "swept_cw": True, "slow": True})  # 3 of 4
    assert not g4_passes({"cw": True, "slow": False})  # 1 of 2 is no majority
    assert g4_passes({"cw": True})


def test_the_ci_readings_are_strict_and_per_baseline():
    """upper = the 97.5th percentile of the crossed replicates of mean LS(IW) - LS(Bk); LS = -log f, lower is better."""
    ok = {b: -1e-9 for b in BASELINES}
    assert superior(ok, DEPLOYABLE) and superior(ok, BASELINES)
    assert not superior({**ok, "B3c": 0.0}, DEPLOYABLE)  # an interval touching 0 does not exclude it
    assert superior({**ok, "B6": 0.5}, DEPLOYABLE) and not superior(
        {**ok, "B6": 0.5}, BASELINES
    )  # B6 decides only the original
    near = {b: NI_MARGIN - 1e-9 for b in BASELINES}
    assert noninferior(near, DEPLOYABLE) and not noninferior({**near, "B1": NI_MARGIN}, DEPLOYABLE)
    assert noninferior({**near, "B6": 1.0}, DEPLOYABLE)  # B6 is reported beside the amended rule, deciding nothing
    assert set(DEPLOYABLE) == {"B1", "B2", "B3", "B3c", "B5"} and set(BASELINES) - set(DEPLOYABLE) == {"B6"}
    # a baseline missing in an assessed class (no interval) fails that comparison for IW, without error
    missing = {b: u for b, u in ok.items() if b != "B2"}
    assert not superior(missing, DEPLOYABLE) and not noninferior({b: 0.0 for b in missing}, DEPLOYABLE)
    assert not superior({**ok, "B5": float("nan")}, DEPLOYABLE) and not noninferior({**near, "B5": None}, DEPLOYABLE)
    assert superior(missing, ("B1", "B3")) and g4_verdicts({"noise": {}, "cw": {}}) == (False, False)


def test_the_amended_g4_rule_counts_and_its_edge_cases():
    """The amended rule: noise non-inferior AND superiority in a strict majority of the structured classes assessed."""
    all_won = {"cw": True, "swept_cw": True, "slow": True}
    assert g4_passes_amended(True, all_won)
    assert not g4_passes_amended(False, all_won)  # noise inferior: fail, whatever the structured classes do
    assert not g4_passes_amended(None, all_won)  # noise not assessed: its conjunct is not shown, fail
    assert not g4_passes_amended(True, {})  # no structured class assessed: fail (the original's "none assessed")
    assert g4_passes_amended(True, {"cw": True, "swept_cw": False, "slow": True})  # 2 of 3
    assert not g4_passes_amended(True, {"cw": False, "swept_cw": False, "slow": True})  # 1 of 3
    assert not g4_passes_amended(True, {"cw": True, "slow": False})  # 1 of 2 is no majority
    assert g4_passes_amended(True, {"cw": True}) and not g4_passes_amended(True, {"cw": False})  # 1 of 1
    with pytest.raises(ValueError):
        g4_passes_amended(True, {"chirp": True})  # the chirp is a control, outside both rules
    with pytest.raises(ValueError):
        g4_passes_amended(True, {"noise": True})  # noise enters only by non-inferiority


def test_both_verdicts_from_one_table_and_neither_rule_is_uniformly_easier():
    """One table of interval ends; the original rule takes every baseline incl. B6 and a majority of four classes."""
    win = {b: -0.01 for b in BASELINES}
    tie = {b: 0.005 for b in BASELINES}  # an interval about 0, inside the margin: non-inferior, not superior
    # IW ties in noise and wins two structured classes: the original counts 2 of 4, the amended rule passes
    table = {"noise": tie, "cw": win, "swept_cw": tie, "slow": win}
    assert g4_verdicts(table) == (False, True)
    # IW is inferior in noise and wins the three others against every baseline: the original passes, the amended fails
    table = {"noise": {**tie, "B5": 0.03}, "cw": win, "swept_cw": win, "slow": win}
    assert g4_verdicts(table) == (True, False)
    # B6 alone unbeaten in every structured class: the original fails, the amended passes
    table = {"noise": tie, **{c: {**win, "B6": 0.01} for c in STRUCTURED}}
    assert g4_verdicts(table) == (False, True)
    # nothing assessed: both fail
    assert g4_verdicts({}) == (False, False)


def test_the_g4_forecast_under_both_rules_with_b3_and_b5_only():
    """s37's forecast (q7_g4_forecast; simulated, per-channel SEs, B3 and B5 only) read under both rules. A class is
    pooled over its forecast cells with equal weights (the cells' epochs are equal), the cells taken as independent; the
    interval's upper end is mean + z_t95 SE. s37's orientation is IW minus the baseline in log density (positive favours
    IW), so LS(IW) - LS(Bk) is its negative. The slow class is its 2 Hz cell (the envelope is not forecast; 0.2 Hz is
    not an E4 cell); the CW cells assumed the noise shares."""
    q = json.loads(S37.read_text())["q7_g4_forecast"]
    z = float(q["z_t95"])
    cells = {c["cell"]: c for c in q["cells"]}
    classes = {
        "noise": ["noise-60", "noise-65", "noise-70"],
        "cw": [f"cw7Hz-{lv} (noise share assumed)" for lv in (60, 65, 70)],
        "swept_cw": ["swept_cw-60", "swept_cw-65", "swept_cw-70"],
        "slow": ["slow dataless CW 2 Hz (share 1 assumed)"],
    }
    mean: dict[str, dict[str, float]] = {}
    upper: dict[str, dict[str, float]] = {}
    for cls, names in classes.items():
        mean[cls], upper[cls] = {}, {}
        for b in ("B3", "B5"):
            p = [cells[n]["paired"][f"iw_gate5-{b.lower()}"] for n in names]
            mean[cls][b] = -float(np.mean([x["mean"] for x in p]))
            upper[cls][b] = mean[cls][b] + z * math.sqrt(sum(x["se"] ** 2 for x in p)) / len(p)
    original, amended = g4_verdicts(upper, deployable=("B3", "B5"), every=("B3", "B5"))
    assert (original, amended) == (False, True)
    # noise: B5 ahead by 0.004 nats pooled (0.006 at 70), far inside the 0.02 margin
    assert mean["noise"]["B5"] == pytest.approx(0.0040, abs=1e-4) and upper["noise"]["B5"] == pytest.approx(
        0.0045, abs=1e-4
    )
    assert max(-cells[n]["paired"]["iw_gate5-b5"]["mean"] for n in classes["noise"]) == pytest.approx(0.0062, abs=1e-4)
    room = (NI_MARGIN - mean["noise"]["B5"]) / (upper["noise"]["B5"] - mean["noise"]["B5"])
    assert room > 30  # the interval could be 30 times wider than s37's before non-inferiority failed
    # swept CW: B5 resolved ahead (its lower end above 0); CW and slow: IW resolved ahead of both
    assert mean["swept_cw"]["B5"] == pytest.approx(0.0384, abs=1e-4) and mean["swept_cw"]["B5"] - (
        upper["swept_cw"]["B5"] - mean["swept_cw"]["B5"]) > 0  # fmt: skip
    assert all(upper[c][b] < 0 for c in ("cw", "slow") for b in ("B3", "B5"))
    # the CW cut drops the weakest CW cell: in the forecast IW's gain grows with the share, so the cut drops the cell
    # with the smallest gain, which weakly favours IW
    gain = [cells[n]["paired"]["iw_gate5-b5"]["mean"] for n in classes["cw"]]
    assert gain == pytest.approx([0.0139, 0.1226, 0.8550], abs=1e-4) and gain[0] < gain[1] < gain[2]


def test_b2s_nominal_elevation_of_90_degrees_is_b2s_most_favourable():
    el = np.array([10.0, 30.0, 45.0, 60.0, 90.0])
    s = b2_sigma_m(el, np.full(el.size, 43.1))
    assert np.all(np.diff(s) < 0)  # sigma falls with elevation: zenith is B2's sharpest
    assert s[-1] == pytest.approx(math.sqrt(0.003**2 + 0.003**2 + 0.005**2 * 10 ** (0.1 * (52 - 43.1))), rel=1e-12)


def test_the_noninferiority_margin_is_the_loss_of_a_gaussian_16_percent_too_wide():
    """E[-log f_r(e)] - E[-log f_1(e)] = ln r + (1/r^2 - 1)/2 for e ~ N(0, 1) and a N(0, r^2) predictive."""
    r = 1.16
    closed = math.log(r) + (1 / r**2 - 1) / 2
    num = integrate.quad(lambda e: stats.norm.pdf(e) * (stats.norm.logpdf(e) - stats.norm.logpdf(e, scale=r)),
                         -12, 12)[0]  # fmt: skip
    assert num == pytest.approx(closed, rel=1e-9)
    assert closed == pytest.approx(0.0200, abs=2e-4)
    # the same 0.02-nat loss is reached by a predictive too narrow, r = 0.874, whose 95 % interval covers only 0.913
    # (the too-wide r = 1.16 covers 0.977): the margin admits that much over-confidence
    loss = lambda x: math.log(x) + (1 / x**2 - 1) / 2  # noqa: E731
    narrow = float(optimize.root_scalar(lambda x: loss(x) - NI_MARGIN, bracket=(0.5, 0.999)).root)
    cover = lambda x: 2 * stats.norm.cdf(stats.norm.ppf(0.975) * x) - 1  # noqa: E731
    assert narrow == pytest.approx(0.8737, abs=1e-4) and cover(narrow) == pytest.approx(0.9132, abs=1e-4)
    assert cover(r) == pytest.approx(0.9770, abs=1e-4)


# -------------------------------------------------------------------------------- the crossed bootstrap's limit
def test_the_tau_diagnostic_threshold_against_white_and_ar1_window_series():
    """D-tau: flag a comparison when tau_int (eval.dependence, in windows) of its window series exceeds 2."""
    rng = np.random.default_rng(20261104)

    def ar1(n: int, j: int, rho: float) -> np.ndarray:
        e = rng.standard_normal((n, j))
        x = np.empty((n, j))
        x[:, 0] = e[:, 0]
        for k in range(1, j):
            x[:, k] = rho * x[:, k - 1] + math.sqrt(1 - rho**2) * e[:, k]
        return x

    rate = {j: float(np.mean([tau_int_s(rng.standard_normal(j), 1.0) > 2.0 for _ in range(10_000)]))
            for j in (12, 31, 62)}  # fmt: skip
    assert 0.02 <= rate[12] <= 0.05 and 0.04 <= rate[31] <= 0.08 and 0.035 <= rate[62] <= 0.075
    assert [rate[12], rate[31], rate[62]] == pytest.approx([0.0340, 0.0538, 0.0495], abs=5e-5)  # the quoted values
    power = float(np.mean([tau_int_s(x, 1.0) > 2.0 for x in ar1(4000, 31, 0.6)]))  # tau_int = 4 windows
    assert 0.66 <= power <= 0.78
    assert power == pytest.approx(0.742, abs=5e-4)


D_TAU_MAX_EXCLUDED = 0.10  # Judgment: above it the window series is too broken to read its memory


def d_tau_flag(dbar: np.ndarray, max_excluded: float = D_TAU_MAX_EXCLUDED) -> bool:
    """D-tau: d-bar_j is NaN in a window with no scored epoch of the class's rows. The excluded windows are dropped and
    the rest read as one series; more than max_excluded of the windows excluded, or fewer than 2 left, flags the
    comparison. Otherwise the flag is tau_int (eval.dependence.tau_int_s, in windows) > 2."""
    ok = np.isfinite(dbar)
    if ok.sum() < 2 or 1 - ok.mean() > max_excluded:
        return True
    return tau_int_s(dbar[ok], 1.0) > 2.0


def test_the_tau_diagnostic_with_excluded_windows():
    """Dropping 3 of 31 windows leaves the false-flag rate where it was (0.051 against 0.054) and lowers the detection
    of the AR(1) case above from 0.742 to 0.665."""
    rng = np.random.default_rng(20261105)

    def holes(x: np.ndarray, n: int) -> np.ndarray:
        x = x.copy()
        x[rng.choice(x.size, n, replace=False)] = np.nan
        return x

    def ar1(j: int, rho: float) -> np.ndarray:
        e = rng.standard_normal(j)
        x = np.empty(j)
        x[0] = e[0]
        for k in range(1, j):
            x[k] = rho * x[k - 1] + math.sqrt(1 - rho**2) * e[k]
        return x

    white3 = float(np.mean([d_tau_flag(holes(rng.standard_normal(31), 3)) for _ in range(10_000)]))
    ar3 = float(np.mean([d_tau_flag(holes(ar1(31, 0.6), 3)) for _ in range(4_000)]))
    assert white3 == pytest.approx(0.0509, abs=5e-5) and ar3 == pytest.approx(0.6653, abs=5e-4)
    x = rng.standard_normal(31)
    assert d_tau_flag(holes(x, 4))  # 4 of 31 (12.9 %) excluded: flagged whatever the series
    assert d_tau_flag(np.full(12, np.nan)) and d_tau_flag(np.r_[1.0, np.full(11, np.nan)])
    assert d_tau_flag(x) == (tau_int_s(x, 1.0) > 2.0)  # nothing excluded: the rule as before


@pytest.mark.slow
def test_the_crossed_interval_covers_the_conditional_estimand_where_it_misses_the_marginal_one():
    """With an AR(1) time effect shared by every realization (rho 0.6, tau_int 4 windows) at G4's size (K = 11,
    2 ghosts, J = 31), the crossed interval misses the marginal mean but covers the mean given the span's own time
    effects (the estimand conditional on the recording). Resampling realizations only (blocks of J windows) covers that
    conditional estimand less well at K = 11."""
    k, g, j = 11, 2, 31
    r = np.repeat(np.arange(k), g * j)
    w = np.tile(np.arange(j), k * g)

    def cover(rho: float, block: int, reps: int, n_boot: int, seed: int) -> tuple[float, float]:
        rng = np.random.default_rng(seed)
        design = Crossed(r, w, block)
        hit_c = hit_m = 0
        for _ in range(reps):
            e0 = rng.standard_normal(j)
            b = np.empty(j)
            b[0] = e0[0]
            for i in range(1, j):
                b[i] = rho * b[i - 1] + math.sqrt(1 - rho**2) * e0[i]
            y = 0.5 * rng.standard_normal(k)[r] + b[w] + 2.0 * rng.standard_normal(k * g * j)
            reps_ = np.array([(wt @ y) / wt.sum() for wt in (crossed_weights(design, rng) for _ in range(n_boot))])
            lo, hi = np.quantile(reps_, [0.025, 0.975])
            hit_c += lo <= b.mean() <= hi
            hit_m += lo <= 0.0 <= hi
        return hit_c / reps, hit_m / reps

    cond, marg = cover(0.6, 1, 300, 1000, 5)
    cond_r, _ = cover(0.6, j, 300, 1000, 6)
    cond0, marg0 = cover(0.0, 1, 300, 1000, 7)
    print(f"crossed, shared AR(1): conditional {cond:.3f}, marginal {marg:.3f}; realization-only conditional "
          f"{cond_r:.3f}; crossed, no shared memory: conditional {cond0:.3f}, marginal {marg0:.3f}")  # fmt: skip
    assert cond >= 0.97 and marg <= 0.88
    assert cond_r <= 0.945  # realization-only: below nominal for the estimand it targets
    assert cond0 >= 0.97 and marg0 >= 0.93  # no shared memory: both readings covered
    # the quoted values, pinned (300 replicates each)
    assert [cond, marg, cond_r, cond0, marg0] == pytest.approx([0.993, 0.790, 0.900, 1.000, 0.960], abs=5e-4)


# ------------------------------------------------------ the oracle when each realization has its own code phase
def test_the_oracle_is_the_total_variance_when_thermal_draws_are_independent():
    """Each realization has its own code phase, so the thermal error differs per realization and the variance across
    realizations at an epoch is thermal plus interference; with a shared thermal error (E2) it is the interference
    alone. phi's denominator therefore subtracts the clean oracle."""
    rng = np.random.default_rng(3)
    k, n, s_th, s_i = 21, 40_000, 1.0, 0.7
    interf = s_i * rng.standard_normal((k, n))
    own = rng.standard_normal((k, n)) * s_th
    shared = np.broadcast_to(rng.standard_normal(n) * s_th, (k, n))
    total = np.var(own + interf, axis=0, ddof=1).mean()
    alone = np.var(shared + interf, axis=0, ddof=1).mean()
    clean = np.var(own, axis=0, ddof=1).mean()
    assert total == pytest.approx(s_th**2 + s_i**2, rel=0.01) and alone == pytest.approx(s_i**2, rel=0.01)
    # a perfect estimator: sigma-hat^2_jam - sigma-hat^2_clean = s_i^2 per epoch
    assert s_i**2 / (total - clean) == pytest.approx(1.0, rel=0.02)  # the amended phi
    assert s_i**2 / total == pytest.approx(s_i**2 / (s_th**2 + s_i**2), rel=0.02)  # phi without the clean oracle


# ------------------------------------------------------------------------------------------------------- E5-cal
def test_e5_matched_levels_oscillator_and_forecast_auc():
    s37 = json.loads(S37.read_text())
    s38 = json.loads(S38.read_text())
    assert hashlib.sha256(S38.read_bytes()).hexdigest() == S38_SHA256  # the s38 s37 pinned
    q5 = s37["q5_lambda_e5"]
    sn, null_sd = q5["sn_rad2_per_hz"], q5["null_sd"]
    th = s37["inputs"]["thermal_cyc2"] * (2 * np.pi) ** 2
    ratio = HD2.sum() / HPHI2.sum()  # Delta Var(d) / Delta Var(e) for white additive interference: 1 / B5's factor
    assert 1 / ratio == pytest.approx(0.0565642, rel=1e-5)

    def dvar_d(rel) -> float:  # s37's computation of delta_var_d (rad^2)
        return float(np.sum(HD2 * rel(F) * sn) / (N_GRID * T))

    screen = {s: dvar_d(phase_screen_psd(s, 1.0, 2.5, sn)) / th for s in (0.6, 0.1)}
    rows = {(r["process"], r.get("sigma_rad"), r["fc_hz"]): r for r in q5["rows"] if r["loop"] == "35Hz"}
    assert screen[0.6] == pytest.approx(rows[("phase screen p=2.5", 0.6, 1.0)]["delta_var_d_over_thermal"], rel=1e-9)
    assert screen[0.1] == pytest.approx(rows[("phase screen p=2.5", 0.1, 1.0)]["delta_var_d_over_thermal"], rel=1e-9)
    grid = [r for r in s38["q2_shares"]["rows"] if r["family"] == "noise" and r["mode"] == "A" and r["block"] == "grid"]
    noise = {lv: float(np.mean([r["share"] for r in grid if r["level"] == lv])) * ratio for lv in ALLOWED_LEVELS}
    assert noise[50.0] == pytest.approx(0.579, abs=0.001) and noise[60.0] == pytest.approx(5.736, abs=0.001)

    def nearest(x: float) -> float:
        return min(ALLOWED_LEVELS, key=lambda lv: abs(math.log(noise[lv] / x)))

    assert nearest(screen[0.6]) == 60.0 and nearest(screen[0.1]) == 50.0
    assert noise[50.0] / screen[0.1] == pytest.approx(3.26, abs=0.01)  # the weak pair's residual mismatch
    # the common-mode oscillator (alpha 3, f_c 1 Hz) at the screens' Delta Var(d)
    d1 = dvar_d(phase_screen_psd(1.0, 1.0, 3.0, sn))
    sigma = {s: math.sqrt(screen[s] * th / d1) for s in (0.6, 0.1)}
    assert sigma[0.6] == pytest.approx(0.8747, abs=1e-4) and sigma[0.1] == pytest.approx(0.1458, abs=1e-4)
    shift = {s: lambda_shift(LOOP, Process("phase", phase_screen_psd(sigma[s], 1.0, 3.0, sn)), 2.0) for s in sigma}
    a_osc = {s: auc(shift[s], null_sd) for s in sigma}
    a_scr = {s: rows[("phase screen p=2.5", s, 1.0)]["auc_window"] for s in (0.6, 0.1)}
    assert a_osc[0.6] == pytest.approx(0.982, abs=0.001) and a_osc[0.1] == pytest.approx(0.537, abs=0.001)
    mean_auc = (a_scr[0.6] + a_scr[0.1] + a_osc[0.6] + a_osc[0.1]) / 4
    assert mean_auc == pytest.approx(0.772, abs=0.001)  # forecast, ignoring the additive class's own shift
    # the dynamics error equals Delta Var(d) up to beta (P2'): about 6 and 1 degrees RMS
    assert [math.degrees(math.sqrt(screen[s] * th)) for s in (0.6, 0.1)] == pytest.approx([5.68, 0.95], abs=0.01)
    # the effective C/N0 of E5-cal's additive cells: the clean ghosts' GNSS-SDR C/N0 (s38, the two ghosts' medians)
    # less 10 log10(1 + share)
    cn0 = float(np.mean([g["cn0_dbhz_median"] for g in s38["q1_thermal"]["ghosts"].values()]))
    assert cn0 == pytest.approx(43.14, abs=0.005)
    eff = {lv: cn0 - 10 * math.log10(1 + noise[lv] / ratio) for lv in (50.0, 60.0, 70.0)}
    assert eff[60.0] == pytest.approx(41.92, abs=0.01) and eff[50.0] == pytest.approx(43.00, abs=0.01)
    assert eff[70.0] == pytest.approx(36.37, abs=0.01)  # E4's noise-70
    weakest = min(S42_VALUES[f"headline.lambda_null.{ch}.cn0_dbhz_gnsssdr"] for ch in REAL_CHANNELS_A)
    assert weakest == pytest.approx(40.56, abs=0.01) and eff[70.0] < weakest  # below every locked real channel (s42)


# ----------------------------------------------------------------------------- s42: segment A's clean structure
# The values of review/results/s42_segment_a_clean_structure.json that the design grid's and E5-cal's rules read,
# copied with their keys; test_s42_values_are_its_committed_json checks them and the SHA-256.
S42 = ROOT / "review" / "results" / "s42_segment_a_clean_structure.json"
S42_SHA256 = "5d7edcc11a9cead8c217762fad00f508e2d20e3590c2e29289eb79a8dbe44d81"
REAL_CHANNELS_A = ("0", "1", "2", "4", "5", "6")  # run 3's A-clean-A: PRNs 4, 6, 7, 11, 16, 26 (channel 3 unlocked)
S42_VALUES: dict[str, float] = {
    "headline.clock_ghost_real_r45.low.r45": 0.005164065054010691,
    "headline.clock_ghost_real_r45.low.r45_se": 0.009285794289508053,
    "headline.clock_ghost_real_r45.low.n_windows": 43,
    "headline.clock_real_real_r45.low.r45": 0.014816954531050839,
    "headline.clock_real_real_r45.low.r45_se": 0.010197887946576353,
    "headline.clock_real_real_r45.lambda.r45": 0.20514592035199075,
    "headline.clock_real_real_r45.lambda.r45_se": 0.015617895762459947,
    "headline.clock_ghost_real_r45.lambda.r45": -0.01233516434157408,
    "headline.clock_ghost_real_r45.lambda.r45_se": 0.010444283835445265,
    "headline.real_real_other_window_lengths.5.level.low.n_windows": 16,
    "headline.ghost_real_other_window_lengths.5.level.low_below_4hz.r45": 0.11315575476940809,
    "headline.ghost_real_other_window_lengths.5.level.low_below_4hz.r45_se": 0.06610167354665564,
    "headline.ghost_real_other_window_lengths.5.level.low_below_4hz.r45_upper95": 0.2218930077536566,
    "headline.lambda_null.ghosts_pooled.se_window_means": 0.020870008631115586,
    "headline.lambda_null.ghosts_pooled.corr_between_ghosts": 0.09605484369133953,
    "units.A-clean-A.q1_common_phase.ghost_real.coh_d.low.mean": 0.14401454644102826,
    "units.A-clean-A.q1_common_phase.ghost_real.coh_d.low.share_ge_null_q99": 0.023255813953488372,
    "coherence_null.2.n7.low.mean": 0.14277798897346608,
    "coherence_null.2.n7.low.sd": 0.021557995480517754,
    "coherence_null.2.n7.low.q99": 0.1973711983752271,
    "headline.real_real_other_window_lengths.5.level.low_below_4hz.r45": 0.4947882388278465,
    "headline.real_real_other_window_lengths.5.level.low_below_4hz.r45_se": 0.07891672792879349,
    "headline.real_real_other_window_lengths.5.level.low_from_4hz.r45": 0.006142175860148856,
    "headline.real_real_other_window_lengths.5.level.low_from_4hz.r45_se": 0.010608844944706021,
    "headline.real_real_other_window_lengths.5.level.low_from_4hz.n_bins": 56,
    "headline.real_real_other_window_lengths.5.coh_d_low.share_ge_null_q99": 0.09375,
    "headline.coh_d_real_real.low.share_ge_null_q99": 0.01937984496124031,
    "headline.coh_m_real_real.low.share_ge_null_q99": 0.6705426356589147,
    "headline.coh_m_real_real.low.share_ge_coh_high": 0.0,
    "headline.common_amplitude_real_real.rms_lagsum": 0.10091241480458561,
    "headline.common_amplitude_ghost_ghost.rms_lag0": 0.018305363429908912,
    "headline.iw_loo.7.noise_ratio_loo_over_off": 1.0002679980755895,
    "headline.iw_loo.8.noise_ratio_loo_over_off": 0.9998630457189168,
    "headline.iw_loo.0.noise_ratio_loo_over_off": 0.7872122621436415,
    "headline.iw_loo.1.noise_ratio_loo_over_off": 0.8865059062849376,
    "headline.iw_loo.2.noise_ratio_loo_over_off": 0.9043658113963687,
    "headline.iw_loo.4.noise_ratio_loo_over_off": 0.8799413610637525,
    "headline.iw_loo.5.noise_ratio_loo_over_off": 0.8751905852022529,
    "headline.iw_loo.6.noise_ratio_loo_over_off": 0.871551418703259,
    "units.A-clean-A.q2_common_amplitude.ghost_real.coh_m.low.mean": 0.14666612827615863,
    "headline.lambda_null.ghosts_pooled.mean": 0.026666049544275663,
    "headline.lambda_null.ghosts_pooled.se": 0.019979579120679568,
    "headline.lambda_null.ghosts_pooled.sd": 0.18528299446575383,
    "headline.lambda_null.ghosts_pooled.n_windows": 86,
    "headline.lambda_null.ghosts_pooled.cn0_eff_dbhz": 42.628113346026105,
    "headline.lambda_null.0.mean": -0.37755695383824284,
    "headline.lambda_null.0.cn0_dbhz_gnsssdr": 44.43705749511719,
    "headline.lambda_null.1.mean": -0.10625759649628544,
    "headline.lambda_null.1.cn0_dbhz_gnsssdr": 40.77113342285156,
    "headline.lambda_null.2.mean": -0.06869671437604408,
    "headline.lambda_null.2.cn0_dbhz_gnsssdr": 40.55667495727539,
    "headline.lambda_null.4.mean": -0.3330271976638136,
    "headline.lambda_null.4.cn0_dbhz_gnsssdr": 43.71328544616699,
    "headline.lambda_null.5.mean": -0.13824936394149875,
    "headline.lambda_null.5.cn0_dbhz_gnsssdr": 41.442949295043945,
    "headline.lambda_null.6.mean": -0.1716471242733451,
    "headline.lambda_null.6.cn0_dbhz_gnsssdr": 42.33673667907715,
}


COH_FLOOR_HZ = 4.0  # a precaution: s42 resolves the recording's common structure below 4 Hz at W = 5 s


def coherence_band(loop: CarrierLoop, window_s: float, floor_hz: float = COH_FLOOR_HZ) -> Band:
    """E5-cal's coherence band: `uq.circularity.low_band` with its bins below floor_hz removed, for
    `uq.circularity.coherence(..., band=coherence_band(loop, W))`."""
    b = low_band(loop, window_s)
    f = np.fft.rfftfreq(window_samples(loop, window_s), loop.t_s)
    keep = f[b.mask] >= floor_hz - 1e-9
    if not keep.any():
        raise ValueError(f"no bin of the low band at W = {window_s} s lies at or above {floor_hz} Hz")
    mask = b.mask.copy()
    mask[np.flatnonzero(b.mask)[~keep]] = False
    idx = np.flatnonzero(mask)
    return Band(float(f[idx[0]]), float(f[idx[-1]]), int(idx.size), mask, b.hd2[keep])


def _dotted(d: dict, key: str) -> object:
    for part in key.split("."):
        d = d[part]
    return d


def test_s42_values_are_its_committed_json():
    assert hashlib.sha256(S42.read_bytes()).hexdigest() == S42_SHA256
    d = json.loads(S42.read_text())
    for key, value in S42_VALUES.items():
        assert _dotted(d, key) == value, key


def test_s42_resolves_the_band_rule_to_the_low_band():
    """E5-cal's band rule: the Lambda band only if the ghosts' d is coherent with the real satellites' common phase on
    the low band above the independent-channel null. s42 finds it at the null by each reading: the mean coherence
    against the null's mean (both ghosts, each against the six real satellites: a set of 7, 2 x 43 windows), the share
    above the null's q99 against its nominal 1 %, and the ghost-real common-phase level r45. The null reading is no
    evidence about the ghosts, because the real satellites show none there either; what the ghosts lack is read at the
    Lambda band's 30 Hz line and below 4 Hz (test_the_ghosts_lack_most_of_the_sub_4_hz_common_phase)."""
    v = S42_VALUES
    n = 2 * int(v["headline.clock_ghost_real_r45.low.n_windows"])
    assert v["coherence_null.2.n7.low.mean"] == pytest.approx(1 / n_tapers(4.0), abs=1e-3)  # 1/L = 0.143
    z_coh = (v["units.A-clean-A.q1_common_phase.ghost_real.coh_d.low.mean"] - v["coherence_null.2.n7.low.mean"]) / (
        v["coherence_null.2.n7.low.sd"] / math.sqrt(n))  # fmt: skip
    k = round(v["units.A-clean-A.q1_common_phase.ghost_real.coh_d.low.share_ge_null_q99"] * n)
    p_tail = float(stats.binom.sf(k - 1, n, 0.01))
    z_r45 = v["headline.clock_ghost_real_r45.low.r45"] / v["headline.clock_ghost_real_r45.low.r45_se"]
    assert z_coh == pytest.approx(0.53, abs=0.01) and k == 2 and p_tail == pytest.approx(0.21, abs=0.01)
    assert z_r45 == pytest.approx(0.56, abs=0.01)
    assert max(z_coh, z_r45) < 2.0 and p_tail > 0.05  # not coherent above the null: the low band stands
    rr = v["headline.clock_real_real_r45.low.r45"] / v["headline.clock_real_real_r45.low.r45_se"]
    assert rr < 2.0  # real-real is itself null on the low band: the test above cannot discriminate there
    lam_rr = v["headline.clock_real_real_r45.lambda.r45"] / v["headline.clock_real_real_r45.lambda.r45_se"]
    lam_gr = v["headline.clock_ghost_real_r45.lambda.r45"] / v["headline.clock_ghost_real_r45.lambda.r45_se"]
    assert lam_rr > 10 and abs(lam_gr) < 2.0  # the 30 Hz line: resolved real-real, not resolved ghost-real


def fieller_upper(a: float, sa: float, b: float, sb: float, level: float = 0.95) -> float:
    """Fieller's one-sided upper confidence bound on a / b, for independent normal estimates a and b > 0."""
    z = float(stats.norm.ppf(level))
    qa, qb, qc = b * b - z * z * sb * sb, -2 * a * b, a * a - z * z * sa * sa
    if qa <= 0:
        raise ValueError("b is not resolved from 0 at this level: the bound is unbounded")
    return (-qb + math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)


def test_the_ghosts_lack_most_of_the_sub_4_hz_common_phase():
    """At W = 5 s below 4 Hz, ghost-real r45 0.113 +- 0.066 against real-real 0.495 +- 0.079. The ghosts carry a share
    0.23 of the real satellites' sub-4 Hz common phase, with a one-sided upper 95 % bound of 0.48 (Fieller): they lack
    most of it, and a part under half is not excluded. Not a measured zero. The bound ignores the correlation between
    the two estimates, and "under half" holds only just, on rough 16-window SEs (s42)."""
    v = S42_VALUES
    gr, rr = "headline.ghost_real_other_window_lengths.5.level.low_below_4hz", (
        "headline.real_real_other_window_lengths.5.level.low_below_4hz")  # fmt: skip
    a, sa, b, sb = v[f"{gr}.r45"], v[f"{gr}.r45_se"], v[f"{rr}.r45"], v[f"{rr}.r45_se"]
    assert a / b == pytest.approx(0.229, abs=5e-4) and fieller_upper(a, sa, b, sb) == pytest.approx(0.482, abs=5e-4)
    assert fieller_upper(a, sa, b, sb) < 0.5 and a / sa == pytest.approx(1.71, abs=0.01)  # not resolved from 0 either
    assert v[f"{gr}.r45_upper95"] == pytest.approx(a + 1.645 * sa, abs=1e-9)  # s42's one-sided bound uses z = 1.645
    # Lambda's ghost null: the SE over window means, with the ghosts' correlation, beside the independent-ghost SE
    g = "headline.lambda_null.ghosts_pooled"
    assert v[f"{g}.se_window_means"] == pytest.approx(0.0209, abs=5e-5) and v[f"{g}.se"] == pytest.approx(
        0.0200, abs=5e-5
    )
    assert v[f"{g}.corr_between_ghosts"] == pytest.approx(0.096, abs=5e-4)


def test_the_4_hz_floor_changes_only_the_5_s_band():
    """The floor is a precaution: s42 resolves the real satellites' common structure (likely the front-end clock) below
    4 Hz at W = 5 s, and does not show it sits only there. At W = 1 and 2 s low_band already starts at or above 4 Hz; at
    W = 5 s it starts at 1.6 Hz and the floor removes 12 bins."""
    for w, (lo, n_low, n_floor) in {1.0: (8.0, 8, 8), 2.0: (4.0, 23, 23), 5.0: (1.6, 68, 56)}.items():
        b, fb = low_band(LOOP, w), coherence_band(LOOP, w)
        assert (b.lo_hz, b.n_bins, fb.n_bins) == (pytest.approx(lo), n_low, n_floor)
        assert fb.lo_hz == pytest.approx(max(lo, 4.0)) and fb.hi_hz == b.hi_hz == pytest.approx(15.0)
        assert np.array_equal(fb.hd2, b.hd2[b.n_bins - fb.n_bins :])
    v = S42_VALUES
    assert coherence_band(LOOP, 5.0).n_bins == v["headline.real_real_other_window_lengths.5.level.low_from_4hz.n_bins"]
    below = "headline.real_real_other_window_lengths.5.level.low_below_4hz"
    above = "headline.real_real_other_window_lengths.5.level.low_from_4hz"
    assert v[f"{below}.r45"] / v[f"{below}.r45_se"] == pytest.approx(6.27, abs=0.01)  # resolved below 4 Hz
    assert abs(v[f"{above}.r45"]) / v[f"{above}.r45_se"] < 1.0  # from 4 Hz up: consistent with 0, not shown to be 0
    n_cw = int(v["headline.real_real_other_window_lengths.5.level.low.n_windows"]) * len(REAL_CHANNELS_A)
    share5 = v["headline.real_real_other_window_lengths.5.coh_d_low.share_ge_null_q99"]
    assert n_cw == 96 and share5 * n_cw == pytest.approx(9.0, abs=1e-9)  # 9 of 96 correlated channel-windows
    # the floored band is a valid uq.circularity.coherence band
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3, window_samples(LOOP, 5.0)))
    coh = coherence(x, rng.standard_normal(x.shape), LOOP, window_s=5.0, band=coherence_band(LOOP, 5.0))
    assert coh.coh_d.shape == (3, 1) and np.all((coh.coh_d > 0) & (coh.coh_d < 1))


def test_s42_numbers_the_rules_quote_beside():
    """The design grid's common-mode limitation and E5-cal's null and confusion-table notes, from s42's keys."""
    v = S42_VALUES
    # the leave-one-out step changes the ghosts' noise term by under 0.03 %: the factor cannot show a benefit on ghosts
    assert max(abs(1 - v[f"headline.iw_loo.{ch}.noise_ratio_loo_over_off"]) for ch in ("7", "8")) < 3e-4
    cut = [1 - v[f"headline.iw_loo.{ch}.noise_ratio_loo_over_off"] for ch in REAL_CHANNELS_A]  # on the real satellites
    assert (min(cut), max(cut)) == pytest.approx((0.096, 0.213), abs=5e-4)
    assert v["headline.common_amplitude_real_real.rms_lagsum"] == pytest.approx(0.101, abs=5e-4)
    assert v["headline.common_amplitude_ghost_ghost.rms_lag0"] == pytest.approx(0.018, abs=5e-4)
    # a significance threshold sees the real satellites' common amplitude in two thirds of windows, 0.5 in none
    assert v["headline.coh_m_real_real.low.share_ge_null_q99"] == pytest.approx(0.67, abs=0.005)
    assert v["headline.coh_m_real_real.low.share_ge_coh_high"] == 0.0
    # a ghost's coherence with the real satellites is at the null for d and for m (1/L = 0.143): their structure does
    # not reach the ghost rows of E5's confusion table
    for key in ("units.A-clean-A.q1_common_phase.ghost_real.coh_d.low.mean",
                "units.A-clean-A.q2_common_amplitude.ghost_real.coh_m.low.mean"):  # fmt: skip
        assert abs(v[key] - 1 / n_tapers(4.0)) < 0.005
    # Lambda's clean null: the ghosts near 0, the real satellites below it, by up to two null SDs
    g = "headline.lambda_null.ghosts_pooled"
    assert (v[f"{g}.mean"], v[f"{g}.se"], v[f"{g}.sd"]) == pytest.approx((0.027, 0.020, 0.185), abs=5e-4)
    real = [v[f"headline.lambda_null.{ch}.mean"] for ch in REAL_CHANNELS_A]
    assert (min(real), max(real)) == pytest.approx((-0.378, -0.069), abs=5e-4)
    assert (v[f"{g}.mean"] - min(real)) / v[f"{g}.sd"] == pytest.approx(2.18, abs=0.01)


# -------------------------------------------------------------------------------------- s39: the K check's bars
# From review/results/s39_e4_k_check_null.json. The K check reads the bar for the selected W at
# bars.T_W["1"|"2"|"5"].value, under the ACF tolerance acf_tolerance.f_max["1"|"2"|"5"]; bars.per_row.value is a
# diagnostic. test_s39_values_are_its_committed_json checks the values and the SHA-256.
S39 = ROOT / "review" / "results" / "s39_e4_k_check_null.json"
S39_SHA256 = "740462f1e727f99bd68d9ba76e5936858d1486526cabd3a024efd2047ed02697"
S39_VALUES: dict[str, float] = {
    "bars.T_W.1.value": 0.02986233114390839,
    "bars.T_W.1.bootstrap_se": 9.091147122189324e-05,
    "bars.T_W.1.percentile": 99.0,
    "bars.T_W.2.value": 0.023202663733260336,
    "bars.T_W.2.bootstrap_se": 0.00010066646530770007,
    "bars.T_W.2.percentile": 99.0,
    "bars.T_W.5.value": 0.01721097892226608,
    "bars.T_W.5.bootstrap_se": 0.00015134804530588823,
    "bars.T_W.5.percentile": 99.0,
    "bars.per_row.value": 0.16934379801129795,
    "acf_tolerance.f_max.1": 0.04991396513380465,
    "acf_tolerance.f_max.2": 0.06595555555555555,
    "acf_tolerance.f_max.5": 0.08145801418186825,
    "acf_tolerance.size_max": 0.02,
    "acf_tolerance.at_fast_families_only.1.f_max": 0.04312171061940673,
    "bars.per_row.bootstrap_se": 8.898451572168451e-05,
}


def acf_row(name: str) -> dict:
    """One of s39's ACF rows (acf_tolerance.rows), read from the pinned JSON: F_W and the share above the bar per W."""
    rows = {r["name"]: r for r in json.loads(S39.read_text())["acf_tolerance"]["rows"]}
    return rows[name]


# The K check's labels: one string per outcome, written exactly so by the analysis. "fail" and "acf" go on every
# cell's oracle outputs but noise-70's (taken from the 51); "slow" goes on the slow class's, whatever the check reads.
K_LABELS = {
    "fail": "K unverified: T_W above its bar",
    "acf": "K unverified: not interpretable as a test (ACF outside s39's validated range)",
    "slow": "K unverified: not covered by the K check (the slow class lies outside s39's validated ACF range)",
}


def k_check_reading(t_w: float, bar: float, f_w: float, f_max: float) -> tuple[str, str]:
    """The K check's reading at the chosen W. T_W at or below the bar: a pass, whatever F_W. Above it: a fail, whose
    consequence applies (noise-70's oracle from the 51; other cells' oracle outputs labelled); with F_W above s39's
    tolerance the label says why the fail is not a test."""
    if not all(math.isfinite(x) for x in (t_w, bar, f_w, f_max)):
        raise ValueError("T_W, its bar, F_W and the tolerance must be finite")
    if t_w <= bar:
        return "pass", ""
    return "fail", K_LABELS["acf" if f_w > f_max else "fail"]


def test_s39_values_are_its_committed_json():
    assert hashlib.sha256(S39.read_bytes()).hexdigest() == S39_SHA256
    d = json.loads(S39.read_text())
    for key, value in S39_VALUES.items():
        assert _dotted(d, key) == value, key


def test_s39_bars_as_quoted():
    v = S39_VALUES
    bars = [v[f"bars.T_W.{w}.value"] for w in ("1", "2", "5")]
    ses = [v[f"bars.T_W.{w}.bootstrap_se"] for w in ("1", "2", "5")]
    assert bars == pytest.approx([0.02986, 0.02320, 0.01721], abs=5e-6)
    assert ses == pytest.approx([0.00009, 0.00010, 0.00015], abs=5e-6)
    assert all(v[f"bars.T_W.{w}.percentile"] == 99.0 for w in ("1", "2", "5")) and bars[0] > bars[1] > bars[2]
    assert v["bars.per_row.value"] == pytest.approx(0.16934, abs=5e-6)  # the diagnostic's bar, 0.1693


def test_s39_acf_tolerance_and_its_edges():
    """The bars hold while E4's F_W at the chosen W is at most acf_tolerance.f_max[W]. At W = 1 s the tolerance rests on
    slow_0.999_0.03 at 1.90 +- 0.22 % against the 2 % criterion, and without the slow rows it would be 0.0431, set by
    ar1_0.225 at 2.02 +- 0.22 %. The slow rows reach time constants of 2, 20 and 200 s only."""
    v = S39_VALUES
    f_max = [v[f"acf_tolerance.f_max.{w}"] for w in ("1", "2", "5")]
    assert f_max == pytest.approx([0.049914, 0.065956, 0.081458], abs=5e-7) and v["acf_tolerance.size_max"] == 0.02
    edge = acf_row("slow_0.999_0.03")
    assert (edge["size"]["1"], edge["size_se"]["1"]) == pytest.approx((0.0190, 0.0022), abs=5e-5)
    assert edge["f_w"]["1"] == pytest.approx(f_max[0], abs=1e-12)  # the edge row is the W = 1 s tolerance
    fast = acf_row("ar1_0.225")
    assert v["acf_tolerance.at_fast_families_only.1.f_max"] == pytest.approx(0.043122, abs=5e-7)
    assert (fast["size"]["1"], fast["size_se"]["1"]) == pytest.approx((0.02025, 0.0022), abs=5e-5)
    # both within one binomial SE of the 2 % criterion: the W = 1 s edge is fragile
    assert abs(edge["size"]["1"] - 0.02) < edge["size_se"]["1"] and abs(fast["size"]["1"] - 0.02) < fast["size_se"]["1"]
    # the slow rows' phi = 0.99, 0.999, 0.9999 on the 20 ms grid: time constants 2, 20 and 200 s, none beyond
    assert [0.02 / (1 - phi) for phi in (0.99, 0.999, 0.9999)] == pytest.approx([2.0, 20.0, 200.0], rel=1e-9)
    # the default loop and run 3's noise-70 lags sit inside every tolerance
    assert all(acf_row(n)["f_w"][w] < v[f"acf_tolerance.f_max.{w}"] for n in ("correlated", "acf_run3") for w in "125")
    # the quoted values: the default loop, and run 3's noise-70 unit from its lags 1 to 5
    assert [acf_row("correlated")["f_w"][w] for w in "125"] == pytest.approx([0.0259, 0.0264, 0.0267], abs=5e-5)
    assert [acf_row("acf_run3")["f_w"][w] for w in "125"] == pytest.approx([0.0327, 0.0331, 0.0333], abs=5e-5)


def test_the_k_check_reading():
    """T_W above the bar fails the K check; F_W above the tolerance makes the fail "not interpretable as a test"."""
    v = S39_VALUES
    bar, f_max = v["bars.T_W.2.value"], v["acf_tolerance.f_max.2"]
    assert k_check_reading(bar, bar, f_max, f_max) == ("pass", "")
    assert k_check_reading(bar - 1e-6, bar, 10 * f_max, f_max) == ("pass", "")  # a pass stays a pass beyond the ACF
    assert k_check_reading(bar + 1e-6, bar, f_max, f_max) == ("fail", "K unverified: T_W above its bar")
    reading = k_check_reading(bar + 1e-6, bar, f_max + 1e-6, f_max)
    assert reading == ("fail", "K unverified: not interpretable as a test (ACF outside s39's validated range)")
    # one label string per outcome, the exact strings the analysis writes; the slow class's cells carry the third
    # whatever the check reads (its tones and slow envelope lie outside s39's validated ACF range)
    assert K_LABELS == {
        "fail": "K unverified: T_W above its bar",
        "acf": "K unverified: not interpretable as a test (ACF outside s39's validated range)",
        "slow": "K unverified: not covered by the K check (the slow class lies outside s39's validated ACF range)",
    }
    assert all(label.startswith("K unverified: ") for label in K_LABELS.values())
    with pytest.raises(ValueError):
        k_check_reading(float("nan"), bar, f_max, f_max)
