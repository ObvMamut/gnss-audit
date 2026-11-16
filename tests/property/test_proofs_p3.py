"""Checks behind the proofs of the in-phase witness propositions P2, P2', P3, P4, P5 and P7.

Each proof's algebra is checked symbolically (sympy). Each statement that depends on the loop, on a spectrum or on
sampling is checked against `uq.loop`, `uq.iw` or a Monte Carlo. The sympy elimination checks of P2', P3 and P7 are
true by construction once the variances are written down; what supports those claims is the loop-equation solve, the
loop model and the Monte Carlo runs. What this file supports is the status "numerically checked", not "proven".

Notation. Spectra are two-sided, per sample, on w in [-pi, pi]. theta is the block-start true phase and A the block
average as a filter on it; n and m are the noise in the quadrature and in-phase arms; u = A theta + n is the equivalent
input, phi = H_phi u the reported phase, psi = P phi the replica's phase over the block, d = u - psi = H_d u the
discriminator and e = phi - theta the error. With the code period equal to T, P = 1 + kappa (1 - z^-1): kappa = 1/2 in
GNSS-SDR, 0 in the simplified model.

Monte Carlo bars are fixed here, before the runs: 2.5 SE for a single comparison (as s37's stop rule) and 3 SE for each
member of a family of cells. The heavy runs are marked slow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pytest
import sympy as sp
from numpy.typing import NDArray
from scipy import linalg, signal, stats

from gnssaudit.uq import iw
from gnssaudit.uq.loop import CarrierLoop
from review.s02_window_and_p5 import ar1
from review.s08_gate_bias import bandpass
from review.s37_iw_default_loop import identity_check, inband_psd, random_walk_psd

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
Psd = Callable[[FloatArray], FloatArray]
Block = Literal["trapezoid", "continuous"]

T = 1e-3
SIG2 = 1 / (2 * 10**4.5 * T)  # thermal variance per arm at 45 dB-Hz (rad^2), as s08 and s37
LOOP_35 = CarrierLoop.gnsssdr(35.0, T)  # GNSS-SDR's default C/A loop, kappa = 1/2
LOOP_5 = CarrierLoop.gnsssdr(5.0, T)
LOOP_TB = CarrierLoop.textbook(5.0, T)  # the textbook 5 Hz loop


# ----------------------------------------------------------------------------------------------------- helpers
def _c(name: str) -> tuple[sp.Expr, sp.Symbol, sp.Symbol]:
    """A complex symbol re + j im with real parts, and the parts."""
    re, im = sp.symbols(f"{name}_re {name}_im", real=True)
    return re + sp.I * im, re, im


def _abs2(x: sp.Expr) -> sp.Expr:
    return sp.expand(x * sp.conjugate(x))


def _is_zero(x: sp.Expr) -> bool:
    return sp.simplify(sp.expand(sp.expand(x).rewrite(sp.exp))) == 0


def _w(f: FloatArray | float) -> FloatArray:
    return np.atleast_1d(2 * np.pi * np.asarray(f, dtype=float) * T)


def _block(w: FloatArray, form: Block) -> ComplexArray:
    """A(w): trapezoid (theta_k + theta_k+1)/2, as the simulations; continuous e^{jw/2} sinc, as a real correlator."""
    if form == "trapezoid":
        return np.asarray((1 + np.exp(1j * w)) / 2, dtype=np.complex128)
    return np.asarray(np.exp(1j * w / 2) * np.sinc(w / (2 * np.pi)), dtype=np.complex128)


def _p(w: FloatArray, kappa: float, t: float = T, t_c: float | None = None) -> ComplexArray:
    """P(e^{jw}) = 1 + kappa T (1 - z^-1) / (T_c + (T - T_c) z^-1): the replica's phase per reported phase."""
    t_c = t if t_c is None else t_c
    zi = np.exp(-1j * w)
    return np.asarray(1 + kappa * t * (1 - zi) / (t_c + (t - t_c) * zi), dtype=np.complex128)


def _grid() -> FloatArray:
    return np.linspace(0.0, np.pi, (1 << 18) + 1)[1:]


def _integral(x: FloatArray, w: FloatArray) -> float:
    """(1/2pi) int_{-pi}^{pi} x dw for x even in w, from the half grid."""
    return float(np.trapezoid(x, w) / np.pi)


def _block_terms(loop: CarrierLoop, psd: Psd, form: Block) -> dict[str, float]:
    """beta, Var(e_dyn) and Var(H_d A theta) for S_theta = psd (any scale), computed independently of s37."""
    w = _grid()
    a = _block(w, form)
    hp, hd = loop.freq_response(w), loop.freq_response(w, "disc")
    s = psd(w / (2 * np.pi * T))
    e2, d2 = np.abs(1 - hp * a) ** 2, np.abs(hd * a) ** 2
    return {"beta": _integral((d2 - e2) * s, w), "dyn": _integral(e2 * s, w), "var": _integral(s, w)}


def _ar1_psd(fc: float) -> Psd:
    """s02's unit-variance AR(1) at corner fc, as a function of frequency in Hz."""
    a = np.exp(-2 * np.pi * fc * T)
    return lambda f: (1 - a * a) / np.abs(1 - a * np.exp(-2j * np.pi * f * T)) ** 2


def _amplitude_weight(loop: CarrierLoop, psd: Psd, *, single_h: bool = False) -> float:
    """b(S_a) / Var(a): P3's weight |H_phi|^2 - |H_d|^2 (or the single-H |H_phi|^2 - |1 - H_phi|^2) on S_a."""
    w = _grid()
    hp = loop.freq_response(w)
    other = loop.error_response(w) if single_h else loop.freq_response(w, "disc")
    s = psd(w / (2 * np.pi * T))
    return _integral((np.abs(hp) ** 2 - np.abs(other) ** 2) * s, w) / _integral(s, w)


def _sign_changes(f: FloatArray, g: FloatArray) -> list[float]:
    idx = np.flatnonzero(np.diff(np.sign(g)) != 0)
    return [float(np.sqrt(f[i] * f[i + 1])) for i in idx]


def _batch_se(x: FloatArray, y: FloatArray | None = None, batches: int = 20) -> float:
    """SE of mean(x) (or var(x) - var(y) if y is given) from batch means."""
    parts = np.array_split(np.arange(x.size), batches)
    if y is None:
        vals = np.array([x[p].mean() for p in parts])
    else:
        vals = np.array([np.var(x[p]) - np.var(y[p]) for p in parts])
    return float(vals.std(ddof=1) / np.sqrt(batches))


# ----------------------------------------------------------------------------------------------------- P2 and P2'
def test_p2_eliminates_the_phase_spectrum_for_every_c() -> None:
    """P2 (kappa = 0, theta the equivalent-input phase): pointwise in w its integrand equals Var(e)'s."""
    h, _, _ = _c("H")
    c = sp.symbols("c", real=True)
    s_th, s_n = sp.symbols("S_theta S_n", positive=True)
    s_m = s_n  # the in-phase and quadrature noise share a spectrum
    var_e = (1 - c) ** 2 * _abs2(1 - h) * s_th + _abs2(h + c * (1 - h)) * s_n
    var_d = _abs2(1 - h) * (s_th + s_n)
    identity = (1 - c) ** 2 * var_d + (_abs2(h + c * (1 - h)) - (1 - c) ** 2 * _abs2(1 - h)) * s_m
    assert _is_zero(identity - var_e)
    assert _is_zero(var_e.subs(c, 1) - s_m)  # c = 1: Var(e) = Var(m)


def test_loop_equations_give_hd_equal_to_one_minus_p_hphi() -> None:
    """P2' step 1: d = u - P phi exactly, from the NCO and replica equations of `CarrierLoop._assemble`."""
    z, t, t_c, kappa = sp.symbols("z T T_c kappa", positive=True)
    f_loop = sp.Function("F")(z)  # any loop filter, f = F(z) d
    phi, f, f_prev, d, psi, u = sp.symbols("phi f f_prev d psi u")
    eqs = [
        sp.Eq(z * phi, phi + t_c * f + (t - t_c) * f_prev),  # phi' = phi + T_c f + (T - T_c) f_prev
        sp.Eq(z * f_prev, f),
        sp.Eq(psi, phi + kappa * t * f_prev),  # the replica of block k ramps from phi_k with f_{k-1}
        sp.Eq(d, u - psi),
        sp.Eq(f, f_loop * d),
    ]
    sol = sp.solve(eqs, [phi, f, f_prev, d, psi], dict=True)[0]
    p = 1 + kappa * t * (1 - 1 / z) / (t_c + (t - t_c) / z)
    assert sp.simplify(sol[d] / u - (1 - p * sol[phi] / u)) == 0
    assert sp.simplify(p.subs(t_c, t) - (1 + kappa * (1 - 1 / z))) == 0
    # the loop model, on its own frequency responses
    w = _w(np.geomspace(1e-3, 499.0, 2000))
    cases: Sequence[tuple[CarrierLoop, float, float, float | None]] = (
        (LOOP_35, 0.5, T, None),
        (CarrierLoop.gnsssdr(35.0, T, kappa=0.0), 0.0, T, None),
        (CarrierLoop.gnsssdr(15.0, 0.02, t_code_s=1e-3), 0.5, 0.02, 1e-3),  # extended integration
    )
    for loop, kap, t_s, t_code in cases:
        wl = w * t_s / T
        hp, hd = loop.freq_response(wl), loop.freq_response(wl, "disc")
        assert np.max(np.abs(hd - (1 - _p(wl, kap, t_s, t_code) * hp))) < 1e-12


@dataclass(frozen=True)
class _P2Prime:
    h_phi: sp.Expr
    h_d: sp.Expr
    a: sp.Expr
    p: sp.Expr
    parts: dict[str, sp.Symbol]  # real and imaginary parts of A and P
    s_th: sp.Symbol
    var_e: sp.Expr
    estimate: sp.Expr
    beta: sp.Expr


def _p2_prime() -> _P2Prime:
    h_phi, _, _ = _c("Hphi")
    a, a_re, a_im = _c("A")
    p, p_re, p_im = _c("P")
    h_d = 1 - p * h_phi
    s_th, s_n = sp.symbols("S_theta S_n", positive=True)
    var_d = _abs2(h_d * a) * s_th + _abs2(h_d) * s_n
    var_e = _abs2(h_phi) * s_n + _abs2(1 - h_phi * a) * s_th
    estimate = var_d - _abs2(h_d) * s_n + _abs2(h_phi) * s_n  # Var(d) - Var(H_d m) + Var(H_phi m), S_m = S_n
    beta = (_abs2(h_d * a) - _abs2(1 - h_phi * a)) * s_th
    parts = {"a_re": a_re, "a_im": a_im, "p_re": p_re, "p_im": p_im}
    return _P2Prime(h_phi, h_d, a, p, parts, s_th, var_e, estimate, beta)


def test_p2_prime_eliminates_the_phase_spectrum_up_to_the_block_average_term() -> None:
    """P2': estimate - Var(e) = beta pointwise; beta = 0 for P = A = 1 (P2) but not for A = P."""
    t = _p2_prime()
    assert _is_zero(t.estimate - t.var_e - t.beta)
    assert _is_zero((1 - t.h_phi * t.a) - (t.h_d + t.h_phi * (t.p - t.a)))
    pt = t.parts
    assert _is_zero(t.beta.subs({pt["a_re"]: 1, pt["a_im"]: 0, pt["p_re"]: 1, pt["p_im"]: 0}))
    # A = P (the replica's operator) does not remove it: beta = (|P|^2 - 1) |H_d|^2 S_theta
    a_eq_p = t.beta.subs({pt["a_re"]: pt["p_re"], pt["a_im"]: pt["p_im"]})
    assert _is_zero(a_eq_p - (_abs2(t.p) - 1) * _abs2(t.h_d) * t.s_th)
    w = sp.symbols("omega", real=True)
    assert _is_zero(_abs2(sp.Rational(3, 2) - sp.exp(-sp.I * w) / 2) - 1 - 3 * sp.sin(w / 2) ** 2)


def test_trapezoid_block_term_closed_form() -> None:
    """With A = (1 + z)/2 and kappa = 1/2: P - A = 2 sin^2(w/2), and beta's integrand is
    -s [|H_d|^2 + 4 Re(conj(H_d) H_phi) + 4 s |H_phi|^2], s = sin^2(w/2)."""
    w = sp.symbols("omega", real=True)
    z = sp.exp(sp.I * w)
    a = (1 + z) / 2
    p = sp.Rational(3, 2) - 1 / (2 * z)
    assert _is_zero(p - a - 2 * sp.sin(w / 2) ** 2)
    h_d, d_re, d_im = _c("Hd")
    h_phi, f_re, f_im = _c("Hphi")
    s = sp.sin(w / 2) ** 2
    lhs = _abs2(h_d * a) - _abs2(h_d + h_phi * 2 * s)
    rhs = -s * (_abs2(h_d) + 4 * (d_re * f_re + d_im * f_im) + 4 * s * _abs2(h_phi))
    assert _is_zero(lhs - rhs)


def test_block_average_term_sign_depends_on_the_dynamics_spectrum() -> None:
    """beta's sign: its integrand per Var(e_dyn), r(f) = |H_d A|^2/|1 - H_phi A|^2 - 1, is negative below about 0.05 Hz,
    positive up to 11.9 Hz (trapezoid) or 27.1 Hz (continuous), and negative above."""
    f = np.geomspace(1e-4, 499.9, 200_000)
    w = _w(f)
    hp, hd = LOOP_35.freq_response(w), LOOP_35.freq_response(w, "disc")
    expected: dict[Block, tuple[tuple[float, float], float, tuple[float, float]]] = {
        "trapezoid": ((0.0531, 11.86), 1.098e-3, (-0.014801, -0.07661)),
        "continuous": ((0.0485, 27.06), 9.18e-4, (-0.001640, -0.012124)),
    }
    for form, (changes, r_max, r_45_100) in expected.items():
        a = _block(w, form)
        e2 = np.abs(1 - hp * a) ** 2
        r = np.abs(hd * a) ** 2 / e2 - 1
        assert _sign_changes(f, r) == pytest.approx(changes, rel=0.01)
        assert r[0] < 0 and r[-1] < 0
        assert r.max() == pytest.approx(r_max, rel=0.01)
        at = [float(r[np.argmin(np.abs(f - ft))]) for ft in (45.0, 100.0)]
        assert at == pytest.approx(r_45_100, rel=0.01)  # in and above the loop band
        # below 0.05 Hz r tends to -1, but the loop leaves Var(e_dyn) < 2e-12 Var(theta) there
        assert e2[f <= 0.05].max() < 2e-12
    a_c = _block(w, "continuous")
    r_c = np.abs(hd * a_c) ** 2 / np.abs(1 - hp * a_c) ** 2 - 1
    narrow = (f >= 0.3) & (f <= 5.0)
    assert 8.85e-4 < r_c[narrow].min() and r_c[narrow].max() < 9.2e-4  # "+0.089 to +0.092 %" from 0.3 to 5 Hz
    # s08's in-band dynamics and the random walk, as fractions of Var(e_dyn)
    cases: Sequence[tuple[CarrierLoop, Block, Psd, float]] = (
        (LOOP_35, "trapezoid", inband_psd(LOOP_35), -0.021874),
        (LOOP_35, "continuous", inband_psd(LOOP_35), -0.002841),
        (LOOP_35, "trapezoid", random_walk_psd(), -0.036526),
        (LOOP_35, "continuous", random_walk_psd(), -0.008957),
        (LOOP_5, "trapezoid", inband_psd(LOOP_5), -0.000571),
        (LOOP_5, "continuous", inband_psd(LOOP_5), -0.000167),
    )
    for loop, form, psd, ratio in cases:
        b = _block_terms(loop, psd, form)
        assert b["beta"] / b["dyn"] == pytest.approx(ratio, rel=2e-3)


def _power_law_psd(fc: float, p: float) -> Psd:
    """(f_c^2 + f^2)^(-p/2), as a function of frequency in Hz."""
    return lambda f: (fc**2 + f**2) ** (-p / 2)


def _band_psd(order: int, lo_hz: float, hi_hz: float) -> Psd:
    sos = signal.butter(order, [lo_hz * 2 * T, hi_hz * 2 * T], btype="band", output="sos")
    return lambda f: np.abs(signal.sosfreqz(sos, worN=2 * np.pi * f * T)[1]) ** 2


def test_block_average_term_sign_is_a_weighted_mean() -> None:
    """beta / Var(e_dyn) is the mean of r weighted by |1 - H_phi A|^2 S_theta. Per family, at the default loop and for
    the two A models only (trapezoid and continuous): beta < 0 for the AR(1) at every corner from 0.03 to 10 Hz and for
    the power laws (f_c^2 + f^2)^(-p/2) with p = 2 and 2.5, f_c from 0.01 to 10 Hz; p = 3 is negative on the trapezoid
    but positive on the continuous A for f_c <= 3 Hz; band-limited phases inside the positive band (Butterworth bands
    of order 2 and 6 between 0.35 and 7 Hz) give +0.05 to +0.11 %. No rule by "broadband" holds."""
    w = _grid()
    hp, hd = LOOP_35.freq_response(w), LOOP_35.freq_response(w, "disc")

    def ratio(psd: Psd, form: Block) -> float:
        a = _block(w, form)
        e2, d2 = np.abs(1 - hp * a) ** 2, np.abs(hd * a) ** 2
        s = psd(w / (2 * np.pi * T))
        r = d2 / e2 - 1
        weighted = _integral(r * e2 * s, w) / _integral(e2 * s, w)
        assert weighted == pytest.approx(_integral((d2 - e2) * s, w) / _integral(e2 * s, w), rel=1e-9)
        return weighted

    corners = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    fcs = (0.01, 0.1, 1.0, 3.0, 10.0)
    ar = {form: [ratio(_ar1_psd(fc), form) for fc in corners] for form in ("trapezoid", "continuous")}
    assert [max(ar["trapezoid"]), min(ar["trapezoid"])] == pytest.approx([-0.036527, -0.063912], rel=2e-3)
    assert [max(ar["continuous"]), min(ar["continuous"])] == pytest.approx([-0.008958, -0.016220], rel=2e-3)
    assert all(v < 0 for vals in ar.values() for v in vals)
    for p, trap_range, cont_range in ((2.0, (-0.04886, -0.02755), (-0.01111, -0.00595)),
                                      (2.5, (-0.01952, -0.00610), (-0.00354, -0.00062))):  # fmt: skip
        trap = [ratio(_power_law_psd(fc, p), "trapezoid") for fc in fcs]
        cont = [ratio(_power_law_psd(fc, p), "continuous") for fc in fcs]
        assert [min(trap), max(trap)] == pytest.approx(trap_range, rel=2e-3)
        assert [min(cont), max(cont)] == pytest.approx(cont_range, rel=5e-3)
    flicker_trap = [ratio(_power_law_psd(fc, 3.0), "trapezoid") for fc in fcs]
    flicker_cont = [ratio(_power_law_psd(fc, 3.0), "continuous") for fc in fcs]
    assert all(v < 0 for v in flicker_trap)
    assert [max(flicker_trap), min(flicker_trap)] == pytest.approx([-0.000683, -0.007947], rel=5e-3)
    assert flicker_cont == pytest.approx([0.000583, 0.000582, 0.000538, 0.000302, -0.000831], rel=1e-2)
    bands = [_band_psd(order, 0.7 * f0, 1.4 * f0) for order in (2, 6) for f0 in (0.5, 1.0, 2.0, 5.0)]
    bands += [_band_psd(order, 0.5, 5.0) for order in (2, 6)]
    vals = [ratio(b, form) for b in bands for form in ("trapezoid", "continuous")]
    assert 5.0e-4 < min(vals) and max(vals) < 1.1e-3


def _grid_kernels(w: FloatArray, tau: float) -> tuple[ComplexArray, ComplexArray]:
    """A phase drawn on a 1 kHz grid g and linearly interpolated (as the slow processes of `inject/families.py`
    `_slow_at`), with the 1 ms code epochs tau grid steps after a grid point: the block-start phase is (1 - tau) g_k +
    tau g_k+1 and the block average ((1 - tau)^2 g_k + (1 + 2 tau - 2 tau^2) g_k+1 + tau^2 g_k+2) / 2. Returns their
    responses on g, (start, average)."""
    z = np.exp(1j * w)
    start = (1 - tau) + tau * z
    average = ((1 - tau) ** 2 + (1 + 2 * tau - 2 * tau**2) * z + tau**2 * z**2) / 2
    return np.asarray(start, dtype=np.complex128), np.asarray(average, dtype=np.complex128)


def test_grid_process_block_average_kernel() -> None:
    """The two kernels of `_grid_kernels` against the linear interpolant itself (a block average over 20 000 points)
    at four offsets, and tau = 0 is the trapezoid."""
    g = np.random.default_rng(0).standard_normal(50)
    k = np.arange(40)

    def interp(u: NDArray[np.floating]) -> FloatArray:
        i = np.floor(u).astype(np.int64)
        return np.asarray(g[i] * (1 - (u - i)) + g[i + 1] * (u - i), dtype=np.float64)

    for tau in (0.0, 0.3, 0.5, 0.77):
        fine = np.mean([interp(k + tau + (j + 0.5) / 20_000) for j in range(20_000)], axis=0)
        avg = ((1 - tau) ** 2 * g[k] + (1 + 2 * tau - 2 * tau**2) * g[k + 1] + tau**2 * g[k + 2]) / 2
        assert np.max(np.abs(fine - avg)) < 1e-12
        assert np.max(np.abs(interp(k + tau) - ((1 - tau) * g[k] + tau * g[k + 1]))) < 1e-12
    w = _grid()
    start, average = _grid_kernels(w, 0.0)
    assert np.max(np.abs(start - 1)) == 0 and np.max(np.abs(average - _block(w, "trapezoid"))) < 1e-15


def _grid_ratio(tau: float, psd: Psd, w: FloatArray, hp: ComplexArray, hd: ComplexArray) -> float:
    """beta / Var(e_dyn) for a grid process of spectrum psd: e = (H_phi G_a - G_s) g and d = H_d G_a g."""
    start, average = _grid_kernels(w, tau)
    s = psd(w / (2 * np.pi * T))
    e2, d2 = np.abs(hp * average - start) ** 2, np.abs(hd * average) ** 2
    return _integral((d2 - e2) * s, w) / _integral(e2 * s, w)


def test_block_average_term_on_grid_processes_depends_on_tau() -> None:
    """For grid processes neither A model applies, and beta's sign depends on tau: over tau = 0, 0.025, ..., 0.975 at
    the default loop every power law spans negative to positive (`cases`: p, f_c, the span, the mean over tau), with
    the minimum at tau = 0 and the maximum within one step of tau = 0.5. `mc_cells` are the spectral values that
    `test_grid_kernel_beta_in_simulation` checks (p = 2 at f_c = 1 Hz, tau = 0 and 0.5)."""
    w = _grid()
    hp, hd = LOOP_35.freq_response(w), LOOP_35.freq_response(w, "disc")
    mc_cells = [_grid_ratio(tau, _power_law_psd(1.0, 2.0), w, hp, hd) for tau in (0.0, 0.5)]
    assert mc_cells == pytest.approx([-0.028466, 0.009547], rel=1e-3)
    taus = np.arange(40) / 40
    cases = ((2.0, 0.01, (-0.027548, 0.009267), -0.003746), (2.0, 10.0, (-0.048861, 0.015938), -0.007205),
             (2.5, 0.01, (-0.006100, 0.002849), -0.000248), (3.0, 0.01, (-0.000683, 0.001314), 0.000632))  # fmt: skip
    for p, fc, (lo, hi), mean in cases:
        r = np.array([_grid_ratio(float(t), _power_law_psd(fc, p), w, hp, hd) for t in taus])
        assert [r.min(), r.max()] == pytest.approx([lo, hi], rel=2e-3)
        assert int(np.argmin(r)) == 0 and abs(int(np.argmax(r)) - 20) <= 1  # tau = 0, and within a step of 0.5
        assert r.mean() == pytest.approx(mean, rel=1e-2)
        trap = _block_terms(LOOP_35, _power_law_psd(fc, p), "trapezoid")
        assert r[0] == pytest.approx(trap["beta"] / trap["dyn"], rel=1e-9)
    # between grid points the maximum is slightly higher: +1.598 % at tau = 0.489 for p = 2 at f_c = 10 Hz
    off_grid = _grid_ratio(0.489, _power_law_psd(10.0, 2.0), w, hp, hd)
    assert off_grid == pytest.approx(0.015977, rel=1e-3) and off_grid > 0.015938


def test_continuous_block_average_sign_boundary_in_p() -> None:
    """On the continuous A the power law's beta changes sign between p = 2.6 and 2.7 for f_c up to 1 Hz."""
    values = {
        (p, fc): _block_terms(LOOP_35, _power_law_psd(fc, p), "continuous") for p in (2.6, 2.7) for fc in (0.01, 1.0)
    }
    ratio = {key: v["beta"] / v["dyn"] for key, v in values.items()}
    assert [ratio[(2.6, 0.01)], ratio[(2.6, 1.0)]] == pytest.approx([-0.000208, -0.000304], abs=1e-6)
    assert [ratio[(2.7, 0.01)], ratio[(2.7, 1.0)]] == pytest.approx([0.000091, 0.000012], abs=1e-6)
    assert ratio[(2.6, 1.0)] < 0 < ratio[(2.7, 1.0)]


def _ratio_with_se(d: FloatArray, e: FloatArray, batches: int = 20) -> tuple[float, float]:
    """R = Var(d)/Var(e) - 1 and its SE from batch means of the linearisation (var(d_q) - (1 + R) var(e_q)) / Var(e),
    which keeps the denominator's noise (holding Var(e) fixed would drop the term R dVar(e)/Var(e))."""
    ve = float(np.var(e))
    r = float(np.var(d)) / ve - 1
    parts = np.array_split(np.arange(e.size), batches)
    lin = np.array([(np.var(d[q]) - (1 + r) * np.var(e[q])) / ve for q in parts])
    return r, float(lin.std(ddof=1) / np.sqrt(batches))


@pytest.mark.slow
def test_grid_kernel_beta_in_simulation() -> None:
    """Time domain: a grid process with p = 2 and f_c = 1 Hz (FFT synthesis on the grid, as `_slow_grid`), 2 paths per
    tau; beta / Var(e_dyn) is within 3 SE of the spectral value at tau = 0 and at tau = 0.5."""
    n, skip, p, fc = 1 << 22, 50_000, 2.0, 1.0
    amp = np.sqrt((fc**2 + np.fft.rfftfreq(n, T) ** 2) ** (-p / 2))
    w = _grid()
    hp, hd = LOOP_35.freq_response(w), LOOP_35.freq_response(w, "disc")
    for tau in (0.0, 0.5):
        pred = _grid_ratio(tau, _power_law_psd(fc, p), w, hp, hd)
        rs, ses = [], []
        for seed in (61, 62):
            g = np.fft.irfft(np.fft.rfft(np.random.default_rng(seed).standard_normal(n)) * amp, n)
            theta = (1 - tau) * g[:-2] + tau * g[1:-1]
            bar = ((1 - tau) ** 2 * g[:-2] + (1 + 2 * tau - 2 * tau**2) * g[1:-1] + tau**2 * g[2:]) / 2
            r, se = _ratio_with_se(LOOP_35.filter(bar, "disc")[skip:], (LOOP_35.filter(bar) - theta)[skip:])
            rs.append(r)
            ses.append(se)
        mean, se = float(np.mean(rs)), float(np.sqrt(np.sum(np.square(ses))) / 2)
        print(f"tau {tau}: {mean:+.4%} +- {se:.4%} against {pred:+.4%} (z {(mean - pred) / se:+.2f})")
        assert abs(mean - pred) < 3 * se


@pytest.mark.slow
def test_p2_prime_holds_on_fresh_seeds() -> None:
    """The stop rule's in-band case (s37 `identity_check`, 35 Hz, white noise plus 3x in-band dynamics) on 12 seeds
    s37 never used: P2' with beta has a mean relative error within 2.5 SE of 0; without beta it is beyond 5 SE."""
    corrected, uncorrected = [], []
    for seed in range(7_000_000, 7_000_012):
        r = identity_check(LOOP_35, "white_noise_inband_dynamics", n=4_000_000, rng=np.random.default_rng(seed))
        rel = (r["estimate"] - r["truth"]) / r["truth"]
        uncorrected.append(rel)
        corrected.append(rel - r["bias_pred"] / r["truth"])
    c, u = np.array(corrected), np.array(uncorrected)
    se_c, se_u = c.std(ddof=1) / np.sqrt(c.size), u.std(ddof=1) / np.sqrt(u.size)
    print(f"corrected {c.mean():+.4%} +- {se_c:.4%}; uncorrected {u.mean():+.4%} +- {se_u:.4%}")
    assert abs(c.mean()) < 2.5 * se_c
    assert u.mean() < -5 * se_u


# ----------------------------------------------------------------------------------------------------- P3 and the bias
def test_witness_bias_is_the_amplitude_weight_plus_the_block_term() -> None:
    """With additive circular disturbance (S_i in both arms), amplitude a and phase theta: E[estimate] - Var(e) =
    b(S_a) + beta(S_theta), b = (1/2pi) int (|H_phi|^2 - |H_d|^2) S_a. P3 is S_theta = 0; P2' is S_a = 0."""
    t = _p2_prime()
    h_phi, h_d, a = t.h_phi, t.h_d, t.a
    s_th, s_n, s_i, s_a = sp.symbols("S_theta S_n S_iota S_a", positive=True)
    var_d = _abs2(h_d * a) * s_th + _abs2(h_d) * (s_n + s_i)
    s_mt = s_n + s_i + s_a  # m~ = m + iota_m + a, S_m = S_n
    estimate = var_d - _abs2(h_d) * s_mt + _abs2(h_phi) * s_mt
    var_e = _abs2(h_phi) * (s_n + s_i) + _abs2(1 - h_phi * a) * s_th
    b = (_abs2(h_phi) - _abs2(h_d)) * s_a
    beta = (_abs2(h_d * a) - _abs2(1 - h_phi * a)) * s_th
    assert _is_zero(estimate - var_e - b - beta)


def test_p3_weight_changes_sign_once() -> None:
    """|H_phi|^2 - |H_d|^2 is positive below 16.91 Hz (35 Hz loop) or 2.40 Hz (5 Hz loop) and negative up to Nyquist;
    the single-H weight |H_phi|^2 - |1 - H_phi|^2 crosses at 16.05 and 2.38 Hz."""
    f = np.geomspace(1e-3, 499.99, 200_000)
    w = _w(f)
    for loop, two, single in ((LOOP_35, 16.908, 16.050), (LOOP_5, 2.4027, 2.3844)):
        hp2 = np.abs(loop.freq_response(w)) ** 2
        g = hp2 - np.abs(loop.freq_response(w, "disc")) ** 2
        assert g[0] > 0
        assert _sign_changes(f, g) == pytest.approx([two], rel=1e-3)
        assert _sign_changes(f, hp2 - np.abs(loop.error_response(w)) ** 2) == pytest.approx([single], rel=1e-3)


def _bias_cell(case: str, seed: int, n: int = 4_000_000, skip: int = 100_000) -> dict[str, float]:
    """One long run at 35 Hz: thermal m, q; amplitude a (AR(1), 5x thermal); optionally 3x thermal in-band dynamics
    and a coloured additive disturbance in both arms. Returns estimate - truth, its batch SE and the predictions."""
    rng = np.random.default_rng(seed)
    loop = LOOP_35
    sig = np.sqrt(SIG2)
    fa = 0.3 if case == "slow_amplitude" else 80.0
    a = np.sqrt(5 * SIG2) * ar1(rng, n, fa)
    m, q = sig * rng.standard_normal(n), sig * rng.standard_normal(n)
    theta = np.zeros(n + 1)
    beta_ratio = 0.0
    if case == "fast_amplitude_dynamics_additive":
        iota = 2 * sig * ar1(rng, n, 3.0)
        m, q = m + iota, q + 2 * sig * ar1(rng, n, 3.0)  # independent arms, equal spectra
        theta = bandpass(rng, n + 1, 1.5 * loop.bn_eff_hz(), 1.0)
        e_th = loop.filter(0.5 * (theta[:-1] + theta[1:])) - theta[:-1]
        theta *= np.sqrt(3.0 * SIG2 * loop.noise_gain() / np.var(e_th[skip:]))  # 3x the thermal error variance
        bt = _block_terms(loop, inband_psd(loop), "trapezoid")
        beta_ratio = bt["beta"] / bt["dyn"]
    theta_bar = 0.5 * (theta[:-1] + theta[1:])
    u = theta_bar + q
    e, d = loop.filter(u) - theta[:-1], loop.filter(u, "disc")
    mt = m + a  # the amplitude process enters the in-phase arm only, to first order
    sm, hm = loop.filter(mt, "disc"), loop.filter(mt)
    sl = slice(skip, None)
    est = float(np.var(d[sl]) - np.var(sm[sl]) + np.var(hm[sl]))
    truth = float(np.var(e[sl]))
    parts = np.array_split(np.arange(skip, n), 20)
    diffs = np.array([np.var(d[p]) - np.var(sm[p]) + np.var(hm[p]) - np.var(e[p]) for p in parts])
    var_a = float(np.var(a[sl]))
    dyn = float(np.var((loop.filter(theta_bar) - theta[:-1])[sl]))
    return {"diff": est - truth, "se": float(diffs.std(ddof=1) / np.sqrt(diffs.size)),
            "b": _amplitude_weight(loop, _ar1_psd(fa)) * var_a,
            "b_single": _amplitude_weight(loop, _ar1_psd(fa), single_h=True) * var_a,
            "beta": beta_ratio * dyn, "truth": truth}  # fmt: skip


@pytest.mark.slow
def test_p3_bias_in_simulation() -> None:
    """P3 restated: the long-run identity's bias is b(S_a) + beta(S_theta) at kappa = 1/2. b > 0 for a slow amplitude
    process, b < 0 for a fast one; the single-H weight misses the fast case."""
    for i, case in enumerate(("slow_amplitude", "fast_amplitude", "fast_amplitude_dynamics_additive")):
        r = _bias_cell(case, 20261030 + i)
        print(case, {k: f"{v:.4g}" for k, v in r.items()})
        assert abs(r["diff"] - r["b"] - r["beta"]) < 3 * r["se"]
        if case == "slow_amplitude":
            assert r["b"] > 10 * r["truth"]  # conservative, and by much: the amplitude is read as noise
        else:
            assert r["b"] < 0
            assert abs(r["diff"] - r["b_single"] - r["beta"]) > 5 * r["se"]


# ----------------------------------------------------------------------------------------------------- P4
def _isserlis(indices: list[int], cov: sp.Matrix) -> sp.Expr:
    """E[x_i1 ... x_ik] of a zero-mean Gaussian vector: the sum over pairings."""
    if not indices:
        return sp.Integer(1)
    first, rest = indices[0], indices[1:]
    out: sp.Expr = sp.Integer(0)
    for k in range(len(rest)):
        out += cov[first, rest[k]] * _isserlis(rest[:k] + rest[k + 1 :], cov)
    return out


def _gaussian_expectation(expr: sp.Expr, xs: Sequence[sp.Symbol], cov: sp.Matrix) -> sp.Expr:
    poly = sp.Poly(sp.expand(expr), *xs)
    total: sp.Expr = sp.Integer(0)
    for exps, coeff in poly.terms():
        total += coeff * _isserlis([i for i, k in enumerate(exps) for _ in range(k)], cov)
    return sp.expand(total)


def test_p4_window_moments_by_isserlis() -> None:
    """P4: for N = 3 and 4 and a symbolic Toeplitz covariance, E[s^2] and Var(s^2) of s^2 = (1/N) sum (x - xbar)^2,
    computed term by term with Isserlis, equal tr(Q S)/N and 2 tr(QSQS)/N^2, and `iw.window_variance_moments` returns
    them for numerical gammas."""
    for n in (3, 4):
        g = sp.symbols(f"g0:{n}", real=True)
        cov = sp.Matrix([[g[abs(i - j)] for j in range(n)] for i in range(n)])
        xs = sp.symbols(f"x0:{n}", real=True)
        xbar = sp.Add(*xs) / n
        s2 = sp.Add(*[(x - xbar) ** 2 for x in xs]) / n
        mean = _gaussian_expectation(s2, xs, cov)
        var = sp.expand(_gaussian_expectation(s2**2, xs, cov) - mean**2)
        q = sp.eye(n) - sp.ones(n, n) / n
        assert sp.expand(mean - (q * cov).trace() / n) == 0
        assert sp.expand(var - 2 * (q * cov * q * cov).trace() / n**2) == 0
        one = sp.ones(n, 1)
        assert sp.expand(mean / g[0] - (1 - (one.T * cov * one)[0, 0] / (n**2 * g[0]))) == 0
        vals = {gi: v for gi, v in zip(g, (1.0, 0.6, 0.2, -0.1)[:n], strict=True)}
        factor, nu = iw.window_variance_moments(np.array(list(vals.values())), n)
        m_num, v_num = float(mean.subs(vals)), float(var.subs(vals))
        assert factor == pytest.approx(m_num / 1.0, rel=1e-12)
        assert nu == pytest.approx(2 * m_num**2 / v_num, rel=1e-12)


def _test_autocovs(n: int) -> list[FloatArray]:
    rng = np.random.default_rng(5)
    ma = rng.standard_normal(6)
    return [
        np.asarray(0.9 ** np.arange(n), dtype=np.float64),
        iw.autocov_white_through(LOOP_35.impulse_response(20_000), n),
        iw.autocov_white_through(LOOP_5.impulse_response(60_000), n),
        iw.autocov_white_through(ma, n),
    ]


def test_p4_fast_moments_match_dense_covariance() -> None:
    """The O(N log N) moments equal the dense trace formulas and the chi-square mixture: s^2 = sum lambda_i chi2_1 with
    lambda the eigenvalues of Q S Q / N, so E = sum lambda and Var = 2 sum lambda^2 (N = 2 to 64)."""
    for n in (2, 3, 5, 8, 17, 64):
        for gamma in _test_autocovs(n):
            s = linalg.toeplitz(gamma[:n])
            q = np.eye(n) - 1.0 / n
            mean, var = np.trace(q @ s) / n, 2 * np.trace(q @ s @ q @ s) / n**2
            lam = linalg.eigvalsh(q @ s @ q) / n
            factor, nu = iw.window_variance_moments(gamma, n)
            assert factor == pytest.approx(mean / gamma[0], rel=1e-9)
            assert nu == pytest.approx(2 * mean**2 / var, rel=1e-9)
            assert lam.sum() == pytest.approx(mean, rel=1e-9)
            assert 2 * np.sum(lam**2) == pytest.approx(var, rel=1e-9)


def test_p4_moments_match_monte_carlo_at_small_n() -> None:
    """400 000 draws of an N = 8 AR(1) (0.8) window: the sample mean and variance of s^2 within 3 SE of the exact."""
    n, draws = 8, 400_000
    gamma = np.asarray(0.8 ** np.arange(n), dtype=np.float64)
    chol = linalg.cholesky(linalg.toeplitz(gamma), lower=True)
    x = np.random.default_rng(8).standard_normal((draws, n)) @ chol.T
    s2 = x.var(axis=1)
    factor, nu = iw.window_variance_moments(gamma, n)
    mean = factor * gamma[0]
    var = 2 * mean**2 / nu
    assert abs(s2.mean() - mean) < 3 * s2.std(ddof=1) / np.sqrt(draws)
    parts = np.array_split(s2, 20)
    se_var = np.std([np.var(p) for p in parts], ddof=1) / np.sqrt(20)
    assert abs(np.var(s2) - var) < 3 * se_var


def test_p4_asymptotes_of_the_factor_and_nu() -> None:
    """f_W = 1 - 1/(2 B_n,eff W) + c/N^2 up to terms exponentially small in N, c = 2 sum_{l>=1} l gamma(l)/gamma_0; and
    nu = N gamma_0^2 / ((1/2pi) int S^2)(1 + O(1/N)). The limit is 2 B_n,eff W times int|H|^2 / int|H|^4, which is 1
    only when int |H|^2 (1 - |H|^2) = 0: it is 1.574, 1.562 and 1.016 at the three loops, although all three peak above
    |H|^2 = 1. At 35 Hz, nu = 190.58 at W = 2 s against N gamma_0^2/I4 = 190.51."""
    wp = np.linspace(1e-6, np.pi, 400_000)
    for loop, limit_ratio, peak_db in ((LOOP_35, 1.574, 2.03), (LOOP_5, 1.562, 2.07), (LOOP_TB, 1.016, 4.72)):
        assert 10 * np.log10(np.max(np.abs(loop.freq_response(wp)) ** 2)) == pytest.approx(peak_db, abs=0.01)
        gamma = iw.autocov_white_through(loop.impulse_response(400_000), 200_000)
        g0 = gamma[0]
        i4 = g0**2 + 2 * np.sum(gamma[1:] ** 2)  # (1/2pi) int |H_phi|^4, by Parseval
        lags = np.arange(1, gamma.size)
        c = 2 * np.sum(lags * gamma[1:]) / g0
        b = loop.bn_eff_hz()
        assert g0 + 2 * gamma[1:].sum() == pytest.approx(1.0, abs=1e-8)  # S(0) = |H_phi(1)|^2 = 1
        assert g0 / i4 == pytest.approx(limit_ratio, abs=1e-3)
        if loop is LOOP_35:
            assert c == pytest.approx(-187.75, rel=1e-3)
        prev = np.inf
        for w_s in (2.0, 5.0, 10.0):
            n = round(w_s / T)
            factor, nu = iw.window_variance_moments(gamma, n)
            resid = factor - (1 - 1 / (2 * b * w_s)) - c / n**2
            gap = abs(nu / (n * g0**2 / i4) - 1)
            if loop is LOOP_35:
                assert abs(resid) < 1e-7
                assert gap < 1e-3
            assert gap < prev
            prev = gap
    factor, nu = iw.window_variance_moments(iw.autocov_white_through(LOOP_35.impulse_response(400_000), 2000), 2000)
    assert nu == pytest.approx(190.58, abs=0.01)


def _t_coverage(loop: CarrierLoop, n: int, reps: int, seed: int) -> tuple[float, float]:
    """Exact coverage of the t_nu 95 % interval when e ~ N(0, gamma_0) is independent of V_W = gamma_0 sum lam chi2_1
    (lam: eigenvalues of Q S Q / N over f_W gamma_0, so the mixture has mean 1); Monte Carlo over V_W only."""
    gamma = iw.autocov_white_through(loop.impulse_response(200_000), n)
    q = np.eye(n) - 1.0 / n
    lam = linalg.eigvalsh(q @ linalg.toeplitz(gamma) @ q) / n
    factor, nu = iw.window_variance_moments(gamma, n)
    lam = lam[lam > 1e-14] / (factor * gamma[0])
    rng = np.random.default_rng(seed)
    tq = stats.t.ppf(0.975, nu)
    cover = np.array([np.mean(2 * stats.norm.cdf(tq * np.sqrt((rng.standard_normal((5_000, lam.size)) ** 2) @ lam)) - 1)
                      for _ in range(reps)])  # fmt: skip
    return float(cover.mean()), float(cover.std(ddof=1) / np.sqrt(reps))


def test_p4_t_interval_under_the_exact_mixture() -> None:
    """With no dynamics, Gaussian eta and S_mn = 0, e is N(0, gamma_0) and independent of V_W, whose law is exactly
    gamma_0 sum lambda_i chi2_1 / f_W. The t_nu 95 % interval's coverage is then within 0.005 of 0.95 at the default
    loop (W = 1 s, nu = 95.4) and at a configured 5 Hz (W = 2 s, nu = 27.0). The bar is the claim's: it rules out the
    Satterthwaite approximation as the source of a 3- to 5-point coverage excess. The measured values are pinned
    beside it, for seeded reproducibility only."""
    cover, se = _t_coverage(LOOP_35, 1000, reps=4, seed=9)
    print(f"35 Hz, W = 1 s: {cover:.5f} +- {se:.5f}")
    assert abs(cover - 0.95) < 5e-3  # the claim's bar
    assert [cover, se] == pytest.approx([0.95025, 0.00015], abs=1e-5)  # post-run reproducibility pin
    cover, se = _t_coverage(LOOP_5, 2000, reps=8, seed=10)
    print(f"5 Hz, W = 2 s: {cover:.5f} +- {se:.5f}")
    assert abs(cover - 0.95) < 5e-3  # the claim's bar
    assert [cover, se] == pytest.approx([0.95071, 0.00015], abs=1e-5)  # post-run reproducibility pin


# ----------------------------------------------------------------------------------------------------- P5
def test_p5_window_mean_projection_is_idempotent() -> None:
    """Q = I - 11'/N satisfies Q^2 = Q (J^2 = N J), and the amplitude normalisation m -> (1 + m)/(1 + mbar) - 1 has
    Jacobian Q at m = 0: to first order both steps apply the same projection, so the cascade applies it once."""
    j, n_sym = sp.symbols("J N", positive=True)
    q = 1 - j / n_sym
    assert sp.rem(sp.expand(n_sym**2 * (q**2 - q)), j**2 - n_sym * j, j) == 0  # Q^2 - Q vanishes modulo J^2 = N J
    for n in range(1, 9):
        qm = sp.eye(n) - sp.ones(n, n) / n
        assert qm * qm == qm
    n = 4
    ms = sp.symbols(f"m0:{n}", real=True)
    mbar = sp.Add(*ms) / n
    normalised = sp.Matrix([(1 + mi) / (1 + mbar) - 1 for mi in ms])
    jac = normalised.jacobian(sp.Matrix(ms)).subs(dict.fromkeys(ms, 0))
    assert sp.simplify(jac - (sp.eye(n) - sp.ones(n, n) / n)) == sp.zeros(n, n)


def test_p5_projection_power_response_is_one_minus_fejer() -> None:
    """E[(1/N)|Q x|^2] = (1/2pi) int S (1 - |B_N|^2) exactly for a stationary x (|D_N|^2 is the Fejer kernel, checked
    symbolically for N = 2 to 5), and applying Q twice changes nothing. The LTI cascade |1 - B_N|^4 gives a different
    weight (N = 10 to 1000): 48 to 90 % of the exact value with the centred boxcar, 127 to 170 % with a causal running
    mean."""
    w_s = sp.symbols("omega", real=True)
    for n in range(2, 6):
        dn = sp.Add(*[sp.exp(-sp.I * w_s * k) for k in range(n)])
        fejer = n + 2 * sp.Add(*[(n - lag) * sp.cos(lag * w_s) for lag in range(1, n)])
        assert _is_zero(_abs2(dn) - fejer)
    a = 0.995
    w = np.linspace(-np.pi, np.pi, 1 << 21, endpoint=False) + np.pi / (1 << 21)
    s = (1 - a * a) / np.abs(1 - a * np.exp(-1j * w)) ** 2
    contrasts = {10: (0.4845, 1.2657), 100: (0.5341, 1.6962), 1000: (0.8998, 1.5299)}
    for n, (centred, causal) in contrasts.items():
        gamma = a ** np.arange(n)
        q = np.eye(n) - 1.0 / n
        exact = np.trace(q @ linalg.toeplitz(gamma)) / n
        twice = np.trace(q @ q @ linalg.toeplitz(gamma) @ q @ q) / n
        bn = np.sin(n * w / 2) / (n * np.sin(w / 2))  # the centred boxcar: real, negative in its side lobes
        assert np.mean(s * (1 - bn**2)) == pytest.approx(exact, rel=1e-6)
        assert twice == pytest.approx(exact, rel=1e-12)
        # the cascade weight |1 - B_N|^4, with the centred boxcar and with a causal running mean
        assert np.mean(s * (1 - bn) ** 4) / exact == pytest.approx(centred, abs=1e-3)
        causal_bn = bn * np.exp(-1j * w * (n - 1) / 2)
        assert np.mean(s * np.abs(1 - causal_bn) ** 4) / exact == pytest.approx(causal, abs=1e-3)


def _fft_h2(loop: CarrierLoop, n_grid: int = 1 << 20) -> tuple[FloatArray, FloatArray]:
    f = np.fft.fftfreq(n_grid, T)
    return f, np.abs(loop.freq_response(_w(np.abs(f)))) ** 2


def _phi_pred(grid: tuple[FloatArray, FloatArray], psd: Psd, n: int) -> tuple[float, float]:
    """(phi_pred, kappa_W) of P5 on the FFT grid (f, |H_phi|^2), computed independently of s37."""
    f, h2 = grid
    x = np.pi * f * T
    with np.errstate(invalid="ignore", divide="ignore"):
        bw = np.where(np.abs(np.sin(x)) < 1e-15, 1.0, np.sin(n * x) / (n * np.sin(x)))
    proj = 1 - bw**2
    s = psd(f)
    kappa = float(np.sum(h2 * proj) / np.sum(h2))
    return float(np.sum(h2 * proj * s) / np.sum(h2 * s) / kappa), kappa


def _filtered_var(grid: tuple[FloatArray, FloatArray], psd: Psd) -> float:
    """(1/2pi) int |H_phi|^2 S dw on the FFT grid: the exact Var(H_phi x) of a unit process with spectrum S."""
    f, h2 = grid
    return float(np.mean(h2 * psd(f)))


def test_p5_kappa_w_is_the_mean_removal_factor() -> None:
    """kappa_W of P5 is P4's mean-removal factor f_W (both are 1 - (1/2pi) int |H_phi|^2 |B_W|^2 / gamma_0)."""
    h = LOOP_35.impulse_response(200_000)
    grid = _fft_h2(LOOP_35)
    for n in (1000, 2000, 5000):
        factor, _ = iw.window_variance_moments(iw.autocov_white_through(h, n), n)
        assert _phi_pred(grid, _ar1_psd(1.0), n)[1] == pytest.approx(factor, rel=1e-6)


def _truth_rel_sd(grid: tuple[FloatArray, FloatArray], psd: Psd, n: int) -> float:
    """Relative SD of one path's sample variance of H_phi x over n samples, sqrt(2 (1/2pi) int S^2 / n) / gamma_0 for
    large n (P4's Var(s^2) with Q dropped)."""
    f, h2 = grid
    sx = h2 * psd(f)
    return float(np.sqrt(2 * np.mean(sx**2) / n) / np.mean(sx))


def test_p5_one_path_truth_is_noisy_at_slow_corners() -> None:
    """Dividing by one path's sample variance adds a noise the batch SE of the window variances does not see: its
    relative SD over 4e6 samples is 2.80 % at an AR(1) corner of 0.1 Hz and 0.87 % at 1 Hz (35 Hz loop)."""
    grid = _fft_h2(LOOP_35, 1 << 22)
    assert _truth_rel_sd(grid, _ar1_psd(0.1), 4_000_000) == pytest.approx(0.0280, rel=1e-2)
    assert _truth_rel_sd(grid, _ar1_psd(1.0), 4_000_000) == pytest.approx(0.0087, rel=1e-2)


@pytest.mark.slow
def test_p5_one_path_truth_noise_in_simulation() -> None:
    """24 paths of 4e6 samples at 0.1 Hz: the SD of Var(H_phi m) over its exact value matches 2.80 % within 3 SE of an
    SD estimate (sqrt(1/46) relative)."""
    grid = _fft_h2(LOOP_35)
    exact = _filtered_var(grid, _ar1_psd(0.1))
    ratios = []
    for seed in range(8_000_000, 8_000_024):
        m = ar1(np.random.default_rng(seed), 4_020_000, 0.1)
        ratios.append(np.var(LOOP_35.filter(m)[20_000:]) / exact)
    sd = float(np.std(ratios, ddof=1))
    print(f"relative SD {sd:.4f}, mean {np.mean(ratios):.4f}")
    assert abs(sd / 0.0280 - 1) < 3 * np.sqrt(1 / 46)


@pytest.mark.slow
def test_p5_prediction_against_filter_then_project_and_the_harness() -> None:
    """At 35 Hz, W = 1 / 2 / 5 s, AR(1) corners 1 / 0.3 / 0.1 Hz: filtering then projecting (no normalisation) recovers
    phi_pred within 3 SE (exact in expectation), and the harness's block normalisation before the filter adds, on the
    same draws, at least -3 SE and less than 3 % of phi_pred. Pinned after the run: that term is positive in every
    cell, beyond 2.5 SE at W = 1 and 2 s, and largest at W = 1 s and 0.1 Hz. Both are divided by the exact Var(H_phi m),
    not one path's sample variance (relative SD 2.80 % at 0.1 Hz, which the batch SE would not see)."""
    burn, n_total, sig = 20_000, 4_000_000, 0.05
    grid = _fft_h2(LOOP_35)
    rel: dict[tuple[float, float], float] = {}
    for i, (w_s, fc) in enumerate((w_s, fc) for w_s in (1.0, 2.0, 5.0) for fc in (1.0, 0.3, 0.1)):
        n = round(w_s / T)
        rng = np.random.default_rng(20261030 + 100 + i)
        m = sig * ar1(rng, n_total + burn, fc)
        truth = sig**2 * _filtered_var(grid, _ar1_psd(fc))
        harness = iw.iw_windows(1.0 + m[burn:], np.zeros(n_total), LOOP_35, iw.IWConfig(window=n, gated=False))
        ideal = iw.iw_windows(
            1.0 + m[burn:], np.zeros(n_total), LOOP_35, iw.IWConfig(window=n, gated=False, normalise=False)
        )
        hv, iv = harness.noise[1:] / truth, ideal.noise[1:] / truth  # window 0 holds the filter's start-up
        pred = _phi_pred(grid, _ar1_psd(fc), n)[0]
        diff, se_diff = float((hv - iv).mean()), _batch_se(hv - iv)
        se_ideal = _batch_se(iv)
        z_ideal = (iv.mean() - pred) / se_ideal
        print(f"W {w_s} fc {fc}: pred {pred:.4f} ideal {iv.mean():.4f} +- {se_ideal:.4f} (z {z_ideal:+.2f})")
        print(f"    harness - ideal {diff:+.4f} +- {se_diff:.4f} ({diff / pred:+.2%} of pred)")
        assert abs(iv.mean() - pred) < 3 * se_ideal
        assert -3 * se_diff < diff < 0.03 * pred
        rel[(w_s, fc)] = diff / pred
        assert diff > 0
        if w_s <= 2.0:
            assert diff > 2.5 * se_diff
    assert max(rel, key=rel.__getitem__) == (1.0, 0.1)


# ----------------------------------------------------------------------------------------------------- P7
def test_p7_spectral_matrices_are_equal() -> None:
    """P7: (m~, d) has the same spectral matrix in P1 (additive, S_D in both arms, independent arms) and P0 (amplitude
    S_D, plus a phase whose block average has spectrum S_D). Their arms' cross-spectrum must be 0: a periodic jammer
    (coherence 1) breaks the equivalence. Var(e) differs by int (|H_phi|^2 - |H_d|^2) S_D + beta."""
    h_d, _, _ = _c("Hd")
    h_phi, _, _ = _c("Hphi")
    a, _, _ = _c("A")
    s_m, s_n, s_th = sp.symbols("S_m S_n S_theta", positive=True)
    s_mn, _, _ = _c("S_mn")  # thermal cross-spectrum, whatever it is
    x_dist, x_re, x_im = _c("S_dist_mn")  # the additive disturbance's arm cross-spectrum
    s_d = _abs2(a) * s_th  # S_D: the disturbance spectrum is the block-averaged phase's

    def spectral(s_mt: sp.Expr, s_cross: sp.Expr, s_u: sp.Expr) -> sp.Matrix:
        return sp.Matrix([[s_mt, sp.conjugate(h_d) * s_cross], [h_d * sp.conjugate(s_cross), _abs2(h_d) * s_u]])

    p1 = spectral(s_m + s_d, s_mn + x_dist, s_n + s_d)
    p0 = spectral(s_m + s_d, s_mn, s_n + s_d)  # a independent of theta and of the thermal noise
    diff = p1 - p0
    assert all(_is_zero(v) for v in diff.subs({x_re: 0, x_im: 0}))
    assert not _is_zero(diff[0, 1])
    var_e1 = _abs2(h_phi) * (s_n + s_d)
    var_e0 = _abs2(h_phi) * s_n + _abs2(1 - h_phi * a) * s_th
    beta = (_abs2(h_d * a) - _abs2(1 - h_phi * a)) * s_th
    assert _is_zero(var_e1 - var_e0 - (_abs2(h_phi) - _abs2(h_d)) * s_d - beta)


def test_p7_coupled_world_mimics_a_cw_jammer() -> None:
    """P7 for any disturbance. A CW at an 8 Hz beat despreads into a Hilbert pair, dm = rho cos and dn = rho sin, so
    S_dm,dn != 0. An independent amplitude and phase cannot mimic it: across random phases, the tone's relative phase
    between m~ and d is fixed in P1 but uniform in such a P0. The coupled P0, a := dm and theta := A^-1 dn (the
    trapezoid A is invertible at 8 Hz), gives the same m~ and d sample by sample, and the Var(e) gap equals int
    (|H_phi|^2 - |H_d|^2) S + beta at the beat to 1e-6, while the form without beta misses."""
    loop = LOOP_35
    n, skip, fb, rho = 120_000, 20_000, 8.0, 0.3  # 125 samples per period: whole periods after skip
    wb = 2 * np.pi * fb * T
    a_b = complex(_block(np.array([wb]), "trapezoid")[0])
    k = np.arange(n + 1)
    lock = np.exp(-1j * wb * np.arange(skip, n))
    rng = np.random.default_rng(31)
    sig = np.sqrt(SIG2)

    def theta_for(phase: float) -> FloatArray:
        """The block-start phase whose trapezoid block average is rho sin(wb k + phase)."""
        return rho / abs(a_b) * np.sin(wb * k + phase - np.angle(a_b))

    def rel_phase(mt: FloatArray, d: FloatArray) -> float:
        return float(np.angle(np.sum(d[skip:] * lock)) - np.angle(np.sum(mt[skip:] * lock)))

    rel_p1, rel_indep = [], []
    for _ in range(32):
        p0, p1, p2 = rng.uniform(0, 2 * np.pi, 3)
        m, q = sig * rng.standard_normal(n), sig * rng.standard_normal(n)
        dm, dn = rho * np.cos(wb * k[:-1] + p0), rho * np.sin(wb * k[:-1] + p0)
        mt1, d1 = m + dm, loop.filter(q + dn, "disc")  # P1: the CW, additive
        th = theta_for(p0)  # coupled P0: a = dm, A theta = dn
        theta_bar = 0.5 * (th[:-1] + th[1:])
        assert np.max(np.abs(theta_bar - dn)) < 1e-12
        assert np.max(np.abs(loop.filter(q + theta_bar, "disc") - d1)) < 1e-9  # IIR round-off over 1.2e5 samples
        th_i = theta_for(p2)  # independent P0: amplitude and phase tones with unrelated phases
        mt_i = m + rho * np.cos(wb * k[:-1] + p1)
        d_i = loop.filter(q + 0.5 * (th_i[:-1] + th_i[1:]), "disc")
        rel_p1.append(rel_phase(mt1, d1))
        rel_indep.append(rel_phase(mt_i, d_i))
    r_p1, r_indep = abs(np.mean(np.exp(1j * np.array(rel_p1)))), abs(np.mean(np.exp(1j * np.array(rel_indep))))
    print(f"mean resultant length of the relative phase: P1 {r_p1:.4f}, independent P0 {r_indep:.4f}")
    assert r_p1 > 0.99
    assert r_indep < 0.5
    # the gap, dynamics only: P1's error is H_phi dn, the coupled P0's is H_phi A theta - theta
    th = theta_for(0.0)
    dn = rho * np.sin(wb * k[:-1])
    gap = np.var(loop.filter(dn)[skip:]) - np.var((loop.filter(0.5 * (th[:-1] + th[1:])) - th[:-1])[skip:])
    hp, hd = complex(loop.freq_response(np.array([wb]))[0]), complex(loop.freq_response(np.array([wb]), "disc")[0])
    uncorrected = rho**2 / 2 * (abs(hp) ** 2 - abs(hd) ** 2)
    beta = rho**2 / 2 * (abs(hd) ** 2 - abs(1 - hp * a_b) ** 2 / abs(a_b) ** 2)
    print(f"gap {gap:.9f}, uncorrected {uncorrected:.9f}, beta {beta:+.3e}")
    assert gap == pytest.approx(uncorrected + beta, rel=1e-6)
    assert abs(gap - uncorrected) > 10 * 1e-6 * abs(gap)


def test_p7_witness_outputs_agree_at_kappa_half() -> None:
    """Simulated at 35 Hz with the block average: P1 and P0 share the thermal noise m, q and differ in independent
    draws of their disturbances. Their IW noise and raw dynamics terms agree within 3 SE of the paired difference
    (window by window), while the true Var(e) differs by more than 3x."""
    loop = LOOP_35
    rng = np.random.default_rng(13)
    n, sig = 600_000, 0.03

    def disturbance() -> FloatArray:
        x = 2 * sig * ar1(rng, n + 1, 3.0)
        return 0.5 * (x[:-1] + x[1:])

    m, q = sig * rng.standard_normal(n), sig * rng.standard_normal(n)
    dn = disturbance()  # P1: additive, independent arms
    r1 = iw.iw_windows(1 + m + disturbance(), loop.filter(q + dn, "disc"), loop, iw.IWConfig(window=2000))
    x0 = 2 * sig * ar1(rng, n + 1, 3.0)  # P0: block-start phase; its block average has the disturbance's spectrum
    theta_bar = 0.5 * (x0[:-1] + x0[1:])
    r0 = iw.iw_windows(
        (1 + disturbance()) * (1 + m), loop.filter(theta_bar + q, "disc"), loop, iw.IWConfig(window=2000)
    )
    for name in ("noise", "dyn_raw"):
        v1, v0 = getattr(r1, name)[5:], getattr(r0, name)[5:]
        print(f"{name}: P1 - P0 = {(v1 - v0).mean():+.3e} +- {_batch_se(v1 - v0):.3e}")
        assert abs((v1 - v0).mean()) < 3 * _batch_se(v1 - v0)
    e1 = loop.filter(q + dn)
    e0 = loop.filter(theta_bar + q) - x0[:-1]
    assert np.var(e1[10_000:]) / np.var(e0[10_000:]) > 3.0


@pytest.mark.slow
def test_p7_variance_gap_in_simulation() -> None:
    """Coupled paths at 35 Hz (dynamics only, trapezoid block average): the additive world's error is H_phi theta_bar,
    the amplitude-plus-phase world's is H_phi theta_bar - theta. Their variance gap equals
    int (|H_phi|^2 - |H_d|^2) S_D + beta within 3 SE; for in-band dynamics the form without beta is beyond 5 SE."""
    n, skip = 4_000_000, 100_000
    loop = LOOP_35
    w = _grid()
    a = _block(w, "trapezoid")
    hp, hd = loop.freq_response(w), loop.freq_response(w, "disc")
    for i, (name, psd) in enumerate((("inband", inband_psd(loop)), ("ar1_3Hz", _ar1_psd(3.0)))):
        rng = np.random.default_rng(20261030 + 200 + i)
        x = bandpass(rng, n + 1, 1.5 * loop.bn_eff_hz(), 1.0) if name == "inband" else ar1(rng, n + 1, 3.0)
        e1 = loop.filter(0.5 * (x[:-1] + x[1:]))
        e0 = e1 - x[:-1]
        gap = float(np.var(e1[skip:]) - np.var(e0[skip:]))
        se = _batch_se(e1[skip:], e0[skip:])
        s = psd(w / (2 * np.pi * T))
        scale = float(np.var(x[skip:])) / _integral(s, w)
        uncorrected = _integral((np.abs(hp) ** 2 - np.abs(hd) ** 2) * np.abs(a) ** 2 * s, w) * scale
        beta = _integral((np.abs(hd * a) ** 2 - np.abs(1 - hp * a) ** 2) * s, w) * scale
        print(f"{name}: gap {gap:.5f} +- {se:.5f}; uncorrected {uncorrected:.5f}, beta {beta:+.5f}")
        assert abs(gap - uncorrected - beta) < 3 * se
        if name == "inband":
            assert abs(gap - uncorrected) > 5 * se
