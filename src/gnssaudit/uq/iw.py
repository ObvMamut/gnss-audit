"""In-phase witness (IW): the windowed estimator of the tracking error's variance, and its sampling theory.

The shadow filters use the loop's two transfers: H_phi (equivalent input -> reported phase), which carries noise into
the error, and H_d (equivalent input -> discriminator), which carries dynamics into the discriminator and into the
error referenced to the block-start true phase. For the simplified loop (kappa = 0) H_d = 1 - H_phi and the identity
reduces to P2. `iw_windows` is the harness form that review/ s02 to s37 ran; `iw_windows_multi` is the production
estimator on GNSS-SDR's dumps (its docstring lists the steps).

Known limits (Monte Carlo with `sim.correlator.track`, `tests/property/test_iw_production_mc.py`): P2' holds with the
block-average term beta (`block_average_term`), which the witness cannot remove. The Costas discriminator adds to d a
second-order term (-n m, variance sigma^4 per record, sigma^2 = Var(m~)) that m~ lacks: for white Gaussian noise, to
second order in sigma^2, the error variance is (1 + sigma^2) times what the noise term estimates (B3's squaring-loss
factor) and the long-run identity form is off by (g_d - g_phi) sigma^4. Verified at 45 dB-Hz (sigma^2 = 0.016); at
35 dB-Hz (sigma^2 = 0.16) higher orders already give 1.19 to 1.23 against 1.158. Coloured or periodic interference is
not covered.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pyarrow as pa
from numpy.typing import ArrayLike, NDArray
from scipy import signal

from gnssaudit.uq.baselines import Flag
from gnssaudit.uq.loop import CarrierLoop
from gnssaudit.uq.prompts import N_BIT, BlockSeries, wipe_bits

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
IntArray = NDArray[np.int64]
Psd = Callable[[FloatArray], FloatArray]
Dyn = Literal["gate", "pospart", "off"]
Amp = Literal["off", "code_err"]
CommonMode = Literal["off", "loo"]


# ----------------------------------------------------------------------------- exact window statistics
def autocov_white_through(h: FloatArray, n_lags: int) -> FloatArray:
    """gamma(l) = sum_i h_i h_{i+l}, l = 0..n_lags-1: autocovariance of unit white noise filtered by h."""
    n = h.size
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    hf = np.fft.rfft(h, nfft)
    g = np.fft.irfft(np.abs(hf) ** 2, nfft)[:n_lags]
    out = np.zeros(n_lags)
    out[: g.size] = g
    return out


def window_variance_moments(gamma: FloatArray, n: int) -> tuple[float, float]:
    """Exact moments of the window variance s^2 = (1/N) sum (x_i - xbar)^2 of a zero-mean Gaussian process.

    Returns (E[s^2] / gamma_0, nu) with nu = 2 E[s^2]^2 / Var(s^2), the Satterthwaite degrees of freedom.
    With Q = I - 11'/N and covariance S: E = tr(QS)/N, Var = 2 tr(QSQS)/N^2.
    """
    g = np.asarray(gamma[:n], dtype=float)
    lags = np.arange(1, n)
    one_s_one = n * g[0] + 2.0 * np.sum((n - lags) * g[1:])
    tr_ss = n * g[0] ** 2 + 2.0 * np.sum((n - lags) * g[1:] ** 2)
    kernel = np.concatenate([g[:0:-1], g])  # gamma(-(N-1)) .. gamma(N-1)
    v = signal.fftconvolve(np.ones(n), kernel)[n - 1 : 2 * n - 1]  # S 1
    tr_qsqs = tr_ss - 2.0 / n * float(v @ v) + one_s_one**2 / n**2
    mean = (n * g[0] - one_s_one / n) / n
    var = 2.0 * tr_qsqs / n**2
    return float(mean / g[0]), float(2.0 * mean**2 / var)


def noise_term_moments(loop: CarrierLoop, n_window: int, n_impulse: int = 200_000) -> tuple[float, float]:
    """(mean-removal factor, nu) of the windowed witness term Var_W(H_phi m) for white m."""
    gamma = autocov_white_through(loop.impulse_response(n_impulse), n_window)
    return window_variance_moments(gamma, n_window)


# ----------------------------------------------------------------------------- identities
def identity_variance(d: FloatArray, m: FloatArray, loop: CarrierLoop, skip: int = 0) -> float:
    """Long-run P2 (c = 0), general timing: Var(e) = Var(d) - Var(H_d m) + Var(H_phi m)."""
    s = loop.filter(m, "disc")
    h = loop.filter(m, "phase")
    sl = slice(skip, None)
    return float(np.var(d[sl]) - np.var(s[sl]) + np.var(h[sl]))


# ----------------------------------------------------------------------------- windowed estimator
@dataclass(frozen=True)
class IWConfig:
    """The witness's configuration.

    The production estimator (`iw_windows_multi`) reads the design factors of E4-cal's design study (window_s, dyn,
    gate_z, fg_mult, amp, common_mode) and causal, then the fixed settings. The harness form (`iw_windows`, review/
    s02 to s37) reads window, gate_z, gate_hz, normalise and gated only; `iw_windows_multi` refuses a configuration
    that sets them.
    """

    # production: design factors
    window_s: float = 2.0
    dyn: Dyn = "gate"
    gate_z: float = 5.0
    fg_mult: float = 4.0  # f_G = fg_mult B_n,eff
    amp: Amp = "off"
    common_mode: CommonMode = "off"
    causal: bool = False
    # production: fixed settings
    lock_th: float = 0.7  # GNSS-SDR's carrier_lock_th: a window whose mean lock statistic is below it is flagged
    linear_max_deg: float = 15.0  # A1: sigma above it is flagged
    bitwipe_max_bits: float = 0.01  # expected wrong bit decisions in a window above which it is flagged
    min_fill: float = 0.99  # a window needs this share of its W / T records
    warmup_s: float = 0.5  # records this close to an arc's start are not used (the filters' start-up)
    # harness form only
    window: int | None = None  # samples per window (W / T)
    gate_hz: float | None = None  # G low-pass corner; default 4 B_n,eff
    normalise: bool = True  # amplitude normalisation by the window mean of I (step 2)
    gated: bool = True

    def __post_init__(self) -> None:
        if self.dyn not in ("gate", "pospart", "off"):
            raise ValueError(f"dyn must be gate, pospart or off, not {self.dyn!r}")
        if self.amp not in ("off", "code_err"):
            raise ValueError(f"amp must be off or code_err, not {self.amp!r}")
        if self.common_mode not in ("off", "loo"):
            raise ValueError(f"common_mode must be off or loo, not {self.common_mode!r}")
        if not self.window_s > 0 or not self.fg_mult > 0:
            raise ValueError("window_s and fg_mult must be positive")


@dataclass(frozen=True)
class IWOutput:
    var: FloatArray  # per-window sigma^2 estimate of the error, same units as m^2
    noise: FloatArray  # noise term V_W (corrected for mean removal)
    dyn: FloatArray  # dynamics term D_W
    gate: NDArray[np.bool_]
    nu: float  # degrees of freedom of the noise term
    dyn_raw: FloatArray  # ungated band-limited dynamics estimate Var(G d) - Var(G s) (may be negative)
    dyn_se: FloatArray  # its chi-square standard error


def _blocks(x: FloatArray, n: int) -> FloatArray:
    nb = x.size // n
    return x[: nb * n].reshape(nb, n)


def iw_windows(
    i_prompt: FloatArray,
    d: FloatArray,
    loop: CarrierLoop,
    cfg: IWConfig,
) -> IWOutput:
    """Windowed IW on non-overlapping boxcar windows (the harness form).

    ``i_prompt`` is the bit-wiped in-phase prompt (amplitude about 1), ``d`` the discriminator (radians).
    """
    if cfg.window is None:
        raise ValueError("the harness form needs IWConfig(window=W / T samples)")
    n = cfg.window
    if cfg.normalise:
        ib = _blocks(i_prompt, n)
        m = (ib / ib.mean(axis=1, keepdims=True) - 1.0).ravel()
    else:
        m = i_prompt - 1.0
    h = loop.filter(m, "phase")
    s = loop.filter(m, "disc")
    factor, nu = noise_term_moments(loop, n)
    noise = _blocks(h, n).var(axis=1) / factor
    nb = noise.size
    dyn = np.zeros(nb)
    dyn_raw = np.zeros(nb)
    se = np.full(nb, np.nan)
    gate = np.zeros(nb, dtype=bool)
    if cfg.gated:
        fg = cfg.gate_hz if cfg.gate_hz is not None else 4.0 * loop.bn_eff_hz()
        sos = signal.butter(4, fg * 2 * loop.t_s, output="sos")
        gd = np.asarray(signal.sosfilt(sos, d[: nb * n]), dtype=np.float64)
        gs = np.asarray(signal.sosfilt(sos, s[: nb * n]), dtype=np.float64)
        vd = _blocks(gd, n).var(axis=1)
        vs = _blocks(gs, n).var(axis=1)
        dyn_raw = vd - vs
        # chi-square SE of G-filtered noise (white-m reading, as step 6)
        imp = np.zeros(50_000)
        imp[0] = 1.0
        hg = np.asarray(signal.sosfilt(sos, loop.filter(imp, "disc")), dtype=np.float64)
        _, nu_g = window_variance_moments(autocov_white_through(hg, n), n)
        se = np.sqrt(2.0 * (vd**2 + vs**2) / nu_g)
        gate = dyn_raw > cfg.gate_z * se
        dyn = np.where(gate, dyn_raw, 0.0)
    return IWOutput(var=noise + dyn, noise=noise, dyn=dyn, gate=gate, nu=nu, dyn_raw=dyn_raw, dyn_se=se)


# ----------------------------------------------------------------------------- P2' with the block average
def block_average_response(w: FloatArray, block: Literal["trapezoid", "continuous"]) -> ComplexArray:
    """A(w): the block average the correlator sees, as a filter on the block-start phase (w in rad/sample). The
    simulations' trapezoid (theta_k + theta_k+1) / 2, or a continuous phase's e^{jw/2} sin(w/2) / (w/2) (aliasing
    ignored). As review/s37_iw_default_loop.py, which verified it."""
    if block == "trapezoid":
        return np.asarray((1 + np.exp(1j * w)) / 2, dtype=np.complex128)
    return np.asarray(np.exp(1j * w / 2) * np.sinc(w / (2 * np.pi)), dtype=np.complex128)


def block_average_term(
    loop: CarrierLoop, psd: Psd, *, block: Literal["trapezoid", "continuous"] = "continuous", n_grid: int = 1 << 18
) -> dict[str, float]:
    """beta = (1/2pi) int (|H_d A|^2 - |1 - H_phi A|^2) S_theta dw, the block-average term of P2': E[Var(d) -
    Var(H_d m) + Var(H_phi m)] = Var(e) + beta. Returns beta, Var(e_dyn) and their ratio for S_theta = psd(f) (f in
    Hz, any scale). The witness cannot remove it (S_theta is unknown); it is a test and reporting quantity."""
    w = np.linspace(0.0, np.pi, n_grid + 1)[1:]
    a = block_average_response(w, block)
    e2 = np.abs(1 - loop.freq_response(w) * a) ** 2
    d2 = np.abs(loop.freq_response(w, "disc") * a) ** 2
    s = psd(w / (2 * np.pi * loop.t_s))
    beta, dyn = float(np.trapezoid((d2 - e2) * s, w) / np.pi), float(np.trapezoid(e2 * s, w) / np.pi)
    return {"beta": beta, "dyn_var": dyn, "ratio": beta / dyn}


# ----------------------------------------------------------------------------- exact moments for the combination
def _cross_lags(hx: FloatArray, hy: FloatArray, n: int) -> FloatArray:
    """gamma_xy(tau) = sum_a hx_a hy_(a + tau) for tau = -(n - 1) .. n - 1 (index tau + n - 1)."""
    nfft = 1 << int(np.ceil(np.log2(hx.size + hy.size + 2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(hx, nfft)) * np.fft.rfft(hy, nfft), nfft)
    return np.concatenate([c[nfft - (n - 1) :], c[:n]]) if n > 1 else c[:1]


def window_cross_moments(hx: FloatArray, hy: FloatArray, n: int) -> tuple[float, float, float]:
    """(E[s_x^2], E[s_y^2], Cov(s_x^2, s_y^2)) for the n-sample window variances (mean removed) of x = hx * w and
    y = hy * w, one unit white Gaussian w. With A = Sigma_xy and Q = I - 11'/n: Cov = 2 tr(QAQA') / n^2, tr(QAQA') =
    tr(AA') - (|A1|^2 + |A'1|^2) / n + (1'A1)^2 / n^2. For hx = hy it is Var(s^2) of `window_variance_moments`."""
    hx, hy = np.asarray(hx, dtype=float), np.asarray(hy, dtype=float)
    lag = np.arange(-(n - 1), n)
    weight = n - np.abs(lag)

    def mean_s2(h: FloatArray) -> float:
        g = _cross_lags(h, h, n)
        return float((n * g[n - 1] - float(weight @ g) / n) / n)

    k = _cross_lags(hx, hy, n)
    a1 = signal.fftconvolve(np.ones(n), k[::-1])[n - 1 : 2 * n - 1]  # (A 1)_i = sum_j gamma(j - i)
    at1 = signal.fftconvolve(np.ones(n), k)[n - 1 : 2 * n - 1]  # (A' 1)_j = sum_i gamma(j - i)
    one_a_one = float(weight @ k)
    tr = float(weight @ k**2) - (float(a1 @ a1) + float(at1 @ at1)) / n + one_a_one**2 / n**2
    return mean_s2(hx), mean_s2(hy), 2.0 * tr / n**2


def satterthwaite_nu(
    noise: ArrayLike,
    vd: ArrayLike,
    vs: ArrayLike,
    nu_w: float,
    nu_g: float,
    kappa: float,
    total: ArrayLike | None = None,
) -> FloatArray:
    """nu of sigma^2 by Satterthwaite: 2 sigma^4 / Var with Var = Var(V_W + V_d - V_s) = 2 V_W^2 / nu_W + 2 (V_d^2 +
    V_s^2) / nu_g - 2 kappa V_W V_s. V_d (from d) is independent of the other two (from m~); kappa = Cov(V_W, V_s) /
    (E V_W E V_s) from `window_cross_moments` (white reading, as nu_W and nu_g). sigma^2 is `total`, by default
    V_W + V_d - V_s; the positive part passes V_W + max(D, 0)."""
    v, a, b = (np.asarray(x, dtype=float) for x in (noise, vd, vs))
    var = 2 * v**2 / nu_w + 2 * (a**2 + b**2) / nu_g - 2 * kappa * v * b
    tot = v + a - b if total is None else np.asarray(total, dtype=float)
    return np.asarray(2 * tot**2 / var, dtype=np.float64)


@dataclass(frozen=True)
class WindowConstants:
    """Per (loop, window, f_G): the exact constants of the white reading."""

    n: int  # records per window, W / T
    factor: float  # E[Var_W(H_phi m)] / Var(H_phi m)
    nu: float  # nu of the noise term
    fg_hz: float
    sos: FloatArray  # G
    g_var: float  # Var(G H_d w) per unit white w
    factor_g: float
    nu_g: float  # nu of Var_W(G H_d m), behind the dynamics term's SE
    kappa: float  # Cov(Var_W(H_phi m), Var_W(G H_d m)) / (E E)


_CONSTANTS: dict[tuple[object, ...], WindowConstants] = {}
EDGE_EPS_S = 1e-9  # a record within 1 ns below a window or grid boundary counts as on it (float representation)


def window_constants(loop: CarrierLoop, n: int, fg_mult: float) -> WindowConstants:
    key = (loop.name, loop.bn_hz, loop.t_s, loop.a.tobytes(), loop.b.tobytes(), loop.c_psi.tobytes(), n, fg_mult)
    if key not in _CONSTANTS:
        factor, nu = noise_term_moments(loop, n)
        fg = fg_mult * loop.bn_eff_hz()
        if not fg * 2 * loop.t_s < 1:
            raise ValueError(f"f_G = {fg:.1f} Hz is above Nyquist")
        sos = np.asarray(signal.butter(4, fg * 2 * loop.t_s, output="sos"), dtype=np.float64)
        hg = np.asarray(signal.sosfilt(sos, loop.impulse_response(50_000, "disc")), dtype=np.float64)
        factor_g, nu_g = window_variance_moments(autocov_white_through(hg, n), n)
        ex, ey, cov = window_cross_moments(loop.impulse_response(50_000), hg, n)
        _CONSTANTS[key] = WindowConstants(n=n, factor=factor, nu=nu, fg_hz=fg, sos=sos, g_var=float(hg @ hg),
                                          factor_g=factor_g, nu_g=nu_g, kappa=cov / (ex * ey))  # fmt: skip
    return _CONSTANTS[key]


# ----------------------------------------------------------------------------- common mode (step 3)
def loo_median(x: FloatArray) -> FloatArray:
    """Leave-one-out median over axis 0, NaN ignored: out[i, g] is the median of x[j, g] over j != i with x[j, g]
    finite (NaN where there is none). One sort for all i."""
    x = np.asarray(x, dtype=float)
    n, g = x.shape
    order = np.argsort(x, axis=0, kind="stable")  # NaN last
    srt = np.take_along_axis(x, order, axis=0)
    valid = np.isfinite(x)
    count = valid.sum(axis=0)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(n)[:, None], (n, g)), axis=0)
    out = np.full((n, g), np.nan)
    for i in range(n):
        own = valid[i]
        cnt = count - own
        ok = cnt > 0
        lo, hi = np.where(ok, (cnt - 1) // 2, 0), np.where(ok, cnt // 2, 0)

        def at(pos: IntArray, own: NDArray[np.bool_] = own, r: IntArray = rank[i]) -> FloatArray:
            idx = pos + (own & (pos >= r))
            return np.take_along_axis(srt, idx[None, :], axis=0)[0]

        out[i] = np.where(ok, 0.5 * (at(lo) + at(hi)), np.nan)
    return out


# ----------------------------------------------------------------------------- the production estimator
IW_WINDOWS = pa.schema(
    [
        ("channel", pa.int16()),
        ("sys", pa.string()),
        ("prn", pa.int16()),
        ("signal", pa.string()),
        ("t_start_s", pa.float64()),  # the target window [t_start, t_end) the estimate is for
        ("t_end_s", pa.float64()),
        ("est_start_s", pa.float64()),  # the window it is estimated on: t_start, or t_start - W when causal
        ("n", pa.int32()),  # records in that window
        ("noise", pa.float64()),  # V_W, rad^2
        ("dyn_raw", pa.float64()),  # D = Var_W(G d) - Var_W(G s), rad^2 (NaN with dyn off)
        ("se", pa.float64()),  # its chi-square SE, rad^2
        ("dyn", pa.float64()),  # the dynamics term added, rad^2
        ("gate", pa.bool_()),  # whether it was added
        ("var", pa.float64()),  # sigma^2 = noise + dyn, rad^2
        ("nu", pa.float64()),  # Student-t degrees of freedom
        ("scale_cyc", pa.float64()),  # sigma in cycles; NaN where the window is missing
        ("disc_var", pa.float64()),  # Var_W(d), rad^2 (B5's input)
        ("cm_beta", pa.float64()),  # the common-mode fit (NaN with common_mode off)
        ("cm_share", pa.float64()),  # the share of Var_W(m~) it removed
        ("amp_share", pa.float64()),  # the share of Var_W(m~) the amplitude regression removed (NaN with amp off)
        ("p10_q95_cyc", pa.float64()),  # P10: the window's 95 % and 99 % quantiles of |h - mean h| / sqrt(f_W)
        ("p10_q99_cyc", pa.float64()),
        ("flags", pa.uint32()),
        ("valid", pa.bool_()),
    ],
    metadata={"table": "iw_windows"},
)


@dataclass(eq=False)
class _Channel:
    """One channel's records, prepared through steps 1 to 3b."""

    s: BlockSeries
    win: IntArray  # estimation-window index from g0, per record
    w0: int  # the first record's window
    count: IntArray  # records per local window
    mt: FloatArray  # the witness m~
    d: FloatArray  # the discriminator atan(Q/I), rad
    warm: NDArray[np.bool_]
    arc_starts: IntArray
    p_error: FloatArray
    ambiguous: bool
    established: bool
    cm_beta: FloatArray
    cm_share: FloatArray
    amp_share: FloatArray

    @property
    def wi(self) -> IntArray:
        return self.win - self.w0


def _wmean(wi: IntArray, x: FloatArray, count: IntArray) -> FloatArray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(wi, x, minlength=count.size) / count


def _wvar(wi: IntArray, x: FloatArray, count: IntArray) -> tuple[FloatArray, FloatArray]:
    """Per-window population variance (np.var's) and mean, two passes."""
    mean = _wmean(wi, x, count)
    return _wmean(wi, (x - mean[wi]) ** 2, count), mean


def _quantiles(x: FloatArray, wi: IntArray, count: IntArray, qs: tuple[float, ...]) -> list[FloatArray]:
    """Per-window quantiles with np.quantile's linear rule; NaN for an empty window."""
    xs = x[np.lexsort((x, wi))]
    start = np.r_[0, np.cumsum(count)[:-1]]
    ok = count > 0
    out = []
    for q in qs:
        pos = np.where(ok, (count - 1) * q, 0.0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, np.maximum(count - 1, 0))
        frac = pos - lo
        v = xs[np.minimum(start + lo, xs.size - 1)] * (1 - frac) + xs[np.minimum(start + hi, xs.size - 1)] * frac
        out.append(np.where(ok, v, np.nan))
    return out


def _targets(targets: ArrayLike, w_s: float) -> FloatArray:
    tg = np.atleast_1d(np.asarray(targets, dtype=float))
    if tg.ndim != 1 or tg.size == 0:
        raise ValueError("targets must be a non-empty 1-D array of window start times")
    steps = (tg - tg[0]) / w_s
    if np.any(np.diff(tg) <= 0) or not np.allclose(steps, np.rint(steps), rtol=0, atol=1e-6):
        raise ValueError(f"targets must increase on one grid of W = {w_s} s (windows aligned to one origin)")
    return tg


def _prepare(s: BlockSeries, g0: float, first_target: float, cfg: IWConfig, loop: CarrierLoop) -> _Channel:
    """Steps 1 and 2 for one channel: wipe-off, the window index, and m~."""
    if s.signal != "1C":
        raise ValueError(f"the production witness handles GPS L1 C/A (Costas, 20 ms bits) only, not {s.signal}")
    t, p = s.t, s.prompt
    if t.size < 2:
        raise ValueError(f"channel {s.channel}: fewer than two blocks")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError(f"channel {s.channel}: block times must increase")
    if abs(float(np.median(dt)) / loop.t_s - 1.0) > 0.01:
        raise ValueError(f"channel {s.channel}: blocks are {np.median(dt):.6g} s apart, not T = {loop.t_s} s (the "
                         f"witness needs every integration, as the patched build dumps them)")  # fmt: skip
    win = np.floor((t - g0) / cfg.window_s + EDGE_EPS_S / cfg.window_s).astype(np.int64)
    arc_new = np.r_[True, np.diff(s.rec) != 1]
    arc_starts = np.flatnonzero(arc_new)
    arc_t0 = t[arc_starts][np.cumsum(arc_new) - 1]
    cuts = np.r_[True, win[1:] != win[:-1]] if cfg.causal else None
    fit = t < first_target if cfg.causal else None
    bw = wipe_bits(p, s.rec, fit=fit, cuts=cuts)
    w0 = int(win[0])
    wi = win - w0
    count = np.bincount(wi)
    i_w = bw.prompt.real
    a_hat = _wmean(wi, i_w, count)
    with np.errstate(invalid="ignore", divide="ignore"):
        mt = i_w / a_hat[wi] - 1.0
        d = np.arctan(p.imag / p.real)  # GNSS-SDR's 1C discriminator, two-quadrant (2 pi carr_err)
    nwin = count.size
    nan = np.full(nwin, np.nan)
    return _Channel(s=s, win=win, w0=w0, count=count, mt=mt, d=d, warm=(t - arc_t0) >= cfg.warmup_s,
                    arc_starts=arc_starts, p_error=bw.p_error, ambiguous=bw.ambiguous, established=bw.established,
                    cm_beta=nan.copy(),
                    cm_share=nan.copy(), amp_share=nan.copy())  # fmt: skip


def _grid_index(ch: _Channel, g0: float, w_s: float, n: int, t_s: float) -> IntArray:
    """Each record's column on the common grid of step T anchored at the window origin g0: the T-bin it falls in,
    clamped to its own window's n columns, so that a column never mixes two windows."""
    within = np.floor((ch.s.t - g0 - ch.win * w_s + EDGE_EPS_S) / t_s).astype(np.int64)
    return ch.win * n + np.clip(within, 0, n - 1)


def _common_mode(chans: Mapping[int, _Channel], outputs: Iterable[int], g0: float, w_s: float, n: int,
                 t_s: float) -> None:  # fmt: skip
    """Step 3: the leave-one-out cross-channel median of m~ on a common grid of step T (each record in the T-bin it
    falls in; channels' records are not simultaneous), each output channel's m~ minus beta times it, beta per window
    through the origin. The median leaves the channel out because a self-included median removes 1 / (n^2 Var(med_n))
    of the witness, the leave-one-out one 1 / N (s37 `q4_common_mode`). The grid's columns never straddle a window
    boundary: a column holds only records of one window, whose m~ are normalised by that window alone, so the causal
    variant reads nothing after its window."""
    keys = list(chans)
    cols = {c: _grid_index(chans[c], g0, w_s, n, t_s) for c in keys}
    lo = min(int(cols[c].min()) for c in keys)
    n_grid = max(int(cols[c].max()) for c in keys) - lo + 1
    mat = np.full((len(keys), n_grid), np.nan)
    for i, c in enumerate(keys):
        mat[i, cols[c] - lo] = chans[c].mt
    loo = loo_median(mat)
    for c in outputs:
        ch = chans[c]
        med = np.nan_to_num(loo[keys.index(c), cols[c] - lo])
        wi = ch.wi
        num = np.bincount(wi, ch.mt * med, minlength=ch.count.size)
        den = np.bincount(wi, med * med, minlength=ch.count.size)
        with np.errstate(invalid="ignore", divide="ignore"):
            beta = np.where(den > 0, num / den, 0.0)
        before, _ = _wvar(wi, ch.mt, ch.count)
        ch.mt = ch.mt - beta[wi] * med
        after, _ = _wvar(wi, ch.mt, ch.count)
        with np.errstate(invalid="ignore", divide="ignore"):  # a one-record window has no variance
            ch.cm_beta, ch.cm_share = beta, 1.0 - after / before


def _amplitude(ch: _Channel) -> tuple[FloatArray, FloatArray, FloatArray, NDArray[np.bool_]]:
    """Step 3b: m~ regressed per window on |code_err| (with an intercept), the fit subtracted. Returns the fit:
    (coef_j, mean_j |code_err|, |code_err|, where it is finite).

    code_err is the dumped DLL discriminator. It is not independent of the witness: GNSS-SDR normalises it by
    |E| + |L| per record, whose noise is correlated with the prompt's in-phase noise, so the regression removes a share
    corr(|code_err|, m~)^2 of the witness (`tests/property/test_iw_production_mc.py`).
    """
    ce = ch.s.field("code_err_chips")
    if ce is None:
        raise ValueError(f"channel {ch.s.channel}: amp = code_err needs the code_err_chips column")
    c = np.abs(ce)
    ok = np.isfinite(c)
    wi, count = ch.wi, ch.count
    n_ok = np.bincount(wi, ok, minlength=count.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        cbar = np.bincount(wi, np.where(ok, c, 0.0), minlength=count.size) / n_ok
    cc = np.where(ok, c - cbar[wi], 0.0)
    num = np.bincount(wi, ch.mt * cc, minlength=count.size)
    den = np.bincount(wi, cc * cc, minlength=count.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        coef = np.where(den > 0, num / den, 0.0)
    before, _ = _wvar(wi, ch.mt, count)
    ch.mt = ch.mt - coef[wi] * cc
    after, _ = _wvar(wi, ch.mt, count)
    with np.errstate(invalid="ignore", divide="ignore"):
        ch.amp_share = 1.0 - after / before
    return coef, cbar, c, ok


def _per_arc(x: FloatArray, starts: IntArray, f: Callable[[FloatArray], FloatArray]) -> FloatArray:
    if starts.size == 1:
        return f(x)
    edges = np.r_[starts, x.size]
    return np.concatenate([f(x[a:b]) for a, b in zip(edges[:-1], edges[1:], strict=True)])


def _windows(ch: _Channel, tg: FloatArray, loop: CarrierLoop, cfg: IWConfig, k: WindowConstants) -> dict[str, object]:
    """Steps 4 to 7 for one channel, one row per target.

    nu is the Satterthwaite combination of V_W, V_d and V_s (`satterthwaite_nu`) in every window of the positive part
    (its sigma^2 always carries D's sampling variance, whatever D's sign) and in the gate's windows where it fires,
    nu_W elsewhere. The P10 quantiles are the window's 95 % and 99 % quantiles of |h - mean h| / sqrt(f_W). Flags:
    BITWIPE for an ambiguous or unestablished bit edge or unhealthy decisions; ASSUMPTION for sigma above
    linear_max_deg or a mean lock statistic below lock_th; MISSING_INPUT for a window without enough warm records.
    """
    wi, count, s = ch.wi, ch.count, ch.s
    h = _per_arc(ch.mt, ch.arc_starts, lambda x: loop.filter(x, "phase"))
    vh, mh = _wvar(wi, h, count)
    noise = vh / k.factor
    disc_var, _ = _wvar(wi, ch.d, count)
    nwin = count.size
    dyn_raw, se = np.full(nwin, np.nan), np.full(nwin, np.nan)
    vd = vs = np.zeros(nwin)
    if cfg.dyn != "off":
        sos = k.sos

        def g_filter(x: FloatArray) -> FloatArray:
            return np.asarray(signal.sosfilt(sos, x), dtype=np.float64)

        gs = _per_arc(ch.mt, ch.arc_starts, lambda x: g_filter(loop.filter(x, "disc")))
        gd = _per_arc(np.nan_to_num(ch.d), ch.arc_starts, g_filter)
        vd, _ = _wvar(wi, gd, count)
        vs, _ = _wvar(wi, gs, count)
        dyn_raw = vd - vs
        se = np.sqrt(2.0 * (vd**2 + vs**2) / k.nu_g)
    two_pi = 2.0 * np.pi
    q95, q99 = _quantiles(np.abs(h - mh[wi]) / np.sqrt(k.factor) / two_pi, wi, count, (0.95, 0.99))
    cold = np.bincount(wi, ~ch.warm, minlength=nwin) > 0
    exp_wrong_bits = np.bincount(wi, ch.p_error, minlength=nwin) / N_BIT
    lock = s.field("lock_test")
    lock_mean = _wmean(wi, lock, count) if lock is not None else np.full(nwin, np.inf)

    # target j's estimation window has grid index j_rel = (t_j - t_0) / W in both modes (g0 moves back by W when causal)
    loc = np.rint((tg - tg[0]) / cfg.window_s).astype(np.int64) - ch.w0
    inside = (loc >= 0) & (loc < nwin)
    li = np.clip(loc, 0, nwin - 1)

    def pick(x: FloatArray, fill: float = np.nan) -> FloatArray:
        return np.where(inside, x[li], fill)

    n_rec = np.where(inside, count[li], 0)
    v_noise, v_raw, v_se, v_vd, v_vs = (pick(x) for x in (noise, dyn_raw, se, vd, vs))
    if cfg.dyn == "gate":
        added = v_raw > cfg.gate_z * v_se
        dyn = np.where(added, v_raw, 0.0)
    elif cfg.dyn == "pospart":
        added = v_raw > 0
        dyn = np.where(added, v_raw, 0.0)
    else:
        added = np.zeros(tg.size, dtype=bool)
        dyn = np.zeros(tg.size)
    var = v_noise + dyn
    with np.errstate(invalid="ignore", divide="ignore"):
        combined = satterthwaite_nu(v_noise, v_vd, v_vs, k.nu, k.nu_g, k.kappa, total=var)
    nu = combined if cfg.dyn == "pospart" else np.where(added, combined, k.nu)
    missing = ~inside | (n_rec < cfg.min_fill * k.n) | pick(cold.astype(float), 1.0).astype(bool)
    missing |= ~np.isfinite(var)
    flags = np.where(missing, np.uint32(Flag.MISSING_INPUT), np.uint32(0)).astype(np.uint32)
    bitwipe = ch.ambiguous | (not ch.established) | (pick(exp_wrong_bits, 0.0) > cfg.bitwipe_max_bits)
    flags |= np.where(bitwipe, np.uint32(Flag.BITWIPE), np.uint32(0)).astype(np.uint32)
    with np.errstate(invalid="ignore"):
        assumption = (np.sqrt(var) > np.radians(cfg.linear_max_deg)) | (pick(lock_mean, np.inf) < cfg.lock_th)
    flags |= np.where(assumption, np.uint32(Flag.ASSUMPTION), np.uint32(0)).astype(np.uint32)
    scale = np.where(missing, np.nan, np.sqrt(var) / two_pi)
    m = tg.size
    return {
        "channel": np.full(m, s.channel), "sys": [s.sys] * m, "prn": np.full(m, s.prn), "signal": [s.signal] * m,
        "t_start_s": tg, "t_end_s": tg + cfg.window_s, "est_start_s": tg - (cfg.window_s if cfg.causal else 0.0),
        "n": n_rec, "noise": v_noise, "dyn_raw": v_raw, "se": v_se, "dyn": np.where(inside, dyn, np.nan),
        "gate": added, "var": var, "nu": nu, "scale_cyc": scale, "disc_var": pick(disc_var),
        "cm_beta": pick(ch.cm_beta), "cm_share": pick(ch.cm_share), "amp_share": pick(ch.amp_share),
        "p10_q95_cyc": pick(q95), "p10_q99_cyc": pick(q99), "flags": flags, "valid": np.isfinite(scale),
    }  # fmt: skip


def _g0(tg: FloatArray, cfg: IWConfig) -> float:
    """The estimation grid's origin: the first target, one window earlier when causal."""
    return float(tg[0] - (cfg.window_s if cfg.causal else 0.0))


def iw_windows_multi(
    series_by_ch: Mapping[int, BlockSeries],
    targets: ArrayLike,
    loop: CarrierLoop,
    cfg: IWConfig,
    *,
    outputs: Iterable[int] | None = None,
) -> pa.Table:
    """The production witness on every channel of `series_by_ch` (`prompts.block_series`), one row per output channel
    and target window [t, t + W) (`IW_WINDOWS`). Every channel feeds the common-mode median; `outputs` (default all)
    are estimated. Targets are window start times (t_rx_s) on one grid of step W. The steps:
      1. data wipe-off with 20 ms decisions whose edges come from the prompt signs (`prompts.wipe_bits`);
      2. amplitude normalisation by the window mean of the wiped in-phase prompt, m~ = I / A^ - 1;
      3. common mode (`common_mode = "loo"`): m~ minus beta times the leave-one-out cross-channel median of m~;
      3b. amplitude covariate (`amp = "code_err"`): m~ regressed per window on |code_err|, the fit subtracted;
      4. shadow filters h = H_phi m~ and s = H_d m~ (never a single H), per contiguous arc of records;
      5. noise term V_W = Var_W(h) / f_W with the exact mean-removal factor, and its nu (`noise_term_moments`);
      6. dynamics term D = Var_W(G d) - Var_W(G s), G a 4th-order low-pass at fg_mult B_n,eff: added if D > z_g SE
         (`dyn = "gate"`), as max(D, 0) (`"pospart"`) or not at all (`"off"`);
      7. sigma^2 = V_W + D (rad^2), its nu, the P10 quantiles and the flags; CIRCULARITY is `uq.circularity.verdict`'s.
    Causal (`causal = True`): the target [t, t + W) is predicted from [t - W, t), from blocks that start before t (the
    last ends by the first block stamp at or after t), with the bit edge from records before the first target and no
    decision across a window boundary.
    """
    if cfg.window is not None or cfg.gate_hz is not None or not cfg.normalise or not cfg.gated:
        raise ValueError("window, gate_hz, normalise and gated are harness fields: the production witness reads "
                         "window_s, dyn, gate_z, fg_mult, amp, common_mode and causal")  # fmt: skip
    tg = _targets(targets, cfg.window_s)
    n = round(cfg.window_s / loop.t_s)
    if not np.isclose(n * loop.t_s, cfg.window_s):
        raise ValueError(f"W = {cfg.window_s} s is not a whole number of T = {loop.t_s} s")
    k = window_constants(loop, n, cfg.fg_mult)
    out_keys = list(series_by_ch) if outputs is None else list(outputs)
    if not out_keys:
        raise ValueError("no channel to estimate")
    if not set(out_keys) <= set(series_by_ch):
        raise ValueError(f"outputs {sorted(set(out_keys) - set(series_by_ch))} are not in series_by_ch")
    g0 = _g0(tg, cfg)
    chans = {c: _prepare(s, g0, float(tg[0]), cfg, loop) for c, s in series_by_ch.items()}
    if cfg.common_mode == "loo":
        _common_mode(chans, out_keys, g0, cfg.window_s, n, loop.t_s)
    if cfg.amp == "code_err":
        for c in out_keys:
            _amplitude(chans[c])
    rows = [_windows(chans[c], tg, loop, cfg, k) for c in out_keys]
    arrays = []
    for f in IW_WINDOWS:
        if f.type == pa.string():
            arrays.append(pa.array([x for r in rows for x in r[f.name]], type=f.type))  # type: ignore[attr-defined]
        else:  # NaN stays NaN (a float, not a null)
            arrays.append(pa.array(np.concatenate([np.asarray(r[f.name]) for r in rows])).cast(f.type, safe=False))
    return pa.Table.from_arrays(arrays, schema=IW_WINDOWS)
