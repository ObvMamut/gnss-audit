"""The tracking-error variance of `sim.correlator.track` (Costas loop, 35 Hz, 50 bit/s data, 45 dB-Hz) against closed
forms through `uq.loop.CarrierLoop`: what a phase process or a CW tone adds to Var(e).
"""

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from gnssaudit.experiments import e4
from gnssaudit.inject.families import SLOW_GRID_HZ, SLOW_GRID_N
from gnssaudit.sim.correlator import thermal_noise, track
from tests.unit import e4_synth as synth
from tests.unit.iw_synth import random_bits

FloatArray = NDArray[np.float64]

LOOP = e4.LOOP
T = synth.T
Z = 2.5  # Monte Carlo bar, in standard errors
GHOST_CN0_DBHZ = 45.0
BITS_PER_BLOCK = 20  # 50 bit/s data at T = 1 ms
TONE_HARMONICS = 3  # the tone's harmonics in the discriminator kept by tone_error_var_cyc2


def z_of(x: np.ndarray, target: float) -> float:
    return float((np.mean(x) - target) / (np.std(x, ddof=1) / np.sqrt(x.size)))


def noise_var(cn0_dbhz: float, ratio: float = 0.0) -> float:
    """Per-component prompt noise variance at amplitude 1: thermal 1 / (2 C/N0 T), times 1 + rho with interference."""
    return float((1.0 + ratio) * 0.5 / (10 ** (cn0_dbhz / 10) * T))


def _bits_psd(w: FloatArray) -> FloatArray:
    """The PSD (per block, unit power) of random +-1 bits held BITS_PER_BLOCK blocks: |sum_n e^(-jwn)|^2 / n."""
    n = BITS_PER_BLOCK
    s = np.sin(w / 2)
    small = np.abs(s) < 1e-12
    return np.where(small, float(n), np.sin(n * w / 2) ** 2 / np.where(small, 1.0, s * s) / n)


def tone_error_var_cyc2(
    ratio: float, beat_hz: float, cn0_dbhz: float = GHOST_CN0_DBHZ, *, dataless: bool = False
) -> float:
    """The tracking-error variance a tone leaves (cycles^2). The Costas discriminator reads the phase of
    1 + a b e^(j phi) + n (a = tone_amplitude, phi = 2 pi f_b t + psi, b the data bit, n the white noise):
    - the tone's own part, arg(1 + z) = sum_n (-1)^(n+1) Im(z^n) / n: harmonic n at n f_b of amplitude a^n / n, which
      the bits b^n spread over their spectrum S_b when n is odd and a ghost has data (TONE_HARMONICS of them);
    - the noise it mixes into the discriminator: the noise reads Im(n / (1 + z)), of mean power s^2 / (1 - a^2) over
      phi (s^2 = noise_var(cn0_dbhz), the thermal part's), so a^2 s^2 / (1 - a^2) above the thermal part's own,
      white, which the loop takes with its noise gain g_phi;
    each through the loop's noise-to-phase response H (`LOOP.freq_response`, "phase"), over (2 pi)^2."""
    a2 = synth.tone_amplitude(cn0_dbhz, ratio) ** 2
    w = np.linspace(-np.pi, np.pi, 1 << 14, endpoint=False)
    h2 = np.abs(LOOP.freq_response(w, "phase")) ** 2
    out = LOOP.noise_gain() * noise_var(cn0_dbhz) * a2 / (1.0 - a2)
    for n in range(1, TONE_HARMONICS + 1):
        power = a2**n / n**2 / 2  # (a^n / n)^2 / 2
        wn = 2 * np.pi * n * beat_hz * T
        if dataless or n % 2 == 0:
            line = (wn + np.pi) % (2 * np.pi) - np.pi  # a line at n f_b, folded onto the block rate
            out += power * np.abs(LOOP.freq_response(np.array([line]), "phase")[0]) ** 2
        else:
            out += power * np.mean(h2 * 0.5 * (_bits_psd(w - wn) + _bits_psd(w + wn)))
    return float(out / (2 * np.pi) ** 2)


def truth_transfer(w: FloatArray) -> NDArray[np.complex128]:
    """E_t(w): the truth's response to a phase in the signal, H(w) e^(jw/2) - 1 (the loop sees the phase at mid-block,
    the truth is read at the block's start), as -E(w) e^(jw/2) + (e^(jw/2) - 1), E = LOOP.error_response."""
    w = np.asarray(w, dtype=float)
    half = np.exp(0.5j * w)
    return -LOOP.error_response(w) * half + (half - 1.0)


@lru_cache(maxsize=32)
def _powerlaw_fraction(fc_hz: float, p: float) -> float:
    """The share of a unit PowerLaw's variance that the truth keeps: sum over the slow grid's two-sided bins of
    |E_t|^2 times its normalised spectrum."""
    f = np.fft.rfftfreq(SLOW_GRID_N, 1.0 / SLOW_GRID_HZ)
    wts = (fc_hz**2 + f**2) ** (-p / 2)
    wts[1:-1] *= 2.0  # the n bins of the two-sided spectrum (n even)
    e2_ = np.abs(truth_transfer(2 * np.pi * f * T)) ** 2
    return float(np.sum(wts * e2_) / np.sum(wts))


def phase_error_var_cyc2(proc: synth.PhaseProcess) -> float:
    """The tracking-error variance a phase process leaves in the truth after its onset (cycles^2), to first order:
    a sinusoid's (A^2 / 2) |E_t(2 pi f T)|^2, a power law's sigma^2 times _powerlaw_fraction, over (2 pi)^2. The
    power law is read at mid-block and at the stamps off its 1 kHz grid (linear interpolation), which this leaves
    out."""
    if isinstance(proc, synth.Sine):
        e = truth_transfer(np.array([2 * np.pi * proc.f_hz * T]))[0]
        return float(proc.amp_rad**2 / 2 * np.abs(e) ** 2 / (2 * np.pi) ** 2)
    return float(proc.sigma_rad**2 * _powerlaw_fraction(float(proc.fc_hz), float(proc.p)) / (2 * np.pi) ** 2)


def loop_error(theta_mid: np.ndarray, x_at: np.ndarray, noise: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """track()'s truth as a receiver dumps it: the NCO phase at each block's start less the phase there (cycles), the
    loop's input the phase at mid-block."""
    return track(synth.SIM, theta_mid, noise, bits=bits).phi - x_at[:, :-1]


def test_the_phase_processes_known_variance_holds_in_the_loop() -> None:
    """Against track() directly, on one noise draw with and without the phase (45 dB-Hz, data bits, 32 channels x 8 s
    scored after 2 s): Var(e with) - Var(e without) is phase_error_var_cyc2 within 2.5 SE, for two sinusoids and
    E4-cal's P1 screen and P3 clock power laws (one draw each, its channels 30 s apart on it). The truth is read at the
    block's start, the loop sees mid-block (truth_transfer)."""
    n, k, warm = 32, 10_000, 2_000
    procs = [synth.Sine(0.3, 25.0, "zero"), synth.Sine(0.3, 5.0, "zero"), synth.PowerLawPhase(0.6, 1.0, 2.5, "zero"),
             synth.PowerLawPhase(0.875, 1.0, 3.0, "zero")]  # fmt: skip
    rng = np.random.default_rng(11)
    noise = thermal_noise(rng, (n, k), 10**4.5, T)
    bits = np.stack([random_bits(rng, k, int(rng.integers(20))) for _ in range(n)])
    t_at = 1e-4 + 0.37e-3 * np.arange(n)[:, None] + T * np.arange(k + 1)[None, :]
    t_mid = t_at[:, :-1] + T / 2
    x_at: list[np.ndarray] = [np.zeros((n, k + 1))]
    x_mid: list[np.ndarray] = [np.zeros((n, k))]
    for proc in procs:
        a, m = np.empty((n, k + 1)), np.empty((n, k))
        for i in range(n):
            off, key = (0.0, [9, i]) if isinstance(proc, synth.Sine) else (30.0 * i, [9])
            x = synth.phase_rad(proc, np.concatenate([t_at[i], t_mid[i]]) + off, 0.0, 7, key)
            a[i], m[i] = x[: k + 1], x[k + 1 :]
        x_at.append(a)
        x_mid.append(m)
    two_pi = 2 * np.pi
    e = loop_error(np.concatenate(x_mid) / two_pi, np.concatenate(x_at) / two_pi, np.tile(noise, (len(procs) + 1, 1)),
                   np.tile(bits, (len(procs) + 1, 1)))[:, warm:].reshape(len(procs) + 1, n, -1)  # fmt: skip
    base = e[0].var(axis=1)
    for j, proc in enumerate(procs, start=1):
        want = phase_error_var_cyc2(proc)
        d = e[j].var(axis=1) - base
        assert abs(z_of(d, want)) <= Z, (proc, d.mean() / want)


def test_the_tones_known_variance_holds_in_the_loop() -> None:
    """Against track() directly, on one noise draw with and without the tone (45 dB-Hz, 32 channels x 8 s scored
    after 2 s): Var(e with) - Var(e without) is tone_error_var_cyc2 within 2.5 SE, for E4-cal's CW at -483 Hz on the
    two ghosts' beats, at ratio 3 with data bits (7 Hz) and at ratio 1 on a dataless ghost (-43 Hz)."""
    n, k, warm = 32, 10_000, 2_000
    cases = [(3.0, 7.0, False), (1.0, -43.0, True)]
    assert [e4.beat_hz(-483.0, dop) for _, dop in synth.GHOSTS] == [7.0, -43.0]
    rng = np.random.default_rng(12)
    noise = thermal_noise(rng, (n, k), 10**4.5, T)
    t_mid = T * np.arange(k)[None, :] + T / 2
    rows, bits = [], []
    for ratio, beat, dataless in cases:
        b = np.ones((n, k)) if dataless else np.stack([random_bits(rng, k, int(rng.integers(20))) for _ in range(n)])
        psi = rng.uniform(0, 2 * np.pi, (n, 1))
        rows += [noise, noise + synth.tone_amplitude(45.0, ratio) * np.exp(1j * (2 * np.pi * beat * t_mid + psi))]
        bits += [b, b]
    phi = track(synth.SIM, np.zeros((len(rows) * n, k)), np.concatenate(rows), bits=np.concatenate(bits)).phi
    v = phi[:, warm:].var(axis=1).reshape(len(rows), n)
    for j, (ratio, beat, dataless) in enumerate(cases):
        want = tone_error_var_cyc2(ratio, beat, dataless=dataless)
        d = v[2 * j + 1] - v[2 * j]
        assert abs(z_of(d, want)) <= Z, ((ratio, beat, dataless), d.mean() / want)
