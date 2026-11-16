"""Disturbance families on the recording's sample grid.

Every waveform is a deterministic function of the absolute sample index and the disturbance seed. It is computed in
fixed blocks of RNG_BLOCK samples and then sliced, so its values are bitwise identical however a caller chunks the
stream: the random draws, the FIR filtering and the vectorized maths always see the same arrays of the same size.
Additive waveforms have unit power; `render` scales them to their level above N0.

Slow processes (the ghost's phase screen, the power-law common-mode phase and the slow envelope) cannot be drawn per
block: their memory is seconds, and a block is 2 ms. Each is drawn once on an absolute low-rate grid, SLOW_GRID_HZ
from sample 0 of the recording, as one period of SLOW_GRID_N points (about 17.5 min, longer than any recording here),
and linearly interpolated to each sample from its absolute index. The value at a sample is therefore a function of
that sample's index and the seed alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sp_fft
from scipy import signal

from gnssaudit.inject.calibrate import gain
from gnssaudit.signals import carrier_hz
from gnssaudit.sim.despread import ca_code, cw, swept_cw

ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]
RNG_BLOCK = 1 << 16
_BIT_BLOCK = 4096  # ghost data bits are drawn in blocks of this many bits
Kind = Literal["noise", "cw", "swept_cw", "chirp", "phase", "ghost", "pulsed_noise", "pulsed_cw", "slow_noise",
               "phase_noise"]  # fmt: skip
PHASE_KINDS = ("phase", "phase_noise")  # common-mode phase processes: they multiply the stream
SLOW_GRID_HZ = 1000.0  # the slow processes' grid, from sample 0 of the recording
SLOW_GRID_N = 1 << 20  # points in one period of a slow process: 1048.576 s at SLOW_GRID_HZ
# RNG streams of a seed (`_rng(seed, stream)`); 0 to 3 are the white noise, the phases and offsets, the bits, the tones
PHASE_NOISE_STREAM, SCREEN_STREAM, ENVELOPE_STREAM, PULSE_STREAM, CODE_STREAM = 4, 5, 6, 7, 8


@dataclass(frozen=True)
class Disturbance:
    """One disturbance. `phase` (tones) and `phase_noise` (power law) are common-mode phase processes, the others are
    additive. A phase process with params `after_ghosts` set multiplies the stream after the ghosts are added, so they
    carry it too (`ghost_specs`); by default it acts before them."""

    kind: Kind
    params: Mapping[str, float]
    onset_s: float
    ramp_s: float
    level_db_hz: float  # J/N0 for additive kinds, C/N0 for a ghost; unused for a phase process
    seed: int


@dataclass(frozen=True)
class PowerLaw:
    """A slow stationary Gaussian process of RMS sigma with two-sided PSD proportional to (f_c^2 + f^2)^(-p/2): flat
    below the corner f_c, falling as f^-p above it. It is drawn on the slow grid from (seed, stream) and interpolated
    (`_slow_at`)."""

    sigma: float
    fc_hz: float
    p: float
    seed: int
    stream: int
    key: tuple[int, ...] = ()  # further keys of the draw after (seed, stream): a screen's own seed

    def at(self, t: FloatArray) -> FloatArray:
        return self.sigma * _slow_at(self.seed, self.stream, self.fc_hz, self.p, t, self.key)


@dataclass(frozen=True)
class GhostSpec:
    """A synthetic GPS L1 C/A satellite: Doppler with a linear rate, random 50 bit/s data.

    Optional, each off by default: `dataless`, no data bits (the code alone); `code_offset_chips`, a code-phase offset
    added to chip0, one per realization (`ghost_code_offset_chips`); `screen`, a phase screen phi_g in the ghost's
    carrier phase; `after`, the common-mode phase processes applied after the ghosts, which the ghost carries as the
    twin holds it (`ghost_specs`). The carrier phase `ghost_phase_rad`, which truth reads, includes phi_g and
    `after`."""

    prn: int
    doppler_hz: float
    doppler_rate_hzps: float
    cn0_db_hz: float
    chip0: float  # code phase in chips at sample 0
    seed: int
    dataless: bool = False
    code_offset_chips: float = 0.0
    screen: PowerLaw | None = None
    after: tuple[Disturbance, ...] = ()

    @classmethod
    def of(cls, d: Disturbance, after: Sequence[Disturbance] = ()) -> GhostSpec:
        """The ghost of disturbance d. Params beyond the C/A ghost's: `dataless` (1 for no data bits),
        `code_offset_chips`, and the screen phi_g: `screen_sigma_rad` (its RMS; 0 or absent for none), `screen_fc_hz`,
        `screen_p` (2.5 by default) and `screen_seed`. The screen is drawn from the ghost's seed and, when given,
        `screen_seed` (an integer below 2^53): a configuration's ghost keeps its psi_0 and bits while each realization
        draws its own screen. `after` holds the common-mode phases applied after the ghosts; a twin that has any must
        take its ghosts from `ghost_specs`, or their truth misses that phase."""
        p = d.params
        sigma = float(p.get("screen_sigma_rad", 0.0))
        screen = None
        if sigma:
            key = () if "screen_seed" not in p else (_integer_key(float(p["screen_seed"]), "screen_seed"),)
            screen = PowerLaw(sigma, float(p["screen_fc_hz"]), float(p.get("screen_p", 2.5)), d.seed, SCREEN_STREAM,
                              key)  # fmt: skip
        return cls(int(p["prn"]), float(p["doppler_hz"]), float(p.get("doppler_rate_hzps", 0.0)), d.level_db_hz,
                   float(p.get("chip0", 0.0)), d.seed, bool(p.get("dataless", 0.0)),
                   float(p.get("code_offset_chips", 0.0)), screen, tuple(after))  # fmt: skip


def _integer_key(v: float, name: str) -> int:
    """A float param that carries an integer key exactly (0 <= v < 2^53, whole)."""
    if not (0 <= v < 2.0**53 and v == np.floor(v)):
        raise ValueError(f"{name} must be a whole number in [0, 2^53), got {v}")
    return int(v)


def after_ghosts(d: Disturbance) -> bool:
    """Whether a common-mode phase process acts after the ghosts are added (params `after_ghosts`)."""
    return d.kind in PHASE_KINDS and bool(d.params.get("after_ghosts", 0.0))


def ghost_specs(ds: Sequence[Disturbance]) -> list[GhostSpec]:
    """The ghosts of a twin's disturbance list, in order, each as the twin carries it: with every common-mode phase
    applied after the ghosts in its own phase, so that their truth includes it."""
    after = tuple(d for d in ds if after_ghosts(d))
    return [GhostSpec.of(d, after) for d in ds if d.kind == "ghost"]


def ghost_code_offset_chips(seed: int) -> float:
    """A ghost's code-phase offset for one realization, uniform on [0, 1023) chips: each realization's ghost then
    despreads the recording's thermal noise with its own code alignment. Independent draws can fall within a chip of
    each other, where the projections correlate as 1 - |delta|: for a set of realizations use
    `ghost_code_offsets_chips`."""
    return float(_rng(seed, CODE_STREAM).uniform(0.0, 1023.0))


def ghost_code_offsets_chips(seed: int, k: int, min_sep_chips: float = 2.0) -> FloatArray:
    """K code-phase offsets on [0, 1023) chips, one per realization, every two at least min_sep_chips (2 or more)
    apart around the code's 1023-chip circle. Two realizations' thermal projections then stay beyond a chip of each
    other, where they correlate at most as the C/A sidelobes (65/1023 for PRNs 31 and 32); within a chip they correlate
    as 1 - |delta|. The draw: K uniform points on a circle shortened by K min_sep_chips, sorted and spread by
    min_sep_chips each, rotated by a uniform draw and put in a random order; deterministic from the seed."""
    if not min_sep_chips >= 2.0:
        raise ValueError(f"the separation must be at least 2 chips, got {min_sep_chips}")
    if not 1 <= k <= 1023 // min_sep_chips:
        raise ValueError(f"{k} offsets {min_sep_chips} chips apart do not fit on 1023 chips")
    rng = _rng(seed, CODE_STREAM, 1)
    x = np.sort(rng.uniform(0.0, 1023.0 - k * min_sep_chips, k)) + min_sep_chips * np.arange(k)
    out = (x + rng.uniform(0.0, 1023.0)) % 1023.0
    return np.asarray(out[rng.permutation(k)], dtype=np.float64)


RESERVE_TRIES = 100_000  # candidates per reserve offset before the draw gives up (the circle is then nearly full)


def ghost_code_reserves_chips(seed: int, n: int, taken: Sequence[float], min_sep_chips: float = 2.0) -> FloatArray:
    """n further code-phase offsets for one ghost, beside the ones already drawn (`taken`, its
    ghost_code_offsets_chips): the reserve entries of `experiments.e4.code_reserves`. The separation rule is
    ghost_code_offsets_chips's, kept over the union: each reserve is at least min_sep_chips around the 1023-chip circle
    from every taken offset and from every reserve before it. The draw: uniform candidates on [0, 1023) from the seed,
    each kept, in draw order, only if it is that far from all; deterministic from the seed and `taken`.
    ghost_code_offsets_chips itself cannot give them, since a larger k redraws all of its points (they are spread on a
    circle shortened by k min_sep_chips)."""
    if not min_sep_chips >= 2.0:
        raise ValueError(f"the separation must be at least 2 chips, got {min_sep_chips}")
    have = [float(x) % 1023.0 for x in taken]
    if n < 0 or (len(have) + n) * min_sep_chips > 1023.0:
        raise ValueError(f"{n} reserves beside {len(have)} offsets, {min_sep_chips} chips apart, do not fit on 1023 "
                         f"chips")  # fmt: skip
    rng = _rng(seed, CODE_STREAM, 2)
    out: list[float] = []
    for _ in range(n * RESERVE_TRIES):
        if len(out) == n:
            break
        x = float(rng.uniform(0.0, 1023.0))
        d = np.abs(np.asarray(have) - x) % 1023.0
        if not have or float(np.min(np.minimum(d, 1023.0 - d))) >= min_sep_chips:
            have.append(x)
            out.append(x)
    if len(out) < n:
        raise ValueError(f"no room for {n} reserves {min_sep_chips} chips apart beside {len(taken)} offsets")
    return np.asarray(out, dtype=np.float64)


def disturbance_seed(root: int, config: int, realization: int, index: int) -> int:
    """The seed of disturbance `index` in realization `realization` of configuration `config`."""
    return int(np.random.SeedSequence([root, config, realization, index]).generate_state(1, dtype=np.uint64)[0])


def _rng(seed: int, *keys: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, *keys])))


def _envelope(t: FloatArray, onset_s: float, ramp_s: float) -> FloatArray:
    e = np.where(t >= onset_s, 1.0, 0.0)
    if ramp_s > 0:
        m = (t >= onset_s) & (t < onset_s + ramp_s)
        e[m] = 0.5 * (1 - np.cos(np.pi * (t[m] - onset_s) / ramp_s))
    return e


@lru_cache(maxsize=8)
def _slow_grid(seed: int, stream: int, fc_hz: float, p: float, key: tuple[int, ...] = ()) -> FloatArray:
    """One period of a slow process on the grid: unit variance, two-sided PSD proportional to (f_c^2 + f^2)^(-p/2), by
    circular FFT synthesis of white noise from (seed, stream). The gains are normalised on the discrete spectrum, so
    the variance is 1 in expectation exactly (for a corner well above 1/period and a spectrum negligible beyond the
    grid's Nyquist frequency, the PSD is the continuous one normalised over all f). Cached and read-only."""
    n = SLOW_GRID_N
    f = np.fft.rfftfreq(n, 1.0 / SLOW_GRID_HZ)
    w = (fc_hz**2 + f**2) ** (-p / 2)
    total = w[0] + w[-1] + 2.0 * np.sum(w[1:-1])  # all n bins of the two-sided spectrum (n even)
    white = _rng(seed, stream, *key).standard_normal(n)
    x = np.fft.irfft(np.fft.rfft(white) * np.sqrt(n * w / total), n)
    x.flags.writeable = False
    return x


def _slow_at(seed: int, stream: int, fc_hz: float, p: float, t: FloatArray, key: tuple[int, ...] = ()) -> FloatArray:
    """The unit slow process at times t (seconds from sample 0), linearly interpolated between its grid points."""
    x = _slow_grid(seed, stream, fc_hz, p, key)
    u = t * SLOW_GRID_HZ
    k = np.floor(u)
    w = u - k
    i = k.astype(np.int64) % SLOW_GRID_N
    return x[i] * (1.0 - w) + x[(i + 1) % SLOW_GRID_N] * w


@lru_cache(maxsize=32)
def _noise_taps(bw_hz: float, f_hz: float, fs_hz: float) -> ComplexArray:
    """Kaiser band-pass of width bw_hz centred at f_hz, transition 0.5 % of bw_hz, 60 dB; unit noise gain."""
    numtaps, beta = signal.kaiserord(60.0, 0.005 * bw_hz / (0.5 * fs_hz))
    numtaps |= 1
    if numtaps >= RNG_BLOCK:
        raise ValueError(f"a {bw_hz} Hz band at {fs_hz} Hz needs {numtaps} taps, more than one block")
    k = np.arange(numtaps) - (numtaps - 1) / 2
    h = np.sinc(bw_hz / fs_hz * k) * np.kaiser(numtaps, beta)  # windowed ideal low-pass, cut-off bw/2
    hc = h * np.exp(2j * np.pi * f_hz * k / fs_hz)
    return hc / np.sqrt(np.sum(np.abs(hc) ** 2))


@lru_cache(maxsize=8)
def _white(seed: int, block: int) -> ComplexArray:
    rng = _rng(seed, 0, block + 1)  # stream 0, offset so that the block before the first one has a key too
    w = (rng.standard_normal(RNG_BLOCK) + 1j * rng.standard_normal(RNG_BLOCK)) / np.sqrt(2)
    w.flags.writeable = False
    return w


@lru_cache(maxsize=32)
def _noise_fft(bw_hz: float, f_hz: float, fs_hz: float) -> tuple[ComplexArray, int, int]:
    """The taps' FFT at the overlap-save size for one block plus the filter history, the size and the tap count."""
    h = _noise_taps(bw_hz, f_hz, fs_hz)
    nfft = sp_fft.next_fast_len(RNG_BLOCK + h.size - 1)
    assert nfft is not None  # scipy returns None only for a non-positive target
    return np.asarray(sp_fft.fft(h, nfft), dtype=np.complex128), nfft, h.size


def _noise_block(d: Disturbance, b: int, fs: float) -> ComplexArray:
    """Overlap-save on the fixed grid: block b's white noise after the last L - 1 samples of block b - 1."""
    hf, nfft, taps = _noise_fft(float(d.params["bw_hz"]), float(d.params.get("f_hz", 0.0)), fs)
    x = np.concatenate([_white(d.seed, b - 1)[RNG_BLOCK - (taps - 1) :], _white(d.seed, b)])
    y = sp_fft.ifft(np.asarray(sp_fft.fft(x, nfft)) * hf)
    return np.asarray(y[taps - 1 : taps - 1 + RNG_BLOCK], dtype=np.complex128)


def _sweep_block(d: Disturbance, b: int, fs: float) -> ComplexArray:
    p = d.params
    span, period = float(p["span_hz"]), float(p["period_s"])
    rng = _rng(d.seed, 1)
    psi, offset = rng.uniform(0, 2 * np.pi), rng.uniform(0, period)
    if "offset_s" in p:  # fixed timing, drawn phase: the conditional oracle
        offset = float(p["offset_s"])
    return swept_cw(RNG_BLOCK, fs, float(p.get("f_hz", 0.0)) - span / 2, span, period, 1.0, psi, offset,
                    b * RNG_BLOCK, bool(p.get("triangle", 0.0)))  # fmt: skip


def _cw_block(d: Disturbance, b: int, fs: float) -> ComplexArray:
    psi = _rng(d.seed, 1).uniform(0, 2 * np.pi)
    return cw(RNG_BLOCK, fs, float(d.params["f_hz"]), 1.0, psi, b * RNG_BLOCK)


def _train(d: Disturbance) -> tuple[float, float]:
    """A pulse train's (prf_hz, duty), refused unless prf_hz > 0 and 0 < duty <= 1 (a missing one is refused too)."""
    p = d.params
    prf, duty = float(p.get("prf_hz", np.nan)), float(p.get("duty", np.nan))
    if not (prf > 0 and 0 < duty <= 1):
        raise ValueError(f"a pulse train needs prf_hz > 0 and 0 < duty <= 1, got {prf} and {duty}")
    return prf, duty


def gate_start_s(d: Disturbance) -> float:
    """A pulse train's start, seconds from sample 0: `offset_s`, or a draw on [0, 1 / prf_hz) from the seed (its own
    stream, PULSE_STREAM), for a valid train only (`_train`). The gate (`_gate`) keys its bursts on from it;
    experiments.e4.pulsed_cw_line_power reads it to place them in a ghost's code."""
    prf, _ = _train(d)
    p = d.params
    return float(p["offset_s"]) if "offset_s" in p else _rng(d.seed, PULSE_STREAM).uniform(0, 1 / prf)


def _gate(d: Disturbance, t: FloatArray) -> FloatArray:
    """On/off keying: 1 / sqrt(duty) for the first duty / prf of every 1 / prf seconds from the train's start, else 0;
    mean power 1 over whole periods. The start is `gate_start_s`."""
    prf, duty = _train(d)
    offset = gate_start_s(d)
    u = (t - offset) * prf
    return np.where(u - np.floor(u) < duty, 1.0 / np.sqrt(duty), 0.0)


def _pulsed_noise_block(d: Disturbance, b: int, fs: float) -> ComplexArray:
    """Bursts of the band-limited noise (`bw_hz`, `f_hz`), keyed on and off (`prf_hz`, `duty`): the noise runs on,
    and the gate cuts it, as a pulsed transmitter would."""
    return _noise_block(d, b, fs) * _gate(d, _times(b, fs))


def _pulsed_cw_block(d: Disturbance, b: int, fs: float) -> ComplexArray:
    """Bursts of the CW at `f_hz`, phase-continuous from burst to burst, keyed on and off (`prf_hz`, `duty`)."""
    return _cw_block(d, b, fs) * _gate(d, _times(b, fs))


def _slow_noise_block(d: Disturbance, b: int, fs: float) -> ComplexArray:
    """Band-limited noise (`bw_hz`, `f_hz`) times a slow log-normal envelope a(t) = exp(s x(t) - s^2), x the unit slow
    process with corner `env_fc_hz` and index `env_p` (2 by default, a Lorentzian, as s37's amplitude process) and
    s = `env_sd_db` ln(10) / 20: E[a^2] = 1, and 10 log10 a^2 has SD `env_sd_db`."""
    p = d.params
    s = float(p["env_sd_db"]) * np.log(10.0) / 20.0
    x = _slow_at(d.seed, ENVELOPE_STREAM, float(p["env_fc_hz"]), float(p.get("env_p", 2.0)), _times(b, fs))
    return _noise_block(d, b, fs) * np.exp(s * x - s * s)


def ghost_phase_rad(g: GhostSpec, sample_index: NDArray[np.int64], fs_hz: float) -> FloatArray:
    """theta_g at the given samples: 2 pi (f_D t + f_dot t^2 / 2) + psi_0, plus the screen phi_g and the common-mode
    phases after the ghosts when the ghost has them, in float64."""
    return _ghost_phase(g, sample_index / fs_hz)


def _ghost_phase(g: GhostSpec, t: FloatArray) -> FloatArray:
    psi0 = _rng(g.seed, 1).uniform(0, 2 * np.pi)
    theta = 2 * np.pi * (g.doppler_hz * t + 0.5 * g.doppler_rate_hzps * t**2) + psi0
    if g.screen is not None:
        theta = theta + g.screen.at(t)
    for d in g.after:
        theta = theta + _phase_at(d, t)
    return theta


def ghost_code_chips(g: GhostSpec, sample_index: NDArray[np.int64], fs_hz: float) -> FloatArray:
    """Code phase in chips: the code clock follows the carrier Doppler, d(chips)/dt = 1.023 MHz (1 + f_D / f_L1)."""
    return ghost_chips_at(g, sample_index / fs_hz)


def ghost_chips_at(g: GhostSpec, t: FloatArray) -> FloatArray:
    """`ghost_code_chips` at times t, seconds from sample 0 (not mod 1023)."""
    chip0 = g.chip0 + g.code_offset_chips  # exactly chip0 without an offset
    return chip0 + 1.023e6 * (t + (g.doppler_hz * t + 0.5 * g.doppler_rate_hzps * t**2) / carrier_hz("G", "1C"))


@lru_cache(maxsize=64)
def _code(prn: int) -> FloatArray:
    code = ca_code(prn)
    code.flags.writeable = False
    return code


@lru_cache(maxsize=8)
def _bit_block(seed: int, block: int) -> FloatArray:
    bits = np.where(_rng(seed, 2, block).random(_BIT_BLOCK) < 0.5, -1.0, 1.0)
    bits.flags.writeable = False
    return bits


def _ghost_bits(seed: int, bit_index: NDArray[np.int64]) -> FloatArray:
    """The data bits at the given bit indices, drawn in fixed blocks of bits (indices rise with the sample index)."""
    b0, b1 = int(bit_index.min()) // _BIT_BLOCK, int(bit_index.max()) // _BIT_BLOCK
    table = np.concatenate([_bit_block(seed, blk) for blk in range(b0, b1 + 1)])
    return table[bit_index - b0 * _BIT_BLOCK]


def ghost_modulation(g: GhostSpec, sample_index: NDArray[np.int64], fs_hz: float) -> ComplexArray:
    """The ghost's unit-amplitude signal at the given native samples: data bits x C/A code x carrier; a dataless ghost
    has no bits. The injector draws exactly this for `GhostSpec.of(d)`; the first-order B1 prediction despreads by it.
    With `after` it is the ghost as the twin holds it: the injector rotates the whole stream by those phases after
    adding the ghost, which this equals to rounding."""
    t = sample_index / fs_hz
    whole = np.floor(ghost_chips_at(g, t)).astype(np.int64)  # chips // 1, without float floor division's cost
    code = _code(g.prn)[whole % 1023]
    if g.dataless:
        return np.asarray(code * np.exp(1j * _ghost_phase(g, t)), dtype=np.complex128)
    bits = _ghost_bits(g.seed, whole // (1023 * 20))  # chips // 20460, as floor(x / n) = floor(floor(x) / n)
    return np.asarray(bits * code * np.exp(1j * _ghost_phase(g, t)), dtype=np.complex128)


def _ghost_block(d: Disturbance, b: int, fs: float) -> ComplexArray:
    return ghost_modulation(GhostSpec.of(d), np.arange(b * RNG_BLOCK, (b + 1) * RNG_BLOCK, dtype=np.int64), fs)


_BLOCKS: dict[str, Callable[[Disturbance, int, float], ComplexArray]] = {
    "noise": _noise_block,
    "cw": _cw_block,
    "swept_cw": _sweep_block,
    "chirp": _sweep_block,  # a PPD-like chirp is a fast sawtooth sweep
    "ghost": _ghost_block,
    "pulsed_noise": _pulsed_noise_block,
    "pulsed_cw": _pulsed_cw_block,
    "slow_noise": _slow_noise_block,
}


def _on_grid(n0: int, n: int, fn: Callable[[int], NDArray[np.generic]], dtype: type) -> NDArray[np.generic]:
    out = np.empty(n, dtype=dtype)
    if n == 0:
        return out
    for b in range(n0 // RNG_BLOCK, (n0 + n - 1) // RNG_BLOCK + 1):
        lo, hi = max(n0, b * RNG_BLOCK), min(n0 + n, (b + 1) * RNG_BLOCK)
        out[lo - n0 : hi - n0] = fn(b)[lo - b * RNG_BLOCK : hi - b * RNG_BLOCK]
    return out


def _times(b: int, fs: float) -> FloatArray:
    return np.arange(b * RNG_BLOCK, (b + 1) * RNG_BLOCK, dtype=np.int64) / fs


def unit_waveform(d: Disturbance, n0: int, n: int, fs_hz: float) -> ComplexArray:
    """Samples [n0, n0 + n) of the unit-power additive waveform, with its raised-cosine onset applied."""
    if d.kind not in _BLOCKS:
        raise ValueError(f"{d.kind!r} is not an additive disturbance (a phase process multiplies the stream)")
    make = _BLOCKS[d.kind]

    def block(b: int) -> ComplexArray:
        # the block's times rise, so its first and last decide where the envelope is constant (the same divisions
        # as `_times`); there the waveform is not drawn (before the onset) or not multiplied (past the ramp)
        if ((b + 1) * RNG_BLOCK - 1) / fs_hz < d.onset_s:
            return np.zeros(RNG_BLOCK, dtype=np.complex128)
        if b * RNG_BLOCK / fs_hz >= d.onset_s + d.ramp_s:
            return make(d, b, fs_hz)
        return make(d, b, fs_hz) * _envelope(_times(b, fs_hz), d.onset_s, d.ramp_s)

    return _on_grid(n0, n, block, np.complex128)  # type: ignore[return-value]


def render(d: Disturbance, n0: int, n: int, fs_hz: float, n0_per_hz: float) -> ComplexArray:
    """The injected component: the unit waveform times sqrt(10^(level/10) N0). A zero gain (the clean twin's
    interference) gives exact zeros without generating the waveform."""
    g = np.float64(gain(d.level_db_hz, n0_per_hz))
    if g == 0.0:
        return np.zeros(n, dtype=np.complex128)
    return g * unit_waveform(d, n0, n, fs_hz)


def tone_set(d: Disturbance) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Frequencies (log-spaced), amplitudes and random phases of a phase-tone process."""
    p = d.params
    k = int(p["n_tones"])
    freqs = np.geomspace(float(p["f_min_hz"]), float(p["f_max_hz"]), k)
    return freqs, np.full(k, float(p["a_rad"])), _rng(d.seed, 3).uniform(0, 2 * np.pi, k)


def _phase_at(d: Disturbance, t: FloatArray) -> FloatArray:
    """A common-mode phase at times t, in radians, with its onset: `phase`, the tones sum_k a_k sin(2 pi f_k t +
    psi_k); `phase_noise`, a power-law process (`sigma_rad`, `fc_hz`, index `alpha`: S proportional to f^-alpha above
    the corner, alpha 2 for a random walk and 3 for flicker-like phase). Elementwise in t."""
    if d.kind == "phase":
        freqs, amps, phases = tone_set(d)
        phi = np.zeros(t.size)
        for f, a, p in zip(freqs, amps, phases, strict=True):
            phi += a * np.sin(2 * np.pi * f * t + p)
    elif d.kind == "phase_noise":
        p = d.params
        proc = PowerLaw(float(p["sigma_rad"]), float(p["fc_hz"]), float(p["alpha"]), d.seed, PHASE_NOISE_STREAM)
        phi = proc.at(t) if proc.sigma else np.zeros(t.size)
    else:
        raise ValueError(f"{d.kind!r} is not a phase process")
    return phi * _envelope(t, d.onset_s, d.ramp_s)


def phase_process(d: Disturbance, n0: int, n: int, fs_hz: float) -> FloatArray:
    """Samples [n0, n0 + n) of a common-mode phase process (`_phase_at`), in radians."""
    if d.kind not in PHASE_KINDS:
        raise ValueError(f"{d.kind!r} is not a phase process")
    return _on_grid(n0, n, lambda b: _phase_at(d, _times(b, fs_hz)), np.float64)  # type: ignore[return-value]
