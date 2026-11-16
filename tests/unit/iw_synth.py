"""Synthetic inputs for the production IW tests: block series built from given witness and discriminator series,
GNSS-SDR-layout tracking dumps built from `sim.correlator.track`, and E/P/L correlator noise.

Nothing here reads truth or a ghost spec: the tests build the signal, so they know it.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gnssaudit.io.schemas import TRACK_STREAM, build
from gnssaudit.sim.correlator import TrackingOutput
from gnssaudit.uq.prompts import BlockSeries

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

T = 1e-3
FS_HZ = 4.0e6
SPB = 4000  # samples per 1 ms record at FS_HZ
AMP = 4.0e4  # correlator amplitude, the order of GNSS-SDR's prompt_i


def series(
    m: FloatArray,
    d: FloatArray,
    *,
    channel: int = 0,
    t0: float = 0.0,
    bits: FloatArray | None = None,
    fields: Mapping[str, FloatArray] | None = None,
    prn: int | None = None,
) -> BlockSeries:
    """A block series whose wiped in-phase residual is m and whose Costas discriminator atan(Q/I) is d (rad):
    P = AMP (1 + m)(1 + j tan d), times the data bits if given."""
    k = m.size
    p = AMP * (1.0 + m) * (1.0 + 1j * np.tan(d))
    if bits is not None:
        p = p * bits
    rec = np.arange(k, dtype=np.int64)
    sc = np.rint((t0 + rec * T) * FS_HZ).astype(np.uint64)
    return BlockSeries(
        channel=channel,
        sys="G",
        prn=channel + 1 if prn is None else prn,
        signal="1C",
        sample_count=sc,
        t=sc.astype(np.float64) / FS_HZ,
        rec=rec,
        prompt=np.asarray(p, dtype=np.complex128),
        fields={} if fields is None else {n: np.asarray(v, dtype=np.float64) for n, v in fields.items()},
    )


def random_bits(rng: np.random.Generator, k: int, edge: int, n_bit: int = 20) -> FloatArray:
    """+-1 data bits of n_bit records whose first edge is at record `edge` (bit starts at rec = edge mod n_bit)."""
    b = np.repeat(np.where(rng.random(k // n_bit + 2) < 0.5, -1.0, 1.0), n_bit)
    return b[n_bit - edge % n_bit :][:k]


def thermal(rng: np.random.Generator, k: int, cn0_dbhz: float) -> tuple[FloatArray, FloatArray]:
    """In-phase and quadrature thermal residuals for A = 1 at a C/N0: each N(0, 1 / (2 C/N0 T))."""
    s = np.sqrt(0.5 / (10 ** (cn0_dbhz / 10) * T))
    return s * rng.standard_normal(k), s * rng.standard_normal(k)


def epl(rng: np.random.Generator, k: int, cn0_dbhz: float, spacing: float = 0.5) -> dict[str, ComplexArray]:
    """Early, prompt and late correlators at zero code error for A = 1 with the triangle's noise correlations:
    corr(P, E) = corr(P, L) = 1 - spacing, corr(E, L) = max(1 - 2 spacing, 0) (infinite front-end bandwidth)."""
    s = np.sqrt(0.5 / (10 ** (cn0_dbhz / 10) * T))
    r1, r2 = 1.0 - spacing, max(1.0 - 2.0 * spacing, 0.0)
    chol = np.linalg.cholesky(np.array([[1.0, r1, r2], [r1, 1.0, r1], [r2, r1, 1.0]]))
    zi = chol @ rng.standard_normal((3, k))
    zq = chol @ rng.standard_normal((3, k))
    noise = s * (zi + 1j * zq)
    return {"E": (1.0 - spacing) + noise[0], "P": 1.0 + noise[1], "L": (1.0 - spacing) + noise[2]}


def gnsssdr_code_err(early: ComplexArray, late: ComplexArray, spacing: float = 0.5) -> FloatArray:
    """GNSS-SDR's dll_nc_e_minus_l_normalized with slope 1 and y-intercept 1 (tracking_discriminators.cc:117-127):
    (1 - spc) (|E| - |L|) / (|E| + |L|), in chips."""
    e, lt = np.abs(early), np.abs(late)
    return np.asarray((1.0 - spacing) * (e - lt) / (e + lt), dtype=np.float64)


def dump_from_track(
    out: TrackingOutput,
    row: int,
    *,
    code_err: FloatArray | None = None,
    stamp0: int = 123_456,
    drop: tuple[int, ...] = (),
) -> pa.Table:
    """Channel `row` of a track() run laid out as GNSS-SDR v0.0.22 dumps it: dump row j carries the stamp at the end
    of block j - 1 (the start of block j), the prompt, the discriminator atan(Q/I) / 2 pi (cycles) and the code error
    of block j - 1, and the NCO phase at its stamp (acc = -2 pi phi). Row 0 carries a block from before the series
    (here zeros). `drop` removes dump rows, as a lost record would."""
    k = out.phi.shape[1]
    prompt = out.prompt[row] * AMP
    ce = np.zeros(k) if code_err is None else code_err

    def lagged(x: NDArray[np.generic], fill: object) -> NDArray[np.generic]:
        return np.r_[np.array([fill], dtype=x.dtype), x]

    stamps = stamp0 + SPB * np.arange(k + 1, dtype=np.uint64)
    phi_next = np.r_[out.phi[row], out.phi[row, -1] + T * out.freq_hz[row, -1]]
    cols: dict[str, object] = {name: None for name in TRACK_STREAM.names}
    p = lagged(prompt, 0.0 + 0.0j)
    cols |= {
        "run_id": ["synthetic"] * (k + 1),
        "channel": np.full(k + 1, 3),
        "sys": ["G"] * (k + 1),
        "prn": np.full(k + 1, 31),
        "signal": ["1C"] * (k + 1),
        "k": np.arange(k + 1),
        "sample_count": stamps,
        "t_rx_s": stamps.astype(np.float64) / FS_HZ,
        "abs_e": np.abs(p) * 0.5,
        "abs_p": np.abs(p),
        "abs_l": np.abs(p) * 0.5,
        "prompt_i": p.real,
        "prompt_q": p.imag,
        "acc_phase_rad": -2 * np.pi * phi_next,
        "carr_err": lagged(out.d[row], 0.0),
        "code_err_chips": lagged(np.asarray(ce, dtype=np.float64), 0.0),
        "cn0_dbhz": lagged(np.nan_to_num(out.cn0_dbhz[row], nan=0.0), 0.0),
        "lock_test": lagged(out.lock[row], 0.0),
        "t_int_s": np.full(k + 1, T),
    }
    table = build(TRACK_STREAM, cols, k + 1)
    if drop:
        keep = np.setdiff1d(np.arange(k + 1), np.asarray(drop))
        table = table.take(pa.array(keep))
    return table
