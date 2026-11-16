"""Prompt correlators for the in-phase witness: dump alignment, the input of `uq.iw.iw_windows_multi`, and data
wipe-off, its step 1. Nothing here reads truth or a ghost spec: bit edges come from the prompts' own signs.

Alignment. GNSS-SDR v0.0.22 stamps a tracking dump record with the sample count at the end of the integration it has
just correlated: row j carries block j - 1's correlators (abs E/P/L, prompt I/Q), discriminator atan(Q/I) / 2 pi
(`carr_err`, cycles), code error, loop-filter outputs and C/N0 and lock statistics, while its stamp and accumulated
phase (the NCO phase after the update) belong to the start of block j. `block_series` moves every per-block field
(PER_BLOCK_FIELDS) by one row, so block k carries its own; `record_prompts` does the same for the prompt alone.

Wipe-off. `wipe_bits` multiplies each prompt by the sign of its 20 ms decision, the sum of the in-phase prompts over
the bit. The bit edge is the phase (record index mod 20) where the per-record signs flip most often; two significant
phases make it ambiguous. No significant phase means no data (a dataless ghost, or a pilot) only if data would have
shown one (`data_edge_z` at least 2 z_edge); otherwise the edge is not established. A decision's health is P(wrong |
its sum S) = 1 / (1 + exp(2 mu |S| / sigma^2)), mu, sigma^2 the wiped prompts' per-record amplitude and noise variance.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from scipy import special

ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

N_BIT = 20  # C/A: 50 bit/s data, 20 records of T = 1 ms per bit
Z_EDGE = 5.0  # an edge phase must stand this many Poisson SDs above the other phases' mean flip count
# the fields computed from a block's correlation, or updated from it, which GNSS-SDR dumps with the next block's stamp
PER_BLOCK_FIELDS = (
    "abs_ve", "abs_e", "abs_p", "abs_l", "abs_vl", "prompt_i", "prompt_q", "carr_err", "carr_err_filt",
    "code_err_chips", "code_err_filt", "cn0_dbhz", "lock_test",
)  # fmt: skip
STEP_TOL = 0.5  # a block is kept only if the next row's stamp is 1 +- STEP_TOL records later


def record_prompts(prompt_i: Any, prompt_q: Any) -> ComplexArray:
    """Record k's prompt P = sum x conj(replica) over [stamp_k, stamp_k+1): GNSS-SDR dumps it with record k+1 (read off
    E2-A: aligned so, the thermal x interference prediction removes most of B1's residual; one record either way, or
    conjugated, it adds variance). The last record's is not dumped: NaN."""
    p = np.asarray(prompt_i, dtype=np.float64) + 1j * np.asarray(prompt_q, dtype=np.float64)
    return np.r_[p[1:], np.nan + 1j * np.nan]


def normalised_prompts(prompts: ComplexArray, on: Any) -> tuple[ComplexArray, float]:
    """(P~, A^): the prompts with the data bit wiped by the sign of their in-phase part, over A^, the mean in-phase
    amplitude on the records `on`: P~ = e^(j dphi) (1 + w~), the ghost at 1 and the thermal noise the twins share."""
    sg = np.where(prompts.real < 0, -1.0, 1.0)
    a_hat = float(np.mean((prompts.real * sg)[on]))
    return prompts * sg / a_hat, a_hat


# ------------------------------------------------------------------------------------------------ alignment
@dataclass(frozen=True, eq=False)
class BlockSeries:
    """One channel's tracking blocks, each with its own per-block fields (module docstring)."""

    channel: int
    sys: str
    prn: int
    signal: str
    sample_count: NDArray[np.uint64]  # the stamp at the start of each block
    t: FloatArray  # its time in s: t_rx_s of the stamp's row, or sample_count / fs_hz
    rec: IntArray  # record index from the table's first row, counting lost records
    prompt: ComplexArray  # the block's prompt I + jQ
    fields: Mapping[str, FloatArray]  # every other per-block field the table holds, by column name

    def field(self, name: str) -> FloatArray | None:
        return self.fields.get(name)


def _identity(table: pa.Table, name: str, given: Any) -> Any:
    if given is not None:
        return given
    if name not in table.column_names:
        raise ValueError(f"the table has no {name} column: give {name}")
    values = table.column(name).unique().to_pylist()
    if len(values) != 1:
        raise ValueError(f"one channel per block series, but {name} takes the values {values}")
    return values[0]


def block_series(
    track: pa.Table,
    *,
    fs_hz: float | None = None,
    channel: int | None = None,
    sys: str | None = None,
    prn: int | None = None,
    signal: str | None = None,
) -> BlockSeries:
    """One channel's dump (a `track_stream` table, or any table with sample_count, prompt_i and prompt_q) as blocks.
    Block k starts at row k's stamp and takes every per-block field from row k+1 (module docstring), so the last row
    starts no block, and a block whose next row is not one record later (a lost record) is dropped rather than paired
    with another block's fields. Times are t_rx_s when the table has it, else sample_count / fs_hz; the channel's
    identity comes from its columns unless given."""
    names = set(track.column_names)
    for need in ("sample_count", "prompt_i", "prompt_q"):
        if need not in names:
            raise ValueError(f"block_series needs the {need} column")
    sc = np.asarray(track.column("sample_count").to_numpy(), dtype=np.uint64)
    if "t_rx_s" in names:
        t_row = np.asarray(track.column("t_rx_s").to_numpy(), dtype=np.float64)
    elif fs_hz is None:
        raise ValueError("the table has no t_rx_s column: give fs_hz")
    else:
        t_row = sc.astype(np.float64) / fs_hz
    ident = {
        "channel": int(_identity(track, "channel", channel)),
        "sys": str(_identity(track, "sys", sys)),
        "prn": int(_identity(track, "prn", prn)),
        "signal": str(_identity(track, "signal", signal)),
    }
    step = np.diff(sc.astype(np.int64))
    if np.any(step <= 0):
        raise ValueError("sample_count must increase from row to row")
    if step.size == 0:
        empty = np.zeros(0)
        return BlockSeries(**ident, sample_count=sc[:0], t=empty, rec=np.zeros(0, dtype=np.int64),
                           prompt=empty.astype(np.complex128), fields={})  # fmt: skip
    nominal = float(np.median(step))
    rec_row = np.r_[0, np.cumsum(np.rint(step / nominal).astype(np.int64))]
    idx = np.flatnonzero(np.abs(step / nominal - 1.0) <= STEP_TOL)  # block k: stamp at row k, fields at row k+1

    def column(name: str) -> FloatArray:
        return np.asarray(track.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)[idx + 1]

    fields = {n: column(n) for n in PER_BLOCK_FIELDS if n in names and n not in ("prompt_i", "prompt_q")
              and track.column(n).null_count < track.num_rows}  # fmt: skip
    return BlockSeries(
        **ident,
        sample_count=sc[idx],
        t=t_row[idx],
        rec=rec_row[idx],
        prompt=column("prompt_i") + 1j * column("prompt_q"),
        fields=fields,
    )


# ------------------------------------------------------------------------------------------------ wipe-off
@dataclass(frozen=True, eq=False)
class BitWipe:
    prompt: ComplexArray  # P times its decision's sign
    sign: FloatArray  # the decision sign per record
    edge: int | None  # the bit-start phase (rec mod n_bit), None when no phase shows transitions
    ambiguous: bool  # a second phase shows transitions too: bit sync is not established
    established: bool  # an edge was found, or data would have shown one (no transitions means no data)
    p_error: FloatArray  # per record: the posterior probability that its decision is wrong
    group: IntArray  # the decision group of each record


def data_edge_z(i_fit: FloatArray, n_pairs: int, n_bit: int = N_BIT) -> float:
    """The z the edge phase would reach if the signal carried data, from the fit records' in-phase prompts and their
    number of consecutive pairs. M2M4 (bits do not change I^2): mu^2 = sqrt((3 M2^2 - M4) / 2), sigma^2 = M2 - mu^2;
    a record's sign is wrong with p = Phi(-mu / sigma), so a phase without an edge flips at q = 2 p (1 - p) per pair
    and the edge phase at 1/2 (bits differ half the time): with nb = n_pairs / n_bit pairs per phase,
    z = nb (1/2 - q) / sqrt(nb q + 1). Zero without fit records or without a signal."""
    if n_pairs == 0 or i_fit.size == 0:
        return 0.0
    m2, m4 = float(np.mean(i_fit**2)), float(np.mean(i_fit**4))
    a2 = np.sqrt(max(3 * m2**2 - m4, 0.0) / 2)
    s2 = m2 - a2
    if a2 <= 0 or s2 <= 0:
        return 0.0 if a2 <= 0 else float("inf")
    p = float(special.ndtr(-np.sqrt(a2 / s2)))
    q = 2 * p * (1 - p)
    nb = n_pairs / n_bit
    return float(nb * (0.5 - q) / np.sqrt(nb * q + 1.0))


def _edge(counts: IntArray, z_edge: float, z_data: float) -> tuple[int | None, bool, bool]:
    """(edge, ambiguous, established) from the per-phase flip counts and the z data would reach (`data_edge_z`)."""
    if counts.sum() > 0:
        order = np.argsort(counts, kind="stable")[::-1]
        mu = float(np.mean(counts[order[2:]]))
        z1, z2 = ((counts[order[i]] - mu) / np.sqrt(mu + 1.0) for i in (0, 1))
        if z1 >= z_edge:
            return int(order[0]), bool(z2 >= z_edge), True
    # no phase stands out: no data, if data would have shown (2 z_edge expected); else the edge is not established
    return None, False, bool(z_data >= 2.0 * z_edge)


def wipe_bits(
    prompt: ComplexArray,
    rec: IntArray,
    *,
    fit: NDArray[np.bool_] | None = None,
    cuts: NDArray[np.bool_] | None = None,
    n_bit: int = N_BIT,
    z_edge: float = Z_EDGE,
) -> BitWipe:
    """Wipe 50 bit/s data with 20 ms integrated decisions (module docstring).

    `rec` is each prompt's record index (BlockSeries.rec); a decision never spans a lost record. `fit` selects the
    records the edge is estimated from (default all; the causal estimator uses only records before its first target).
    `cuts` marks records that start a new decision group, as at a causal window boundary: no decision then uses a
    record beyond the cut, and the health's amplitude and noise are estimated within each cut segment."""
    p = np.asarray(prompt, dtype=np.complex128)
    rec = np.asarray(rec, dtype=np.int64)
    if p.ndim != 1 or p.shape != rec.shape:
        raise ValueError(f"prompt {p.shape} and rec {rec.shape} must be 1-D and of one length")
    k = p.size
    fit_m = np.ones(k, dtype=bool) if fit is None else np.asarray(fit, dtype=bool)
    cut_m = np.zeros(k, dtype=bool) if cuts is None else np.asarray(cuts, dtype=bool)
    if fit_m.shape != p.shape or cut_m.shape != p.shape:
        raise ValueError("fit and cuts must have one entry per prompt")
    if k == 0:
        z = np.zeros(0)
        return BitWipe(p, z, None, False, False, z, np.zeros(0, dtype=np.int64))
    s = np.where(p.real < 0, -1.0, 1.0)
    step1 = np.r_[False, np.diff(rec) == 1]
    flip = step1 & np.r_[False, s[1:] != s[:-1]] & fit_m & np.r_[False, fit_m[:-1]]
    counts = np.bincount(np.mod(rec[flip], n_bit), minlength=n_bit)
    pairs = step1 & fit_m & np.r_[False, fit_m[:-1]]
    edge, ambiguous, established = _edge(counts, z_edge, data_edge_z(p.real[fit_m], int(pairs.sum()), n_bit))
    bit = np.floor_divide(rec - (0 if edge is None else edge), n_bit)
    new = np.r_[True, (bit[1:] != bit[:-1]) | ~step1[1:]] | cut_m
    group = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    n_g = np.diff(np.r_[starts, k])
    sums = np.add.reduceat(p.real, starts)
    sign_g = np.where(sums < 0, -1.0, 1.0)
    sign = sign_g[group]
    wiped = p * sign
    # health, per cut segment: mu from the wiped in-phase prompts, sigma^2 pooled within the decision groups
    seg_new = np.r_[True, cut_m[1:]]
    seg = np.cumsum(seg_new) - 1
    seg_g = seg[starts]
    iw = wiped.real
    dev2 = (iw - (sums * sign_g / n_g)[group]) ** 2
    n_seg = int(seg[-1]) + 1
    mu = np.bincount(seg, iw, minlength=n_seg) / np.bincount(seg, minlength=n_seg)
    dof = np.bincount(seg_g, n_g - 1, minlength=n_seg)
    with np.errstate(invalid="ignore", divide="ignore"):
        s2 = np.bincount(seg, dev2, minlength=n_seg) / dof
        llr = 2.0 * mu[seg_g] * np.abs(sums) / s2[seg_g]
    p_err_g = np.where(np.isfinite(llr), special.expit(-llr), 0.5)
    return BitWipe(prompt=wiped, sign=sign, edge=edge, ambiguous=ambiguous, established=established,
                   p_error=p_err_g[group], group=group)  # fmt: skip
