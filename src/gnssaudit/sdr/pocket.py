"""Pocket SDR's C library `libsdr` (T. Takasu, BSD-2) as an exploratory second receiver on E3's and E7's twins. It
decides nothing. `tools/pocketsdr/build.sh` builds libsdr at POCKETSDR_COMMIT with `tools/pocketsdr/harness.c`, which
tracks one forced GPS L1 C/A channel and writes one CSV row per 1 ms.

The twin (`experiments.twin.inject_twin`: interleaved little-endian int16 I then Q at 7.6725 MHz) cannot go to libsdr as
it is: libsdr truncates the samples per 1 ms code period to an integer (`sdr_ch.c`, ch->N = (int)(fs * ch->T)), and
7672.5 is not one. The twin is resampled to FS_POCKET_HZ = 10.23 MHz (`scipy.signal.resample_poly`, 4 / 3) in chunks of
about one second with real context on both sides, so the stream equals the resampling of the whole twin. libsdr's IF
buffer holds 4-bit I and Q (SDR_CPX8, levels -7..7), so the stream is quantised as libsdr's AGC does (`Agc`), written as
interleaved int8 I then Q, and piped to one harness process per ghost.

Conventions:
- Q sign: the twin holds I + jQ, so a tone at +f appears at +f (`inject.realif`). The harness packs each pair as
  SDR_CPX8(I, Q), without the Q negation of libsdr's INT8X2 format and of `sdr_read_data`; libsdr mixes by
  exp(-j 2 pi (fi + fd) t) with fi = 0, so a carrier at +f is tracked at fd = +f.
- Rows: see COLUMNS. A ghost (`PocketGhost`) has its code advance at 1.023 MHz (1 + f_D / f_L1), as the injector draws
  it (`inject.families.ghost_chips_at`).
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from numpy.typing import NDArray
from scipy import signal

from gnssaudit.inject.families import GhostSpec, ghost_chips_at
from gnssaudit.signals import carrier_hz

POCKETSDR_COMMIT = "23c91c732365a3668d303656de95a36e7604b58a"  # tomojitakasu/PocketSDR
BUILD_SCRIPT = "tools/pocketsdr/build.sh"
FS_POCKET_HZ = 10.23e6  # 10230 samples per 1 ms
AGC_LEVEL = 2.3  # libsdr's AGC target SD in levels (sdr_rcv.c, AGC_LEVEL)
MAX_LEVEL = 7  # libsdr's 4-bit IF buffer (SDR_CPX8): levels -7..7
CN0_INIT_DBHZ = 40.0  # the C/N0 the channel starts from (libsdr's start_track takes the acquisition's)
CHIP_RATE_HZ = 1.023e6
CODE_CHIPS = 1023.0
F_L1_HZ = carrier_hz("G", "1C")
CHUNK_S = 1.0  # seconds of twin per resampled chunk, and per AGC block, as libsdr's AGC updates each second
PAD = 96  # PAD x down input samples of context on each side of a chunk, far beyond resample_poly's half-length (10)
SAMPLE_FORMATS: dict[str, type[np.integer[Any]]] = {"ishort": np.int16, "ibyte": np.int8}  # interleaved I then Q
# One row per 1 ms window [t_s, t_s + 1 ms) of the 10.23 MHz stream, read after libsdr's update for that window.
# t_s is recording time (without a clock the twin's first sample is at 0). code_phase_chips is the replica's code phase
# at t_s, from libsdr's code offset coff (the delay from the window's first sample to the next code start):
# chips = -coff 1.023 MHz mod 1023. carrier_phase_cyc is libsdr's accumulated carrier phase `adr`, the NCO phase at t_s
# from the start, +integral of the Doppler (libsdr's own RINEX carrier phase is -adr). carrier_doppler_hz is the loop's
# Doppler after the update; prompt_i, prompt_q the window's prompt; cn0_dbhz and pli (cos 2 phi) libsdr's, updated every
# 0.5 s; state libsdr's channel state (3: tracking).
COLUMNS = ("t_s", "carrier_doppler_hz", "carrier_phase_cyc", "prompt_i", "prompt_q", "code_phase_chips", "cn0_dbhz",
           "pli", "state")  # fmt: skip
_DEFAULT_HARNESS = Path(__file__).resolve().parents[3] / ".cache" / "pocketsdr" / "bin" / "pocket_harness"
_CSV_TYPES = {"ms": pa.int64(), "sample": pa.int64(), "coff_s": pa.float64(), "doppler_hz": pa.float64(),
              "adr_cyc": pa.float64(), "prompt_i": pa.float64(), "prompt_q": pa.float64(), "cn0_dbhz": pa.float64(),
              "pli": pa.float64(), "state": pa.int8(), "lock": pa.int64()}  # fmt: skip
_SUMMARY = re.compile(r"^pocket_harness: rows=(\d+) clipped=(\d+) cpu_s=([0-9.]+)$", re.M)

ComplexArray = NDArray[np.complex128]


class HarnessMissing(FileNotFoundError):
    """The Pocket SDR harness has not been built."""


class TwinClock(Protocol):
    """What track_twin reads of the twin's clock (`truth.rxtime.TwinClock`, matched by its shape: `sdr` imports
    neither `truth` nor `uq`): its native rate, its decimation and each output sample's recording
    time."""

    @property
    def fs_native_hz(self) -> float: ...
    @property
    def decim(self) -> int: ...
    def file_time(self, stamps: NDArray[np.integer[Any]]) -> NDArray[np.float64]: ...


class GhostLike(Protocol):
    @property
    def prn(self) -> int: ...
    @property
    def doppler_hz(self) -> float: ...
    @property
    def doppler_rate_hzps(self) -> float: ...
    @property
    def code_phase_chips(self) -> float: ...
    @property
    def t0_s(self) -> float: ...


@dataclass(frozen=True)
class PocketGhost:
    prn: int
    doppler_hz: float  # carrier Doppler at t0_s
    doppler_rate_hzps: float
    code_phase_chips: float  # code phase at t0_s, chips
    t0_s: float  # recording time

    @classmethod
    def from_spec(cls, g: GhostSpec, t0_s: float) -> PocketGhost:
        """An injector ghost's state at recording time t0_s (its Doppler and code are drawn from t = 0)."""
        chips = float(np.mod(ghost_chips_at(g, np.array([t0_s]))[0], CODE_CHIPS))
        return cls(g.prn, g.doppler_hz + g.doppler_rate_hzps * t0_s, g.doppler_rate_hzps, chips, t0_s)

    def at(self, t_s: float) -> tuple[float, float]:
        """(Doppler in Hz, code phase in chips mod 1023) at recording time t_s."""
        dt = t_s - self.t0_s
        dop = self.doppler_hz + self.doppler_rate_hzps * dt
        cycles = self.doppler_hz * dt + 0.5 * self.doppler_rate_hzps * dt * dt
        return dop, (self.code_phase_chips + CHIP_RATE_HZ * (dt + cycles / F_L1_HZ)) % CODE_CHIPS


def coff_of(chips: float) -> float:
    """libsdr's code offset (s, in [0, 1 ms)) for a code phase in chips at the window's first sample: the delay to the
    next code start."""
    c = (-chips) % CODE_CHIPS
    return 0.0 if c >= CODE_CHIPS else c / CHIP_RATE_HZ


def chips_of(coff_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """The code phase in chips at the window's first sample, from libsdr's code offset."""
    return np.mod(-np.asarray(coff_s, dtype=np.float64) * CHIP_RATE_HZ, CODE_CHIPS)


def harness_path() -> Path:
    """$GNSSAUDIT_POCKETSDR_HARNESS, by default .cache/pocketsdr/bin/pocket_harness in the repository."""
    value = os.environ.get("GNSSAUDIT_POCKETSDR_HARNESS")
    return Path(value) if value else _DEFAULT_HARNESS


# ---------------------------------------------------------------------------------------- resampling and quantising
def resample_stream(read: Callable[[int, int], NDArray[Any]], n_in: int, start: int, stop: int, *, chunk: int,
                    up: int = 4, down: int = 3) -> Iterator[ComplexArray]:  # fmt: skip
    """`scipy.signal.resample_poly(x, up, down)` of the whole input x (n_in samples, zero outside them), from input
    sample `start` (a multiple of `down`) to `stop`, in chunks of about `chunk` input samples: output m of the stream
    sits at input position start + down m / up. `read(a, b)` returns input samples [a, b). Each chunk is resampled
    with PAD x down input samples of context on each side, so the chunks join seamlessly."""
    if start % down:
        raise ValueError(f"the stream must start on a multiple of {down} input samples, not {start}")
    step = max(down, chunk - chunk % down)
    for a in range(start, stop, step):
        b = min(a + step, stop)
        lo, hi = a - PAD * down, b + PAD * down
        x = np.zeros(hi - lo, dtype=np.complex128)
        s0, s1 = max(lo, 0), min(hi, n_in)
        if s1 > s0:
            x[s0 - lo : s1 - lo] = read(s0, s1)
        y = signal.resample_poly(x, up, down)
        m0 = PAD * up
        yield np.asarray(y[m0 : m0 + -(-(b - a) * up // down)], dtype=np.complex128)


class Agc:
    """libsdr's AGC with -SCALE=0 (`sdr_rcv.c`, update_scale and gen_LUT8): I and Q each mapped to floor((x - mean) /
    (SD / AGC_LEVEL) + 0.5), clipped to +-MAX_LEVEL. libsdr re-estimates the mean and SD every second from the second
    before; here each block takes the statistics of the block before it, and the first block its own (libsdr's first
    second runs at a fixed scale of 1 count per level, meaningless for an int16 twin)."""

    def __init__(self) -> None:
        self._prev: tuple[float, float, float, float] | None = None

    def quantise(self, x: ComplexArray) -> NDArray[np.int8]:
        """Interleaved int8 I then Q."""
        stats = (float(x.real.mean()), float(x.real.std()), float(x.imag.mean()), float(x.imag.std()))
        m_i, s_i, m_q, s_q = self._prev or stats
        self._prev = stats
        out = np.empty(2 * len(x), dtype=np.int8)
        for k, (v, m, s) in enumerate(((x.real, m_i, s_i), (x.imag, m_q, s_q))):
            scale = s / AGC_LEVEL if s > 0 else 1.0  # gen_LUT8: a scale <= 0 becomes 1
            out[k::2] = np.clip(np.floor((v - m) / scale + 0.5), -MAX_LEVEL, MAX_LEVEL)
        return out


def stream_start(fs_hz: float, start_s: float, clock: TwinClock | None, down: int = 3) -> tuple[int, float]:
    """(a0, t0): the twin's first streamed sample, on the resampler's grid of `down` samples at or before recording time
    start_s (0 when start_s is before the twin), and its recording time."""
    t_first = 0.0 if clock is None else float(clock.file_time(np.zeros(1, dtype=np.int64))[0])
    m = max(0, math.floor((start_s - t_first) * fs_hz))
    a0 = m - m % down
    return a0, t_first + a0 / fs_hz


# ---------------------------------------------------------------------------------------- the harness
def read_harness_csv(path: Path, *, t_start_s: float, fs_hz: float = FS_POCKET_HZ) -> pa.Table:
    """The harness's CSV as COLUMNS; its sample index counts from the stream's first sample, at t_start_s."""
    raw = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(column_types=_CSV_TYPES))
    sample = raw.column("sample").to_numpy()
    cols = {
        "t_s": pa.array(t_start_s + sample / fs_hz, pa.float64()),
        "carrier_doppler_hz": raw.column("doppler_hz"),
        "carrier_phase_cyc": raw.column("adr_cyc"),
        "prompt_i": raw.column("prompt_i"),
        "prompt_q": raw.column("prompt_q"),
        "code_phase_chips": pa.array(chips_of(raw.column("coff_s").to_numpy()), pa.float64()),
        "cn0_dbhz": raw.column("cn0_dbhz"),
        "pli": raw.column("pli"),
        "state": raw.column("state"),
    }
    return pa.table({c: cols[c] for c in COLUMNS})


def _harness_commit(harness: Path) -> str:
    out = subprocess.run([str(harness), "-V"], capture_output=True, text=True, check=True, timeout=30)
    return out.stdout.strip()


def _close_stdin(p: subprocess.Popen[bytes]) -> None:
    """Close a harness's stdin; a harness that has already exited is reported from its exit code and log."""
    if p.stdin is not None and not p.stdin.closed:
        with contextlib.suppress(BrokenPipeError):
            p.stdin.close()


def _twin_reader(path: Path, dtype: type[np.integer[Any]]) -> tuple[Callable[[int, int], ComplexArray], int]:
    mm = np.memmap(path, dtype=dtype, mode="r")

    def read(a: int, b: int) -> ComplexArray:
        iq = np.asarray(mm[2 * a : 2 * b], dtype=np.float64)
        return iq[0::2] + 1j * iq[1::2]

    return read, len(mm) // 2


def track_twin(
    twin_path: Path,
    *,
    fs_hz: float,
    sample_format: str,
    ghosts: Sequence[GhostLike],
    out_dir: Path,
    pll_bw_hz: float = 15.0,
    start_s: float = 0.0,
    clock: TwinClock | None = None,
) -> dict[str, Any]:
    """Track each ghost on the twin with libsdr, one harness process per ghost, from recording time start_s to the
    twin's end, each channel forced at the ghost's Doppler, rate and code phase at the stream's first sample, its PLL
    at pll_bw_hz and never dropped. Writes out_dir/pocket_ch<prn>.parquet (COLUMNS) and the harness's log per ghost.
    `clock` places the twin on recording time (without it the twin's first sample is at 0). Returns the paths,
    timings, settings and `error` (None, or what failed: a failed channel has no parquet file)."""
    if sample_format not in SAMPLE_FORMATS:
        raise ValueError(f"sample_format must be one of {sorted(SAMPLE_FORMATS)}, not {sample_format!r}")
    prns = [g.prn for g in ghosts]
    if len(set(prns)) != len(prns):
        raise ValueError(f"one ghost per PRN: {prns}")
    harness = harness_path()
    if not harness.is_file():
        raise HarnessMissing(f"{harness}: the Pocket SDR harness is not built; run {BUILD_SCRIPT}")
    ratio = Fraction(FS_POCKET_HZ) / Fraction(fs_hz)
    if ratio.numerator > 64 or ratio.denominator > 64:
        raise ValueError(f"fs_hz {fs_hz} is not a small rational fraction of {FS_POCKET_HZ}")
    if clock is not None and not math.isclose(clock.fs_native_hz / clock.decim, fs_hz, rel_tol=1e-12):
        raise ValueError(f"the clock's output rate {clock.fs_native_hz / clock.decim} is not fs_hz {fs_hz}")
    commit = _harness_commit(harness)
    if commit != POCKETSDR_COMMIT:
        raise RuntimeError(f"{harness} was built from Pocket SDR {commit}, not {POCKETSDR_COMMIT}; run {BUILD_SCRIPT}")
    t_wall = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    read, n_in = _twin_reader(Path(twin_path), SAMPLE_FORMATS[sample_format])
    a0, t0 = stream_start(fs_hz, start_s, clock, ratio.denominator)
    if a0 >= n_in:
        raise ValueError(f"start_s {start_s} is at or after the twin's end")
    procs: dict[int, tuple[subprocess.Popen[bytes], Path, Path, Any]] = {}
    settings: dict[int, dict[str, float]] = {}
    for g in ghosts:
        dop, chips = PocketGhost(g.prn, g.doppler_hz, g.doppler_rate_hzps, g.code_phase_chips, g.t0_s).at(t0)
        settings[g.prn] = {"doppler_hz": dop, "doppler_rate_hzps": g.doppler_rate_hzps, "code_phase_chips": chips}
        csv, log = out_dir / f"pocket_ch{g.prn}.csv", out_dir / f"pocket_ch{g.prn}.log"
        argv = [str(harness), "-fs", repr(FS_POCKET_HZ), "-prn", str(g.prn), "-dop", repr(dop),
                "-rate", repr(g.doppler_rate_hzps), "-coff", repr(coff_of(chips)), "-bpll", repr(pll_bw_hz),
                "-cn0", repr(CN0_INIT_DBHZ), "-o", str(csv), "-"]  # fmt: skip
        fh = log.open("wb")
        procs[g.prn] = (subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=fh, stderr=fh), csv, log, fh)
    errors: list[str] = []
    t_res = 0.0
    try:
        agc = Agc()
        chunk = round(CHUNK_S * fs_hz)
        stream = resample_stream(read, n_in, a0, n_in, chunk=chunk, up=ratio.numerator, down=ratio.denominator)
        while True:
            t1 = time.perf_counter()
            y = next(stream, None)
            if y is None:
                break
            data = agc.quantise(y).tobytes()
            t_res += time.perf_counter() - t1
            for prn, (p, *_rest) in procs.items():
                if p.stdin is not None and not p.stdin.closed:
                    try:
                        p.stdin.write(data)
                    except BrokenPipeError:
                        _close_stdin(p)
                        errors.append(f"PRN {prn}: the harness stopped reading")
    finally:
        for p, *_rest in procs.values():
            _close_stdin(p)
        for p, _csv, _log, fh in procs.values():
            p.wait()
            fh.close()
    files: dict[int, str] = {}
    logs: dict[int, str] = {}
    rows: dict[int, int] = {}
    cpu: dict[int, float] = {}
    for prn, (p, csv, log, _fh) in procs.items():
        logs[prn] = str(log)
        text = log.read_text(errors="replace")
        if p.returncode != 0:
            errors.append(f"PRN {prn}: the harness exited {p.returncode}: {text[-500:]}")
            continue
        summary = _SUMMARY.search(text)
        if summary is None or int(summary.group(2)):
            errors.append(f"PRN {prn}: no summary line, or clipped input, in {log}")
            continue
        tab = read_harness_csv(csv, t_start_s=t0)
        path = out_dir / f"pocket_ch{prn}.parquet"
        pq.write_table(tab, path, compression="zstd")
        csv.unlink()
        files[prn], rows[prn], cpu[prn] = str(path), tab.num_rows, float(summary.group(3))
    return {"files": files, "logs": logs, "rows": rows, "harness_cpu_s": cpu, "resample_quantise_s": t_res,
            "wall_s": time.perf_counter() - t_wall, "t_start_s": t0, "start_sample": a0, "fs_pocket_hz": FS_POCKET_HZ,
            "resample": [ratio.numerator, ratio.denominator], "pll_bw_hz": pll_bw_hz, "start": settings,
            "pocketsdr_commit": commit, "harness": str(harness), "error": "; ".join(errors) or None}  # fmt: skip
