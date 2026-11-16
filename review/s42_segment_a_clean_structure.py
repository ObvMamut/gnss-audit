"""S42: segment A's clean structure, from E2 run 3's segment A clean twins.

Exploratory, for the E4-cal and E5-cal rules (E5's coherence band, Lambda's null, the common-mode step); it decides
nothing. Segment B stays held out: every unit path goes through s38's `segment_a_file`, `load_unit` refuses any unit not
named "A-clean-...", and only the files in PINS are read, each at its pinned SHA-256.
  1. The common phase shared by the real satellites, by the two ghosts and between them, on the low coherence band
     (4-15 Hz at W = 2 s) and the Lambda band (15.5-50 Hz), in multiples r45 of the thermal input-phase PSD at 45 dB-Hz.
     Real satellites carry the front end's oscillator phase; ghosts, synthesised on the sample clock, should not.
  2. The common amplitude the real satellites share and the ghosts lack: its RMS in m = I_wiped / A^ - 1, its spectrum
     and coherence, and what IW's leave-one-out common-mode step removes on each channel.
  3. Lambda's clean null per channel against C/N0, beside the simulated curve TASK4_NULL_CURVE.
Each channel's blocks go onto one grid of T-cells in 2 s windows (`on_grid`); spectra are multitaper (NW = 4, 7 DPSS
tapers, as Lambda and the coherence use), and a process common to two channels shows in Re of their cross-spectrum. The
five clean twins are one recording interval, not independent replicates; A-clean-A, E4's main front end, is the primary
unit. It reads run 3 (9650dc00e766) read-only and writes review/results/s42_segment_a_clean_structure.json.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gnssaudit.experiments.e2 import SETTLE_S
from gnssaudit.uq import circularity as circ
from gnssaudit.uq.baselines import Flag
from gnssaudit.uq.iw import EDGE_EPS_S, IWConfig, iw_windows_multi
from gnssaudit.uq.loop import CarrierLoop
from gnssaudit.uq.prompts import BlockSeries, block_series, wipe_bits
from review._common import RESULTS, save
from review._common import _jsonable as jsonable
from review.s30_k_rule_null import SourceRefused
from review.s34_front_end_acceptance import RUN3_DIR, RUN3_ID, RUN3_SUMMARY_SHA256
from review.s38_e4_design_inputs import pinned_bytes, segment_a_file

__all__ = ["RESULTS", "RUN3_DIR", "jsonable"]

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
Pairs = Sequence[tuple[int, int]]
BandName = Literal["low", "lambda"]

T_S = 1e-3
W_S = 2.0
NW = circ.NW_DEFAULT
# The circularity simulations behind uq/circularity.py's verdict, quoted here (their script is not available)
TH45 = 1.0 / (2.0 * 10**4.5)  # two-sided thermal input-phase PSD at 45 dB-Hz, rad^2/Hz (the simulations' "thermal")
# Simulated clean-null mean of Lambda against C/N0, Costas at the default loop: (C/N0 dB-Hz, sigma_n^2 = 1 / (2 C/N0 T),
# mean); 760 windows per level, SE 0.006 each
TASK4_NULL_CURVE = ((45.0, 0.0158, 0.018), (40.0, 0.0500, 0.062), (37.0, 0.0998, 0.118), (35.0, 0.1581, 0.171))
TASK4_NULL_SE = 0.006
# The simulations' exposure table (in-band per-satellite excess, flat 15-60 Hz at 3x thermal, with a common f^-3 clock):
# clock r -> mean low-band coh_d and the share of windows read as COMMON_PHASE
TASK4_EXPOSURE = {"0.1": {"low_band_coh_d": 0.20, "share_common": 0.00},
                  "1": {"low_band_coh_d": 0.44, "share_common": 0.11},
                  "10": {"low_band_coh_d": 0.80, "share_common": 1.00}}  # fmt: skip
UNITS = ("A-clean-A", "A-clean-A2", "A-clean-B1", "A-clean-B10", "A-clean-B100")
PRIMARY = "A-clean-A"
UNIT_ROLE = {
    "A-clean-A": "mode A clean twin: E4's main front end (no AGC, no requantiser)",
    "A-clean-A2": "mode A, A-clean-A's G-null twin: the same IF bytes (output_sha256), tracked again",
    "A-clean-B1": "mode B clean twin, AGC tau 1 ms, requantised",
    "A-clean-B10": "mode B clean twin, AGC tau 10 ms, requantised",
    "A-clean-B100": "mode B clean twin, AGC tau 100 ms, requantised",
}
AMP_BANDS = ((0.5, 3.5), (4.0, 15.0), (15.5, 50.0), (50.5, 150.0), (150.5, 300.0), (300.5, 500.0))
PER_BIN_HZ = (4.0, 120.0)
NULL_N = (2, 5, 6, 7, 8)
NULL_WINDOWS = 2000
NULL_SEED = 20261104
OTHER_W_S = (1.0, 5.0)  # E4's other candidate window lengths: their low bands only
OTHER_NULL_N = (5, 6)
OTHER_NULL_WINDOWS = 1000
SHIFT_FRACTION = 0.5  # the data's own null pairs each window with the window half the span later
TRACK_COLUMNS = ("channel", "sys", "prn", "signal", "sample_count", "t_rx_s", "prompt_i", "prompt_q", "cn0_dbhz",
                 "lock_test")  # fmt: skip

# Every file read, relative to the run directory, with its SHA-256 (each unit file's equals its done.json record).
PINS: dict[str, str] = {
    "summary.json": "f38389b07f8c025114d980d4c0cef1952f6f102b2f5d493e1eb19f717be2a88b",
    "manifest.json": "da1808ad5c142345fb18aa90834a9d8e214028609761c2d473cc3d292ed3212a",
    "units/A-clean-A/done.json": "0f59e132947745422e5e37d088f92726d84d9d42e8f3a04cfb93732f4a858288",
    "units/A-clean-A/unit.json": "90976828870654c653b0d96eafbc0f6165ebd08e698f032080be8e894de49cb2",
    "units/A-clean-A/track_ch0.parquet": "04a18db7e6fa4e47f9145e25afe59d9edcaecfba9948988a236ed34885aba5e8",
    "units/A-clean-A/track_ch1.parquet": "fc977e2d16357f71f53f3e9328c68baa1fe801864e45e8652173fea4e3acbf52",
    "units/A-clean-A/track_ch2.parquet": "6195291233f751e43b9bf7e734c5d516c50a61981cc065e7cbb603bef4706fed",
    "units/A-clean-A/track_ch4.parquet": "36516e286a3fbd64ae5a0cb1b3de2409515d1330734dd4fe1d2656358ed0b165",
    "units/A-clean-A/track_ch5.parquet": "13bddf8c86cf802241c155586a395667ecbe383d09e157ef931d12f2feeb221d",
    "units/A-clean-A/track_ch6.parquet": "8ab1a3395526b7c14b4d4f74ab0fc82080bf41c0a14638a03a30e2bf2df1bcd3",
    "units/A-clean-A/track_ch7.parquet": "2e47b229d241f3321bb97206ee273a02aea076fe79b984856e651b31712868e7",
    "units/A-clean-A/track_ch8.parquet": "29db7ab3aca9b635d5778516c509cbd5f5d4a9799ac414c9fdd389ee51806fb3",
    "units/A-clean-A2/done.json": "3532235dae02245f404a529f0be3531e812f2731fe2f532cd0293de627a51b68",
    "units/A-clean-A2/unit.json": "430d61cab756dfecd9613643e7583388f925b3ce4d835ce8534b78b7b36f2413",
    "units/A-clean-A2/track_ch0.parquet": "eb7a56e0ce838121cbc9914753ee9efbef003fc194e8b9137fc9196f670abfcc",
    "units/A-clean-A2/track_ch1.parquet": "032bef303173438e354d648ce39c216efee9dfa5189d46d632b733812d728533",
    "units/A-clean-A2/track_ch2.parquet": "5afd3f5fa4a6c9a437aa40c6f132f24ef53932289331be645f610ed79ece2406",
    "units/A-clean-A2/track_ch4.parquet": "7b253d67a5941d41c700edc209790b3eb8339dd0fe59ee08782fdb428fa85b07",
    "units/A-clean-A2/track_ch5.parquet": "3c404a6baba6ce3c57135cb5765cc3983fb2d3bad10000a5a45ab0c0b4403568",
    "units/A-clean-A2/track_ch6.parquet": "e16a65074745f5488480bff906b458e6eb494713657531985ad0aca8ae3d818e",
    "units/A-clean-A2/track_ch7.parquet": "5c2b6821b5fa50e233b0654c2820b633b6f90119f1e24545c0996789031aef3b",
    "units/A-clean-A2/track_ch8.parquet": "e735cc898818c10a4ff286514ba86a5d037db0f8148d8604f8c05cf4482a1e60",
    "units/A-clean-B1/done.json": "669bfa4dc228b8d414e233df4d93af20a0143c7d80faac839d747e8aa2269263",
    "units/A-clean-B1/unit.json": "5931500bf363a192719c28f816a6bbb418363723d268069137d64de50b8a1691",
    "units/A-clean-B1/track_ch0.parquet": "73df0b662fd8205129cc1ab2b5a1fad11567201bd8a544d930271ab42538a19e",
    "units/A-clean-B1/track_ch1.parquet": "559b37d3c5b228f496336b4e47ad533f414aaef4c8712628832c7ed7122cd0ed",
    "units/A-clean-B1/track_ch2.parquet": "d749333c38c07e85239aaa087db03aa6a0edf253edd1141e87cef694a8ed7fe7",
    "units/A-clean-B1/track_ch4.parquet": "1df805d50300e85da16d7aa53cae68c2511e588e3f9b0825797547db80960a02",
    "units/A-clean-B1/track_ch5.parquet": "ae1dbc64d1fd1efe1333e9ad438c5321772ae59a9e17b9db563be3e3441659b4",
    "units/A-clean-B1/track_ch6.parquet": "f0c2407fbae1474a08024dc363cb2fdc0a89c97560b43b7125ee5783d750fdb9",
    "units/A-clean-B1/track_ch7.parquet": "8ee391f3de883b9de68f13a6f812cbe1321de0fc2715e161eeb1c808b2ba1801",
    "units/A-clean-B1/track_ch8.parquet": "6d6a8b36c6323db133e870dcf77b505d1115992af6810fc4ae06a77ed28648f6",
    "units/A-clean-B10/done.json": "0b0f9fee5b163b212a560360bc546ba00c5c8db6b32c5d9fdf971a16d910eeb2",
    "units/A-clean-B10/unit.json": "a905270bb7ed836df3e8e315934769982c1bf119c1ffe73012cc21df5ed51d25",
    "units/A-clean-B10/track_ch0.parquet": "2b5cf501e011e25a87d7d102eb025fdd71697703d3eff5e0e4faaf09b93361f0",
    "units/A-clean-B10/track_ch1.parquet": "88e4372bb2f06109a028d72f6084faa24a97d14452012eb3d0839c66cd490b08",
    "units/A-clean-B10/track_ch2.parquet": "b883ed6f3cf97d7e68bc7e70105279949b9ca1be838df268ab483e063b581a42",
    "units/A-clean-B10/track_ch4.parquet": "138e5fef9d036ce9b13e7c22c99bd82a3f46291580a19113241622529efebca9",
    "units/A-clean-B10/track_ch5.parquet": "4a09b22a65541e36fa077f3d96ac0c3ce64a9db85e0ab420cee46aad2f19a876",
    "units/A-clean-B10/track_ch6.parquet": "540322357e6beef88a54fd51f2b021e7724b45f673a6b38deffca6427dd3eef6",
    "units/A-clean-B10/track_ch7.parquet": "20b0f80040dd7dfdb8db6acc9fa6e692e344f60b1c682dc70b279da158b4692f",
    "units/A-clean-B10/track_ch8.parquet": "0201f6b3f247d04480f262a005b59538aa7791268a9d9a899b2b8144869e698c",
    "units/A-clean-B100/done.json": "aa6d786c7aa3679e45ab5b1164c1e6710f0ba58b547c5c247f2a959fa4fc93a2",
    "units/A-clean-B100/unit.json": "ddbe0c43fe1d616746f26d34091da76e9f6175ecef88f547d052ea82d01db98f",
    "units/A-clean-B100/track_ch0.parquet": "390a0141993bb0cb540bb08f7c918c532cf8708abf722ba35e299947d81b8b7b",
    "units/A-clean-B100/track_ch1.parquet": "3cb777b827f3f0e5fc75bee77ecc389256ec5999ab82f8b9a3ef085b33f9adc5",
    "units/A-clean-B100/track_ch4.parquet": "6fae8f6e52cc5f6ce20a6a785f3531e439354276fd2dc8d35ae04a7511c75907",
    "units/A-clean-B100/track_ch5.parquet": "815e5204ddaeff5dbd7699f4f172365eb062427ce60cd91dd333471c34e537f2",
    "units/A-clean-B100/track_ch6.parquet": "8ab8281bbdbe741fb47f841038ab69b53c761bcb569d4ddca0dc3ad0adf794dd",
    "units/A-clean-B100/track_ch7.parquet": "f4e8ba3f8112562429c54924b399e3d5e5491fef55105ff3bd1ceee31b08721a",
    "units/A-clean-B100/track_ch8.parquet": "c672ca8088355f1234e55416c6db58a315d7aae4dd578c05ef7d66fe1c1b26ed",
}
assert PINS["summary.json"] == RUN3_SUMMARY_SHA256
_TRACK = re.compile(r"track_ch(\d+)\.parquet")


# ------------------------------------------------------------------------------------------------ the held-out guard
def read_pinned(run_dir: Path, rel: str, pins: Mapping[str, str]) -> bytes:
    """A run file by its run-relative path: summary.json and manifest.json by name, unit files only through s38's
    `segment_a_file` (segment A's units), and only if pinned, at its pinned SHA-256."""
    parts = PurePosixPath(rel).parts
    if rel in ("summary.json", "manifest.json"):
        path = run_dir / rel
    elif len(parts) == 3 and parts[0] == "units":
        path = segment_a_file(run_dir, parts[1], parts[2])
    else:
        raise SourceRefused(f"{rel}: not a run file this study reads")
    if rel not in pins:
        raise SourceRefused(f"{rel}: not pinned by this study")
    return pinned_bytes(path, pins[rel], rel)


@dataclass(frozen=True)
class UnitInputs:
    name: str
    unit_json: dict[str, Any]
    series: dict[int, BlockSeries]


def load_unit(run_dir: Path, unit: str, pins: Mapping[str, str]) -> UnitInputs:
    """One segment A clean unit from its pinned files: done.json first, then every pinned file of the unit, each of
    whose pins must be the hash done.json records. A unit not named A-clean-... is refused before anything is read."""
    if not unit.startswith("A-clean-") or "/" in unit or ".." in unit:
        raise SourceRefused(f"{unit}: not a segment A clean unit; segment B is held out until the freeze")
    done = json.loads(read_pinned(run_dir, f"units/{unit}/done.json", pins))
    mine = sorted(r for r in pins if PurePosixPath(r).parts[:2] == ("units", unit) and not r.endswith("done.json"))
    for rel in mine:
        name = PurePosixPath(rel).parts[2]
        if done["files"].get(name) != pins[rel]:
            raise SourceRefused(f"{rel}: pinned {pins[rel][:8]}..., but done.json records {done['files'].get(name)}")
    unit_json = json.loads(read_pinned(run_dir, f"units/{unit}/unit.json", pins))
    series: dict[int, BlockSeries] = {}
    for rel in mine:
        hit = _TRACK.fullmatch(PurePosixPath(rel).parts[2])
        if hit:
            table = pq.read_table(pa.BufferReader(read_pinned(run_dir, rel, pins)), columns=list(TRACK_COLUMNS))
            series[int(hit.group(1))] = block_series(table)
    return UnitInputs(name=unit, unit_json=unit_json, series=series)


def run_context(run_dir: Path = RUN3_DIR) -> dict[str, Any]:
    """Segment A's ghost PRNs (summary.json segments.A, nothing else) and the window origins (manifest.json), at W_S
    ("g0") and at each of OTHER_W_S ("other_g0")."""
    summary = json.loads(read_pinned(run_dir, "summary.json", PINS))
    spec = json.loads(read_pinned(run_dir, "manifest.json", PINS))["spec"]
    onset, warm = float(spec["onset_s"]), float(spec["warmup_s"])
    return {"ghost_prn": tuple(int(p) for p in summary["segments"]["A"]["ghost_prn"]),
            "g0": window_origin(onset, SETTLE_S, warm, W_S),
            "other_g0": {w: window_origin(onset, SETTLE_S, warm, w) for w in OTHER_W_S}}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the grid
def window_origin(onset_s: float, settle_s: float, warmup_s: float, window_s: float = W_S) -> float:
    """The first window start at or after the warm-up on the grid through onset + settle."""
    a = onset_s + settle_s
    return a - window_s * math.floor((a - warmup_s) / window_s + 1e-9)


@dataclass(frozen=True, eq=False)
class Grid:
    """Channels on one grid of T-cells from g0: d (rad) and m per cell, each (n_channels, n_windows * n)."""

    channels: tuple[int, ...]
    d: FloatArray
    m: FloatArray
    cn0: FloatArray  # GNSS-SDR's C/N0 of the block in the cell
    offset_s: FloatArray  # per channel: the median time from a cell's start to its block's start
    complete: NDArray[np.bool_]  # per window: every channel has exactly one block in each cell
    g0: float
    n: int
    t_s: float

    def complete_windows(self, x: FloatArray) -> FloatArray:
        return x.reshape(x.shape[0], -1, self.n)[:, self.complete].reshape(x.shape[0], -1)

    @cached_property
    def e_d(self) -> ComplexArray:
        return eigencoefficients(self.complete_windows(self.d), self.n)

    @cached_property
    def e_m(self) -> ComplexArray:
        return eigencoefficients(self.complete_windows(self.m), self.n)

    @property
    def f_hz(self) -> FloatArray:
        return np.fft.rfftfreq(self.n, self.t_s)


def on_grid(
    series: Mapping[int, BlockSeries], g0: float, n_windows: int, *, window_s: float = W_S, t_s: float = T_S
) -> Grid:
    """The channels' blocks on the common grid of T-cells from g0, each block in the cell it starts in (floor, as
    uq.iw joins channels): d = atan(Q / I) (GNSS-SDR's two-quadrant Costas discriminator, rad), m = I_wiped / A^ - 1
    with A^ the window's mean wiped I, bits wiped with 20 ms decisions by `wipe_bits` on the whole series. A window is
    complete when every channel has exactly one block in each of its cells."""
    n = round(window_s / t_s)
    n_cells = n_windows * n
    chans = tuple(sorted(series))
    d, m, cn0 = (np.zeros((len(chans), n_cells)) for _ in range(3))
    cn0[:] = np.nan
    complete = np.ones(n_windows, dtype=bool)
    offset = np.zeros(len(chans))
    for i, c in enumerate(chans):
        s = series[c]
        col = np.floor((s.t - g0 + EDGE_EPS_S) / t_s).astype(np.int64)
        ok = (col >= 0) & (col < n_cells)
        cols = col[ok]
        win = cols // n
        i_w = wipe_bits(s.prompt, s.rec).prompt.real[ok]
        with np.errstate(invalid="ignore", divide="ignore"):
            a_hat = np.bincount(win, i_w, minlength=n_windows) / np.bincount(win, minlength=n_windows)
            d[i, cols] = np.arctan(s.prompt.imag[ok] / s.prompt.real[ok])
        m[i, cols] = i_w / a_hat[win] - 1.0
        cell = s.field("cn0_dbhz")
        if cell is not None:
            cn0[i, cols] = cell[ok]
        per_cell = np.bincount(cols, minlength=n_cells)
        complete &= (per_cell == 1).reshape(n_windows, n).all(axis=1)
        offset[i] = float(np.median((s.t - g0)[ok] - cols * t_s))
    return Grid(channels=chans, d=d, m=m, cn0=cn0, offset_s=offset, complete=complete, g0=g0, n=n, t_s=t_s)


# ------------------------------------------------------------------------------------------------ spectra
def eigencoefficients(x: FloatArray, n: int) -> ComplexArray:
    """(channels, windows, L, every rfft bin): Lambda's and the coherence's multitaper estimator, each window less its
    mean (`circularity._eigencoefficients`)."""
    return circ._eigencoefficients(x, n, NW, np.ones(n // 2 + 1, dtype=bool))


def common_cross(e: ComplexArray, pairs: Pairs, t_s: float = T_S) -> FloatArray:
    """(windows, bins): the mean over pairs of Re of the two-sided cross-spectrum, T mean_k E_i E_j*."""
    return np.asarray(np.mean([np.mean(e[i] * e[j].conj(), axis=1).real for i, j in pairs], axis=0) * t_s)


def _summary(per_window: FloatArray, scale: float = 1.0) -> dict[str, float]:
    x = np.asarray(per_window, dtype=np.float64) / scale
    se = float(np.std(x, ddof=1) / np.sqrt(x.size))
    return {"mean": float(np.mean(x)), "se": se, "upper95": float(np.mean(x) + 1.645 * se), "n_windows": int(x.size)}


def _input_referred(grid: Grid, pairs: Pairs, loop: CarrierLoop) -> FloatArray:
    """(windows, bins): the common phase PSD at the loop's input, Re cross-spectrum of d over |H_d|^2 (NaN at DC): a
    phase input reaches d through H_d as additive noise does."""
    hd2 = np.abs(loop.freq_response(2 * np.pi * grid.f_hz * grid.t_s, "disc")) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hd2 > 0, common_cross(grid.e_d, pairs, grid.t_s) / hd2, np.nan)


def common_phase_level(
    grid: Grid, pairs: Pairs, loop: CarrierLoop, bands: Mapping[str, NDArray[np.bool_]]
) -> dict[str, dict[str, float]]:
    """Per band: r45, the input-referred common phase PSD in TH45 multiples (mean over the band's bins, then mean and
    SE over windows), and the band's common phase variance at the input, 2 sum S_c df (rad^2)."""
    s = _input_referred(grid, pairs, loop)
    df = 1.0 / (grid.n * grid.t_s)
    out = {}
    for name, mask in bands.items():
        r = _summary(s[:, mask].mean(axis=1), TH45)
        v = _summary(2.0 * s[:, mask].sum(axis=1) * df)
        out[name] = {"r45": r["mean"], "r45_se": r["se"], "r45_upper95": r["upper95"], "var_rad2": v["mean"],
                     "var_rad2_se": v["se"], "n_bins": int(mask.sum()), "n_windows": r["n_windows"]}  # fmt: skip
    return out


def pair_coherence(grid: Grid, pairs: Pairs, loop: CarrierLoop, band: BandName) -> tuple[FloatArray, FloatArray]:
    """(coh_d, coh_m), each (pairs, windows): `circularity.coherence` of each pair on the used windows."""
    d, m = grid.complete_windows(grid.d), grid.complete_windows(grid.m)
    out = [circ.coherence(d[[i, j]], m[[i, j]], loop, window_s=grid.n * grid.t_s, band=band) for i, j in pairs]
    return np.array([c.coh_d[0] for c in out]), np.array([c.coh_m[0] for c in out])


def per_channel_mean(values: FloatArray, pairs: Pairs, rows: Sequence[int]) -> FloatArray:
    """(len(rows), windows): each row's mean over its pairs, the statistic `verdict` reads for the set."""
    return np.array([np.mean([values[k] for k, p in enumerate(pairs) if r in p], axis=0) for r in rows])


def common_amplitude(grid: Grid, pairs: Pairs) -> dict[str, Any]:
    """The common in-phase residual over pairs: cross-covariance of m at lags -2..2 (mean and SE over windows),
    var_lag0 and var_lagsum, and their square roots. Blocks offset by tau share a common amplitude finer than a record
    as (1 - |tau| / T) at lag 0 and |tau| / T at lag +-1, so var_lagsum (lags -1..1) is its record-level variance;
    that reading needs lags +-2 near 0. A slower common process has lags +-1 as large as lag 0: read var_lag0."""
    mw = grid.complete_windows(grid.m).reshape(len(grid.channels), -1, grid.n)
    mw = mw - mw.mean(axis=2, keepdims=True)
    n = grid.n

    def lag_cov(lag: int) -> FloatArray:
        vals = []
        for i, j in pairs:
            a, b = mw[i], mw[j]
            vals.append(np.sum(a[:, : n - lag] * b[:, lag:] if lag >= 0 else a[:, -lag:] * b[:, : n + lag], axis=1))
        return np.mean(vals, axis=0) / n

    lags = {lag: lag_cov(lag) for lag in range(-2, 3)}
    v0, vs = _summary(lags[0]), _summary(lags[-1] + lags[0] + lags[1])
    return {"lag_cov": {str(k): _summary(v) for k, v in lags.items()}, "var_lag0": v0, "var_lagsum": vs,
            "rms_lag0": math.sqrt(max(v0["mean"], 0.0)), "rms_lagsum": math.sqrt(max(vs["mean"], 0.0))}  # fmt: skip


def misalignment_factor(offset_s: FloatArray, pairs: Pairs, f_hz: FloatArray, t_s: float = T_S) -> FloatArray:
    """Per bin, the mean over pairs of (1 - |tau| / T) + (|tau| / T) cos(2 pi f T), tau the pair's block offset: the
    Re cross-spectrum of a flat record-level common process over its flat level."""
    x = np.array([abs(float(offset_s[j] - offset_s[i])) / t_s for i, j in pairs])
    return np.asarray(np.mean((1 - x)[:, None] + x[:, None] * np.cos(2 * np.pi * f_hz * t_s)[None], axis=0))


def coherence_null(
    n_ch: int, loop: CarrierLoop, *, band: BandName, n_windows: int, seed: int, window_s: float = W_S, chunk: int = 250
) -> dict[str, float]:
    """The per-channel coherence statistic (mean over the other n_ch - 1 channels and the band's bins) for independent
    white channels: d and m are two independent draws, both kept."""
    rng = np.random.default_rng(seed)
    n = circ.window_samples(loop, window_s)
    vals, win_means = [], []
    for start in range(0, n_windows, chunk):
        k = min(chunk, n_windows - start)
        x = rng.standard_normal((2, n_ch, k * n))
        c = circ.coherence(x[0], x[1], loop, window_s=window_s, band=band)
        for v in (c.coh_d, c.coh_m):
            vals.append(v.ravel())
            win_means.append(v.mean(axis=0))
    v, w = np.concatenate(vals), np.concatenate(win_means)
    q95, q99, q999 = (float(q) for q in np.quantile(v, [0.95, 0.99, 0.999]))
    return {"n_channels": n_ch, "n_windows": 2 * n_windows, "mean": float(v.mean()),
            "mean_se": float(w.std(ddof=1) / np.sqrt(w.size)), "sd": float(v.std(ddof=1)), "q95": q95, "q99": q99,
            "q999": q999, "share_ge_coh_high": float(np.mean(v >= circ.COH_HIGH))}  # fmt: skip


def _accounting_parts(
    grid: Grid, row: int, partners: Sequence[int], loop: CarrierLoop
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """(windows, Lambda-band bins) each, per used window: the channel's auto-spectra of d and m (S_d, S_m) and its
    mean Re cross-spectra with the partners (C_d, C_m)."""
    mask = circ.lambda_band(loop, grid.n * grid.t_s).mask
    pairs = [(row, j) for j in partners]
    sd, sm = (np.mean(np.abs(e[row]) ** 2, axis=1)[:, mask] * grid.t_s for e in (grid.e_d, grid.e_m))
    cd, cm = (common_cross(e, pairs, grid.t_s)[:, mask] for e in (grid.e_d, grid.e_m))
    return sd, cd, sm, cm


def _accounting(sd: FloatArray, cd: FloatArray, sm: FloatArray, cm: FloatArray) -> float:
    if np.any(sd - cd <= 0) or np.any(sm - cm <= 0):
        return float("nan")
    return float(np.mean(np.log(sd / (sd - cd)) - np.log(sm / (sm - cm))))


def lambda_accounting(grid: Grid, row: int, partners: Sequence[int], loop: CarrierLoop) -> float:
    """The shift of a channel's Lambda that the structure it shares with `partners` accounts for: the mean over the
    Lambda band's bins of log(S_d / (S_d - C_d)) - log(S_m / (S_m - C_m)), the S the channel's window-averaged auto-
    spectra and the C its mean Re cross-spectra with the partners (the shared part of each). Lambda is a mean of
    log(S_d / (|H_d|^2 S_m)) over those bins, so removing the shared parts would move it by minus this (tested by Monte
    Carlo against paired runs without the shared structure). It reads a part shared with the same sign, whose cross-
    spectrum is its PSD (>= 0). NaN if a shared part reaches its auto-spectrum."""
    return _accounting(*(p.mean(axis=0) for p in _accounting_parts(grid, row, partners, loop)))


def accounting_residual_se(grid: Grid, lam: FloatArray, row: int, partners: Sequence[int], loop: CarrierLoop) -> float:
    """The delete-one-window jackknife SE of mean(lam) - `lambda_accounting`, lam the channel's Lambda on the grid's
    used windows. The accounting is estimated from the same windows as Lambda, so the plain SE of Lambda's mean leaves
    its error out; this keeps it."""
    parts = _accounting_parts(grid, row, partners, loop)
    x = np.asarray(lam, dtype=np.float64)
    n = x.size
    if any(p.shape[0] != n for p in parts):
        raise ValueError(f"{n} Lambda values for {parts[0].shape[0]} used windows")
    totals = [p.sum(axis=0) for p in parts]
    loo = np.array([(x.sum() - x[w]) / (n - 1)
                    - _accounting(*((t - p[w]) / (n - 1) for t, p in zip(totals, parts, strict=True)))
                    for w in range(n)])  # fmt: skip
    return float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


def task4_null_mean(sigma2: float) -> float:
    """The simulated clean-null mean of Lambda, linear in sigma_n^2 between its points; refused outside them."""
    xs = [s for _, s, _ in TASK4_NULL_CURVE]
    ys = [m for _, _, m in TASK4_NULL_CURVE]
    if not xs[0] <= sigma2 <= xs[-1]:
        raise ValueError(f"sigma_n^2 = {sigma2:.4g} is outside Task 4's curve [{xs[0]}, {xs[-1]}]")
    return float(np.interp(sigma2, xs, ys))


def _cn0_db(sigma2: float, t_s: float = T_S) -> float:
    return float(10 * np.log10(1.0 / (2.0 * t_s * sigma2)))


# ------------------------------------------------------------------------------------------------ one unit
def _shares(per_channel: FloatArray, null: Mapping[str, float]) -> dict[str, float]:
    return {"mean": float(per_channel.mean()), "share_ge_coh_high": float(np.mean(per_channel >= circ.COH_HIGH)),
            "share_ge_null_q95": float(np.mean(per_channel >= null["q95"])),
            "share_ge_null_q99": float(np.mean(per_channel >= null["q99"]))}  # fmt: skip


def _shifted(grid: Grid, pairs: Pairs, rows: Sequence[int], loop: CarrierLoop, band: BandName) -> dict[str, Any]:
    """The data's own coherence null: each pair's second channel moved by half the used span (whole windows)."""
    d, m = grid.complete_windows(grid.d), grid.complete_windows(grid.m)
    n_used = d.shape[1] // grid.n
    shift = int(n_used * SHIFT_FRACTION) * grid.n
    cd, cm = [], []
    for i, j in pairs:
        c = circ.coherence(np.stack([d[i], np.roll(d[j], shift)]), np.stack([m[i], np.roll(m[j], shift)]), loop,
                           window_s=grid.n * grid.t_s, band=band)  # fmt: skip
        cd.append(c.coh_d[0])
        cm.append(c.coh_m[0])
    out = {}
    for name, v in (("coh_d", np.array(cd)), ("coh_m", np.array(cm))):
        pc = per_channel_mean(v, pairs, rows)
        out[name] = {"mean": float(pc.mean()), "q95": float(np.quantile(pc, 0.95)), "q99": float(np.quantile(pc, 0.99))}
    out["shift_windows"] = shift // grid.n
    return out


def _n_windows(use: Mapping[int, BlockSeries], g0: float, window_s: float) -> int:
    t_end = min(float(s.t[-1]) for s in use.values()) + T_S
    return int(math.floor((t_end - g0) / window_s + 1e-9))


def unit_structure(
    u: UnitInputs,
    *,
    ghost_prn: Sequence[int],
    g0: float,
    loop: CarrierLoop,
    null: Mapping[str, Any],
    other_g0: Mapping[float, float] | None = None,
    arrays: bool = True,
) -> dict[str, Any]:
    """Questions 1 to 3 on one clean unit (module docstring). `null` is `coherence_null` by window length ("2"),
    "n<channels>" and band; `other_g0` gives the window origin of each other window length whose low band is read.
    With `arrays` false the per-bin spectra and per-window coherences are left out (the study keeps them for the
    primary unit only: the other units repeat it)."""
    unlocked = {int(c) for c in u.unit_json.get("unlocked", [])}
    use = {c: s for c, s in sorted(u.series.items()) if c not in unlocked}
    n_windows = _n_windows(use, g0, W_S)
    grid = on_grid(use, g0, n_windows)
    rows = {c: i for i, c in enumerate(grid.channels)}
    ghosts = [rows[c] for c in grid.channels if use[c].prn in ghost_prn]
    real = [rows[c] for c in grid.channels if use[c].prn not in ghost_prn]
    sets: dict[str, list[tuple[int, int]]] = {
        "real_real": list(itertools.combinations(real, 2)),
        "ghost_ghost": list(itertools.combinations(ghosts, 2)),
        "ghost_real": [(g, r) for g in ghosts for r in real],
        "all": list(itertools.combinations(sorted(rows.values()), 2)),
    }
    # each set's per-channel statistic: its rows and the null it is read against
    reads = {"real_real": (real, len(real)), "ghost_ghost": (ghosts, 2), "ghost_real": (ghosts, len(real) + 1),
             "all": (sorted(rows.values()), len(rows))}  # fmt: skip
    f = grid.f_hz
    low, lam = circ.low_band(loop, W_S), circ.lambda_band(loop, W_S)
    # 8_12hz: one DPSS half-bandwidth NW / W around 10 Hz; sub_low lies below 2 NW / W, unresolved from DC (reported)
    bands = {"sub_low": (f >= 0.5) & (f <= 3.5), "low": low.mask, "8_12hz": (f >= 8.0) & (f <= 12.0),
             "lambda": lam.mask}  # fmt: skip
    used = grid.complete
    null2 = null[f"{W_S:g}"]

    # per channel: sigma_n^2 = Var_W(m~) averaged over the windows, the per-record in-phase noise variance, and the
    # effective C/N0 1 / (2 T sigma_n^2)
    sigma2 = grid.complete_windows(grid.m) ** 2
    sigma2_m = sigma2.reshape(len(rows), -1, grid.n).mean(axis=2).mean(axis=1)
    channels = {}
    for c, i in rows.items():
        channels[str(c)] = {"prn": use[c].prn, "role": "ghost" if i in ghosts else "real",
                            "cn0_dbhz_gnsssdr": float(np.nanmedian(grid.complete_windows(grid.cn0)[i])),
                            "sigma2_m": float(sigma2_m[i]), "cn0_eff_dbhz": _cn0_db(float(sigma2_m[i])),
                            "record_offset_ms": float(grid.offset_s[i] * 1e3)}  # fmt: skip

    # question 1: the common phase. The simulated clock was S_c = r TH45 task4_shape; its band means at r = 1 turn a
    # measured r45 into an equivalent r
    task4_shape = ((0.1**2 + f**2) / (0.1**2 + 10.0**2)) ** -1.5
    q1: dict[str, Any] = {"bands_hz": {k: [float(f[v][0]), float(f[v][-1])] for k, v in bands.items()}}
    coh: dict[str, dict[str, tuple[FloatArray, FloatArray]]] = {}
    for name, pairs in sets.items():
        if not pairs:
            continue
        block: dict[str, Any] = {"pairs": len(pairs), "level": common_phase_level(grid, pairs, loop, bands)}
        coh[name] = {b: pair_coherence(grid, pairs, loop, b) for b in ("low", "lambda")}
        members, n_null = reads[name]
        block["coh_d"] = {b: _shares(per_channel_mean(coh[name][b][0], pairs, members), null2[f"n{n_null}"][b])
                          for b in ("low", "lambda")}  # fmt: skip
        if arrays:
            block["coh_d_pair_mean_by_window"] = {b: coh[name][b][0].mean(axis=0) for b in ("low", "lambda")}
        q1[name] = block
    s_rr = _input_referred(grid, sets["real_real"], loop)
    s_gg = _input_referred(grid, sets["ghost_ghost"], loop)
    s_gr = _input_referred(grid, sets["ghost_real"], loop)
    pb = (f >= PER_BIN_HZ[0]) & (f <= PER_BIN_HZ[1])
    nw_used = s_rr.shape[0]
    if arrays:
        q1["per_bin"] = {"f_hz": f[pb]}
        for name, s in (("real_real", s_rr), ("ghost_ghost", s_gg), ("ghost_real", s_gr)):
            q1["per_bin"][f"{name}_r45"] = s[:, pb].mean(axis=0) / TH45
            q1["per_bin"][f"{name}_r45_se"] = s[:, pb].std(axis=0, ddof=1) / np.sqrt(nw_used) / TH45
    in_lam = np.flatnonzero(lam.mask)
    k_peak = int(in_lam[np.argmax(s_rr[:, lam.mask].mean(axis=0))])
    q1["real_real_lambda_band_peak"] = {"f_hz": float(f[k_peak]), "r45": float(s_rr[:, k_peak].mean() / TH45),
                                        "r45_se": float(s_rr[:, k_peak].std(ddof=1) / np.sqrt(nw_used) / TH45)}  # fmt: skip
    auto_d = np.mean(np.abs(grid.e_d) ** 2, axis=2).mean(axis=1) * grid.t_s  # (ch, bins), window mean
    common_d = common_cross(grid.e_d, sets["real_real"], grid.t_s).mean(axis=0)
    q1["real_common_share_of_d"] = {str(grid.channels[i]): {b: float(common_d[bands[b]].sum() / auto_d[i, bands[b]].sum())
                                                            for b in ("low", "lambda")} for i in real}  # fmt: skip
    rr = q1["real_real"]["level"]
    q1["task4_mapping"] = {
        "task4_clock_r1_low_band_mean_r45": float(task4_shape[low.mask].mean()),
        "task4_clock_r1_8_12hz_mean_r45": float(task4_shape[bands["8_12hz"]].mean()),
        "equivalent_r_low_band": rr["low"]["r45"] / float(task4_shape[low.mask].mean()),
        "equivalent_r_low_band_upper95": rr["low"]["r45_upper95"] / float(task4_shape[low.mask].mean()),
        "equivalent_r_10hz": rr["8_12hz"]["r45"] / float(task4_shape[bands["8_12hz"]].mean()),
        "equivalent_r_10hz_upper95": rr["8_12hz"]["r45_upper95"] / float(task4_shape[bands["8_12hz"]].mean()),
        "task4_exposure": TASK4_EXPOSURE,
    }
    q1["real_real_shifted_null"] = {b: _shifted(grid, sets["real_real"], real, loop, b) for b in ("low", "lambda")}
    q1["real_real_other_window_lengths"] = {}
    q1["ghost_real_other_window_lengths"] = {}
    for w, g0_w in (other_g0 or {}).items():
        grid_w = on_grid(use, g0_w, _n_windows(use, g0_w, w), window_s=w)
        rr_w = list(itertools.combinations([grid_w.channels.index(grid.channels[i]) for i in real], 2))
        gr_w = [(grid_w.channels.index(grid.channels[g]), grid_w.channels.index(grid.channels[r]))
                for g in ghosts for r in real]  # fmt: skip
        low_w = circ.low_band(loop, w)
        f_w = grid_w.f_hz
        bands_w = {"low": low_w.mask}
        if np.any(low_w.mask & (f_w < 4.0)):
            bands_w |= {"low_below_4hz": low_w.mask & (f_w < 4.0), "low_from_4hz": low_w.mask & (f_w >= 4.0)}
        coh_w = pair_coherence(grid_w, rr_w, loop, "low")[0]
        real_w = sorted({r for p in rr_w for r in p})
        q1["real_real_other_window_lengths"][f"{w:g}"] = {
            "g0_s": g0_w, "n_used": int(grid_w.complete.sum()), "low_band_hz": [low_w.lo_hz, low_w.hi_hz],
            "level": common_phase_level(grid_w, rr_w, loop, bands_w),
            "coh_d_low": _shares(per_channel_mean(coh_w, rr_w, real_w), null[f"{w:g}"][f"n{len(real_w)}"]["low"]),
        }  # fmt: skip
        if gr_w:  # whether the ghosts carry what the real satellites share there (below 4 Hz at W = 5 s)
            q1["ghost_real_other_window_lengths"][f"{w:g}"] = {
                "g0_s": g0_w, "n_used": int(grid_w.complete.sum()), "pairs": len(gr_w),
                "level": common_phase_level(grid_w, gr_w, loop, bands_w),
            }  # fmt: skip

    # question 2: the common amplitude
    q2: dict[str, Any] = {}
    auto_m = np.mean(np.abs(grid.e_m) ** 2, axis=2) * grid.t_s  # (ch, windows, bins)
    factor = misalignment_factor(grid.offset_s, sets["real_real"], f, grid.t_s)
    for name, pairs in sets.items():
        if not pairs or name == "all":
            continue
        members, n_null = reads[name]
        cross = common_cross(grid.e_m, pairs, grid.t_s)
        spec = []
        for lo, hi in AMP_BANDS:
            mk = (f >= lo) & (f <= hi)
            row = {"band_hz": [lo, hi], **_summary(cross[:, mk].mean(axis=1), TH45)}
            if name == "real_real":
                row["misalignment_factor"] = float(factor[mk].mean())
                row["flat_level_r45"] = row["mean"] / row["misalignment_factor"]
                row["share_of_own_s_m"] = float(np.mean([cross[:, mk].mean() / auto_m[i][:, mk].mean() for i in real]))
            spec.append(row)
        q2[name] = {"pairs": len(pairs), **common_amplitude(grid, pairs), "spectrum_r45": spec,
                    "coh_m": {b: _shares(per_channel_mean(coh[name][b][1], pairs, members), null2[f"n{n_null}"][b])
                              for b in ("low", "lambda")}}  # fmt: skip
    q2["all"] = {"coh_m": {b: _shares(per_channel_mean(coh["all"][b][1], sets["all"], reads["all"][0]),
                                      null2[f"n{reads['all'][1]}"][b]) for b in ("low", "lambda")}}  # fmt: skip
    mw = grid.complete_windows(grid.m).reshape(len(rows), -1, grid.n)
    var_w = (mw**2).mean(axis=2)
    cov0 = {(i, j): (mw[i] * mw[j]).mean(axis=1) for i, j in sets["real_real"]}
    targets = g0 + W_S * np.arange(n_windows)
    tables = {mode: iw_windows_multi(use, targets, loop, IWConfig(window_s=W_S, common_mode=mode))
              for mode in ("loo", "off")}  # fmt: skip
    cols = {mode: {k: tables[mode].column(k).to_numpy(zero_copy_only=False)
                   for k in ("channel", "noise", "cm_beta", "cm_share", "flags")} for mode in tables}  # fmt: skip
    iw: dict[str, Any] = {}
    for c, i in rows.items():
        sel = {mode: cols[mode]["channel"] == c for mode in cols}
        ok = ((cols["loo"]["flags"][sel["loo"]] & int(Flag.MISSING_INPUT)) == 0) & (
            (cols["off"]["flags"][sel["off"]] & int(Flag.MISSING_INPUT)) == 0
        )
        ratio = cols["loo"]["noise"][sel["loo"]][ok] / cols["off"]["noise"][sel["off"]][ok]
        row = {"n_windows": int(ok.sum()), "cm_beta": float(np.mean(cols["loo"]["cm_beta"][sel["loo"]][ok])),
               "cm_share": float(np.mean(cols["loo"]["cm_share"][sel["loo"]][ok])),
               "noise_ratio_loo_over_off": float(np.mean(ratio))}  # fmt: skip
        if i in real:
            share = np.mean([cov0[p] / var_w[i] for p in cov0 if i in p], axis=0)
            row["common_share_lag0"] = float(np.mean(share))
        iw[str(c)] = row
    q2["iw_loo"] = iw

    # question 3: Lambda's clean null
    lam_ch = {i: circ.lambda_windows(grid.complete_windows(grid.d)[i], grid.complete_windows(grid.m)[i], loop,
                                     window_s=W_S) for i in rows.values()}  # fmt: skip
    q3: dict[str, Any] = {}
    for c, i in rows.items():
        cal = circ.NullCalibration.fit(lam_ch[i])
        se = math.sqrt(cal.var / cal.n_windows)
        row = {"prn": use[c].prn, "role": channels[str(c)]["role"], **_lambda_vs_curve(cal, se, float(sigma2_m[i])),
               "cn0_dbhz_gnsssdr": channels[str(c)]["cn0_dbhz_gnsssdr"]}  # fmt: skip
        # real satellites only: the accounting reads a part shared with the same sign, whose cross-spectrum is its PSD
        # (>= 0); the ghost pair's d cross-spectrum is negative in 15-100 Hz (q1 ghost_ghost), so what the two ghosts
        # share is not of that kind (an opposite-sign coupling could give it), and the accounting is not applied
        partners = [j for j in real if j != i] if i in real else []
        if partners and row["task4_curve"] is not None:
            acc = lambda_accounting(grid, i, partners, loop)
            resid = cal.mean - row["task4_curve"] - acc
            row["shared_structure_shift"] = acc
            # the SE of Lambda's mean only: the accounting's own error, from the same windows, is left out
            row["minus_curve_minus_shift_z"] = resid / math.sqrt(se**2 + TASK4_NULL_SE**2)
            se_jk = accounting_residual_se(grid, lam_ch[i], i, partners, loop)
            row["minus_curve_minus_shift_se_jackknife"] = se_jk
            row["minus_curve_minus_shift_z_jackknife"] = resid / math.sqrt(se_jk**2 + TASK4_NULL_SE**2)
        q3[str(c)] = row
    if ghosts:
        cal = circ.NullCalibration.fit(np.concatenate([lam_ch[i] for i in ghosts]))
        s2 = float(np.mean([sigma2_m[i] for i in ghosts]))
        # the SE treats the ghosts' windows as independent, but the two ghosts share a small structure (q1, q2
        # ghost_ghost); the SE over the windows' ghost means keeps their correlation
        q3["ghosts_pooled"] = _lambda_vs_curve(cal, math.sqrt(cal.var / cal.n_windows), s2)
        by_window = np.mean([lam_ch[i] for i in ghosts], axis=0)
        se_w = float(by_window.std(ddof=1) / math.sqrt(by_window.size))
        q3["ghosts_pooled"]["se_window_means"] = se_w
        if q3["ghosts_pooled"]["task4_curve"] is not None:
            q3["ghosts_pooled"]["minus_curve_z_window_means"] = q3["ghosts_pooled"]["minus_curve"] / math.sqrt(
                se_w**2 + TASK4_NULL_SE**2
            )
        if len(ghosts) == 2:
            q3["ghosts_pooled"]["corr_between_ghosts"] = float(np.corrcoef(lam_ch[ghosts[0]], lam_ch[ghosts[1]])[0, 1])
    return {
        "role": UNIT_ROLE[u.name],
        "output_sha256": u.unit_json.get("output_sha256"),
        "windows": {
            "g0_s": g0,
            "n_windows": n_windows,
            "n_used": int(used.sum()),
            "unused": np.flatnonzero(~used).tolist(),
        },  # fmt: skip
        "unlocked": sorted(unlocked),
        "channels": channels,
        "q1_common_phase": q1,
        "q2_common_amplitude": q2,
        "q3_lambda_null": q3,
    }


def _lambda_vs_curve(cal: circ.NullCalibration, se: float, sigma2: float) -> dict[str, Any]:
    try:
        curve: float | None = task4_null_mean(sigma2)
    except ValueError:
        curve = None
    out: dict[str, Any] = {"n_windows": cal.n_windows, "mean": cal.mean, "sd": math.sqrt(cal.var), "se": se,
                           "sigma2_m": sigma2, "cn0_eff_dbhz": _cn0_db(sigma2), "task4_curve": curve}  # fmt: skip
    if curve is not None:
        out["minus_curve"] = cal.mean - curve
        out["minus_curve_z"] = (cal.mean - curve) / math.sqrt(se**2 + TASK4_NULL_SE**2)
    return out


def primary_block(null: Mapping[str, Any], run_dir: Path = RUN3_DIR) -> dict[str, Any]:
    """The primary unit's block, from the pinned files (the JSON's reproduction check)."""
    ctx = run_context(run_dir)
    return unit_structure(load_unit(run_dir, PRIMARY, PINS), ghost_prn=ctx["ghost_prn"], g0=ctx["g0"],
                          loop=CarrierLoop.gnsssdr(35.0, T_S), null=null, other_g0=ctx["other_g0"])  # fmt: skip


def shared_noise(primary: UnitInputs, other: UnitInputs, start_s: float) -> dict[str, float]:
    """Per channel in both units: the correlation of the blocks' Q prompt at equal stamps from start_s (1 when the
    twins hold the same recording noise and track it alike)."""
    out = {}
    for c in sorted(set(primary.series) & set(other.series)):
        a, b = primary.series[c], other.series[c]
        _, ia, ib = np.intersect1d(a.sample_count, b.sample_count, return_indices=True)
        keep = a.t[ia] >= start_s
        out[str(c)] = float(np.corrcoef(a.prompt.imag[ia][keep], b.prompt.imag[ib][keep])[0, 1])
    return out


# ------------------------------------------------------------------------------------------------ the study
def main() -> None:
    t0 = time.time()
    loop = CarrierLoop.gnsssdr(35.0, T_S)
    ctx = run_context(RUN3_DIR)
    null: dict[str, Any] = {
        f"{W_S:g}": {f"n{n}": {b: coherence_null(n, loop, band=b, n_windows=NULL_WINDOWS, seed=NULL_SEED + n)
                               for b in ("low", "lambda")} for n in NULL_N}}  # fmt: skip
    for w in OTHER_W_S:
        null[f"{w:g}"] = {f"n{n}": {"low": coherence_null(n, loop, band="low", n_windows=OTHER_NULL_WINDOWS,
                                                          seed=NULL_SEED + 100 * round(w) + n, window_s=w)}
                          for n in OTHER_NULL_N}  # fmt: skip
    primary = load_unit(RUN3_DIR, PRIMARY, PINS)
    blocks, noise = {}, {}
    for name in UNITS:
        u = primary if name == PRIMARY else load_unit(RUN3_DIR, name, PINS)
        blocks[name] = unit_structure(u, ghost_prn=ctx["ghost_prn"], g0=ctx["g0"], loop=loop, null=null,
                                      other_g0=ctx["other_g0"], arrays=name == PRIMARY)  # fmt: skip
        if name != PRIMARY:
            noise[name] = {"same_if_bytes": u.unit_json.get("output_sha256") == primary.unit_json.get("output_sha256"),
                           "corr_q": shared_noise(primary, u, ctx["g0"])}  # fmt: skip
        print(f"{name}: done at {time.time() - t0:.0f} s", flush=True)

    p = blocks[PRIMARY]
    q1, q2, q3 = p["q1_common_phase"], p["q2_common_amplitude"], p["q3_lambda_null"]
    headline = {
        "unit": PRIMARY,
        "clock_real_real_r45": {b: q1["real_real"]["level"][b] for b in ("low", "8_12hz", "lambda")},
        "clock_ghost_ghost_r45": {b: q1["ghost_ghost"]["level"][b] for b in ("low", "lambda")},
        "clock_ghost_real_r45": {b: q1["ghost_real"]["level"][b] for b in ("low", "lambda")},
        "task4_mapping": q1["task4_mapping"],
        "real_real_lambda_band_peak": q1["real_real_lambda_band_peak"],
        "coh_d_real_real": q1["real_real"]["coh_d"],
        "common_amplitude_real_real": {
            k: q2["real_real"][k] for k in ("var_lag0", "var_lagsum", "rms_lag0", "rms_lagsum")
        },  # fmt: skip
        "common_amplitude_ghost_ghost": {k: q2["ghost_ghost"][k] for k in ("lag_cov", "var_lag0", "rms_lag0")},
        "common_amplitude_ghost_real": {k: q2["ghost_real"][k] for k in ("lag_cov", "var_lag0", "rms_lag0")},
        "real_real_other_window_lengths": q1["real_real_other_window_lengths"],
        "ghost_real_other_window_lengths": q1["ghost_real_other_window_lengths"],
        "coh_m_real_real": q2["real_real"]["coh_m"],
        "iw_loo": q2["iw_loo"],
        "lambda_null": q3,
    }
    for b, v in q1["real_real"]["level"].items():
        print(f"real-real common phase {b}: r45 {v['r45']:+.4f} +- {v['r45_se']:.4f} (upper95 {v['r45_upper95']:.4f})")
    for b in ("low", "lambda"):
        print(f"ghost-ghost {b}: r45 {q1['ghost_ghost']['level'][b]['r45']:+.4f} +- "
              f"{q1['ghost_ghost']['level'][b]['r45_se']:.4f}; ghost-real {q1['ghost_real']['level'][b]['r45']:+.4f}"
              f" +- {q1['ghost_real']['level'][b]['r45_se']:.4f}")  # fmt: skip
    for w, blk in q1["ghost_real_other_window_lengths"].items():
        for b, v in blk["level"].items():
            print(f"ghost-real at W = {w} s, {b}: r45 {v['r45']:+.4f} +- {v['r45_se']:.4f} ({v['n_windows']} windows)")
    print(f"Lambda-band peak: {headline['real_real_lambda_band_peak']}")
    print(f"task 4 mapping: {q1['task4_mapping']['equivalent_r_10hz']:.4f} at 10 Hz, "
          f"{q1['task4_mapping']['equivalent_r_low_band']:.4f} on the low band")  # fmt: skip
    amp = q2["real_real"]
    print(f"common amplitude (real): RMS {amp['rms_lagsum']:.4f} (lags -1..1), {amp['rms_lag0']:.4f} (lag 0)")
    for c, v in q3.items():
        print(f"Lambda {c}: {json.dumps(jsonable(v))}")

    save(
        "s42_segment_a_clean_structure",
        {
            "label": "exploratory, for the E4-cal and E5-cal rules (P3 task 7); conditional, exploratory; front-end "
            "premise unresolved (R-5, R-P3-0)",
            "decides": "nothing",
            "held_out": "segment A's clean twins only: every unit path through segment_a_file and load_unit (A-clean-"
            "units); segment B is never listed or opened",
            "inputs": {"run_id": RUN3_ID, "run_dir": str(RUN3_DIR), "pins": PINS},
            "design": {
                "grid": f"blocks in T-cells from g0 = {ctx['g0']:g} s (onset + SETTLE_S grid, first window after the "
                "warm-up), W = 2 s windows to the last full one; a window is used when every channel has one block in "
                "each cell; d = atan(Q/I) rad, m = I_wiped / window mean - 1 (20 ms bit decisions)",
                "spectra": "multitaper NW = 4, L = 7, two-sided PSD = T mean_k E_i E_j*, each window less its mean",
                "r45": "Re cross-spectrum of d over the set's pairs / |H_d|^2 / TH45, band mean, then mean and SE over "
                "windows; TH45 = 1 / (2 C/N0) at 45 dB-Hz = 1.5811e-5 rad^2/Hz (Task 4's thermal)",
                "var_rad2": "2 sum_band S_c df, the band's common phase variance at the loop input",
                "coh": "circularity.coherence per pair; a channel's value is its mean over its partners in the set "
                "(verdict's statistic); null: coherence_null on independent white channels, the same band and count",
                "common_amplitude": "cross-covariance of m over pairs at lags -2..2; var_lagsum = lags -1..1 (a "
                "common amplitude finer than a record is split by the blocks' offsets)",
                "misalignment_factor": "mean over pairs of (1 - |tau|/T) + (|tau|/T) cos(2 pi f T)",
                "iw_loo": "iw_windows_multi with common_mode loo against off, IWConfig defaults otherwise, every used "
                "channel in the median",
                "lambda": "lambda_windows per channel, NullCalibration.fit; sigma2_m = mean over windows of "
                "Var_W(m~); cn0_eff = 1 / (2 T sigma2_m); task4_curve linear in sigma_n^2; shared_structure_shift = "
                "lambda_accounting against the other real satellites (real channels only: it reads a part shared with "
                "the same sign, whose cross-spectrum is its PSD, >= 0, and the ghost pair's cross-spectrum of d is "
                "negative in 15-100 Hz); minus_curve_minus_shift_z uses the SE of Lambda's mean only, "
                "minus_curve_minus_shift_z_jackknife a delete-one-window jackknife SE that keeps the accounting's own "
                "error (fix round 1); ghosts_pooled.se is over the 2 x n windows as if independent, se_window_means "
                "over the windows' ghost means, which keeps the two ghosts' correlation (fix round 1)",
                "sub_low": "0.5-3.5 Hz at W = 2 s lies below 2 NW / W: its bins overlap DC's main lobe and |H_d|^2 is "
                "near 0 there, so the input-referred value is leakage-dominated; read the W = 5 s low band's bins "
                "below 4 Hz (real_real_other_window_lengths) instead",
            },
            "claim_check": {
                "claim": "injected ghosts carry no front-end clock phase; real satellites do",
                "code": "src/gnssaudit/inject/families.py _ghost_phase: theta_g = 2 pi (f_D t + f_dot t^2 / 2) + "
                "psi_0 (+ the P3 screen and after-ghost phases, absent from run 3) with t = sample_index / fs_hz; "
                "src/gnssaudit/inject/pipeline.py adds the ghosts to the recording's samples",
                "measured": "units.<unit>.q1_common_phase: ghost_ghost and ghost_real against real_real, on the low "
                "and Lambda bands at W = 2 s, and ghost_real_other_window_lengths against real_real_other_window_"
                "lengths at W = 1 and 5 s (W = 5 s reaches below 4 Hz; fix round 1)",
                "source": "the measured common phase is in the recording, shared by the real satellites and the "
                "same in mode A and mode B; the ghosts lack most of it (the code argument, and the data at 30 Hz; "
                "below 4 Hz ghost-real is 1.7 SE from 0 and under half of real-real only just); its source is not "
                "shown: the front end's oscillator is the likely one, and platform vibration or pulse saturation in "
                "the recording would also fit",
            },
            "coherence_null": null,
            "shared_noise": noise,
            "headline": headline,
            "units": blocks,
            "run_time_s": round(time.time() - t0, 1),
        },
    )


if __name__ == "__main__":
    main()
