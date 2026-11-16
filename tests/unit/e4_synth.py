"""A synthetic E4 run in the exact layout E4 writes, for the tests of the analyses of its runs (s40, s41, s43, E4-cal's
figures). No recording is read and no receiver runs.

E4's own code plans the units (`plan`, as e4.plan_e4), draws their disturbances, writes every unit file (`e4.run_clean`,
`e4.run_jammed`), runs the lock reserve and aggregates the summary and gates; started.json and manifest.json are
written as `gnssaudit run` writes them. Only the receiver is simulated: `e2._inject_receive` is replaced by tracks from
`sim.correlator.track` (GNSS-SDR's Costas loop at 35 Hz, T = 1 ms, kappa = 1/2), dumped in GNSS-SDR v0.0.22's layout
(`iw_synth.dump_from_track`).

Each cell's interference is known by construction (`CellSpec`: white noise, a tone, phase processes, an envelope, a
pulse gate). The twins share their draws as E4's do, so they are identical before the onset (`_Receiver.simulate`).
The segment is a registered interval at the sample rate that makes it duration_s long, its recording a sparse file
never read; onset and warm-up are early (13 s and 2 s), so a 25 s run scores 10 s per unit.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import yaml
from numpy.typing import NDArray

from gnssaudit.experiments import e2, e4
from gnssaudit.experiments import twin as twin_module
from gnssaudit.experiments.twin import Twin, jsonable, receiver_spec, track_as_obs
from gnssaudit.inject import ClipError, Disturbance, InjectionReport, IQSource, disturbance_seed
from gnssaudit.inject.families import (
    ENVELOPE_STREAM,
    PHASE_KINDS,
    GhostSpec,
    PowerLaw,
    gate_start_s,
    ghost_phase_rad,
    ghost_specs,
)
from gnssaudit.io.schemas import TRACK_STREAM, build
from gnssaudit.provenance import run_id, write_manifest
from gnssaudit.registry import load_intervals
from gnssaudit.sdr import RunArtifacts
from gnssaudit.sim.correlator import TrackingConfig, thermal_noise, track
from gnssaudit.truth.ghost import RESET_STEP_CYC
from gnssaudit.truth.rxtime import TwinClock
from tests.unit.iw_synth import AMP, gnsssdr_code_err, random_bits

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

REPO = Path(__file__).resolve().parents[2]
E4_CAL = REPO / "experiments" / "E4-cal.yaml"  # the synthetic spec is E4-cal's, made small
T = e4.T_S
SIM = TrackingConfig(bn_hz=35.0, t_s=T, pilot=False)  # the same loop, simulated (Costas atan(Q/I), kappa = 1/2)
GHOST_CN0_DBHZ = 45.0  # E4-cal's ghosts
GHOSTS = ((32, 1510.0), (31, -2440.0))  # PRN, Doppler: E4-cal's survey reference (run 3's survey A)
REAL = ((4, -2002.5, 44.0), (9, -112.1, 46.0), (11, 2687.3, 42.0))  # PRN, Doppler (Hz), C/N0 (dB-Hz)
CELLS = {("noise", 60.0): 0.3, ("noise", 70.0): 3.0}  # (family, level) -> interference over thermal variance
WARMUP_S, PRE_WINDOW_S, ONSET_S = 2.0, 5.0, 13.0  # from the twin's start
DEV_ROOT = 20261106  # the development set's root: never a confirmatory one
EXPERIMENTS = {"E4-dev": ("dev", DEV_ROOT, False), "E4": ("A", e4.CONFIG_SET_ROOTS["A"], True)}
SEGMENT_OF = {"dev": "A", "A": "A", "B": "B"}  # the segment key a configuration set runs on (set B: segment B)
DESCRIBE = "e4-synthetic"
STARTED_UTC = "2026-11-20T08:00:00+00:00"
PREREGISTERED = {  # e4.record_preregistration's record: fake commits, both before the start, s39 the rules' pin
    "rules": {"path": e4.RULES_DOC, "commit": "a" * 40, "committed_utc": "2026-11-06T16:00:00+00:00",
              "sha256": "b" * 64},
    "s39": {"path": e4.S39_RESULT, "commit": "c" * 40, "committed_utc": "2026-11-05T12:00:00+00:00",
            "sha256": e4.S39_SHA256},
}  # fmt: skip
SEGMENT = {"n0": 1.77e-7, "line_excess_db": 2.08, "agc_rms": 2.16, "analog_sd": 1.5, "scale": 76.6}  # a survey's
CHUNK_ROWS = 100  # channels per track() call (its cost is mostly per block, so few calls; ~0.5 GB at 25 s)
SYNTH_STREAM = 64  # the PowerLaw stream of the synthetic phase processes, above inject.families' streams (0 to 8)
# early and late noise = 1/2 the prompt's plus independent parts: corr(E, P) = corr(L, P) = 1/2, corr(E, L) = 0
E_W1 = float(np.sqrt(0.75))
L_W1 = -0.25 / E_W1
L_W2 = float(np.sqrt(0.75 - L_W1**2))


# ------------------------------------------------------------------------------------- the cells' structure
@dataclass(frozen=True)
class Tone:
    """An additive tone in the prompt from the onset: `ratio` times the channel's thermal noise power
    E|eta|^2 = 1 / (C/N0 T) (the power white interference of that ratio has), at a beat per channel: `beats_hz` the
    ghosts' (in ghost order; the real satellites get none) or, when None, every channel's despread beat of the family's
    CW, e4.beat_hz(f_hz, the channel's Doppler). Each unit and channel draws its starting phase. The early and late
    correlators carry the tone as they carry the prompt's noise, at half its amplitude."""

    ratio: float
    beats_hz: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Sine:
    """A sinusoidal phase, amp_rad sin(2 pi f_hz t + psi), psi drawn per unit (and per ghost for a ghost phase), from
    the onset (`start` "onset", with E4's raised-cosine ramp e4.RAMP_S) or from sample 0 ("zero")."""

    amp_rad: float
    f_hz: float
    start: str = "onset"


@dataclass(frozen=True)
class PowerLawPhase:
    """A power-law phase (inject.families.PowerLaw, as E4's screens: RMS sigma_rad, two-sided PSD proportional to
    (fc_hz^2 + f^2)^(-p/2) on the slow grid), drawn per unit (and per ghost for a ghost phase), from the onset or from
    sample 0 (`start`, as Sine's)."""

    sigma_rad: float
    fc_hz: float
    p: float = 2.5
    start: str = "onset"


PhaseProcess = Sine | PowerLawPhase
SLIP_RAMP_S = 0.02  # a slip's ramp: one step of the slip rule's grid (truth.twin.SLIP_GRID_S), 20 records at T


@dataclass(frozen=True)
class GhostFault:
    """A fault in one ghost's own-track truth of one jammed unit: from onset + after_onset_s (recording time seg.t0 +
    onset_s + after_onset_s) the dump's accumulated phase gains `cycles`, ramped linearly over ramp_s, and the ghost
    truth (-acc - theta_g) and the twin difference gain the same. The loop, its correlators, lock and C/N0 are the run's
    own, as for a fault after the loop. One cycle over SLIP_RAMP_S is a slip under truth.twin's slip rule (two Costas
    half cycles); a fraction of a cycle over a longer ramp is an error increment and no slip, which cancels in C-1's
    twin difference. A slip late in the scored span leaves C-1 and the cell's truth as they were; one early in it can
    leave C-1 too few slip-free epochs (e4.C1_MIN_FRACTION)."""

    ghost: int
    after_onset_s: float
    cycles: float = 1.0
    ramp_s: float = SLIP_RAMP_S

    def offset_cyc(self, t: FloatArray, onset: float) -> FloatArray:
        """The fault at recording times t, cycles."""
        return self.cycles * np.clip((t - (onset + self.after_onset_s)) / self.ramp_s, 0.0, 1.0)


@dataclass(frozen=True)
class Gate:
    """A pulse train keying a cell's additive part as the injector keys a pulsed family (inject.families._gate): on
    for duty / prf_hz of every 1 / prf_hz from start_s (recording time), at amplitude 1 / sqrt(duty), so of mean power
    1 over whole periods. start_s None: the unit's own draw, as the injector draws it (`unit_gate_start`). Per block of
    the loop the white part takes the gate's RMS and the tone its mean (`gate_gains`). How a pulsed CW's level depends
    on where its bursts fall in the code (e4.pulsed_cw_line_power's rho) is not simulated: the gated tone's level is
    its on-time's."""

    prf_hz: float
    duty: float
    start_s: float | None = None


@dataclass(frozen=True)
class CellSpec:
    """One cell of the synthetic run. `ratio` is the white interference over thermal variance (what a float in
    `cells` means), from the onset in every channel of a jammed unit, on the channel's own draw (a broadband jammer
    raises every channel's floor by one ratio); `tone` an additive tone; `ghost_phase` a phase in each ghost, each
    ghost its own draw (from sample 0 it needs a screen family: E4's screen rule for G-identity,
    e4.IDENTITY_SCREEN_RULE); `common_phase` one phase in every channel, ghosts and real satellites alike (start "onset"
    only: from sample 0 it would differ from the clean twin before the onset in every channel); `envelope` scales the
    additive part by the family's slow envelope (a slow_noise family); `gate` keys the additive part (white and tone)
    on and off, and a pulsed family's cell needs one, its family's train; `block` is the cell's block of the spec and
    `also` names further blocks holding the same cell, each on its own draws. A family's own phase in E4 (a screen, or
    a common phase) is simulated whatever the CellSpec holds."""

    ratio: float = 0.0
    tone: Tone | None = None
    ghost_phase: PhaseProcess | None = None
    common_phase: PhaseProcess | None = None
    envelope: bool = False
    block: str = "main"
    gate: Gate | None = None
    also: tuple[str, ...] = ()


CellKey = tuple[str, float | None]
# what `cells` takes: (family, level) -> a white ratio or a CellSpec (a level of None for a phase or screen family);
# either key type, as Mapping's keys are invariant
Cells = Mapping[tuple[str, float], float | CellSpec] | Mapping[tuple[str, float | None], float | CellSpec]


def cell_specs(cells: Cells) -> dict[CellKey, CellSpec]:
    """The cells as CellSpecs: a float is CellSpec(ratio=float)."""
    return {(str(f), None if lv is None else float(lv)): c if isinstance(c, CellSpec) else CellSpec(ratio=float(c))
            for (f, lv), c in cells.items()}  # fmt: skip


def _cell_key(block: str, family: str, level: float | None) -> int:
    """The draw key of a cell: its block, family and level, hashed (stable across runs and cell sets)."""
    return int.from_bytes(hashlib.sha256(f"{block}|{family}|{level!r}".encode()).digest()[:8], "big")


def _ramp(t: FloatArray, onset: float) -> FloatArray:
    """E4's onset: 0 before it, a raised cosine over e4.RAMP_S, then 1."""
    u = np.clip((t - onset) / e4.RAMP_S, 0.0, 1.0)
    return np.where(t >= onset, 0.5 * (1.0 - np.cos(np.pi * u)), 0.0)


def phase_rad(proc: PhaseProcess, t: FloatArray, onset: float, seed: int, key: Sequence[int]) -> FloatArray:
    """A synthetic phase process at recording times t (radians), its draw keyed by (seed, key)."""
    gate = _ramp(t, onset) if proc.start == "onset" else np.ones(t.size)
    if isinstance(proc, Sine):
        psi = np.random.default_rng([seed, *key]).uniform(0.0, 2 * np.pi)
        return proc.amp_rad * np.sin(2 * np.pi * proc.f_hz * t + psi) * gate
    return PowerLaw(proc.sigma_rad, proc.fc_hz, proc.p, seed, SYNTH_STREAM, tuple(key)).at(t) * gate


def gate_gains(gate: Gate, start_s: float, edges: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Per block [edges[i], edges[i + 1]) (recording time), the gains of a gate whose train starts at start_s: the
    white part's, the gate's RMS over the block, sqrt(on / (L duty)), and the tone's, its mean, on / (L sqrt(duty)),
    `on` the block's on-time and L its length. The on-time is exact: the train's cumulative on-time from its start is
    (floor(u) duty + min(u - floor(u), duty)) / prf_hz at u = (t - start_s) prf_hz, the train running over every t as
    inject.families._gate keys it."""
    prf, duty = float(gate.prf_hz), float(gate.duty)
    u = (np.asarray(edges, dtype=np.float64) - start_s) * prf
    whole = np.floor(u)
    cum = (whole * duty + np.minimum(u - whole, duty)) / prf
    on, length = np.diff(cum), np.diff(np.asarray(edges, dtype=np.float64))
    return np.sqrt(on / (length * duty)), on / (length * np.sqrt(duty))


def unit_gate_start(gate: Gate, u: e4.Unit, ds: Sequence[Disturbance]) -> float:
    """Where a gate's train starts in unit u (recording time): the gate's start_s if it has one; else the injector's
    draw (inject.families.gate_start_s), on the unit's own pulsed jammer in its disturbance list ds when its family is
    pulsed, otherwise on a train of the gate's with the unit's seed (the same draw rule)."""
    if gate.start_s is not None:
        return float(gate.start_s)
    jam = [d for d in ds if d.kind in e4.PULSED]
    if jam:
        return gate_start_s(jam[0])
    return gate_start_s(Disturbance("pulsed_noise", {"prf_hz": float(gate.prf_hz), "duty": float(gate.duty)}, 0.0,
                                    0.0, 0.0, u.seed))  # fmt: skip


def tone_amplitude(cn0_dbhz: float, ratio: float) -> float:
    """A tone's amplitude in the prompt (the signal's is 1) at `ratio` times the thermal noise power 1 / (C/N0 T)."""
    return float(np.sqrt(ratio / (10 ** (cn0_dbhz / 10) * T)))


def envelope_sq(params: Mapping[str, Any], seed: int, t: FloatArray) -> FloatArray:
    """a(t)^2, the slow envelope's power gain of a slow_noise family (`params`: env_sd_db, env_fc_hz, env_p) on a unit
    of E4 seed `seed` (unit.json's unit.seed), as inject.families draws it: a = exp(s x - s^2), x the unit PowerLaw of
    (seed, ENVELOPE_STREAM), s = env_sd_db ln(10) / 20; E[a^2] = 1. t is recording time."""
    s = float(params["env_sd_db"]) * np.log(10.0) / 20.0
    x = PowerLaw(1.0, float(params["env_fc_hz"]), float(params.get("env_p", 2.0)), int(seed), ENVELOPE_STREAM).at(
        np.asarray(t, dtype=float))  # fmt: skip
    return np.exp(2.0 * (s * x - s * s))


# ------------------------------------------------------------------------------------------------ the spec
def _check_cell(key: CellKey, c: CellSpec, every: Mapping[str, Mapping[str, Any]]) -> None:
    fam, lv = key
    kind = e4.family_kind({"families": every}, fam)
    if (kind in (*PHASE_KINDS, e4.SCREEN)) != (lv is None):
        raise ValueError(f"cell {key}: a phase or screen family's cell has no level, an additive family's has one")
    if c.ratio < 0 or (c.tone is not None and c.tone.ratio <= 0):
        raise ValueError(f"cell {key}: ratios are non-negative and a tone's positive")
    if c.tone is not None and c.tone.beats_hz is None and (kind not in e4.CW_KINDS or "f_hz" not in every[fam]):
        raise ValueError(f"cell {key}: a tone without beats_hz takes its beats from a CW family's f_hz")
    if c.tone is not None and c.tone.beats_hz is not None and len(c.tone.beats_hz) != len(GHOSTS):
        raise ValueError(f"cell {key}: beats_hz holds one beat per ghost ({len(GHOSTS)})")
    for name, proc in (("ghost_phase", c.ghost_phase), ("common_phase", c.common_phase)):
        if proc is not None and proc.start not in ("onset", "zero"):
            raise ValueError(f"cell {key}: {name} starts at the onset or at sample 0, not {proc.start!r}")
    if c.ghost_phase is not None and c.ghost_phase.start == "zero" and kind != e4.SCREEN:
        raise ValueError(f"cell {key}: a ghost phase from sample 0 differs from the clean twin before the onset, "
                         f"which G-identity accepts on the ghosts only under E4's screen rule: give it a screen "
                         f"family")  # fmt: skip
    if c.common_phase is not None and c.common_phase.start != "onset":
        raise ValueError(f"cell {key}: a common phase from sample 0 would fail G-identity on every channel")
    if c.envelope and kind != "slow_noise":
        raise ValueError(f"cell {key}: an envelope is a slow_noise family's (env_sd_db, env_fc_hz, env_p)")
    if c.gate is not None:
        if not (c.gate.prf_hz > 0 and 0 < c.gate.duty <= 1):
            raise ValueError(f"cell {key}: a gate needs prf_hz > 0 and 0 < duty <= 1, not {c.gate}")
        if not c.ratio and c.tone is None:
            raise ValueError(f"cell {key}: a gate keys the additive part on and off: give the cell a ratio or a tone")
    if kind in e4.PULSED:
        train = (float(every[fam]["prf_hz"]), float(every[fam]["duty"]))
        if c.gate is None or (float(c.gate.prf_hz), float(c.gate.duty)) != train:
            raise ValueError(f"cell {key}: a pulsed family's cell is gated by its own train, Gate(prf_hz={train[0]}, "
                             f"duty={train[1]}), not {c.gate}")  # fmt: skip
    if c.block in c.also or len(set(c.also)) != len(c.also):
        raise ValueError(f"cell {key}: `also` names further blocks, each once, not its own block {c.block!r}")


def synthetic_spec(
    *,
    cells: Cells = CELLS,
    realizations: int = 6,
    duration_s: float = 25.0,
    clean: int | Mapping[str, int] = 5,
    experiment: str = "E4-dev",
    interval: str | None = None,
    families: Mapping[str, Mapping[str, Any]] | None = None,
    overrides: Mapping[str, Any] | None = None,
    blocks: Mapping[str, Mapping[str, Any]] | None = None,
    config_set: str | None = None,
) -> dict[str, Any]:
    """E4-cal's spec made small: the cells' (family, level) in their blocks (`CellSpec.block`, `main` by default, and
    `CellSpec.also`) at K = realizations (a block that `blocks` gives realizations has no K), clean twins of
    realizations 1 to `clean` (an int: the data layout's; or per layout), the twin duration_s long (its interval at
    fs = samples / duration_s, undecimated, as e4._times reads the twin's end from the registry), 3 real satellites
    and E4-cal's 2 ghosts. `experiment` E4-dev is the development set (root 20261106, exploratory,
    abort_on_gate_failure false); E4 is set A, confirmatory, as E4-cal, or with `config_set` B set B (root 20261104)
    on segment B. `families` are added to E4-cal's, `blocks` gives a block further keys (seed_block, K or
    realizations, ghosts, scored_ghosts), `overrides` replace top-level keys last. Mode B is refused: the simulated
    receiver has no front end, so it would be mode A under another name."""
    if duration_s <= ONSET_S + e2.SETTLE_S + 2.0:
        raise ValueError(f"a {duration_s} s twin scores nothing after the onset at {ONSET_S} s")
    base = yaml.safe_load(E4_CAL.read_text())
    config_set_, seed, confirmatory = EXPERIMENTS[experiment]
    if config_set is not None:
        if experiment != "E4" or config_set not in e4.CONFIG_SETS:
            raise ValueError(f"configuration set {config_set!r}: sets {e4.CONFIG_SETS} run as experiment E4")
        config_set_, seed = config_set, e4.CONFIG_SET_ROOTS[config_set]
    seg_key = SEGMENT_OF[config_set_]
    seg = {**base["segments"]["A"], **({"interval": interval} if interval else {})}
    iv = load_intervals()[seg["interval"]]
    seg["fs_hz"] = (int(iv["sample_end"]) - int(iv["sample_start"])) / duration_s
    every = {**base["families"], **(families or {})}
    by_block: dict[str, dict[str, list[float] | None]] = {}
    for key, c in sorted(cell_specs(cells).items(), key=lambda kc: (kc[0][0], -1.0 if kc[0][1] is None else kc[0][1])):
        fam, lv = key
        if fam not in every:
            raise ValueError(f"cell {key}: no family {fam!r} in the spec")
        _check_cell(key, c, every)
        for tag in (c.block, *c.also):
            mine = by_block.setdefault(tag, {})
            if lv is None:
                mine[fam] = None
            else:
                levels = mine.setdefault(fam, [])
                assert levels is not None
                levels.append(lv)
    extra = dict(blocks or {})
    if set(extra) - set(by_block):
        raise ValueError(f"blocks {sorted(set(extra) - set(by_block))} have no cells")
    others = sorted(t for t in by_block if t != "main")
    spec_blocks = {}
    for tag, mine in sorted(by_block.items()):
        sb = 10 if tag == "main" else 11 + others.index(tag)
        given = extra.get(tag, {})  # a block given its realizations has no K, as the manifest's and E4-cal's oracle
        b = {"seed_block": sb, **({} if "realizations" in given else {"K": realizations}), **given, "cells": mine}
        if str(b.get("mode", "A")) != "A":
            raise ValueError(f"block {tag}: mode B is not simulated (no front end, no AGC)")
        spec_blocks[tag] = b
    ref = {k: v for k, v in base["survey_check"]["reference"]["A"].items() if k != "path"}  # no run 3 file read
    cleans = {"data": int(clean)} if isinstance(clean, int) else {str(k): int(v) for k, v in clean.items()}
    k_offsets = max(realizations, *cleans.values(),
                    *(max(e4._realizations(b), default=0) for b in spec_blocks.values()))  # fmt: skip
    spec = {**base, "id": experiment, "config_set": config_set_, "seed": seed, "confirmatory": confirmatory,
            "segments": {seg_key: seg}, "decim": 1, "fir_taps": 1, "max_channels": len(REAL) + len(GHOSTS),
            "min_locked_real": 1, "warmup_s": WARMUP_S, "pre_window_s": PRE_WINDOW_S, "onset_s": ONSET_S,
            "code_offsets": {"k": k_offsets, "min_sep_chips": 2.0},
            "families": every, "blocks": spec_blocks, "clean": cleans,
            "survey_check": {**base["survey_check"], "reference": {seg_key: ref}}, "pipelines": 1,
            "timeout_s": 60}  # fmt: skip
    if experiment == "E4-dev":
        spec["abort_on_gate_failure"] = False
    return {**spec, **(overrides or {})}


def segment(tmp: Path, spec: Mapping[str, Any]) -> e2.Segment:
    """The segment as e2._segment_survey returns it: REAL's satellites on channels 0-2, the ghosts on 3 and 4 with
    E4's parameters and seeds, on the interval's clock (undecimated), under the spec's one segment key. The recording
    is a sparse file, never read."""
    ((key, rec),) = spec["segments"].items()
    iv = load_intervals()[rec["interval"]]
    s0, s1, fs = int(iv["sample_start"]), int(iv["sample_end"]), float(rec["fs_hz"])
    path = tmp / "recording.iq"
    if not path.exists():
        with path.open("wb") as fh:
            fh.truncate(2 * s1)  # ibyte: I and Q one byte each; IQSource checks the length only
    src = IQSource(path=path, item_type="ibyte", fs_hz=fs, sample_start=s0, sample_end=s1)
    seed = int(spec["seed"])
    ghosts = [Disturbance("ghost", {"prn": prn, "doppler_hz": dop, "doppler_rate_hzps": 0.0, "chip0": 17.3 + 101.0 * i},
                          0.0, 0.0, float(spec["ghosts"]["cn0_db_hz"]), disturbance_seed(seed, 0, 0, i))
              for i, (prn, dop) in enumerate(GHOSTS)]  # fmt: skip
    prns = [p for p, _, _ in REAL] + [p for p, _ in GHOSTS]
    channels: dict[int, tuple[str, str, int]] = {ch: ("G", "1C", p) for ch, p in enumerate(prns)}
    expected = {p: d for p, d, _ in REAL} | dict(GHOSTS)
    return e2.Segment(key, src, TwinClock(fs, s0, 1, 0.0), SEGMENT["n0"], SEGMENT["line_excess_db"],
                      SEGMENT["agc_rms"], SEGMENT["analog_sd"], channels, list(range(len(REAL), len(prns))), ghosts,
                      SEGMENT["scale"], s0 / fs, expected)  # fmt: skip


def plan(spec: Mapping[str, Any], seg: e2.Segment) -> list[e4.Unit]:
    """The units as e4.plan_e4 plans them, without its check_spec; the tag's test_e4_run.py checks this."""
    offs = e4.code_offsets(spec)
    every = tuple(range(len(seg.ghosts)))

    def off(r: int) -> tuple[float, ...]:
        return tuple(float(x) for x in offs[:, r - 1])

    units = [e4.Unit(f"{seg.key}-clean-{layout}-r{r}", seg.key, "clean", "A", None, layout, r, None, None, 0, None,
                     None, off(r), every)
             for layout, n in sorted(spec.get("clean", {}).items()) for r in range(1, int(n) + 1)]  # fmt: skip
    cleans = {u.name for u in units}
    for tag, b in sorted(spec["blocks"].items()):
        mode, layout, sb = str(b.get("mode", "A")), str(b.get("ghosts", "data")), int(b["seed_block"])
        tau = float(spec["mode_b"]["tau_s"]) if mode == "B" else None
        scored = tuple(int(i) for i in b.get("scored_ghosts", every))
        for fam, lvs in sorted(b["cells"].items()):
            for lv in [None] if lvs is None else [float(v) for v in lvs]:
                for r in e4._realizations(b):
                    seed = e2._cell(spec, fam, 0.0 if lv is None else lv, r, sb)
                    name = f"{seg.key}-{tag}-{fam}{'' if lv is None else f'-{lv:g}'}-{mode}{e2._tau_tag(tau)}-r{r}"
                    clean = f"{seg.key}-clean-{layout}-r{r}"
                    pair = clean if mode == "A" and clean in cleans else None
                    units.append(
                        e4.Unit(name, seg.key, tag, mode, tau, layout, r, fam, lv, seed, sb, pair, off(r), scored)
                    )
    return units


# ------------------------------------------------------------------------------------------- the receiver
@dataclass(frozen=True)
class _Channel:
    """One channel of one unit as the loop ran it: the NCO phase (cycles) at each of the K + 1 dump stamps, per block
    (K) the prompt, early and late correlators at amplitude 1, the discriminator (cycles), C/N0 and lock, and the
    synthetic phase at the stamps (radians: what the dump's phase leaves out, `_Receiver._dump`)."""

    phi_next: FloatArray
    prompt: ComplexArray
    early: ComplexArray
    late: ComplexArray
    d: FloatArray
    cn0: FloatArray
    lock: FloatArray
    x_syn: FloatArray


class _Receiver:
    """e2._inject_receive replaced: the tracks of the unit's own disturbance list and its cell, from the simulated
    loop. `simulate` runs the loop for a group of units; a call returns the unit's twin, its channels in `unlocked`
    excluded at the warm-up (the lock policy: every ghost, and min_locked_real real channels)."""

    def __init__(self, spec: Mapping[str, Any], seg: e2.Segment, cells: Mapping[CellKey, CellSpec], seed: int,
                 unlocked: Mapping[str, Sequence[int]], *, clips: Mapping[str, tuple[int, int]] | None = None,
                 faults: Mapping[str, Sequence[GhostFault]] | None = None,
                 unlocked_at: Mapping[tuple[str, int], Sequence[int]] | None = None) -> None:  # fmt: skip
        self.spec, self.seg, self.cells, self.seed, self.unlocked = spec, seg, dict(cells), seed, unlocked
        self.unlocked_at = dict(unlocked_at or {})
        self.clips, self.faults = dict(clips or {}), {k: tuple(v) for k, v in (faults or {}).items()}
        fs, s0 = seg.clock.fs_native_hz, seg.clock.sample_start
        self.k = int(round((seg.source.sample_end - s0) / fs / T)) - 1  # blocks: every stamp before the twin's end
        spb = fs * T
        # the receiver's sample counts from the twin's first sample (TwinClock.native_index adds sample_start)
        self.stamps = {ch: (1 + 1009 * ch + np.rint(spb * np.arange(self.k + 1))).astype(np.uint64)
                       for ch in seg.channels}  # fmt: skip
        self.mids = {ch: s[:-1] + (s[1:] - s[:-1]) // 2 for ch, s in self.stamps.items()}  # mid-block sample counts
        self.onset = seg.t0 + float(spec["onset_s"])
        self.warm = seg.t0 + float(spec["warmup_s"])
        self.cn0 = {ch: GHOST_CN0_DBHZ if ch in seg.ghost_ch else REAL[ch][2] for ch in seg.channels}
        self.runs: dict[str, dict[int, _Channel]] = {}
        self.ghosts: dict[str, list[GhostSpec]] = {}
        self.ds: dict[str, list[Disturbance]] = {}

    def _cell(self, u: e4.Unit) -> CellSpec | None:
        """The unit's cell; a clean twin has none."""
        if u.family is None:
            return None
        key = (u.family, None if u.level is None else float(u.level))
        c = self.cells.get(key)
        if c is None or u.block not in (c.block, *c.also):
            raise ValueError(f"{u.name}: cell {key} of block {u.block} is not in `cells`")
        return c

    def _native(self, stamps: NDArray[np.uint64]) -> NDArray[np.int64]:
        return np.rint(self.seg.clock.native_index(stamps)).astype(np.int64)

    def _t(self, ch: int) -> FloatArray:
        return self.seg.clock.file_time(self.stamps[ch])

    def _e4_phase(self, u: e4.Unit, ch: int) -> tuple[FloatArray, FloatArray]:
        """E4's own phase processes on channel ch at the stamps and at mid-block (radians): a ghost's screen and the
        common phases after the ghosts (its GhostSpec's, less its plain phase), a real satellite's every common
        phase."""
        fs = self.seg.clock.fs_native_hz
        at, mid = self._native(self.stamps[ch]), self._native(self.mids[ch])
        if ch in self.seg.ghost_ch:
            g = self.ghosts[u.name][self.seg.ghost_ch.index(ch)]
            flat = e4.plain(g)
        else:
            phases = tuple(d for d in self.ds[u.name] if d.kind in PHASE_KINDS)
            flat = GhostSpec(1, 0.0, 0.0, 0.0, 0.0, 0)
            g = replace(flat, after=phases)
        if g == flat:
            return np.zeros(at.size), np.zeros(mid.size)
        return (ghost_phase_rad(g, at, fs) - ghost_phase_rad(flat, at, fs),
                ghost_phase_rad(g, mid, fs) - ghost_phase_rad(flat, mid, fs))  # fmt: skip

    def _beat(self, u: e4.Unit, tone: Tone, ch: int) -> float | None:
        g = self.seg.ghost_ch.index(ch) if ch in self.seg.ghost_ch else None
        if tone.beats_hz is not None:
            return None if g is None else float(tone.beats_hz[g])
        f_j = float(self.spec["families"][str(u.family)]["f_hz"])
        return e4.beat_hz(f_j, float(self.seg.expected_doppler_hz[self.seg.channels[ch][2]]))

    def simulate(self, units: Sequence[e4.Unit]) -> None:
        """Runs the loop for a group of units, on draws shared as E4's twins share them: a realization's ghosts have one
        thermal draw in its clean twin and in every cell, the real satellites one draw in every unit, every channel
        one bit sequence. A jammed unit's interference, tone and synthetic phases are its own draws, keyed by its
        block, family and level (`_cell_key`: adding a cell redraws nothing else), realization and channel; E4's own
        processes are E4's draws. So the twins are identical before the onset. The loop's input is the true phase at
        mid-block (the block average to second order)."""
        rows = [(u, ch) for u in units for ch in sorted(self.seg.channels)]
        k = self.k
        noise = np.empty((3, len(rows), k), dtype=np.complex128)  # prompt, then the two early/late parts
        bits = np.empty((len(rows), k))
        theta = np.zeros((len(rows), k))  # the loop's input: the true phase at mid-block, cycles
        x_syn: list[FloatArray] = []
        for u in units:
            self.ds[u.name] = e4.disturbances(self.spec, self.seg, u)
            self.ghosts[u.name] = ghost_specs(self.ds[u.name])
        for i, (u, ch) in enumerate(rows):
            g = self.seg.ghost_ch.index(ch) if ch in self.seg.ghost_ch else None
            cn0_hz = 10 ** (self.cn0[ch] / 10)
            rk = u.realization if g is not None else 0  # the recording's satellites: one draw in every unit
            w = thermal_noise(np.random.default_rng([self.seed, 0, rk, ch]), (3, k), cn0_hz, T)
            x_at, x_mid = self._e4_phase(u, ch)
            s_at, s_mid = np.zeros(k + 1), np.zeros(k)
            c = self._cell(u)
            if c is not None:
                ck, r = _cell_key(u.block, str(u.family), u.level), u.realization
                t_at, t_mid = self._t(ch), self.seg.clock.file_time(self.mids[ch])
                after = t_at[:-1] >= self.onset
                env = (np.sqrt(envelope_sq(self.spec["families"][str(u.family)], u.seed, t_mid)) if c.envelope
                       else np.ones(k))  # fmt: skip
                white = tone = env
                if c.gate is not None:  # the pulse gate on the additive part (an ungated cell skips this)
                    g_white, g_tone = gate_gains(c.gate, unit_gate_start(c.gate, u, self.ds[u.name]), t_at)
                    white, tone = env * g_white, env * g_tone
                if c.ratio > 0:
                    j = thermal_noise(np.random.default_rng([self.seed, 1, ck, r, ch]), (3, k), cn0_hz, T)
                    w = w + np.sqrt(c.ratio) * j * (after * white)
                beat = None if c.tone is None else self._beat(u, c.tone, ch)
                if c.tone is not None and beat is not None:
                    psi = np.random.default_rng([self.seed, 3, ck, r, ch]).uniform(0.0, 2 * np.pi)
                    a = tone_amplitude(self.cn0[ch], c.tone.ratio)
                    w[0] = w[0] + a * np.exp(1j * (2 * np.pi * beat * t_mid + psi)) * (after * tone)
                both = np.concatenate([t_at, t_mid])
                if c.ghost_phase is not None and g is not None:
                    x = phase_rad(c.ghost_phase, both, self.onset, self.seed, [4, ck, r, g])
                    s_at, s_mid = s_at + x[: k + 1], s_mid + x[k + 1 :]
                if c.common_phase is not None:
                    x = phase_rad(c.common_phase, both, self.onset, self.seed, [5, ck, r])
                    s_at, s_mid = s_at + x[: k + 1], s_mid + x[k + 1 :]
            noise[:, i] = w
            theta[i] = (x_mid + s_mid) / (2 * np.pi)
            x_syn.append(s_at)
            rng = np.random.default_rng([self.seed, 2, ch])
            bits[i] = 1.0 if g is not None and self.ghosts[u.name][g].dataless else random_bits(rng, k, int(
                rng.integers(20)))  # fmt: skip
        out = track(SIM, theta, noise[0], bits=bits)
        rot = np.exp(-2j * np.pi * out.psi)
        sig = 0.5 * bits * np.exp(2j * np.pi * theta) * rot  # the early and late signal at half a chip
        early = sig + (0.5 * noise[0] + E_W1 * noise[1]) * rot
        late = sig + (0.5 * noise[0] + L_W1 * noise[1] + L_W2 * noise[2]) * rot
        phi_next = np.concatenate([out.phi, (out.phi[:, -1] + T * out.freq_hz[:, -1])[:, None]], axis=1)
        for i, (u, ch) in enumerate(rows):
            self.runs.setdefault(u.name, {})[ch] = _Channel(phi_next[i], out.prompt[i], early[i], late[i], out.d[i],
                                                            out.cn0_dbhz[i], out.lock[i], x_syn[i])  # fmt: skip

    def _dump(self, u: e4.Unit, ch: int, c: _Channel, *, unlocked: bool = False) -> pa.Table:
        """Channel ch of unit u as GNSS-SDR dumps it (`iw_synth.dump_from_track`'s convention). The signal's true
        phase is theta_nom + X: theta_nom its nominal carrier (a ghost's plain phase, `e4.plain`), X its phase
        processes (E4's own and the cell's synthetic ones, X_syn). The dump's accumulated phase is
        -acc = theta_nom + 2 pi phi - X_syn, phi the NCO phase at the stamp, so E4's ghost truth, -acc - theta_g over
        2 pi with theta_g E4's phase (which holds E4's own processes), is phi - X / 2 pi: the tracking error against
        the signal's whole true phase. An unlocked channel's lock statistic reads 0 up to the warm-up's end, as a
        channel that failed the warm-up check. A ghost's faults (`GhostFault`) move its accumulated phase alone."""
        clock, k = self.seg.clock, self.k
        stamps, t = self.stamps[ch], self._t(ch)
        prn = self.seg.channels[ch][2]
        phi = c.phi_next
        if ch in self.seg.ghost_ch:
            gi = self.seg.ghost_ch.index(ch)
            g = self.ghosts[u.name][gi]
            theta = ghost_phase_rad(e4.plain(g), self._native(stamps), clock.fs_native_hz)
            for f in self.faults.get(u.name, ()):
                if f.ghost == gi:
                    phi = phi + f.offset_cyc(t, self.onset)
        else:
            theta = 2 * np.pi * self.seg.expected_doppler_hz[prn] * t + 0.3 * ch
        acc = -(theta + 2 * np.pi * phi - c.x_syn)

        def lagged(x: NDArray[Any]) -> NDArray[Any]:  # row j carries block j - 1's; row 0 a block before the series
            return np.r_[np.zeros(1, dtype=x.dtype), x]

        p = np.asarray(lagged(c.prompt), dtype=np.complex128)
        ce = lagged(gnsssdr_code_err(c.early, c.late))
        lock = lagged(c.lock)
        if unlocked:
            lock = np.where(t < self.warm, 0.0, lock)
        cols: dict[str, object] = {name: None for name in TRACK_STREAM.names}
        cols |= {
            "run_id": [u.name] * (k + 1), "channel": np.full(k + 1, ch), "sys": ["G"] * (k + 1),
            "prn": np.full(k + 1, prn), "signal": ["1C"] * (k + 1), "k": np.arange(k + 1), "sample_count": stamps,
            "t_rx_s": t, "abs_ve": np.zeros(k + 1), "abs_e": AMP * np.abs(lagged(c.early)), "abs_p": AMP * np.abs(p),
            "abs_l": AMP * np.abs(lagged(c.late)), "abs_vl": np.zeros(k + 1), "prompt_i": AMP * p.real,
            "prompt_q": AMP * p.imag, "acc_phase_rad_f32": acc.astype(np.float32), "acc_phase_rad": acc,
            "dop_hz": np.full(k + 1, self.seg.expected_doppler_hz[prn]), "dop_rate_hzps": np.zeros(k + 1),
            "code_freq_chips": np.full(k + 1, 1.023e6), "code_rate_chipsps2": np.zeros(k + 1),
            "carr_err": lagged(c.d), "carr_err_filt": lagged(c.d), "code_err_chips": ce, "code_err_filt": ce,
            "cn0_dbhz": lagged(np.nan_to_num(c.cn0, nan=0.0)), "lock_test": lock, "t_int_s": np.full(k + 1, T),
        }  # fmt: skip
        return build(TRACK_STREAM, cols, k + 1)

    def __call__(self, ctx: e2.Context, u: e4.Unit, *, keep: Path | None = None,
                 ds: Sequence[Disturbance] | None = None, max_attempts: int | None = None,
                 free_failed_dumps: bool = False) -> tuple[Twin, None]:  # fmt: skip
        """One twin. It takes e2._inject_receive's keywords and no others (a misspelt one raises TypeError); a
        simulated receiver, run once, ignores max_attempts and free_failed_dumps. On a Twin that has `warmup` and
        `excluded`, the warm-up statistics of the one attempt (twin.warmup_stats on every channel, the unlocked ones
        failing the lock test) and the unlocked channels' tracks set aside are filled in."""
        assert ds is not None and keep is None
        if ghost_specs(ds) != self.ghosts[u.name]:
            raise RuntimeError(f"{u.name}: the runner's disturbance list is not the one simulated")
        run = self.runs.pop(u.name)
        if u.name in self.clips:  # a clip on demand: the injector's ClipError, before any output (E4 records it)
            raise ClipError(*self.clips[u.name])
        entry = getattr(ctx, "reserve", {}).get(u.name, {}).get("entry", u.realization)  # the reserve's, or r's
        dropped = sorted(set(self.unlocked.get(u.name, ())) | set(self.unlocked_at.get((u.name, entry), ())))
        tracks = {ch: self._dump(u, ch, c) for ch, c in sorted(run.items()) if ch not in dropped}
        real = [ch for ch in tracks if ch not in self.seg.ghost_ch]
        lock_ok = all(ch in tracks for ch in self.seg.ghost_ch) and len(real) >= int(self.spec["min_locked_real"])
        obs = pa.concat_tables([track_as_obs(tracks[ch].take(pa.array(np.arange(0, tracks[ch].num_rows, 20))),
                                             source_id="e4", receiver_id=u.name) for ch in real])  # fmt: skip
        src = self.seg.source
        report = InjectionReport(self.seg.n0, {}, 0, hashlib.sha256(u.name.encode()).hexdigest(), "",
                                 src.sample_end - src.sample_start, (), {"total": 0.0})  # fmt: skip
        art = RunArtifacts(ctx.work / u.name, "synthetic", ctx.work / u.name / "gnss-sdr.log", 0, {}, None, 0.0)
        fields = {f.name for f in dataclasses.fields(Twin)}
        extra: dict[str, Any] = {}
        if fields & {"excluded", "warmup"}:
            aside = {ch: self._dump(u, ch, run[ch], unlocked=True) for ch in dropped}
            if "excluded" in fields:
                extra["excluded"] = aside
            stats = getattr(twin_module, "warmup_stats", None)
            if "warmup" in fields:
                extra["warmup"] = [] if stats is None else [
                    stats({**tracks, **aside}, self.seg.channels, self.warm,
                          expected_doppler_hz=self.seg.expected_doppler_hz)]  # fmt: skip
        return Twin(u.name, report, art, tracks, obs, attempts=1, unlocked=dropped, lock_ok=lock_ok, **extra), None


# ------------------------------------------------------------------------------------------------ the run
def spec_file(run_dir: Path) -> Path:
    """Where build_synthetic_run writes the run's spec: beside its directory, as <run id>.yaml."""
    return run_dir.parent / f"{run_dir.name}.yaml"


def _check_on_demand(spec: Mapping[str, Any], seg: e2.Segment, units: Sequence[e4.Unit],
                     clips: Mapping[str, tuple[int, int]],
                     faults: Mapping[str, Sequence[GhostFault]]) -> None:  # fmt: skip
    """The clips and ghost faults a run can hold (`build_synthetic_run`), before any unit: each on a jammed unit of
    the plan (a clean twin carries no interference to clip, and its truth is every cell's reference); a clip of at
    least one value from a sample at or after 0, on a pulsed twin (e4.run_jammed records only a pulsed twin's clip,
    and any other fails its unit); a fault not on a clipped twin (never received), on a ghost of the layout, ramped
    under ghost_truth's reset step (RESET_STEP_CYC in one record) and inside the scored span (onset + settle to the
    twin's end)."""
    by_name = {u.name: u for u in units}
    onset, end, _ = e4._times(seg, spec)

    def jammed(name: str, what: str) -> None:
        u = by_name.get(name)
        if u is None:
            raise ValueError(f"{name}: not a unit of the plan, so it holds no {what}")
        if u.family is None:
            raise ValueError(f"{name}: a clean twin holds no {what} (no interference; its truth is every cell's "
                             "reference)")  # fmt: skip

    for name, (count, first) in clips.items():
        jammed(name, "clip")
        if int(count) < 1 or int(first) < 0:
            raise ValueError(f"{name}: a clip has a count of at least one and a first sample at or after 0, not "
                             f"{count} and {first}")  # fmt: skip
        if e4.family_kind(spec, str(by_name[name].family)) not in e4.PULSED:
            raise ValueError(f"{name}: not a pulsed twin, so R2's runner would raise its clip, not record it "
                             f"(e4.run_jammed)")  # fmt: skip
    for name, fs in faults.items():
        jammed(name, "ghost fault")
        if name in clips:
            raise ValueError(f"{name}: a clipped twin is not received, so it holds no ghost fault")
        for f in fs:
            if f.ghost not in range(len(seg.ghosts)):
                raise ValueError(
                    f"{name}: ghost {f.ghost} is not one of the layout's ghosts 0 to {len(seg.ghosts) - 1}"
                )
            step = abs(f.cycles) * T / f.ramp_s if f.ramp_s > 0 else np.inf
            if not step < RESET_STEP_CYC:
                raise ValueError(f"{name}: a ramp of {f.ramp_s} s moves the truth {step:g} cycle in one record, at or "
                                 f"above ghost_truth's reset step ({RESET_STEP_CYC} cycle)")  # fmt: skip
            t0, lo = onset + f.after_onset_s, onset + e2.SETTLE_S
            if not (lo <= t0 and t0 + f.ramp_s <= end):
                raise ValueError(f"{name}: a fault from {t0:g} s to {t0 + f.ramp_s:g} s is outside the scored span "
                                 f"[{lo:g}, {end:g}] s")  # fmt: skip


def build_synthetic_run(
    tmp_path: Path,
    *,
    cells: Cells = CELLS,
    realizations: int = 6,
    duration_s: float = 25.0,
    clean: int | Mapping[str, int] = 5,
    experiment: str = "E4-dev",
    unlocked: Mapping[str, Sequence[int]] | None = None,
    seed: int = 1,
    interval: str | None = None,
    families: Mapping[str, Mapping[str, Any]] | None = None,
    overrides: Mapping[str, Any] | None = None,
    blocks: Mapping[str, Mapping[str, Any]] | None = None,
    config_set: str | None = None,
    preregistered: Mapping[str, Mapping[str, str]] | None = None,
    pulsed_cw_reading: bool = False,
    clips: Mapping[str, tuple[int, int]] | None = None,
    ghost_faults: Mapping[str, Sequence[GhostFault]] | None = None,
    unlocked_at: Mapping[tuple[str, int], Sequence[int]] | None = None,
) -> Path:
    """A synthetic E4 run at tmp_path/results/<experiment>/<run id>, its spec at spec_file(run_dir); manifest.json
    is written when the CLI would write it (the gates pass, or abort_on_gate_failure is false, as the dev spec sets).
    `cells` maps each (family, level) to a white ratio or a CellSpec (`Cells`); `unlocked` names, per unit, channels
    excluded at the warm-up; `seed` is the simulation's (the spec's root seeds only the plan's records and E4's own
    processes, as no injection runs); `preregistered` is a confirmatory run's pre-registration record (PREREGISTERED
    by default). The rest are off by default, and checked before any unit but the last:
    - `pulsed_cw_reading`: e4.pulsed_cw_line_power's record for every pulsed CW unit and scored ghost in the plan's
      order, in pulsed_cw_reading.json before any unit and in the summary;
    - `clips` (unit to (count, first_sample)): the simulated receiver raises inject.pipeline's ClipError for that
      pulsed twin in place of any output, so E4's runner records the clip and its cell keeps no truth (`e4._clipped`);
    - `ghost_faults` (unit to its GhostFaults): slips and error increments in a jammed unit's ghosts;
    - `unlocked_at` ((unit, entry) to channels): channels excluded at the warm-up only while the unit runs on that
      code-phase entry (its realization's, or the one the lock reserve gave its group), where `unlocked` holds on
      every entry. A spec with `lock_reserve` replaces a group whose scored ghost missed; one without runs the plan
      once.
    The remaining arguments are synthetic_spec's."""
    spec = synthetic_spec(cells=cells, realizations=realizations, duration_s=duration_s, clean=clean,
                          experiment=experiment, interval=interval, families=families, overrides=overrides,
                          blocks=blocks, config_set=config_set)  # fmt: skip
    record = PREREGISTERED if preregistered is None else preregistered
    seg = segment(tmp_path, spec)
    units = plan(spec, seg)
    _check_on_demand(spec, seg, units, clips or {}, ghost_faults or {})
    run_dir = tmp_path / "results" / str(spec["id"]) / run_id(spec)
    run_dir.mkdir(parents=True)
    spec_file(run_dir).write_text(yaml.safe_dump(spec, sort_keys=True))
    confirmatory = bool(spec["confirmatory"])
    started: dict[str, Any] = {"git_describe": DESCRIBE, "started_utc": STARTED_UTC, "confirmatory": confirmatory}
    if confirmatory:  # e4.run_e4 records the pre-registration of a confirmatory run only
        started["preregistered"] = record
    (run_dir / "started.json").write_text(json.dumps(started) + "\n")
    work = tmp_path / "work"
    work.mkdir()
    rx_spec = receiver_spec(spec, template=str(spec.get("template", "1C")))
    ctx = e4.Context(dict(spec), run_dir, work, DESCRIBE, rx_spec, {seg.key: seg}, {}, {}, {},
                     plan={u.name: u for u in units})  # fmt: skip
    readings = None
    if pulsed_cw_reading:  # the pulsed CW reading, before any unit: its file now, the summary's key with the tail
        pulsed = [u for u in units if u.family is not None and e4.family_kind(spec, u.family) == "pulsed_cw"]
        readings = [e4.pulsed_cw_line_power(spec, seg, u, g).record() for u in pulsed for g in u.scored]
        (run_dir / "pulsed_cw_reading.json").write_text(json.dumps(jsonable(readings), indent=2, sort_keys=True) + "\n")
    rx = _Receiver(spec, seg, cell_specs(cells), seed, unlocked or {}, clips=clips, faults=ghost_faults,
                   unlocked_at=unlocked_at)  # fmt: skip
    per = max(1, CHUNK_ROWS // len(seg.channels))

    def run_units(c: e4.Context, us: Sequence[e4.Unit]) -> None:
        """e4.run_units with the simulated loop: clean twins first, as their truth and tracks serve C-1 and
        G-identity. The draws are keyed, not ordered, so how the units are grouped for track() changes nothing."""
        order = [*(u for u in us if u.block == "clean"), *(u for u in us if u.block != "clean")]
        for group in (order[i : i + per] for i in range(0, len(order), per)):
            rx.simulate(group)
            for u in group:
                (e4.run_clean if u.block == "clean" else e4.run_jammed)(c, u)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(e2, "_inject_receive", rx)
        mp.setattr(e4, "_room", lambda ctx, u: None)  # the 40 GB reserve guards real runs; this one keeps a few MB
        units = e4.lock_reserve(ctx, units, run_units)  # the reserve under the spec's lock_reserve, as run_e4
        summary, gates = e4.aggregate(ctx, units)
    # run_e4's tail
    if readings is not None:
        summary["pulsed_cw_reading"] = e4.reading_after(readings, ctx.rounds)
    summary["preregistered"] = record if confirmatory else None
    summary["survey_check"] = {seg.key: e4.check_survey(spec, seg)}
    summary["receivers"] = {"overrides": dict(rx_spec.overrides), "image": rx_spec.image, "patch_id": rx_spec.patch_id}
    summary["gates"] = {g.gate + sfx: {"passed": g.passed, **jsonable(g.details)} for sfx, g in gates}
    (run_dir / "summary.json").write_text(json.dumps(jsonable(summary), indent=2, sort_keys=True) + "\n")
    failed = [g for _, g in gates if not g.passed]
    if not failed or not spec.get("abort_on_gate_failure", True):  # the CLI's manifest: the runner returned
        write_manifest(run_dir, dict(spec), DESCRIBE, [], {"total": 0.0},
                       {"units": len(units), "gates_failed": len(failed)}, STARTED_UTC, jsonable(summary))  # fmt: skip
    return run_dir
