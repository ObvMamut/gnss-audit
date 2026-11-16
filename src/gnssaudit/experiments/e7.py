"""E7's runner: a pre-registered test of E3's capture reading, on E3's machinery (`experiments.e3`, imported and never
edited: E3's analysis record pins src/gnssaudit).

What differs from E3
- **Sets and roots.** `E7` (confirmatory) and `E7-dev` (development data, never confirmatory), each on its own root
  (ROOT_E7, DEV_ROOT_E7). Set B, segment B and the pulsed families are refused before anything is read.
- **Configurations.** Names `<loop>-a<alpha>[-stock]`. A confirmatory run receives every twin under exactly E7_CONFIGS:
  the baseline, the default-loop anchor, T = 20 ms, and the baseline under GNSS-SDR's stock carrier lock-fail limit
  (STOCK_LOCK, read beside: it decides nothing). Each receive keeps E3's records and each ghost's tracking episodes.
- **Families.** Swept CW with `f_hz` (the sweep's centre) and optional `offset_s`. `lock_points` gives each family's
  despread spacing, its lock-point grid and every ghost's signed distance to its nearest lock point, as s54 reads them.
- **The ghosts' rate.** `ghosts.doppler_rate_hzps`, one per ghost, 0 by default (`with_rates`). E2, E3, E4 never use it.
- **A second receiver** (`second_receiver: {kind, pll_bw_hz, configs}`), exploratory: `gnssaudit.sdr.pocket.track_twin`
  reads each twin after the GNSS-SDR receives (`second_receive`); a failure is recorded and the unit goes on.
- **The completion clause** (`check_design`): PREREGISTERED_E7 committed before the start, the spec as committed, and
  the analysis record's pins at HEAD (`check_analysis_pins`).
- **Planning** (`plan_summary`): the spec validated and planned and its storage estimated, with no run and no data.

Every result carries LABEL.
"""

from __future__ import annotations

import errno
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from gnssaudit.experiments import Outcome, e2, e3, e4
from gnssaudit.experiments.e0b import loop_cell
from gnssaudit.experiments.twin import inject_twin, jsonable, receiver_spec
from gnssaudit.gates import GateFailure
from gnssaudit.inject import Disturbance
from gnssaudit.inject.families import disturbance_seed, ghost_chips_at, ghost_specs
from gnssaudit.io.fairdata import StorageGuardError, require_free
from gnssaudit.paths import results_root
from gnssaudit.registry import load_intervals
from gnssaudit.sdr.lock import stock_rule
from gnssaudit.truth.ghost import GAP_SPACINGS, reference_spacing
from gnssaudit.truth.rxtime import TwinClock

LABEL = e3.LABEL  # E3's label
CONFIG_SETS = ("E7", "E7-dev")  # the confirmatory run and its development data; nothing else
DEV_SET = "E7-dev"
DEV_ROOT_E7 = 20261115  # E7-dev's root
ROOT_E7 = 20261116  # E7's root; experiments/E7.yaml draws from it
DESIGN_REF = e3.DESIGN_REF  # the spec key naming the local branch E7's design commits are on
PREREGISTERED_E7 = {  # committed strictly before a confirmatory start, at E7's design commit
    "rules": e4.RULES_DOC,
    "spec": "experiments/E7.yaml",
    "analysis": "registry/e7-analysis.yaml",
}
BASELINE = "bn15-t1-a0.002"  # E3's baseline: the 15 Hz, 1 ms loop at the stock alpha
STOCK_SUFFIX = "-stock"
E7_CONFIGS = (BASELINE, "default-a0.002", "bn15-t20-a0.002", BASELINE + STOCK_SUFFIX)
LOOPS = (*e3.LOOP_CELLS, e3.ANCHOR[0])  # E3's three C/A loop cells and the anchor's default loop
# The stock variant runs GNSS-SDR v0.0.22's own carrier lock-fail limit (5000; gnss_sdr_flags.cc:44-53) instead of the
# twin runs' 1000000 (receiver_overrides); FLL pull-in and every other key stay as the twin runs set them
STOCK_LOCK = {
    t: {f"Tracking_{t}.max_carrier_lock_fail": str(stock_rule(t).max_carrier_lock_fail)} for t in ("1C", "L5")
}
STOPPED_S = 1.0  # a ghost's records that end this long before the twin does: lost, and not re-acquired
SECOND_RECEIVER = "second_receiver"  # the spec key: {kind, pll_bw_hz, configs}
SECOND_RX_KINDS = ("pocketsdr",)  # gnssaudit.sdr.pocket: Pocket SDR's libsdr, pinned, BSD-2
SECOND_RX_DIR = "second_receiver"  # in the unit's folder: whatever track_twin writes
SECOND_RX_B_PER_GHOST = 2_000_000  # the storage estimate's allowance per ghost per twin
SHM_WAIT_S = 3600.0  # how long a twin waits for room on /dev/shm before the storage guard's stop stands
SHM_POLL_S = 30.0  # how often it looks again


# ------------------------------------------------------------------------------------- configurations
@dataclass(frozen=True)
class E7Config(e3.ReceiverConfig):
    """One receive of a twin, as E3's (`e3.ReceiverConfig`), optionally under the stock lock-fail limit."""

    stock_lock: bool = False

    def overrides(self, template: str) -> dict[str, str]:
        base = super().overrides(template)
        return {**base, **STOCK_LOCK[template]} if self.stock_lock else base


def _config(name: str, template: str) -> E7Config:
    loop, sep, a = name.removesuffix(STOCK_SUFFIX).rpartition("-a")
    try:
        alpha = float(a)
    except ValueError:
        alpha = math.nan
    if not sep or loop not in LOOPS:
        raise ValueError(f"configuration {name!r} is not <loop>-a<alpha>[{STOCK_SUFFIX}] with a loop of {LOOPS}"
                         + (f" ({e3.DROPPED[loop]})" if loop in e3.DROPPED else ""))  # fmt: skip
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"configuration {name!r}: alpha {a} must lie in (0, 1]")
    stock = name.endswith(STOCK_SUFFIX)
    canonical = e3.config_name(loop, alpha) + (STOCK_SUFFIX if stock else "")
    if canonical != name:
        raise ValueError(f"configuration {name!r} is written {canonical!r}")
    if stock and template not in STOCK_LOCK:
        raise ValueError(f"configuration {name!r}: no stock lock-fail limit for template {template!r}")
    cell = loop_cell(loop, template)
    return E7Config(name, cell, alpha, cell.t_s, e3.configured_bn_eff_hz(cell, template), stock)


def receive_configs(spec: dict[str, Any] | Any) -> list[E7Config]:
    """The spec's configurations, a list of names `<loop>-a<alpha>[-stock]` received in the spec's order: a loop of
    E3's cells or the anchor's default loop at a C/N0 smoother alpha, `-stock` for GNSS-SDR's own lock-fail limit. An
    unknown or dropped loop, an alpha outside (0, 1], a name not written as `e3.config_name` writes it, and a
    repeated or empty list are refused."""
    names = [str(x) for x in spec["configurations"]]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"configurations {names} must be non-empty and distinct")
    template = str(spec.get("template", "1C"))
    return [_config(n, template) for n in names]


# ------------------------------------------------------------------------------------------ lock points
CA_PERIOD_S = Fraction(1, 1000)  # the C/A code repeats every 1 ms: its lines sit every 1 kHz
LOCK_T_S = 1e-3  # the Costas lock points are read at T = 1 ms, the baseline's and the anchor's T


def _q(x: float) -> Fraction:
    """A float as the decimal it was written as (1e-4 is 1/10000)."""
    return Fraction(repr(float(x)))


def _gcd(a: Fraction, b: Fraction) -> Fraction:
    d = a.denominator * b.denominator // math.gcd(a.denominator, b.denominator)
    return Fraction(math.gcd(int(a * d), int(b * d)), d)


@dataclass(frozen=True)
class LockPoints:
    """A swept CW's despread lines and the Costas loop's lock points (`lock_points`), in Hz."""

    despread_spacing_hz: float
    grid_step_hz: float | None  # 1 / (2T); None when no common grid exists
    grid_offset_hz: float | None  # the lock points sit at grid_offset + k grid_step, the offset in [0, grid_step)
    delta_hz: tuple[float | None, ...]  # per ghost: f_g - its nearest lock point, on (-step / 2, step / 2]


def lock_points(span_hz: float, period_s: float, f_hz: float, ghosts_hz: Sequence[float],
                t_s: float = LOCK_T_S) -> LockPoints:  # fmt: skip
    """The lock points of a sawtooth sweep (`sim.despread.swept_cw`: f0 + span frac((t + offset) / P), f0 = f_hz -
    span / 2) for a Costas loop at T, and each ghost's signed distance delta = f_g - p to the nearest one, p.

    s54's reading (`review/s54_e3_capture.py`, comb, despread, costas_grid, lock_point), in exact decimals: the sweep
    advances f0 P + span P / 2 = f_hz P cycles per period P, so its lines sit at (f_hz P + n) / P; despread by the C/A
    code (lines every 1 kHz) they sit every s = gcd(1 / P, 1 kHz) from the same offset; a Costas loop at T is still
    when every line turns by a multiple of half a cycle per record, which needs s a multiple of 1 / (2T): then the lock
    points are the despread offset plus multiples of 1 / (2T) (500 Hz at 1 ms), else there is no common grid (None).
    A ghost midway between two lock points (|delta| = 250 Hz at 1 ms) takes delta = +250 (s54's rounding, half to
    even, may name the other point, at the same distance). The offset timing (`offset_s`) moves no line."""
    period = _q(period_s)
    advance = _q(f_hz) * period  # (f_hz - span / 2) P + span P / 2
    line_offset = (advance - math.floor(advance)) / period
    spacing = _gcd(1 / period, 1 / CA_PERIOD_S)
    t = _q(t_s)
    if (2 * spacing * t).denominator != 1:
        return LockPoints(float(spacing), None, None, tuple(None for _ in ghosts_hz))
    step = 1 / (2 * t)
    offset = line_offset % spacing % step
    deltas = []
    for g in ghosts_hz:
        r = (_q(g) - offset) % step
        deltas.append(float(r if r <= step / 2 else r - step))
    return LockPoints(float(spacing), float(step), float(offset), tuple(deltas))


def family_lock_points(spec: dict[str, Any] | Any, ghosts_hz: Sequence[float],
                       t_s: float = LOCK_T_S) -> dict[str, dict[str, Any]]:  # fmt: skip
    """`lock_points` of every swept CW of the spec, for the ghosts at ghosts_hz (the survey's Dopplers), by family."""
    out = {}
    for fam, p in spec["families"].items():
        if e4.family_kind(spec, fam) != "swept_cw":
            continue
        span, period, f_hz = float(p["span_hz"]), float(p["period_s"]), float(p.get("f_hz", 0.0))
        lp = lock_points(span, period, f_hz, ghosts_hz, t_s)
        out[fam] = {"span_hz": span, "period_s": period, "f_hz": f_hz, "t_s": t_s,
                    "despread_spacing_hz": lp.despread_spacing_hz, "grid_step_hz": lp.grid_step_hz,
                    "grid_offset_hz": lp.grid_offset_hz, "delta_hz": list(lp.delta_hz)}  # fmt: skip
    return out


# -------------------------------------------------------------------------------------- the ghosts' rate
def ghost_rates(spec: dict[str, Any] | Any) -> tuple[float, ...]:
    """`ghosts.doppler_rate_hzps`, one finite rate per ghost (Hz/s; all 0.0 by default): ghost i's carrier Doppler is
    f_D + rate t, t recording time (`inject.GhostSpec`). A list of another length, or a value that is not a finite
    number, is refused."""
    g = spec["ghosts"]
    n = len(g["doppler_hz"])
    rates = g.get("doppler_rate_hzps", [0.0] * n)
    if not isinstance(rates, list) or len(rates) != n or not all(_finite(r) for r in rates):
        raise ValueError(f"ghosts.doppler_rate_hzps {rates!r} must list {n} finite rates (Hz/s), one per ghost")
    return tuple(float(r) for r in rates)


def with_rates(spec: dict[str, Any] | Any, seg: e2.Segment) -> e2.Segment:
    """E2's survey segment (`e2._segment_survey`, whose ghosts it draws at rate 0) with ghost i at the spec's rate i:
    the injector draws it (`e4.disturbances` keeps the params, `GhostSpec.of` reads the rate) and its truth reads it
    (`e4._truth` builds the GhostSpec from the same disturbances). The warm-up check's expected Doppler of each ghost
    PRN becomes its Doppler at the end of the warm-up, f_D + rate (t0 + warmup_s). Without the key, seg itself: E2, E3
    and E4 never call this, so their ghosts are untouched."""
    if "doppler_rate_hzps" not in spec["ghosts"]:
        return seg
    rates = ghost_rates(spec)
    if len(rates) != len(seg.ghosts):
        raise ValueError(f"segment {seg.key}: {len(seg.ghosts)} ghosts, {len(rates)} rates in the spec")
    ghosts = [replace(g, params={**g.params, "doppler_rate_hzps": r}) for g, r in zip(seg.ghosts, rates, strict=True)]
    t_warm = seg.t0 + float(spec["warmup_s"])
    expected = dict(seg.expected_doppler_hz)
    for g in ghosts:
        expected[int(g.params["prn"])] = float(g.params["doppler_hz"]) + float(g.params["doppler_rate_hzps"]) * t_warm
    return replace(seg, ghosts=ghosts, expected_doppler_hz=expected)


# --------------------------------------------------------------------------------------- held out, seeds
def refuse_heldout(spec: dict[str, Any] | Any) -> None:
    """Before anything is read: refuse (e4.HeldOut), with no escape, a configuration set other than E7 or E7-dev,
    set B as E4's start rule reads it (`e4.is_set_b`) and any pulsed family (E3's guard, `e3.refuse_heldout`)."""
    reasons = []
    cs = spec.get("config_set")
    if cs not in CONFIG_SETS:
        reasons.append(f"configuration set {cs!r} is not one of {', '.join(CONFIG_SETS)}")
    if e4.is_set_b({**spec, "config_set": cs}):
        reasons.append("the spec reaches set B or the held-out recording")
    pulsed = sorted(f for f in spec.get("families", {}) if e4.family_kind(spec, f) in e4.PULSED)
    if pulsed:
        reasons.append(f"pulsed families {pulsed}")
    if reasons:
        raise e4.HeldOut("; ".join(reasons) + ": E7 never reads set B, segment B or a pulsed family (E3's held-out "
                         "guard, with no D-20 escape)")  # fmt: skip


def _finite(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(float(x))


def check_families(spec: dict[str, Any] | Any) -> None:
    """Every family an additive jammer (E3's rule); a swept CW (or chirp) with a positive finite span and period, and
    a finite `f_hz` (the sweep's centre) and `offset_s` (fixed timing) when given."""
    for fam, p in spec["families"].items():
        kind = e4.family_kind(spec, fam)
        if kind not in e4.ADDITIVE:
            raise ValueError(f"family {fam}: kind {kind!r} is not an additive jammer")
        if kind not in ("swept_cw", "chirp"):
            continue
        bad = [k for k in ("span_hz", "period_s") if not (_finite(p.get(k)) and float(p[k]) > 0.0)]
        bad += [k for k in ("f_hz", "offset_s") if k in p and not _finite(p[k])]
        if bad:
            raise ValueError(f"swept family {fam}: {', '.join(bad)} must be finite (span and period positive)")


def check_spec(spec: dict[str, Any] | Any, *, repo: Path | None = None) -> None:
    """Refuse a spec the runner cannot run as written: E3's checks (`e3.check_spec`, restated for E7's sets, roots and
    configurations) and E7's own. No explicit confirmatory flag; an id that is not its configuration set; development
    data marked confirmatory; a set off its own root (E7-dev DEV_ROOT_E7, E7 ROOT_E7), or that root held by a
    configuration set or another committed spec (`e3.other_roots`); an rx_attempts outside 1 to e4.RX_ATTEMPTS_MAX; a
    confirmatory run without exactly E7_CONFIGS or without `design_ref`; two levels with one integer part (the jammer
    seed keys on int(level), `e2._cell`); a family check_families refuses; a block without a seed block of at least
    e4.SEED_BLOCK_MIN or with a level outside levels_db_hz; a realization beyond the code offsets drawn; clean twins
    of another layout than `data`; no reference ghosts for a segment."""
    if not isinstance(spec.get("confirmatory"), bool):
        raise ValueError(f"confirmatory must be an explicit true or false, not {spec.get('confirmatory')!r}")
    cs = spec.get("config_set")
    if cs not in CONFIG_SETS:
        raise ValueError(f"configuration set {cs!r} is not one of {', '.join(CONFIG_SETS)}")
    if spec.get("id") != cs:
        raise ValueError(f"configuration set {cs!r} runs as experiment {cs}, not {spec.get('id')!r}")
    if cs == DEV_SET and spec["confirmatory"]:
        raise ValueError("E7-dev is development data and is never confirmatory")
    own = DEV_ROOT_E7 if cs == DEV_SET else ROOT_E7
    if int(spec["seed"]) != own:
        raise ValueError(f"{cs} draws from its own root {own}, not {spec['seed']}")
    roots = e3.other_roots(spec, repo)
    if own in roots:
        raise ValueError(f"root {own} is drawn by a configuration set or another committed spec ({sorted(roots)}): "
                         f"{cs} draws from a root of its own")  # fmt: skip
    n_rx = spec.get("rx_attempts")
    if isinstance(n_rx, bool) or not isinstance(n_rx, int) or not 1 <= n_rx <= e4.RX_ATTEMPTS_MAX:
        raise ValueError(f"rx_attempts must be an integer from 1 to {e4.RX_ATTEMPTS_MAX}, not {n_rx!r}")
    configs = receive_configs(spec)
    if spec["confirmatory"]:
        if sorted(c.name for c in configs) != sorted(E7_CONFIGS):
            raise ValueError(f"a confirmatory E7 run receives every twin under exactly E7's configurations "
                             f"{list(E7_CONFIGS)}, not {[c.name for c in configs]}")  # fmt: skip
        if not isinstance(spec.get(DESIGN_REF), str) or not spec[DESIGN_REF]:
            raise ValueError(f"a confirmatory E7 run names the local branch its design is on ({DESIGN_REF})")
    levels = [float(v) for v in spec["levels_db_hz"]]
    if len({int(v) for v in levels}) != len(levels):
        raise ValueError(f"levels_db_hz {levels}: two levels share an integer part, and the jammer seed keys on "
                         f"int(level) (e2._cell), so they would draw one jammer")  # fmt: skip
    check_families(spec)
    ghost_rates(spec)
    k = int(spec["code_offsets"]["k"])
    for tag, b in spec["blocks"].items():
        if tag == "clean":
            raise ValueError("a block may not be called clean: the clean twins' names use it")
        sb = b.get("seed_block")
        if not isinstance(sb, int) or isinstance(sb, bool) or sb < e4.SEED_BLOCK_MIN:
            raise ValueError(f"block {tag}: seed_block {sb!r} must be an integer of at least {e4.SEED_BLOCK_MIN}")
        rs = e4._realizations(b)
        if not rs or rs[0] < 1 or rs[-1] > k:
            raise ValueError(f"block {tag}: realizations outside 1..{k}, the code offsets drawn")
        for fam, lvs in b["cells"].items():
            if fam not in spec["families"]:
                raise ValueError(f"block {tag}: {fam!r} is not a family of the spec")
            if not lvs or any(float(lv) not in levels for lv in lvs):
                raise ValueError(f"block {tag}: {fam}'s levels {lvs} must be in levels_db_hz {sorted(levels)}")
    clean = spec.get("clean", {})
    if set(clean) - {"data"} or not 0 <= int(clean.get("data", 0)) <= k:
        raise ValueError(f"clean twins: {clean!r} (the data layout only, at most {k})")
    for key in spec["segments"]:
        ref = spec.get("survey_check", {}).get("reference", {}).get(key)
        if ref is None or len(ref["ghosts"]) != len(spec["ghosts"]["doppler_hz"]):
            raise ValueError(f"survey_check: segment {key} names no reference ghosts")
    second_receiver(spec, configs)


def second_receiver(spec: dict[str, Any] | Any, configs: Sequence[E7Config]) -> dict[str, Any] | None:
    """The spec's `second_receiver` ({kind, pll_bw_hz, configs}), None without one; refused unless its kind is one of
    SECOND_RX_KINDS, its PLL bandwidth positive and finite, and `configs` a non-empty list of distinct configurations
    of the run: the GNSS-SDR receives it is read beside (it runs once per twin, on the bytes they all share)."""
    sr = spec.get(SECOND_RECEIVER)
    if sr is None:
        return None
    names = {c.name for c in configs}
    beside = sr.get("configs") if isinstance(sr, dict) else None
    ok = (isinstance(sr, dict) and set(sr) == {"kind", "pll_bw_hz", "configs"} and sr["kind"] in SECOND_RX_KINDS
          and _finite(sr["pll_bw_hz"]) and float(sr["pll_bw_hz"]) > 0.0 and isinstance(beside, list) and beside
          and len(set(beside)) == len(beside) and set(beside) <= names)  # fmt: skip
    if not ok:
        raise ValueError(f"{SECOND_RECEIVER} {sr!r} must be {{kind: one of {SECOND_RX_KINDS}, pll_bw_hz: > 0, configs: "
                         f"distinct configurations of the run {sorted(names)}}}")  # fmt: skip
    return dict(sr)


# --------------------------------------------------------------------------------- what a receive keeps
def episodes(track: pa.Table, clock: TwinClock, t_int_s: float, end_s: float) -> dict[str, Any]:
    """A ghost channel's tracking episodes in the records it kept (`sample_count`, `prn`): a new one after a gap of more
    than GAP_SPACINGS record spacings (a loss of lock and a re-acquisition; `truth.ghost.reference_spacing`) or a change
    of PRN on the channel. `stopped_s`, the last record, when the records end more than STOPPED_S before end_s (lost,
    not re-acquired). Drops: every loss, re-acquired or not. Under the twin runs' limit a channel is never dropped;
    under the stock limit this is what the receiver did. With no record, nothing is read (None)."""
    n = track.num_rows
    if n == 0:
        return {"records": 0, "episodes": [], "prns": [], "drops": None, "reacquisitions": None, "stopped_s": None}
    order = np.argsort(track.column("sample_count").to_numpy(), kind="stable")
    s = track.column("sample_count").to_numpy().astype(np.int64)[order]
    prn = track.column("prn").to_numpy().astype(np.int64)[order]
    t = clock.file_time(s)
    new = np.ones(n, dtype=bool)
    if n > 1:
        new[1:] = (np.diff(s) > GAP_SPACINGS * reference_spacing(s, t_int_s, clock)) | (prn[1:] != prn[:-1])
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:] - 1, n - 1]
    eps = [{"prn": int(prn[a]), "start_s": float(t[a]), "end_s": float(t[b]), "records": int(b - a + 1)}
           for a, b in zip(starts, ends, strict=True)]  # fmt: skip
    stopped = float(t[-1]) if end_s - float(t[-1]) > STOPPED_S else None
    return {"records": n, "episodes": eps, "prns": sorted({int(p) for p in prn}),
            "drops": len(eps) - 1 + (stopped is not None), "reacquisitions": len(eps) - 1,
            "stopped_s": stopped}  # fmt: skip


def receive_one(ctx: e3.Context, u: e4.Unit, cfg: E7Config, src: Any, ds: list[Disturbance],
                udir: Path) -> dict[str, Any]:  # fmt: skip
    """E3's receive (`e3.receive_one`: the reduced columns and truth each ghost keeps from 5 s before onset, the stock
    lock verdict replayed, the logs), and each ghost channel's `episodes` in those kept records (`tracking`; None for a
    channel set aside unlocked, which keeps no records)."""
    rec = e3.receive_one(ctx, u, cfg, src, ds, udir)
    seg = ctx.segments[u.segment]
    onset, end, _ = e4._times(seg, ctx.spec)
    tracking: dict[str, Any] = {"from_s": onset - e3.KEEP_BEFORE_ONSET_S}
    for ch in seg.ghost_ch:
        path = udir / cfg.name / f"iw_ch{ch}.parquet"
        tracking[str(ch)] = (episodes(pq.read_table(path, columns=["sample_count", "prn"]), seg.clock, cfg.t_s, end)
                             if path.is_file() else None)  # fmt: skip
    rec["tracking"] = tracking
    return rec


# --------------------------------------------------------------------------------- the second receiver
@dataclass(frozen=True)
class TwinGhost:
    """A ghost as the second receiver is told it: the injector's GhostSpec read at the twin's first sample t0_s."""

    prn: int
    doppler_hz: float  # the carrier Doppler at t0_s, f_D + rate t0_s
    doppler_rate_hzps: float
    code_phase_chips: float  # the code phase at t0_s, on [0, 1023) (`inject.families.ghost_chips_at`)
    t0_s: float  # recording time


def twin_ghosts(ds: Sequence[Disturbance], t0_s: float) -> list[TwinGhost]:
    """The twin's ghosts, from the very disturbances the injector drew (`ghost_specs`: PRN, Doppler and rate, chip0 and
    the realization's code offset), at recording time t0_s."""
    return [TwinGhost(g.prn, g.doppler_hz + g.doppler_rate_hzps * t0_s, g.doppler_rate_hzps,
                      float(ghost_chips_at(g, np.array([t0_s]))[0] % 1023.0), t0_s)
            for g in ghost_specs(ds)]  # fmt: skip


def _recorded(x: Any, base: Path) -> Any:
    """track_twin's return value for unit.json: paths relative to the unit's folder, anything else JSON as it is, or its
    repr when it is not."""
    if isinstance(x, Path):
        return str(x.relative_to(base)) if x.is_relative_to(base) else str(x)
    if isinstance(x, Mapping):
        return {str(k): _recorded(v, base) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_recorded(v, base) for v in x]
    try:
        json.dumps(jsonable(x))
    except TypeError:
        return repr(x)
    return jsonable(x)


def second_receive(ctx: e3.Context, u: e4.Unit, src: Any, ds: list[Disturbance], udir: Path) -> dict[str, Any]:
    """The twin received by the second receiver (exploratory; it decides nothing), after every GNSS-SDR receive
    and before the twin's bytes are deleted: `gnssaudit.sdr.pocket.track_twin`, imported here, writes
    into units/<unit>/second_receiver/. A failure, the import's included, is recorded (`ok`, `error`, `traceback`) and
    the unit goes on.

    The twin as track_twin reads it (`twin.inject_twin`, `inject.pipeline`): /dev/shm/gnssaudit/<run id>/<unit>.bin,
    GNSS-SDR's `ishort`, interleaved little-endian int16, I then Q, one complex sample per 4 bytes, at the recording's
    rate over `decim` (30.69 MHz / 4 = 7.6725 MHz on segment A), each component rint(scale x the decimated complex
    baseband in the recording's own counts), scale the survey's (`e2.Segment.scale`: the floor and the top level of
    levels_db_hz, `inject.int16_scale`, at most half of full scale for the recording's peak). Output sample m stands
    for native sample sample_start + decim m - delay, delay (taps - 1) / 2 (`TwinClock`), so the first sample is at
    recording time start_s = (sample_start - delay) / fs_native, the time the ghosts are given at (`twin_ghosts`).
    track_twin is given the segment's clock, so it streams from that first sample and stamps recording time."""
    sr = ctx.spec[SECOND_RECEIVER]
    seg = ctx.segments[u.segment]
    t0 = float(seg.clock.file_time(np.zeros(1, dtype=np.int64))[0])
    out_dir = udir / SECOND_RX_DIR
    out_dir.mkdir()
    rec: dict[str, Any] = {"kind": sr["kind"], "pll_bw_hz": float(sr["pll_bw_hz"]), "beside": list(sr["configs"]),
                           "start_s": t0, "ok": False, "error": None, "traceback": None, "outputs": None}  # fmt: skip
    t_start = time.perf_counter()
    try:
        pocket = importlib.import_module("gnssaudit.sdr.pocket")
        result = pocket.track_twin(Path(src.path), fs_hz=float(src.fs_hz), sample_format=str(src.item_type),
                                   ghosts=twin_ghosts(ds, t0), out_dir=out_dir, pll_bw_hz=float(sr["pll_bw_hz"]),
                                   start_s=t0, clock=seg.clock)  # fmt: skip
    except Exception as exc:  # recorded in unit.json, never raised: the second receiver decides nothing
        rec.update(error="".join(traceback.format_exception_only(exc)).strip(), traceback=traceback.format_exc())
    else:
        rec.update(ok=True, outputs=_recorded(result, udir))
    rec["files"] = sorted(p.relative_to(udir).as_posix() for p in out_dir.rglob("*") if p.is_file())
    rec["wall_s"] = time.perf_counter() - t_start
    return rec


# ------------------------------------------------------------------------------------------- one unit
@dataclass
class ShmWait:
    seconds: float = 0.0


@contextmanager
def hold_shm(nbytes: int, path: Path, *, budget: Any = None, wait_s: float = SHM_WAIT_S, poll_s: float = SHM_POLL_S,
             sleep: Callable[[float], None] | None = None,
             now: Callable[[], float] | None = None) -> Iterator[ShmWait]:  # fmt: skip
    """E2's /dev/shm budget for one twin (`e2.SHM_BUDGET.hold`), waiting for room instead of stopping the run:
    /dev/shm is shared with other processes, whose files can fill it for a while. A check that fails is tried again
    every poll_s seconds; once wait_s have passed, the guard's stop stands. A failed check holds nothing
    (`ShmBudget.hold` registers a twin only once it fits). Yields the seconds waited, which run_unit records as
    `shm_wait_s`; the guard and its reserve are E2's, unchanged."""
    budget = e2.SHM_BUDGET if budget is None else budget
    sleep = time.sleep if sleep is None else sleep
    now = time.monotonic if now is None else now
    t0 = now()
    wait = ShmWait()
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(budget.hold(nbytes, path))
                break
            except StorageGuardError:
                if now() - t0 >= wait_s:
                    raise
                sleep(poll_s)
        wait.seconds = now() - t0
        yield wait


def unit_need(ctx: e3.Context, u: e4.Unit) -> int:
    """E3's (`e3.unit_need`: every configuration's kept bytes and one receive's dumps) and, with a second receiver,
    SECOND_RX_B_PER_GHOST per ghost."""
    second = SECOND_RX_B_PER_GHOST * len(ctx.segments[u.segment].ghost_ch) if SECOND_RECEIVER in ctx.spec else 0
    return e3.unit_need(ctx, u) + second


def storage_need(ctx: e3.Context, units: list[e4.Unit]) -> int:
    """Every unfinished unit's files (`unit_need`), and `pipelines` units' dumps at once (`e3.storage_need`'s rule)."""
    todo = [u for u in units if not (ctx.unit_dir(u.name) / "done.json").exists()]
    if not todo:
        return 0
    seg_d = max(e3.receive_bytes(ctx.segments[u.segment], c, float(ctx.spec["onset_s"]))[1] for u in todo
                for c in ctx.configs)  # fmt: skip
    kept = sum(unit_need(ctx, u) for u in todo) - len(todo) * seg_d
    return kept + int(ctx.spec.get("pipelines", 1)) * seg_d


def inject_with_room(ctx: e3.Context, u: e4.Unit, seg: Any, ds: list[Disturbance], n_out: int, *,
                     wait_s: float = SHM_WAIT_S, poll_s: float = SHM_POLL_S) -> tuple[Any, Any, float]:  # fmt: skip
    """The unit's twin, written under E2's /dev/shm budget (`hold_shm`). If another process takes the room between
    the budget's check and the twin's reservation (`inject.pipeline._create_part`), the reservation fails at once with
    Errno 28, before any piece is computed, and the twin waits and tries again within the same wait_s; any other
    error stands. Returns the twin, its injection report and the seconds waited: the time before the successful
    injection starts, never the injection's own."""
    t0 = time.monotonic()
    while True:
        left = max(0.0, wait_s - (time.monotonic() - t0))
        with hold_shm(4 * n_out, e2.shm_path(ctx, u.name), wait_s=left, poll_s=poll_s):
            t_inject = time.monotonic()
            try:
                src, report = inject_twin(u.name, seg.source, ds, e2.front_end(ctx, u), ctx.work, seg.n0,
                                          workers=e2.inject_workers(ctx.spec, u.mode))  # fmt: skip
                return src, report, t_inject - t0
            except OSError as exc:
                if exc.errno != errno.ENOSPC or time.monotonic() - t0 >= wait_s:
                    raise
        time.sleep(poll_s)


def run_unit(ctx: e3.Context, u: e4.Unit) -> None:
    """E3's unit (`e3.run_unit`): inject the twin once, receive it under every configuration (`receive_one`), then the
    second receiver when the spec names one, delete its bytes; unit.json and done.json. unit.json is written with sorted
    keys, so it records the receives' order as `configurations`, which a resume checks (E3's seven names sort as they
    run; E7's four do not)."""
    udir = ctx.unit_dir(u.name)
    second = SECOND_RECEIVER in ctx.spec
    names = [c.name for c in ctx.configs]
    if e2.is_done(udir, ctx.describe):
        rec = json.loads((udir / "unit.json").read_text())
        if (rec["unit"] != e4.unit_json(u) or rec.get("configurations") != names
                or sorted(rec["receives"]) != sorted(names)
                or (rec.get("second_receiver") is not None) != second):  # fmt: skip
            raise RuntimeError(f"{u.name}: unit.json does not record this plan's unit, configurations and receivers")
        return
    require_free(ctx.run_dir, int(ctx.spec.get("pipelines", 1)) * unit_need(ctx, u))
    shutil.rmtree(udir, ignore_errors=True)
    udir.mkdir(parents=True)
    t_start = time.perf_counter()
    seg = ctx.segments[u.segment]
    ds = e4.disturbances(ctx.spec, seg, u)
    n_out = (seg.source.sample_end - seg.source.sample_start) // seg.clock.decim
    for c in ctx.configs:
        for stale in [ctx.work / e3.receive_name(u, c), *ctx.work.glob(f"{e3.receive_name(u, c)}~*")]:
            shutil.rmtree(stale, ignore_errors=True)
    src, report, shm_wait_s = inject_with_room(ctx, u, seg, ds, n_out)
    receives: dict[str, Any] = {}
    other = None
    try:
        for cfg in ctx.configs:
            receives[cfg.name] = receive_one(ctx, u, cfg, src, ds, udir)  # type: ignore[arg-type]
        if second:
            other = second_receive(ctx, u, src, ds, udir)
    finally:
        src.path.unlink(missing_ok=True)
    files = [f"{c}/{f}" for c, r in receives.items() for f in r["files"]] + ([] if other is None else other["files"])
    rec = {"label": LABEL, "unit": e4.unit_json(u), "clock": asdict(seg.clock), "configurations": names,
           "receives": receives, "second_receiver": other,
           "injection": {"output_sha256": report.output_sha256, "clip_count": report.clip_count,
                         "achieved_db_hz": report.achieved_db_hz, "inject_s": report.timings_s.get("total")},
           "bytes": sum((udir / f).stat().st_size for f in files), "wall_s": time.perf_counter() - t_start,
           "shm_wait_s": shm_wait_s}  # fmt: skip
    (udir / "unit.json").write_text(json.dumps(jsonable(rec), indent=1, sort_keys=True) + "\n")
    e2.mark_done(udir, ctx.describe, [*files, "unit.json"])


# ----------------------------------------------------------------------------- the completion clause
def _git_bytes(repo: Path, *args: str) -> bytes:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, timeout=120, check=False)
    if out.returncode != 0:
        raise e4.PreregistrationError(f"git {' '.join(args[:2])} failed in {repo}: {out.stderr.decode().strip()!r}")
    return out.stdout


def pinned_files(repo: Path, rev: str, paths: Sequence[str]) -> dict[str, str]:
    """Path -> SHA-256 of every file the paths hold at rev, from git's own blobs: the hashes of E7's analysis record
    (s58's `--write-analysis` writes `s50.analysis_record`, whose `analysis_files` this repeats, since the runner cannot
    import review/: `gnssaudit run` does not put the repository on sys.path; tests/unit/test_e7.py holds the two
    equal)."""
    listed = _git_bytes(repo, "ls-tree", "-r", "-z", "--full-tree", f"{rev}^{{commit}}", "--", *paths)
    out = {}
    for entry in listed.split(b"\0")[:-1]:
        meta, path = entry.decode().split("\t", 1)
        _, kind, oid = meta.split()
        if kind != "blob":
            raise e4.PreregistrationError(f"{path} at {rev} is a {kind}, not a file")
        out[path] = hashlib.sha256(_git_bytes(repo, "cat-file", "blob", oid)).hexdigest()
    return dict(sorted(out.items()))


def check_analysis_pins(repo: Path) -> None:
    """E7's analysis record (PREREGISTERED_E7's `analysis`, as committed at HEAD) borne out at the run's commit: every
    file under its `analysis_paths` at HEAD hashes as its `analysis_files` record, none changed, added or removed;
    refused otherwise, naming the paths."""
    rel = PREREGISTERED_E7["analysis"]
    raw = e4._committed(repo, rel)
    rec = yaml.safe_load(raw) if raw is not None else None
    paths = rec.get("analysis_paths") if isinstance(rec, dict) else None
    want = rec.get("analysis_files") if isinstance(rec, dict) else None
    if not isinstance(paths, list) or not paths or not isinstance(want, dict):
        raise e4.PreregistrationError(f"{rel} at HEAD is not an analysis record with its paths and files (s58's "
                                      f"--write-analysis writes it)")  # fmt: skip
    got = pinned_files(repo, "HEAD", [str(p) for p in paths])
    diff = sorted(p for p in set(got) | set(want) if got.get(p) != want.get(p))
    if diff:
        raise e4.PreregistrationError(f"the files at HEAD are not those {rel} pins ({len(diff)} paths): {diff[:20]}")


def check_design(run_dir: Path, spec: dict[str, Any] | Any, *, repo: Path | None = None) -> dict[str, dict[str, str]]:
    """A confirmatory start (`e3.check_design` on E7's files): every file of PREREGISTERED_E7 committed strictly before
    started_utc and recorded in started.json (`e4.record_preregistration`), each recorded commit on the local branch
    `design_ref`, the spec the run was given exactly experiments/E7.yaml as committed (its working copy is the
    committed one, which record_preregistration checks first), and the files at HEAD those the analysis record pins
    (`check_analysis_pins`), so that a stale pin stops the start, not the scoring."""
    repo = e4.REPO if repo is None else repo
    rec = e4.record_preregistration(run_dir, repo=repo, files=PREREGISTERED_E7, pins={})
    ref = str(spec[DESIGN_REF])
    off = {k: r["commit"][:12] for k, r in rec.items() if not e3.on_branch(repo, r["commit"], ref)}
    if off:
        raise e4.PreregistrationError(f"{off}: not on the local branch {ref} (E7's design is committed on {ref} "
                                      "before its start)")  # fmt: skip
    if yaml.safe_load((repo / PREREGISTERED_E7["spec"]).read_text()) != spec:
        raise e4.PreregistrationError(f"the run's spec is not {PREREGISTERED_E7['spec']} as committed")
    check_analysis_pins(repo)
    return rec


# -------------------------------------------------------------------------------------------- the run
def second_summary(ctx: e3.Context, units: Sequence[e4.Unit]) -> dict[str, Any] | None:
    """The second receiver over the run: its kind, the receives it is read beside, how many twins it read and each
    failure's error, by unit."""
    sr = ctx.spec.get(SECOND_RECEIVER)
    if sr is None:
        return None
    recs = {u.name: json.loads((ctx.unit_dir(u.name) / "unit.json").read_text())["second_receiver"] for u in units}
    return {"kind": sr["kind"], "beside": list(sr["configs"]), "ok": sum(bool(r["ok"]) for r in recs.values()),
            "failed": {n: r["error"] for n, r in recs.items() if not r["ok"]}}  # fmt: skip


def run_e7(spec: dict[str, Any], run_dir: Path) -> Outcome:
    """E3's run (`e3.run_e3`) on E7's guard, checks, configurations and completion clause: each segment's survey
    (`e2._segment_survey`, its ghosts at the spec's rates, `with_rates`) must place the ghosts at the reference
    (`e3.check_ghosts`); E3's plan (`e3.plan_e3`); the storage check (`storage_need`) above the reserve; every unit
    (`run_unit`); E3's aggregation (`e3.aggregate`), with each swept family's lock points for the survey's ghosts,
    the ghosts' rates and the second receiver's summary."""
    refuse_heldout(spec)  # before anything is read
    check_spec(spec)
    try:
        first = json.loads((run_dir / "started.json").read_text())
    except FileNotFoundError:
        raise RuntimeError(
            f"{run_dir}: no started.json; E7 runs under `gnssaudit run`, which writes it first"
        ) from None
    confirmatory = bool(spec["confirmatory"]) or bool(first.get("confirmatory"))
    if confirmatory and spec["config_set"] == DEV_SET:
        raise ValueError(f"{run_dir}: E7-dev is development data and is never confirmatory")
    prereg = check_design(run_dir, spec) if confirmatory else None
    work = results_root() / f"{spec['id']}-work" / run_dir.name
    work.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(e2.SHM_ROOT / work.name, ignore_errors=True)
    template = str(spec.get("template", "1C"))
    ctx = e3.Context(spec, run_dir, work, str(first["git_describe"]), receiver_spec(spec, template=template), {}, {},
                     {}, {}, configs=list(receive_configs(spec)))  # fmt: skip
    try:
        for key in spec["segments"]:
            ctx.segments[key] = with_rates(spec, e2._segment_survey(ctx, key))
        surveys = {key: e3.check_ghosts(spec, ctx.segments[key]) for key in spec["segments"]}
        units = [u for key in spec["segments"] for u in e3.plan_e3(spec, ctx.segments[key])]
        ctx.plan = {u.name: u for u in units}
        require_free(results_root(), storage_need(ctx, units))
        e2._parallel(ctx, run_unit, units)
        summary, gates = e3.aggregate(ctx, units)
    finally:
        shutil.rmtree(e2.SHM_ROOT / work.name, ignore_errors=True)
    summary["preregistered"] = prereg
    summary["survey_check"] = surveys
    summary["ghost_rates_hzps"] = list(ghost_rates(spec))
    summary["lock_points"] = {key: family_lock_points(spec, [float(d) for _, d in s["ghosts"]])
                              for key, s in surveys.items()}  # fmt: skip
    summary["second_receiver"] = second_summary(ctx, units)
    summary["gates"] = {g.gate + sfx: {"passed": g.passed, **jsonable(g.details)} for sfx, g in gates}
    (run_dir / "summary.json").write_text(json.dumps(jsonable(summary), indent=2, sort_keys=True) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    failed = [g for _, g in gates if not g.passed]
    if failed and spec.get("abort_on_gate_failure", False):
        raise GateFailure(failed[0])
    inputs = [seg.source.path for seg in ctx.segments.values()]
    inputs += [e4.REPO / rel for rel in PREREGISTERED_E7.values()] if prereg is not None else []
    second = len(units) if SECOND_RECEIVER in spec else 0
    return Outcome(inputs=inputs, counts={"units": len(units), "receives": len(units) * len(ctx.configs),
                                          "second_receives": second, "gates_failed": len(failed)},
                   summary=jsonable(summary))  # fmt: skip


# ------------------------------------------------------------------------------------------ planning
@dataclass(frozen=True)
class _Span:
    """What planning reads of a segment's source: its samples and rate. No file is opened (an IQSource stats its
    file)."""

    path: Path
    sample_start: int
    sample_end: int
    fs_hz: float


def planning_segment(spec: dict[str, Any] | Any, key: str) -> e2.Segment:
    """Segment key as the run's survey would return it, for planning only, from the registry and the spec alone: the
    interval's samples (registry/intervals.yaml) and its twins' clock (`e0b.recording_source`'s), max_channels
    channels, the reference ghosts as `e2._segment_survey` draws them (rate 0, chip0 17.3 + 101 i, seed configuration
    0) then the spec's rates (`with_rates`). The real channels' PRNs are the survey's to choose: 0 here. Nothing is
    read but the registry."""
    rec = spec["segments"][key]
    iv = load_intervals()[rec["interval"]]
    fs, s0, s1 = float(rec["fs_hz"]), int(iv["sample_start"]), int(iv["sample_end"])
    decim, taps = int(spec.get("decim", 1)), int(spec.get("fir_taps", 1))
    clock = TwinClock(fs_native_hz=fs, sample_start=s0, decim=decim, delay=(taps - 1) / 2 if decim > 1 else 0.0)
    root, template = int(spec["seed"]), str(spec.get("template", "1C"))
    ref = [(int(p), float(d)) for p, d in spec["survey_check"]["reference"][key]["ghosts"]]
    ghosts = [Disturbance("ghost", {"prn": p, "doppler_hz": d, "doppler_rate_hzps": 0.0, "chip0": 17.3 + 101.0 * i},
                          0.0, 0.0, float(spec["ghosts"]["cn0_db_hz"]), disturbance_seed(root, 0, 0, i))
              for i, (p, d) in enumerate(ref)]  # fmt: skip
    n_real = int(spec["max_channels"]) - len(ghosts)
    channels = {i: ("G", template, 0) for i in range(n_real)} | {n_real + i: ("G", template, p)
                                                                 for i, (p, _) in enumerate(ref)}  # fmt: skip
    source = _Span(Path(iv["file"]), s0, s1, fs)
    seg = e2.Segment(key, source, clock, 0.0, 0.0, 0.0, 0.0, channels, list(range(n_real, len(channels))),  # type: ignore[arg-type]
                     ghosts, 1.0, s0 / fs, dict(ref))  # fmt: skip
    return with_rates(spec, seg)


def plan_summary(spec: dict[str, Any] | Any, *, repo: Path | None = None) -> dict[str, Any]:
    """The spec validated (`refuse_heldout`, `check_spec`) and planned on planning segments, with no run and no data:
    the units by block, the GNSS-SDR and second-receiver receives, the distinct jammer draws, each swept family's lock
    points for the reference ghosts and the storage estimate the run's start checks (`storage_need`; no unit
    finished). `uv run python -c "import yaml; from gnssaudit.experiments import e7; print(e7.plan_summary(
    yaml.safe_load(open('experiments/E7-dev.yaml'))))"`."""
    refuse_heldout(spec)
    check_spec(spec, repo=repo)
    configs = receive_configs(spec)
    segs = {key: planning_segment(spec, key) for key in spec["segments"]}
    units = [u for key in spec["segments"] for u in e3.plan_e3(spec, segs[key])]
    nowhere = Path(os.devnull) / "plan"  # no run directory: no unit is finished
    ctx = e3.Context(spec, nowhere, nowhere, "plan", None, segs, {}, {}, {}, configs=list(configs))
    blocks: dict[str, int] = {}
    for u in units:
        blocks[u.block] = blocks.get(u.block, 0) + 1
    return {"units": len(units), "by_block": blocks, "receives": len(units) * len(configs),
            "second_receives": len(units) if SECOND_RECEIVER in spec else 0,
            "configurations": [c.name for c in configs], "jammer_seeds": len({u.seed for u in units if u.family}),
            "lock_points": {key: family_lock_points(spec, [float(g.params["doppler_hz"]) for g in s.ghosts])
                            for key, s in segs.items()},
            "unit_bytes": unit_need(ctx, units[0]) if units else 0,
            "storage_bytes": storage_need(ctx, units)}  # fmt: skip
