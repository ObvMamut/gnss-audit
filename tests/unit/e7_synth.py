"""Synthetic E7 runs in E3's on-disk layout, for `review/_e7_run.py` and `review/s58_e7.py`: tiny
runs under a test's tmp_path, each receive's behaviour chosen (`Rx`). Never a real run.

Layout (E3's, `experiments.e3`, as E7's runner writes it, `experiments.e7.run_unit` and `run_e7`):
<root>/<experiment>/<run id>/{manifest.json, started.json, summary.json} and units/<unit>/{unit.json, done.json,
<config>/iw_ch<ch>.parquet, <config>/ghost_truth_ch<ch>.parquet}; a unit with a second receiver also holds
second_receiver/pocket_ch<prn>.parquet (Pocket SDR's columns), recorded in done.json. Every JSON file is written with
sorted keys, as the runner and `provenance.write_manifest` write theirs; unit.json records the receives' order as
`configurations`, each receive's ghost tracking episodes (`tracking`, `e7.episodes` on the kept records), and the
unit's wall time, bytes, injection time and second receiver as the runner does.

Time. The native rate is 1 GHz, so a record's stamp is its recording time to 1 ns (0.001 chip of code), and the code
error the scorer reads from the stamps (`s54.code_error_chips`) is the one built here. A receive's records run from T0_S
to T_END_S on recording time, one per integration; the jammer's onset is ONSET_S.

A receive (`Rx`):
- held (the default): the carrier error is noise about 0 and the records sit at the ghost's own PRN starts (code error
  about 0);
- captured at capture_s with offset_hz: from capture_s the carrier error grows at offset_hz (the receiver's carrier
  minus the ghost's, so a capture at a lock point delta from the ghost is offset -delta) and the reported C/N0 and lock
  test read healthy; when the code leaves, the records come every T exactly from the last PRN start before capture_s
  (a replica at zero code Doppler: the code error drifts at the ghost's code Doppler);
- drop = (t_drop, t_resume, offset_after_hz): no records in [t_drop, t_resume), then a new arc (not valid) whose error
  grows at offset_after_hz (t_resume inf: lost, never re-acquired);
- truth False: no truth file, the truth recorded as not computed;
- track False: the ghost never locked, as the runner records a ghost channel still unlocked after every attempt
  (`twin.set_aside_excluded`, `e4._truth`): no iw file and no truth file, the truth {"computed": False, "reason":
  "no track"}, no truth lost and no stock verdict on the channel, the receive's lock policy not met.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gnssaudit.experiments import e7
from gnssaudit.experiments.e3 import KEEP_BEFORE_ONSET_S
from gnssaudit.inject.families import GhostSpec, disturbance_seed, ghost_chips_at, ghost_phase_rad
from gnssaudit.signals import carrier_hz
from gnssaudit.truth.rxtime import TwinClock

FloatArray = NDArray[np.float64]

FS = 1.0e9
CLOCK = TwinClock(fs_native_hz=FS, sample_start=0, decim=1, delay=0.0)
ONSET_S, T0_S, T_END_S = 55.0, 52.0, 64.0
GHOSTS = ((7, 32), (8, 31))  # (channel, PRN), ghost 0 first
SURVEY = ((32, 1510.0), (31, -2440.0))  # segment A's ghosts (E3's survey, experiments/E3.yaml)
CHIP0 = (17.3, 101.0)  # ghost g's chip0 is 17.3 + 101 g (`experiments.e2`)
SEED = 20261117  # the synthetic spec's root
GHOST_CN0 = 45.0
INTERVAL = "fgi-jt2023-JT23_4.1.5_L1_E1-clean"  # segment A's interval (registry/intervals.yaml)
BASELINE, ANCHOR, SLOW, STOCK = "bn15-t1-a0.002", "default-a0.002", "bn15-t20-a0.002", "bn15-t1-a0.002-stock"
RECEIVERS = {
    BASELINE: {"loop": "bn15-t1", "alpha": 0.002, "t_s": 0.001, "bn_eff_hz": 15.0},
    ANCHOR: {"loop": "default", "alpha": 0.002, "t_s": 0.001, "bn_eff_hz": 35.0},
    SLOW: {"loop": "bn15-t20", "alpha": 0.002, "t_s": 0.02, "bn_eff_hz": 15.0},
    STOCK: {"loop": "bn15-t1", "alpha": 0.002, "t_s": 0.001, "bn_eff_hz": 15.0},
}
RUN_ID = "0123456789ab"
SECOND_RX_DIR = "second_receiver"  # e7.SECOND_RX_DIR
PIPELINES = 3  # experiments/E7-dev.yaml's


@dataclass(frozen=True)
class Rx:
    capture_s: float | None = None
    offset_hz: float = 0.0
    code_leaves: bool = True
    truth: bool = True
    track: bool = True
    drop: tuple[float, float, float] | None = None
    noise_cyc: float = 0.01


HELD = Rx()


def at_lock(delta_hz: float, capture_s: float = 57.0, *, code_leaves: bool = True) -> Rx:
    """Captured at the lock point delta_hz from the ghost (delta = ghost - lock point): the offset is -delta."""
    return Rx(capture_s=capture_s, offset_hz=-delta_hz, code_leaves=code_leaves)


@dataclass(frozen=True)
class U:
    """One unit: its block, family (None: a clean twin), level and realization; per configuration and ghost its
    receive (`Rx`, held unless named); with `pocket`, Pocket SDR's receive per ghost; with `pocket_error`, a second
    receiver that failed (no files); its wall time in seconds."""

    block: str
    family: str | None
    level: float | None
    realization: int
    rx: Mapping[str, Mapping[int, Rx]] = field(default_factory=dict)
    pocket: Mapping[int, Rx] | None = None
    pocket_error: str | None = None
    wall_s: float = 900.0

    @property
    def name(self) -> str:
        if self.family is None:
            return f"A-clean-data-r{self.realization}"
        return f"A-{self.block}-{self.family}-{self.level:g}-r{self.realization}"


def code_offsets(r: int) -> tuple[float, float]:
    """Realization r's code offsets (chips), one per ghost."""
    return ((100.0 + 37.0 * r) % 1023.0, (500.0 + 53.0 * r) % 1023.0)


def ghost(g: int, r: int) -> GhostSpec:
    """Ghost g of realization r as the injector draws it (s54's `ghost_spec` on this spec)."""
    prn, dop = SURVEY[g]
    return GhostSpec(prn=prn, doppler_hz=dop, doppler_rate_hzps=0.0, cn0_db_hz=GHOST_CN0,
                     chip0=CHIP0[0] + CHIP0[1] * g, seed=disturbance_seed(SEED, 0, 0, g),
                     code_offset_chips=code_offsets(r)[g])  # fmt: skip


def prn_starts(gs: GhostSpec, t0: float, t1: float) -> FloatArray:
    """The times in [t0, t1) at which the ghost's code phase is a whole number of code periods (rate 0)."""
    rate = 1.023e6 * (1.0 + gs.doppler_hz / carrier_hz("G", "1C"))
    c0 = gs.chip0 + gs.code_offset_chips
    k = np.arange(math.ceil((c0 + rate * t0) / 1023.0), math.floor((c0 + rate * t1) / 1023.0) + 1)
    t = (1023.0 * k - c0) / rate
    return np.asarray(t[(t >= t0) & (t < t1)], dtype=np.float64)


def record_times(gs: GhostSpec, t_s: float, rx: Rx) -> FloatArray:
    t = prn_starts(gs, T0_S, T_END_S)[:: round(t_s / 1e-3)]
    if rx.capture_s is not None and rx.code_leaves:
        before = t[t < rx.capture_s]
        n = math.floor((T_END_S - before[-1]) / t_s)
        t = np.r_[before, before[-1] + t_s * np.arange(1, n)]
    if rx.drop is not None:
        t = t[(t < rx.drop[0]) | (t >= rx.drop[1])]
    return np.asarray(t, dtype=np.float64)


def carrier_error(t: FloatArray, rx: Rx, rng: np.random.Generator) -> tuple[FloatArray, NDArray[np.int32], Any]:
    """The receiver's carrier minus the ghost's (cycles), the arc and the valid flag of each record."""
    e = rng.normal(0.0, rx.noise_cyc, t.size)
    if rx.capture_s is not None:
        e += np.where(t >= rx.capture_s, rx.offset_hz * (t - rx.capture_s), 0.0)
    arc = np.zeros(t.size, np.int32)
    valid = np.ones(t.size, bool)
    if rx.drop is not None:
        after = t >= rx.drop[1]
        arc[after], valid[after] = 1, False
        e[after] = 0.37 + rx.drop[2] * (t[after] - rx.drop[1]) + rng.normal(0.0, rx.noise_cyc, int(after.sum()))
    return np.asarray(e, dtype=np.float64), arc, valid


def indicators(t: FloatArray, rx: Rx) -> tuple[FloatArray, FloatArray]:
    """The reported C/N0 and lock test: clean before onset, low on the ghost under the jammer, healthy once captured."""
    cn0 = np.where(t < ONSET_S, 42.0, 37.0)
    lock = np.where(t < ONSET_S, 0.95, 0.75)
    if rx.capture_s is not None:
        cn0 = np.where(t >= rx.capture_s, 44.0, cn0)
        lock = np.where(t >= rx.capture_s, 0.96, lock)
    return np.asarray(cn0, dtype=np.float64), np.asarray(lock, dtype=np.float64)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _receive(cdir: Path, t_s: float, per_ghost: Mapping[int, Rx], r: int,
             rng: np.random.Generator) -> dict[str, Any]:  # fmt: skip
    cdir.mkdir(parents=True)
    rec: dict[str, Any] = {"lock_ok": True, "truth": {}, "lost_ghost_s": {}, "stock_lock_verdict": {}, "files": [],
                           "t_s": t_s, "tracking": {"from_s": ONSET_S - KEEP_BEFORE_ONSET_S}}  # fmt: skip
    for g, (ch, prn) in enumerate(GHOSTS):
        rx = per_ghost.get(g, HELD)
        if not rx.track:  # never locked: the runner keeps no file for the channel and records no track
            rec["truth"][str(ch)] = {"computed": False, "reason": "no track"}
            rec["lost_ghost_s"][str(ch)] = None
            rec["tracking"][str(ch)] = None
            rec["lock_ok"] = False
            continue
        stamps = np.rint(record_times(ghost(g, r), t_s, rx) * FS).astype(np.uint64)
        t = CLOCK.file_time(stamps)
        n = t.size
        e, arc, valid = carrier_error(t, rx, rng)
        cn0, lock = indicators(t, rx)
        amp = np.sqrt(10 ** (cn0 / 10) * t_s)
        prompts = amp + rng.normal(0.0, np.sqrt(0.5), n) + 1j * rng.normal(0.0, np.sqrt(0.5), n)
        iw = pa.table({"channel": np.full(n, ch, np.int32), "sys": ["G"] * n, "prn": np.full(n, prn, np.int16),
                       "signal": ["1C"] * n, "sample_count": stamps, "prompt_i": prompts.real,
                       "prompt_q": prompts.imag, "abs_e": np.full(n, 0.5), "abs_l": np.full(n, 0.5),
                       "abs_p": np.ones(n), "code_err_chips": np.zeros(n), "cn0_dbhz": cn0,
                       "lock_test": lock})  # fmt: skip
        pq.write_table(iw, cdir / f"iw_ch{ch}.parquet")
        rec["files"].append(f"iw_ch{ch}.parquet")
        rec["tracking"][str(ch)] = e7.episodes(iw, CLOCK, t_s, T_END_S)  # as `e7.receive_one` reads the kept records
        if rx.truth:
            truth = pa.table({"truth_id": ["u"] * n, "kind": ["ghost"] * n, "sys": ["G"] * n,
                              "prn": np.full(n, prn, np.int16), "signal": ["1C"] * n, "t_rx_s": t, "e_cyc": e,
                              "slip_count": np.zeros(n, np.int16), "arc_id": arc, "transient": np.zeros(n, bool),
                              "valid": valid, "regime": np.zeros(n, np.uint8)})  # fmt: skip
            pq.write_table(truth, cdir / f"ghost_truth_ch{ch}.parquet")
            rec["files"].append(f"ghost_truth_ch{ch}.parquet")
        rec["truth"][str(ch)] = {"computed": True} if rx.truth else {"computed": False, "reason": "no track"}
        rec["lost_ghost_s"][str(ch)] = 0.0 if rx.truth else None
        rec["stock_lock_verdict"][str(ch)] = {"first_drop_s": rx.drop[0] if rx.drop else None,
                                              "drops": int(rx.drop is not None)}  # fmt: skip
    return rec


def _pocket(pdir: Path, per_ghost: Mapping[int, Rx], r: int, rng: np.random.Generator, sign: float) -> list[str]:
    """Pocket SDR's columns per ghost: the carrier phase is sign x (the ghost's true phase + the error)."""
    pdir.mkdir(parents=True)
    files = []
    for g, rx in sorted(per_ghost.items()):
        gs = ghost(g, r)
        t = np.rint(np.arange(T0_S, T_END_S, 1e-3) * FS) / FS
        n = t.size
        e, _, _ = carrier_error(t, rx, rng)
        theta = ghost_phase_rad(gs, np.rint(t * FS).astype(np.int64), FS) / (2 * np.pi)
        chips = ghost_chips_at(gs, t)
        if rx.capture_s is not None and rx.code_leaves:
            at = float(ghost_chips_at(gs, np.asarray([rx.capture_s]))[0])
            chips = np.where(t >= rx.capture_s, at + 1.023e6 * (t - rx.capture_s), chips)
        dop = gs.doppler_hz + np.where(t >= (rx.capture_s or math.inf), rx.offset_hz, 0.0)
        cn0, lock = indicators(t, rx)
        tab = pa.table({"t_s": t, "carrier_doppler_hz": sign * dop, "carrier_phase_cyc": sign * (theta + e),
                        "prompt_i": np.sqrt(10 ** (cn0 / 10) * 1e-3) + rng.normal(0, 0.7, n),
                        "prompt_q": rng.normal(0, 0.7, n), "code_phase_chips": np.mod(chips, 1023.0),
                        "cn0_dbhz": cn0, "pli": lock})  # fmt: skip
        name = f"pocket_ch{gs.prn}.parquet"
        pq.write_table(tab, pdir / name)
        files.append(f"{pdir.name}/{name}")
    return files


def make_run(root: Path, units: Sequence[U], families: Mapping[str, Mapping[str, Any]], *, experiment: str = "E7",
             configs: Sequence[str] = (BASELINE,), describe: str = "synthetic", confirmatory: bool = False,
             prereg: Mapping[str, Any] | None = None, started_utc: str = "2026-11-20T08:00:00+00:00",
             spec_over: Mapping[str, Any] | None = None, seed: int = 1, pocket_sign: float = 1.0,
             unrecorded_pocket: bool = False) -> Path:  # fmt: skip
    """A run of `units` under `configs`, the spec's families `families`. With `prereg` the run records it in
    started.json and the summary (a confirmatory run's record); `unrecorded_pocket` writes the Pocket SDR files after
    done.json, so done.json does not cover them."""
    run = root / experiment / RUN_ID
    rng = np.random.default_rng(seed)
    rx_of = {c: RECEIVERS[c] for c in configs}
    for u in units:
        udir = run / "units" / u.name
        receives = {c: {**_receive(udir / c, v["t_s"], u.rx.get(c, {}), u.realization, rng), "config": c}
                    for c, v in rx_of.items()}  # fmt: skip
        files = [f"{c}/{f}" for c, rr in receives.items() for f in rr["files"]]
        pocket = _pocket(udir / SECOND_RX_DIR, u.pocket, u.realization, rng, pocket_sign) if u.pocket else []
        unit = {"name": u.name, "family": u.family, "level": u.level, "realization": u.realization, "block": u.block,
                "code_offsets_chips": list(code_offsets(u.realization)), "clean": None}  # fmt: skip
        rec = {"unit": unit, "receives": receives, "clock": asdict(CLOCK), "configurations": list(configs),
               "label": "conditional, exploratory; front-end premise unresolved",
               "second_receiver": _second(u, pocket), "wall_s": u.wall_s,
               "injection": {"output_sha256": "0" * 64, "clip_count": 0, "achieved_db_hz": {},
                             "inject_s": u.wall_s / 10},
               "bytes": sum((udir / f).stat().st_size for f in [*files, *pocket])}  # fmt: skip
        (udir / "unit.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        recorded = [*files, *([] if unrecorded_pocket else pocket), "unit.json"]
        (udir / "done.json").write_text(json.dumps({"describe": describe,
                                                    "files": {f: _sha(udir / f) for f in recorded}}))  # fmt: skip
    spec = {"id": experiment, "config_set": experiment, "confirmatory": confirmatory, "seed": SEED, "onset_s": ONSET_S,
            "segments": {"A": {"interval": INTERVAL}}, "template": "1C",
            "ghosts": {"cn0_db_hz": GHOST_CN0, "doppler_hz": [1500.0, -2500.0]}, "pipelines": PIPELINES,
            "families": {k: dict(v) for k, v in families.items()}, **(spec_over or {})}  # fmt: skip
    summary = {"units": [u.name for u in units], "receivers": rx_of, "preregistered": None if prereg is None else
               dict(prereg), "survey_check": {"A": {"ghosts": [list(g) for g in SURVEY]}}}  # fmt: skip
    started = {"confirmatory": confirmatory, "git_describe": describe, "started_utc": started_utc,
               **({"preregistered": dict(prereg)} if prereg is not None else {})}  # fmt: skip
    (run / "manifest.json").write_text(json.dumps({"run_id": run.name, "git_describe": describe, "spec": spec,
                                                   "summary": summary}, indent=2, sort_keys=True))  # fmt: skip
    (run / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    (run / "started.json").write_text(json.dumps(started))
    return run


def _second(u: U, files: Sequence[str]) -> dict[str, Any] | None:
    """The second receiver's record as `experiments.e7.second_receive` writes it; None for a unit without one."""
    if u.pocket is None and u.pocket_error is None:
        return None
    ok = u.pocket_error is None
    outputs = {"error": None, "files": {f.split("pocket_ch")[1].split(".")[0]: f for f in files}}
    trace = f"Traceback (most recent call last):\n{u.pocket_error}"
    return {"kind": "pocketsdr", "pll_bw_hz": 15.0, "beside": [BASELINE], "start_s": T0_S, "ok": ok,
            "error": u.pocket_error, "traceback": None if ok else trace, "outputs": outputs if ok else None,
            "files": list(files), "wall_s": u.wall_s / 4}  # fmt: skip
