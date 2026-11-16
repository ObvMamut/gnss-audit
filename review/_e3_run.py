"""E3's run loader.

What it refuses, before any unit is read
- held-out material: set B, a segment on the held-out recording, a pulsed family (`review._e4_run._held_out`);
- a run that is not E3's: an E3-dev run unless `allow_dev` (the pilot and the smoke test are development data, and
  H2 is never read on them), any other experiment;
- a confirmatory E3 run whose pre-registered record does not stand against git (`review._e4_run._git_verify`), or a
  dirty code version; a unit whose files do not hash as its done.json records (`review._e4_run._verified`).

What it gives
- `E3Run`: the receivers (configuration, loop, alpha, T and B_n,eff as the runner recorded them), the units, and per
  (unit, configuration, ghost channel) the record series `Series`: recording time, the ghost-truth error in radians
  (e_cyc x 2 pi), whether each record is valid and settled, the reported C/N0 and the prompts. Truth and the reduced
  columns come from the same dump, row for row.
- `kept(unit, configuration, channel)`: the truth-kept rule per receive: the receive met the lock policy, the
  ghost's truth was computed, and at most TRUTH_LOST_MAX_S of it was lost after onset plus settle (run 3's bar).
- `analysis_start(unit)`: onset plus E2's settle, on recording time; the analysis epochs are the records after it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gnssaudit.experiments import e2, e3
from gnssaudit.truth.rxtime import TwinClock
from review._e4_run import REPO, RunRefused, _git_verify, _held_out, _verified

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
ComplexArray = NDArray[np.complex128]

EXPERIMENT = "E3"
TRUTH_LOST_MAX_S = 1.0  # E2 run 3's bar for truth kept; s49 reads the same


@dataclass(frozen=True)
class Receiver:
    name: str
    loop: str
    alpha: float
    t_s: float
    bn_eff_hz: float


@dataclass(frozen=True)
class Unit:
    name: str
    family: str | None  # None: a clean twin
    level: float | None
    realization: int
    block: str
    clock: TwinClock

    @property
    def cell(self) -> tuple[str, float] | None:
        return None if self.family is None or self.level is None else (self.family, float(self.level))


@dataclass(frozen=True)
class Series:
    """One ghost channel of one receive, every record: recording time, error (rad), valid and settled, the reported
    C/N0 and the prompts."""

    t: FloatArray
    err_rad: FloatArray
    ok: BoolArray
    cn0_dbhz: FloatArray
    prompts: ComplexArray


@dataclass(frozen=True)
class E3Run:
    run_dir: Path
    run_id: str
    experiment: str
    confirmatory: bool
    describe: str
    spec: Mapping[str, Any]
    summary: Mapping[str, Any]
    started: Mapping[str, Any]
    receivers: Mapping[str, Receiver]
    units: Mapping[str, Unit]
    ghosts: tuple[tuple[int, int], ...]  # (channel, PRN), ghost 0 first: the survey's order
    preregistered: Mapping[str, Any] | None
    git_verified: bool | str
    _records: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def receive(self, unit: str, config: str) -> Mapping[str, Any]:
        if unit not in self._records:
            self._records[unit] = json.loads((self.run_dir / "units" / unit / "unit.json").read_text())
        return self._records[unit]["receives"][config]

    def kept(self, unit: str, config: str, ch: int) -> bool:
        r = self.receive(unit, config)
        truth, lost = r["truth"].get(str(ch)), r["lost_ghost_s"].get(str(ch))
        return bool(r["lock_ok"]) and truth is not None and bool(truth["computed"]) and lost is not None and (
            float(lost) <= TRUTH_LOST_MAX_S)  # fmt: skip

    def analysis_start(self, unit: str) -> float:
        clock = self.units[unit].clock
        return clock.sample_start / clock.fs_native_hz + float(self.spec["onset_s"]) + e2.SETTLE_S

    def series(self, unit: str, config: str, ch: int) -> Series:
        cdir = self.run_dir / "units" / unit / config
        truth = pq.read_table(cdir / f"ghost_truth_ch{ch}.parquet")
        iw = pq.read_table(cdir / f"iw_ch{ch}.parquet")
        if truth.num_rows != iw.num_rows:
            raise RunRefused(f"{cdir}: channel {ch}'s truth and reduced columns differ in length")
        t = truth.column("t_rx_s").to_numpy().astype(np.float64)
        stamp_t = self.units[unit].clock.file_time(iw.column("sample_count").to_numpy())
        if not np.allclose(stamp_t, t, rtol=0.0, atol=1e-9):
            raise RunRefused(f"{cdir}: channel {ch}'s truth and reduced columns are not the same records")
        ok = truth.column("valid").to_numpy(zero_copy_only=False) & ~truth.column("transient").to_numpy(
            zero_copy_only=False)  # fmt: skip
        return Series(t=t, err_rad=truth.column("e_cyc").to_numpy().astype(np.float64) * 2 * np.pi, ok=ok,
                      cn0_dbhz=iw.column("cn0_dbhz").to_numpy().astype(np.float64),
                      prompts=iw.column("prompt_i").to_numpy().astype(np.float64)
                      + 1j * iw.column("prompt_q").to_numpy().astype(np.float64))  # fmt: skip

    def cells(self) -> dict[tuple[str, float], tuple[str, ...]]:
        """Each jammed cell's units, by realization."""
        out: dict[tuple[str, float], list[Unit]] = {}
        for u in self.units.values():
            if u.cell is not None:
                out.setdefault(u.cell, []).append(u)
        return {c: tuple(u.name for u in sorted(us, key=lambda u: u.realization)) for c, us in sorted(out.items())}


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RunRefused(f"{path}: {exc}") from None


def _ghosts(run_dir: Path, summary: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    """(channel, PRN) of each ghost in the survey's order (ghost 0 first), each channel's PRN read from its truth."""
    name = summary["units"][0]
    rec = _json(run_dir / "units" / name / "unit.json")
    config, r = next(iter(rec["receives"].items()))
    prn_of = {}
    for ch in r["truth"]:
        path = run_dir / "units" / name / config / f"iw_ch{ch}.parquet"
        prn_of[int(pq.read_table(path, columns=["prn"]).column("prn")[0].as_py())] = int(ch)
    ref = [int(p) for p, _ in summary["survey_check"]["A"]["ghosts"]]
    if sorted(prn_of) != sorted(ref):
        raise RunRefused(f"{run_dir}: the ghost channels hold PRNs {sorted(prn_of)}, the survey's ghosts are {ref}")
    return tuple((prn_of[p], p) for p in ref)


def load_e3_run(run_dir: Path, *, allow_dev: bool = False, repo: Path | None = None) -> E3Run:
    repo = REPO if repo is None else repo
    started = _json(run_dir / "started.json")
    manifest = _json(run_dir / "manifest.json")
    spec, summary = manifest["spec"], manifest["summary"]
    _held_out(spec)  # before any unit is read
    exp = spec.get("id")
    if spec.get("config_set") != exp or exp not in (EXPERIMENT, e3.DEV_SET):
        raise RunRefused(f"{run_dir}: experiment {exp!r} is not E3's")
    if exp == e3.DEV_SET and not allow_dev:
        raise RunRefused(f"{run_dir}: E3-dev is development data; H2 is never read on it")
    confirmatory = bool(started.get("confirmatory"))
    if exp == e3.DEV_SET and confirmatory:
        raise RunRefused(f"{run_dir}: an E3-dev run marked confirmatory")
    describe = str(started["git_describe"])
    prereg = summary.get("preregistered")
    if confirmatory:
        if not prereg or set(prereg) != set(e3.PREREGISTERED_E3):
            raise RunRefused(f"{run_dir}: a confirmatory E3 run without its pre-registered record "
                             f"{sorted(e3.PREREGISTERED_E3)}")  # fmt: skip
        verified = _git_verify(prereg, describe, repo)
    else:
        verified = "not confirmatory"
    receivers = {n: Receiver(n, str(r["loop"]), float(r["alpha"]), float(r["t_s"]), float(r["bn_eff_hz"]))
                 for n, r in summary["receivers"].items()}  # fmt: skip
    units: dict[str, Unit] = {}
    for name in summary["units"]:
        udir = run_dir / "units" / name
        _verified(udir, describe)
        rec = _json(udir / "unit.json")
        u = rec["unit"]
        if u["name"] != name or list(rec["receives"]) != list(receivers):
            raise RunRefused(f"{udir}: unit.json does not record this unit under the run's configurations")
        units[name] = Unit(name, u["family"], None if u["level"] is None else float(u["level"]), int(u["realization"]),
                           str(u["block"]), TwinClock(**rec["clock"]))  # fmt: skip
    ghosts = _ghosts(run_dir, summary)
    return E3Run(run_dir, run_dir.name, str(exp), confirmatory, describe, spec, summary, started, receivers, units,
                 ghosts, prereg, verified)  # fmt: skip
