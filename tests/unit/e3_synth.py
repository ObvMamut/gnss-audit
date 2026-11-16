"""Synthetic E3 runs with a known log10 r per (cell, configuration, ghost), in the runner's layout.

Each receive of each ghost holds independent Gaussian errors at every record, with variance r * sigma_th^2, sigma_th
being B3's thermal SD at the reported C/N0 the file carries (constant) and the configuration's B_n,eff and T. So the
oracle variance over realizations is r * sigma_th^2 and log10 r is known. Records come every T on recording time,
offset by a fraction of a record per realization (as a real receiver's are), over a short analysis span after onset.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from gnssaudit.experiments import e2, e3, e4
from gnssaudit.truth.rxtime import TwinClock
from gnssaudit.uq.baselines import b3_sigma_rad
from tests.helpers import file_sha

FS = 1.0e6  # a small native rate keeps the stamps exact
CLOCK = TwinClock(fs_native_hz=FS, sample_start=0, decim=1, delay=0.0)
GHOSTS = ((7, 32), (8, 31))  # (channel, PRN): ghost 0 first, as run 3's survey A gives
ONSET_S, SPAN_S, CN0 = 55.0, 3.0, 40.0


def receivers(configs: list[str] | None = None) -> dict[str, dict[str, Any]]:
    spec = {"configurations": {"loops": list(e3.LOOP_CELLS), "alphas": list(e3.ALPHAS), "anchor": True}}
    out = {c.name: {"loop": c.cell.name, "alpha": c.alpha, "t_s": c.t_s, "bn_eff_hz": c.bn_eff_hz}
           for c in e3.receive_configs(spec)}  # fmt: skip
    return out if configs is None else {k: v for k, v in out.items() if k in configs}


def _receive(cdir: Path, t_s: float, bn: float, log10_r: Mapping[int, float], rng: np.random.Generator,
             offset: float, kept: bool, cn0_true: float) -> dict[str, Any]:  # fmt: skip
    cdir.mkdir(parents=True)
    t = ONSET_S - 1.0 + offset + np.arange(0.0, SPAN_S + e2.SETTLE_S + 1.0, t_s)
    stamps = np.rint(t * FS).astype(np.uint64)
    t = CLOCK.file_time(stamps)
    sd = b3_sigma_rad(np.full(t.size, CN0), bn, t_s)
    rec: dict[str, Any] = {"lock_ok": True, "truth": {}, "lost_ghost_s": {}, "files": []}
    for ch, prn in GHOSTS:
        e_rad = rng.normal(0.0, sd * np.sqrt(10 ** log10_r[prn]))
        n = t.size
        truth = pa.table({"truth_id": ["u"] * n, "kind": ["ghost"] * n, "sys": ["G"] * n,
                          "prn": np.full(n, prn, np.int16), "signal": ["1C"] * n, "t_rx_s": t,
                          "e_cyc": e_rad / (2 * np.pi), "slip_count": np.zeros(n, np.int16),
                          "arc_id": np.zeros(n, np.int32), "transient": np.zeros(n, bool),
                          "valid": np.ones(n, bool), "regime": np.zeros(n, np.uint8)})  # fmt: skip
        amp = np.sqrt(10 ** (cn0_true / 10) * t_s)  # |P|^2 / E|n|^2 = C/N0 T, the noise of unit power
        prompts = amp + rng.normal(0.0, np.sqrt(0.5), n) + 1j * rng.normal(0.0, np.sqrt(0.5), n)
        iw = pa.table({"channel": np.full(n, ch, np.int32), "sys": ["G"] * n, "prn": np.full(n, prn, np.int16),
                       "signal": ["1C"] * n, "sample_count": stamps, "prompt_i": prompts.real,
                       "prompt_q": prompts.imag, "abs_e": np.ones(n), "abs_l": np.ones(n),
                       "abs_p": np.ones(n), "code_err_chips": np.zeros(n), "cn0_dbhz": np.full(n, CN0),
                       "lock_test": np.ones(n)})  # fmt: skip
        pq.write_table(truth, cdir / f"ghost_truth_ch{ch}.parquet")
        pq.write_table(iw, cdir / f"iw_ch{ch}.parquet")
        rec["files"] += [f"iw_ch{ch}.parquet", f"ghost_truth_ch{ch}.parquet"]
        rec["truth"][str(ch)] = {"computed": kept}
        rec["lost_ghost_s"][str(ch)] = 0.05 if kept else None
    return rec


def make_run(root: Path, cells: Mapping[tuple[str, float], Mapping[str, Mapping[int, float]]], k: int, *,
             experiment: str = "E3", configs: list[str] | None = None, seed: int = 1,
             lost: frozenset[tuple[str, str, int]] = frozenset(), spec_over: Mapping[str, Any] | None = None,
             describe: str = "synthetic", cn0_true: float = CN0, kinds: Mapping[str, str] | None = None,
             ks: Mapping[str, int] | None = None) -> Path:  # fmt: skip
    """A run with `cells[(family, level)][config][prn]` = log10 r at the reported C/N0 CN0, K realizations each (a
    family in `ks` has its own), every configuration of `receivers(configs)`; a (family, config, realization) in `lost`
    has no truth there. The prompts carry cn0_true, which M2's offline estimates read. A family's kind is its name's
    prefix before "-" unless `kinds` names it. Not confirmatory."""
    rx = receivers(configs)
    run = root / experiment / "0123456789ab"
    rng = np.random.default_rng(seed)
    units = []
    for (fam, lv), per_cfg in sorted(cells.items()):
        for r in range(1, (ks or {}).get(fam, k) + 1):
            name = f"A-main-{fam}-{lv:g}-r{r}"
            units.append(name)
            udir = run / "units" / name
            offset = rng.uniform(0.0, 0.02)
            receives = {c: _receive(udir / c, v["t_s"], v["bn_eff_hz"], per_cfg[c], rng, offset,
                                    (fam, c, r) not in lost, cn0_true) for c, v in rx.items()}  # fmt: skip
            unit = {"name": name, "family": fam, "level": lv, "realization": r, "block": "main", "clean": None}
            (udir / "unit.json").write_text(json.dumps({"unit": unit, "receives": receives, "clock": asdict(CLOCK),
                                                        "label": e4.LABEL}))  # fmt: skip
            files = [f"{c}/{f}" for c, rr in receives.items() for f in rr["files"]] + ["unit.json"]
            (udir / "done.json").write_text(json.dumps({"describe": describe,
                                                        "files": {f: file_sha(udir / f) for f in files}}))  # fmt: skip
    spec = {"id": experiment, "config_set": experiment, "confirmatory": False, "seed": 20261120, "onset_s": ONSET_S,
            "segments": {"A": {"interval": "fgi-jt2023-JT23_4.1.5_L1_E1-clean"}},
            "families": {f: {"kind": (kinds or {}).get(f, f.split("-")[0])} for f, _ in cells},
            **(spec_over or {})}  # fmt: skip
    summary = {"units": units, "receivers": rx, "label": e4.LABEL, "preregistered": None,
               "survey_check": {"A": {"ghosts": [[32, 1510.0], [31, -2440.0]]}}}  # fmt: skip
    (run / "manifest.json").write_text(json.dumps({"run_id": run.name, "git_describe": describe, "spec": spec,
                                                   "summary": summary}))  # fmt: skip
    (run / "started.json").write_text(json.dumps({"confirmatory": False, "git_describe": describe,
                                                  "started_utc": "2026-11-20T08:00:00+00:00"}))  # fmt: skip
    return run
