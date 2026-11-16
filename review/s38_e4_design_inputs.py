"""S38: E4's design inputs from E2 run 3, segment A only.

Exploratory; it decides nothing. Segment B stays held out: every unit path goes through `segment_a_file`, which
refuses any unit not named "A-..." or "survey-A" and any file name that leaves the unit's folder, and the files read
are exactly the keys of PINS and UNIT_PINS, each checked against its SHA-256 (equal to its unit's done.json record).
  1. The ghosts' thermal variance: Var(e_cyc) of the clean twin's absolute ghost error (units/A-clean-A/
     ghost_abs_ch{7,8}.parquet; channel 7 is PRN 32, channel 8 PRN 31) on valid, non-transient epochs from onset +
     SETTLE_S, the window var_cyc2 uses; beside it B3's value from the clean tracks' median C/N0 at the default loop
     (configured 35 Hz, B_n,eff 30.256 Hz, T = 1 ms). Which ghost has the design's single value PLAN_THERMAL_CYC2?
  2. The interference shares: per unit and ghost, unit.json var_cyc2.ghostNN (the jammed-minus-clean twin difference
     after onset + 2 s) over that ghost's thermal variance; `e4_mixing` gives the mode A grid shares at E4's levels,
     which s37's G4 forecast uses.
  3. The channels on segment A's common time grid: the survey channels less those the clean twin did not lock.

Inputs: run 3 (9650dc00e766) summary.json, manifest.json and the pinned unit files, read-only.
Output: review/results/s38_e4_design_inputs.json.

Usage: uv run python -m review.s38_e4_design_inputs (seconds).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from gnssaudit.experiments.e2 import SETTLE_S
from gnssaudit.uq.loop import CarrierLoop
from review._common import save
from review.s30_k_rule_null import SourceRefused
from review.s34_front_end_acceptance import RUN3_DIR, RUN3_ID, RUN3_SUMMARY_SHA256

T_S = 1e-3
PLAN_THERMAL_CYC2 = 3.996e-5  # the E4 design's single "ghost thermal variance"; question 1 identifies the ghost
E4_LEVELS = (60.0, 65.0, 70.0)  # E4's interference levels, dB-Hz
SEGMENT_A = ("A-", "survey-A")
CLEAN = "A-clean-A"
GHOST_CHANNELS = (7, 8)

# Every file read, relative to the run directory, with its SHA-256 (equal to its unit's done.json record).
PINS: dict[str, str] = {
    "summary.json": "f38389b07f8c025114d980d4c0cef1952f6f102b2f5d493e1eb19f717be2a88b",
    "manifest.json": "da1808ad5c142345fb18aa90834a9d8e214028609761c2d473cc3d292ed3212a",
    "units/A-clean-A/unit.json": "90976828870654c653b0d96eafbc0f6165ebd08e698f032080be8e894de49cb2",
    "units/A-clean-A/ghost_abs_ch7.parquet": "7781b32b9899b788141791b83bcc0f5dc0dea5ff904408cf50757505b73b3a4e",
    "units/A-clean-A/ghost_abs_ch8.parquet": "8253e94e0cc85eda6c6de59138f439f9e5c757a4701d1c6926fb006e8372d510",
    "units/A-clean-A/track_ch7.parquet": "2e47b229d241f3321bb97206ee273a02aea076fe79b984856e651b31712868e7",
    "units/A-clean-A/track_ch8.parquet": "29db7ab3aca9b635d5778516c509cbd5f5d4a9799ac414c9fdd389ee51806fb3",
}
UNIT_PINS: dict[str, str] = {
    "units/A-grid-chirp-50-A/unit.json": "b37485fd9cf866e308e4c05eee9aa47642eaf2d27c5b4152db41c7f334cb8a83",
    "units/A-grid-chirp-50-B10/unit.json": "4fb58552aa2b333048a76a898de1fac6600220c6f04f233aa996cee5f9c01048",
    "units/A-grid-chirp-55-A/unit.json": "23a053aba0005f0041e7d0297954cc7de0ca6ff6cd374d27463a186e9be99723",
    "units/A-grid-chirp-55-B10/unit.json": "308b69ab36b320e34826dc2eefbb5e85d500aaa33240ba7d9b409b9ef3838801",
    "units/A-grid-chirp-60-A/unit.json": "63fb08b2765f3e66f420b68cb988221a8ce047c7fe26283b5417b34b1fe006ca",
    "units/A-grid-chirp-60-B10/unit.json": "cf181a5f12e3dedee8f3106bd073af4a8dd1a3ab770286c65dee7362a12f6043",
    "units/A-grid-chirp-65-A/unit.json": "cdc709d8774591d24c756e30a688bd3d673b23b10dc6138646106f949c81b521",
    "units/A-grid-chirp-65-B10/unit.json": "8891c8a28866e26007edc5d5a11ee845dabae6bd0c6d2ea09465a0555ae1fc76",
    "units/A-grid-chirp-70-A/unit.json": "972c12cd69ac910864da0f3caaf2ed87fbc4666e9dbf9705a174ae42dd339e36",
    "units/A-grid-chirp-70-B10/unit.json": "c9d2704c1010ca7221148520c5e67d31edb878e23cc12fc0c00eae5ef5afa275",
    "units/A-grid-noise-50-A/unit.json": "a543d720aa6572980c69fd95c42d36cdd28230bc7a259b279f9fc39fb695f273",
    "units/A-grid-noise-50-B10/unit.json": "cde3ae29a2d5d084e8d30dbb5890eae191a0b25955a0e49841cc72deb95f692e",
    "units/A-grid-noise-55-A/unit.json": "8ffcd30574d308ce1afed3e0d72f15ea7981a4b067da8e991b5f2b26f3b762a8",
    "units/A-grid-noise-55-B10/unit.json": "14be2856e9a7a3deaf4e2f46a2007449b0b1394bce734ed7ade45132e8e6ad0f",
    "units/A-grid-noise-60-A/unit.json": "00ee87faaa47eeb74eb974bb6f8f4629d7d746c302a25bf7f3406b4db7ae1c63",
    "units/A-grid-noise-60-B10/unit.json": "8c140a38e3aeec11282b51a1aa5e54b07c4ccec5fac706ab5b4dd2aff19b9e77",
    "units/A-grid-noise-65-A/unit.json": "d7d8670734f4324e2e613c7950190c618a06c424d3ab0fed83fc639f447c2024",
    "units/A-grid-noise-65-B10/unit.json": "d1357a0a836531162a2229a4e8f190c0cf4ac81a5510f401db8acf0881aae46d",
    "units/A-grid-noise-70-A/unit.json": "fcac2b7f232e47dbcbdd4a17eef620c4d3af659ad2af73aed49da50a0bdfdb81",
    "units/A-grid-noise-70-B10/unit.json": "a617d9323a6b592147be75c4d6cceff8d4657ac00b12884c4eb8bccdddce9769",
    "units/A-grid-swept_cw-50-A/unit.json": "cc0250f26b71a2c03125a4a8dcf286781e347a94fdbfe622950172a409cce358",
    "units/A-grid-swept_cw-50-B10/unit.json": "29044403f50941fab5a382dce6518dcd9b921db96280e274f9934ebfe456bbeb",
    "units/A-grid-swept_cw-55-A/unit.json": "f528e3a26a2bd6c8ff35993754dc5e600f04965848d9a97247d69c0dad07f46d",
    "units/A-grid-swept_cw-55-B10/unit.json": "bd194e347784445ee70457d768bfda162caed0cfb56a8f748af9672579fe518f",
    "units/A-grid-swept_cw-60-A/unit.json": "ebd34f8f34ec02f8954132ecf4e1ab22fd307097c8d6163451741c859836ac0e",
    "units/A-grid-swept_cw-60-B10/unit.json": "c8e7515a6c91a9c03918544264f1bfa4261d54cca3ba83abc301b7341c532d22",
    "units/A-grid-swept_cw-65-A/unit.json": "050ad9e2a1c32e43ba68ede5a4bc35f6cb024ef7e16fb433bf76526104e9d932",
    "units/A-grid-swept_cw-65-B10/unit.json": "11a83aa6fa16f811a11e0c0325e9a00b29c22199a48d7967bc73720771ab5f5c",
    "units/A-grid-swept_cw-70-A/unit.json": "8cac0649c565f80e1699da5cee0ca212fb8f64cd0e8bd2f780bcff3ff6f45c8a",
    "units/A-grid-swept_cw-70-B10/unit.json": "91e51a7e8831df911fe6b5b6d981e5f2c4b2cd372982b97c336de84f064ec040",
    "units/A-tau-noise-65-B1/unit.json": "7ce3f0044312ae83b6f89d1e691baff31f9547c78b2abe37ed1b6680fadce184",
    "units/A-tau-noise-65-B100/unit.json": "514e518edc55d2aa25bede9d97a219603d48aa11d5d523ad01ca45642ddb318a",
    "units/A-tau-swept_cw-65-B1/unit.json": "e3a608b6c98b6a9926958331d17e7288377b6368fa44b67ea97b38d6c6eafd75",
    "units/A-tau-swept_cw-65-B100/unit.json": "95e9ff48e20782d193f502b5c876660d7686ab422988f51b9fd9c7467ac59f39",
}
assert PINS["summary.json"] == RUN3_SUMMARY_SHA256


# ------------------------------------------------------------------------------------------------ the held-out guard
def segment_a_file(run_dir: Path, unit: str, name: str) -> Path:
    """run_dir/units/unit/name, refused (SourceRefused) unless the unit is segment A's (a name starting "A-", or
    "survey-A") and the file name stays inside the unit's folder. The only way this study forms a unit path."""
    if not (unit.startswith(SEGMENT_A[0]) or unit == SEGMENT_A[1]) or "/" in unit or ".." in unit:
        raise SourceRefused(f"{unit}: not a segment A unit; segment B is held out until the freeze")
    parts = PurePosixPath(name).parts
    if not parts or PurePosixPath(name).is_absolute() or any(p in ("..", ".") for p in parts) or len(parts) != 1:
        raise SourceRefused(f"{name}: not a file name inside unit {unit}")
    return run_dir / "units" / unit / name


def pinned_bytes(path: Path, sha256: str, what: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise SourceRefused(f"{path}: not the pinned {what} (SHA-256 {sha256[:8]}...)")
    return raw


def _read(run_dir: Path, rel: str, sha256: str) -> bytes:
    """A pinned file by its run-relative path: run-level files by name, unit files through segment_a_file."""
    parts = PurePosixPath(rel).parts
    if len(parts) == 1 and rel in ("summary.json", "manifest.json"):
        return pinned_bytes(run_dir / rel, sha256, rel)
    if len(parts) != 3 or parts[0] != "units":
        raise SourceRefused(f"{rel}: not a run file this study reads")
    return pinned_bytes(segment_a_file(run_dir, parts[1], parts[2]), sha256, rel)


def _parquet(raw: bytes, columns: Sequence[str]) -> pa.Table:
    return pq.read_table(pa.BufferReader(raw), columns=list(columns))


# ------------------------------------------------------------------------------------------------ question 1
def ghost_thermal(table: pa.Table, *, start_s: float) -> float:
    """Variance of e_cyc on valid, non-transient epochs at or after start_s (cycles^2)."""
    t = table.column("t_rx_s").to_numpy()
    ok = table.column("valid").to_numpy(zero_copy_only=False) & ~table.column("transient").to_numpy(
        zero_copy_only=False
    )
    ok &= t >= start_s
    return float(np.var(table.column("e_cyc").to_numpy()[ok]))


def b3_thermal_cyc2(cn0_dbhz: float, loop: CarrierLoop) -> float:
    """B3's thermal PLL jitter B_n,eff / (C/N0) (1 + 1 / (2 T C/N0)) rad^2, returned in cycles^2."""
    c = 10 ** (cn0_dbhz / 10)
    return loop.bn_eff_hz() / c * (1 + 1 / (2 * loop.t_s * c)) / (2 * np.pi) ** 2


# ------------------------------------------------------------------------------------------------ question 2
def variance_shares(run_dir: Path, thermal: Mapping[str, float], pins: Mapping[str, str]) -> list[dict[str, Any]]:
    """Each pinned unit's ghost interference variance over that ghost's thermal variance. Only the pinned unit.json
    files are read, each through segment_a_file (a segment B pin is refused before anything is opened)."""
    rows: list[dict[str, Any]] = []
    for rel in sorted(pins):
        parts = PurePosixPath(rel).parts
        if len(parts) != 3 or parts[0] != "units" or parts[2] != "unit.json":
            continue
        u = json.loads(_read(run_dir, rel, pins[rel]))
        meta = u["unit"]
        for ghost, var in sorted(u["var_cyc2"].items()):
            if not ghost.startswith("ghost") or ghost not in thermal:
                continue
            rows.append({"unit": parts[1], "family": meta["family"], "level": float(meta["level"]),
                         "mode": meta["mode"], "tau_s": meta.get("tau_s"), "block": meta.get("block"),
                         "ghost": ghost, "var_cyc2": float(var), "share": float(var) / thermal[ghost]})  # fmt: skip
    return rows


def e4_mixing(rows: Sequence[Mapping[str, Any]], levels: Sequence[float] = E4_LEVELS) -> dict[str, Any]:
    """Mode A grid shares at E4's levels: per family and level, each ghost's share and their mean."""
    out: dict[str, Any] = {}
    for r in rows:
        if r["mode"] != "A" or r["block"] != "grid" or r["level"] not in levels:
            continue
        cell = out.setdefault(r["family"], {}).setdefault(f"{r['level']:.1f}", {})
        cell[r["ghost"]] = r["share"]
    for fam in out.values():
        for cell in fam.values():
            cell["mean"] = float(np.mean([v for k, v in cell.items() if k.startswith("ghost")]))
    return out


# ------------------------------------------------------------------------------------------------ the study
def read_inputs(run_dir: Path = RUN3_DIR) -> dict[str, Any]:
    summary = json.loads(_read(run_dir, "summary.json", PINS["summary.json"]))
    manifest = json.loads(_read(run_dir, "manifest.json", PINS["manifest.json"]))
    clean_unit = json.loads(_read(run_dir, f"units/{CLEAN}/unit.json", PINS[f"units/{CLEAN}/unit.json"]))
    abs_tabs, tracks = {}, {}
    for ch in GHOST_CHANNELS:
        rel = f"units/{CLEAN}/ghost_abs_ch{ch}.parquet"
        abs_tabs[ch] = _parquet(_read(run_dir, rel, PINS[rel]), ("t_rx_s", "e_cyc", "valid", "transient"))
        rel = f"units/{CLEAN}/track_ch{ch}.parquet"
        tracks[ch] = _parquet(_read(run_dir, rel, PINS[rel]), ("t_rx_s", "cn0_dbhz"))
    return {"summary": summary, "manifest": manifest, "clean_unit": clean_unit, "abs": abs_tabs, "tracks": tracks}


def main() -> None:
    t0 = time.time()
    inp = read_inputs()
    seg = inp["summary"]["segments"]["A"]
    channels = {int(ch): v for ch, v in seg["channels"].items()}
    start = float(inp["manifest"]["spec"]["onset_s"]) + SETTLE_S  # segment A's t0 is 0 (its records start at 0.12 s)
    loop = CarrierLoop.gnsssdr(35.0, T_S)

    # 1. thermal
    thermal: dict[str, float] = {}
    q1: dict[str, Any] = {}
    for ch in GHOST_CHANNELS:
        prn = int(channels[ch][2])
        if prn not in seg["ghost_prn"]:
            raise SourceRefused(f"channel {ch} is PRN {prn}, not a ghost {seg['ghost_prn']}")
        key = f"ghost{prn:02d}"
        thermal[key] = ghost_thermal(inp["abs"][ch], start_s=start)
        tr = inp["tracks"][ch]
        sel = tr.column("t_rx_s").to_numpy() >= start
        cn0 = float(np.median(tr.column("cn0_dbhz").to_numpy()[sel]))
        b3 = b3_thermal_cyc2(cn0, loop)
        q1[key] = {"channel": ch, "prn": prn, "thermal_cyc2": thermal[key], "cn0_dbhz_median": cn0,
                   "b3_thermal_cyc2": b3, "measured_over_b3": thermal[key] / b3,
                   "over_plan_value": thermal[key] / PLAN_THERMAL_CYC2}  # fmt: skip
    matches = [k for k, v in thermal.items() if abs(v / PLAN_THERMAL_CYC2 - 1) < 1e-3]
    if not matches:
        raise SourceRefused(f"no ghost's thermal variance reproduces the plan's {PLAN_THERMAL_CYC2}: {thermal}")

    # 2. shares, with each ghost's own thermal and with the design's single value
    rows = variance_shares(RUN3_DIR, thermal, UNIT_PINS)
    plan_rows = variance_shares(RUN3_DIR, dict.fromkeys(thermal, PLAN_THERMAL_CYC2), UNIT_PINS)
    mixing = e4_mixing(rows)
    mixing_plan = e4_mixing(plan_rows)

    # 3. channels on the common grid
    unlocked = sorted(int(c) for c in inp["clean_unit"]["unlocked"])
    tracked = sorted(c for c in channels if c not in unlocked)

    for k, v in q1.items():
        print(f"{k}: thermal {v['thermal_cyc2']:.4e} cyc^2 (C/N0 {v['cn0_dbhz_median']:.2f} dB-Hz, B3 "
              f"{v['b3_thermal_cyc2']:.4e}, measured/B3 {v['measured_over_b3']:.3f}, /plan {v['over_plan_value']:.4f})")  # fmt: skip
    for fam, cells in mixing.items():
        for lv, c in cells.items():
            print(
                f"{fam} {lv}: mean {c['mean']:.3f} ({', '.join(f'{k} {v:.3f}' for k, v in c.items() if k != 'mean')})"
            )
    print(f"channels on the common grid: {len(tracked)} {tracked} (unlocked {unlocked})")

    save(
        "s38_e4_design_inputs",
        {
            "label": "exploratory, for the E4-cal design (P3 task 7); conditional, exploratory; front-end premise "
            "unresolved (R-5, R-P3-0)",
            "decides": "nothing",
            "held_out": "segment A only: every unit path through segment_a_file; segment B is never listed or opened",
            "inputs": {"run_id": RUN3_ID, "run_dir": str(RUN3_DIR), "pins": {**PINS, **UNIT_PINS}},
            "design": {
                "thermal": "Var(e_cyc) of units/A-clean-A/ghost_abs_ch{7,8}.parquet on valid, non-transient epochs "
                f"with t_rx_s >= onset_s + SETTLE_S = {start:g} s (var_cyc2's window, experiments/e2.py)",
                "b3": "B_n,eff / (C/N0) (1 + 1 / (2 T C/N0)) rad^2 at CarrierLoop.gnsssdr(35, 1e-3), the median clean "
                "cn0_dbhz over the same epochs",
                "share": "unit.json var_cyc2.ghostNN / thermal(ghostNN)",
                "e4_mixing": f"mode A grid units at {', '.join(f'{x:g}' for x in E4_LEVELS)} dB-Hz",
            },
            "q1_thermal": {"ghosts": q1, "plan_value_cyc2": PLAN_THERMAL_CYC2, "plan_value_is": matches},
            "q2_shares": {"rows": rows, "e4_mixing": mixing, "e4_mixing_plan_thermal": mixing_plan},
            "q3_channels": {
                "survey": sorted(channels),
                "unlocked_in_clean_twin": unlocked,
                "common_grid": tracked,
                "n": len(tracked),
            },  # fmt: skip
            "run_time_s": round(time.time() - t0, 1),
        },
    )


if __name__ == "__main__":
    main()
