"""E3's runner: one injected twin per (cell, realization), received under every receiver configuration.

- **Segment A only.** The configuration set is `E3` (confirmatory) or `E3-dev` (development data, never
  confirmatory). Set B, segment B and the pulsed families are always refused, before anything is read.
- **Units** are E4's (`e4.Unit`, `e4.disturbances`). One jammer draw per (cell, realization), seeded by `e2._cell`, is
  shared by every configuration, so configuration contrasts are paired. A clean twin is the realization's ghosts alone.
- **Receives.** Each twin is injected once into /dev/shm and received under every configuration (a `LOOP_CELLS` cell at
  a C/N0 smoother alpha, and `ANCHOR`, the default loop); a receive keeps the ghosts' reduced columns and truth, the
  stock lock verdict and the logs; lock is retried as in E4 (`rx_attempts`), and a channel still unlocked is set
  aside and counted. G-warmup-lock is reported per configuration (a lock failure is data, not re-run) and stops the
  run only under `abort_on_gate_failure`.
- **Confirmatory start.** started.json records `PREREGISTERED_E3`, each file committed before `started_utc`, and the
  start refuses unless each commit is on the local branch `design_ref`.
- **Seeds.** E3's root is set in `experiments/E3.yaml`, E3-dev's is `DEV_ROOT`; a root that a configuration set or
  another committed spec holds is refused. Every result carries `e4.LABEL`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from gnssaudit.experiments import Outcome, e2, e4
from gnssaudit.experiments.e0b import T_S, LoopCell, lock_report, loop_cell
from gnssaudit.experiments.e4 import DUMP_RUNS_AT_ONCE
from gnssaudit.experiments.twin import (
    LockPolicy,
    finish_run,
    inject_twin,
    jsonable,
    receive,
    receiver_spec,
    runs_of,
    set_aside_excluded,
)
from gnssaudit.gates import GateReport
from gnssaudit.io.fairdata import require_free
from gnssaudit.paths import results_root
from gnssaudit.uq.loop import CarrierLoop

LABEL = e4.LABEL
CONFIG_SETS = ("E3", "E3-dev")  # the confirmatory run and its development data; nothing else
DEV_SET = "E3-dev"
DEV_ROOT = 20261113  # E3-dev's root; E3's own is set in experiments/E3.yaml
LOOP_CELLS = ("bn15-t1", "bn15-t20", "bn5-t20")  # the C/A cells; bn5-t1 failed to pull in
ALPHAS = (0.002, 0.05)  # cn0_smoother_alpha
DROPPED = {"bn5-t1": "the 5 Hz, 1 ms cell is dropped on C/A: it failed to pull in in 9 of 9 runs on segment A"}
ANCHOR = ("default", 0.002)  # the default loop at the stock alpha, received beside the cells
ALPHA_KEY = "cn0_smoother_alpha"
DESIGN_REF = "design_ref"  # the spec key naming the local branch the design commits must be on
PREREGISTERED_E3 = {
    "rules": e4.RULES_DOC,
    "s48": "review/results/s48_e3_design_inputs.json",
    "analysis": "registry/e3-analysis.yaml",
}
# a ghost's records are kept from this long before onset (s50 reads from onset + settle)
KEEP_BEFORE_ONSET_S = 5.0


# ------------------------------------------------------------------------------------- configurations
@dataclass(frozen=True)
class ReceiverConfig:
    """One receive of a twin: a loop cell at a C/N0 smoother alpha. `t_s` and `bn_eff_hz` are the loop the receiver
    is configured with: B_n,eff is computed from the bandwidth the configuration file carries (`cell.overrides`, 4
    decimals), not from the target, so r's thermal side reads the loop that ran."""

    name: str
    cell: LoopCell
    alpha: float
    t_s: float
    bn_eff_hz: float

    def overrides(self, template: str) -> dict[str, str]:
        return {**self.cell.overrides, f"Tracking_{template}.{ALPHA_KEY}": f"{self.alpha:g}"}


def configured_bn_eff_hz(cell: LoopCell, template: str = "1C") -> float:
    """B_n,eff of the loop the configuration file sets: the inverse map's bandwidth as written (`pll_bw_hz` at 1 ms,
    `pll_bw_narrow_hz` at an extended T), through GNSS-SDR's recursion with its source timing (kappa = 1/2); the
    default loop's own model when no bandwidth is overridden."""
    role = f"Tracking_{template}"
    if f"{role}.pll_bw_narrow_hz" in cell.overrides:
        bn = float(cell.overrides[f"{role}.pll_bw_narrow_hz"])
        return CarrierLoop.gnsssdr(bn, cell.t_s, kappa=0.5, t_code_s=T_S).bn_eff_hz()
    if f"{role}.pll_bw_hz" in cell.overrides:
        return CarrierLoop.gnsssdr(float(cell.overrides[f"{role}.pll_bw_hz"]), cell.t_s, kappa=0.5).bn_eff_hz()
    return cell.loop.bn_eff_hz()


def config_name(loop: str, alpha: float) -> str:
    return f"{loop}-a{alpha:g}"


def _config(loop: str, alpha: float, template: str) -> ReceiverConfig:
    cell = loop_cell(loop, template)
    return ReceiverConfig(config_name(loop, alpha), cell, float(alpha), cell.t_s, configured_bn_eff_hz(cell, template))


def receive_configs(spec: dict[str, Any] | Any) -> list[ReceiverConfig]:
    """The spec's configurations (`configurations: {loops, alphas, anchor}`): every loop at every alpha, then the
    anchor when `anchor` is true. A dropped loop, an unknown loop, a repeated one, or an alpha outside (0, 1] is
    refused."""
    c = spec["configurations"]
    loops, alphas = [str(x) for x in c["loops"]], [float(a) for a in c["alphas"]]
    if not loops or not alphas or len(set(loops)) != len(loops) or len(set(alphas)) != len(alphas):
        raise ValueError(f"configurations: loops {loops} and alphas {alphas} must be non-empty and distinct")
    if not all(0.0 < a <= 1.0 for a in alphas):
        raise ValueError(f"configurations: alphas {alphas} must lie in (0, 1]")
    for loop in loops:
        if loop not in LOOP_CELLS:
            raise ValueError(f"configurations: loop cell {loop!r} is not one of {', '.join(LOOP_CELLS)}"
                             + (f" ({DROPPED[loop]})" if loop in DROPPED else ""))  # fmt: skip
    template = str(spec.get("template", "1C"))
    out = [_config(loop, a, template) for loop in loops for a in alphas]
    if c.get("anchor", False):
        out.append(_config(*ANCHOR, template))
    return out


# --------------------------------------------------------------------------------------- held out, seeds
def refuse_heldout(spec: dict[str, Any] | Any) -> None:
    """Before anything is read, refuse unconditionally (e4.HeldOut) a configuration set other than E3 or E3-dev, set B
    as E4's start rule reads it (`e4.is_set_b`: configuration set B, or any segment on the held-out recording) and any
    pulsed family."""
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
        raise e4.HeldOut("; ".join(reasons) + ": E3 never reads set B, segment B or a pulsed family")


def other_roots(spec: dict[str, Any] | Any, repo: Path | None = None) -> frozenset[int]:
    """The roots E3's spec may not draw from: the configuration sets' (`e4.CONFIG_SET_ROOTS`) and every `seed` of a
    spec committed at HEAD under experiments/ with another id (so E3's own spec, on a resume, is not its own rival).
    Fails closed without a git HEAD."""
    repo = e4.REPO if repo is None else repo
    head = e4._git_out(repo, "rev-parse", "HEAD")
    if head is None:
        raise ValueError(f"{repo}: no git HEAD, so the committed specs cannot be read: E3's root guard fails closed")
    listing = e4._git_out(repo, "ls-tree", "-z", "--name-only", head.strip(), f"{e4.SPECS_REL}/") or ""
    seeds = set(e4.CONFIG_SET_ROOTS.values())
    for name in sorted(n for n in listing.split("\0") if n.endswith(".yaml")):
        d = yaml.safe_load(e4._git_out(repo, "show", f"{head.strip()}:{name}") or "")
        if isinstance(d, dict) and "seed" in d and d.get("id") != spec.get("id"):
            seeds.add(int(d["seed"]))
    return frozenset(seeds)


def check_spec(spec: dict[str, Any] | Any, *, repo: Path | None = None) -> None:
    """Refuse a spec the runner cannot run as written: no explicit confirmatory flag, an id that is not its
    configuration set, development data marked confirmatory or not on DEV_ROOT, a root another spec or a configuration
    set holds, a confirmatory run without the six configurations (LOOP_CELLS x ALPHAS) or without `design_ref`, a
    family that is not additive, a block without a seed block of at least e4.SEED_BLOCK_MIN or with a level outside
    levels_db_hz, a realization beyond the code offsets drawn, clean twins of another layout than `data`, an
    rx_attempts outside 1 to e4.RX_ATTEMPTS_MAX, and no reference ghosts for a segment
    (`survey_check.reference.<segment>.ghosts`)."""
    if not isinstance(spec.get("confirmatory"), bool):
        raise ValueError(f"confirmatory must be an explicit true or false, not {spec.get('confirmatory')!r}")
    cs = spec.get("config_set")
    if spec.get("id") != cs:
        raise ValueError(f"configuration set {cs!r} runs as experiment {cs}, not {spec.get('id')!r}")
    if cs == DEV_SET:
        if spec["confirmatory"]:
            raise ValueError("E3-dev is development data and is never confirmatory")
        if int(spec["seed"]) != DEV_ROOT:
            raise ValueError(f"E3-dev draws from its own root {DEV_ROOT}, not {spec['seed']}")
    roots = other_roots(spec, repo)
    if int(spec["seed"]) in roots:
        raise ValueError(f"root {spec['seed']} is drawn by a configuration set or another committed spec "
                         f"({sorted(roots)}): E3 draws from a root of its own")  # fmt: skip
    n_rx = spec.get("rx_attempts")
    if isinstance(n_rx, bool) or not isinstance(n_rx, int) or not 1 <= n_rx <= e4.RX_ATTEMPTS_MAX:
        raise ValueError(f"rx_attempts must be an integer from 1 to {e4.RX_ATTEMPTS_MAX}, not {n_rx!r}")
    configs = receive_configs(spec)
    if spec["confirmatory"]:
        names = {c.name for c in configs}
        want = {config_name(loop, a) for loop in LOOP_CELLS for a in ALPHAS}
        if not want <= names:
            raise ValueError(f"a confirmatory E3 run receives every twin under the six configurations "
                             f"{sorted(want)}, not {sorted(names)} (every loop cell at every alpha)")  # fmt: skip
        if not isinstance(spec.get(DESIGN_REF), str) or not spec[DESIGN_REF]:
            raise ValueError(f"a confirmatory E3 run names the local branch its design is on ({DESIGN_REF})")
    levels = {float(v) for v in spec["levels_db_hz"]}
    k = int(spec["code_offsets"]["k"])
    for fam in spec["families"]:
        if e4.family_kind(spec, fam) not in e4.ADDITIVE:
            raise ValueError(f"family {fam}: kind {e4.family_kind(spec, fam)!r} is not an additive jammer")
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


# ------------------------------------------------------------------------------ the confirmatory start
def on_branch(repo: Path, commit: str, ref: str) -> bool:
    """Whether `commit` is an ancestor of the local branch `ref` (the design check reads a local branch, not a
    remote)."""
    r = subprocess.run(["git", "merge-base", "--is-ancestor", commit, f"refs/heads/{ref}"], cwd=repo,
                       capture_output=True, text=True, timeout=30, check=False)  # fmt: skip
    return r.returncode == 0


def check_design(run_dir: Path, spec: dict[str, Any] | Any, *, repo: Path | None = None) -> dict[str, dict[str, str]]:
    """A confirmatory start: every file of `PREREGISTERED_E3` committed strictly before started_utc and recorded in
    started.json (`e4.record_preregistration`), and each recorded commit on the local branch `design_ref`."""
    repo = e4.REPO if repo is None else repo
    rec = e4.record_preregistration(run_dir, repo=repo, files=PREREGISTERED_E3, pins={})
    ref = str(spec[DESIGN_REF])
    off = {k: r["commit"][:12] for k, r in rec.items() if not on_branch(repo, r["commit"], ref)}
    if off:
        raise e4.PreregistrationError(f"{off}: not on the local branch {ref} (E3's design is committed on {ref} "
                                      f"before its start)")  # fmt: skip
    return rec


# -------------------------------------------------------------------------------------------- the plan
@dataclass
class Context(e2.Context):
    configs: list[ReceiverConfig] = field(default_factory=list)
    plan: dict[str, e4.Unit] = field(default_factory=dict)
    # e4.Context's other two fields, left empty: no reserve rule in E3
    reserve: dict[str, Any] = field(default_factory=dict)
    rounds: list[dict[str, Any]] = field(default_factory=list)


def plan_e3(spec: dict[str, Any] | Any, seg: e2.Segment) -> list[e4.Unit]:
    """Segment seg's units: the clean twins (data layout), then each block's cells by realization, every ghost scored.
    Realization r takes code-phase entry r - 1 of the run's own draw (`e4.code_offsets` on the spec's root)."""
    offs = e4.code_offsets(spec)
    if offs.shape[0] != len(seg.ghosts):
        raise ValueError(f"segment {seg.key}: {len(seg.ghosts)} ghosts, {offs.shape[0]} in the spec")

    def off(r: int) -> tuple[float, ...]:
        return tuple(float(x) for x in offs[:, r - 1])

    every = tuple(range(len(seg.ghosts)))
    units = [e4.Unit(f"{seg.key}-clean-data-r{r}", seg.key, "clean", "A", None, "data", r, None, None, 0, None, None,
                     off(r), every)
             for r in range(1, int(spec.get("clean", {}).get("data", 0)) + 1)]  # fmt: skip
    seeds: dict[int, str] = {}
    for tag, b in sorted(spec["blocks"].items()):
        sb = int(b["seed_block"])
        for fam, lvs in sorted(b["cells"].items()):
            for lv in sorted(float(v) for v in lvs):
                for r in e4._realizations(b):
                    seed = e2._cell(spec, fam, lv, r, sb)
                    name = f"{seg.key}-{tag}-{fam}-{lv:g}-r{r}"
                    if seed in seeds:
                        raise ValueError(f"{name} and {seeds[seed]} would run the same jammer draw")
                    seeds[seed] = name
                    units.append(e4.Unit(name, seg.key, tag, "A", None, "data", r, fam, lv, seed, sb, None, off(r),
                                         every))  # fmt: skip
    return units


def check_ghosts(spec: dict[str, Any] | Any, seg: e2.Segment) -> dict[str, Any]:
    """The run's own survey must place the ghosts where the spec's reference does (PRN, Doppler), else the run does
    not start (e4.SurveyRefused)."""
    ref = [[int(p), float(d)] for p, d in spec["survey_check"]["reference"][seg.key]["ghosts"]]
    got = [[int(g.params["prn"]), float(g.params["doppler_hz"])] for g in seg.ghosts]
    if got != ref:
        raise e4.SurveyRefused(f"segment {seg.key}: the survey places the ghosts at {got}, not the reference {ref}")
    return {"ghosts": got, "reference": ref}


# ------------------------------------------------------------------------------------------- one unit
def receive_bytes(seg: e2.Segment, cfg: ReceiverConfig, onset_s: float) -> tuple[int, int]:
    """(kept, dumps) for one receive of a twin: what `keep_ghosts` keeps, each ghost's reduced columns and truth over
    the seconds from KEEP_BEFORE_ONSET_S before onset (E4's bytes per record) at the configuration's record rate, and
    DUMP_RUNS_AT_ONCE runs' dumps of every channel at the code-period rate."""
    seconds = (seg.source.sample_end - seg.source.sample_start) / seg.source.fs_hz
    kept_s = max(0.0, seconds - (onset_s - KEEP_BEFORE_ONSET_S))
    k = e4.KEPT_B_PER_RECORD
    kept = int(np.ceil(kept_s / cfg.t_s)) * len(seg.ghost_ch) * (k["iw_ghost"] + k["truth"])
    return kept, int(np.ceil(seconds / T_S)) * len(seg.channels) * e4.DUMP_B_PER_RECORD * DUMP_RUNS_AT_ONCE


def unit_need(ctx: Context, u: e4.Unit) -> int:
    seg = ctx.segments[u.segment]
    sizes = [receive_bytes(seg, c, float(ctx.spec["onset_s"])) for c in ctx.configs]
    return sum(k for k, _ in sizes) + max(d for _, d in sizes)


def storage_need(ctx: Context, units: list[e4.Unit]) -> int:
    """Every unfinished unit's files, and `pipelines` units' dumps at once."""
    todo = [u for u in units if not (ctx.unit_dir(u.name) / "done.json").exists()]
    if not todo:
        return 0
    seg_d = max(receive_bytes(ctx.segments[u.segment], c, float(ctx.spec["onset_s"]))[1] for u in todo
                for c in ctx.configs)  # fmt: skip
    kept = sum(unit_need(ctx, u) for u in todo) - len(todo) * seg_d
    return kept + int(ctx.spec.get("pipelines", 1)) * seg_d


def receive_name(u: e4.Unit, cfg: ReceiverConfig) -> str:
    return f"{u.name}@{cfg.name}"


def _from(tab: pa.Table, t: float) -> pa.Table:
    return tab.filter(pa.array(tab.column("t_rx_s").to_numpy() >= t))


def keep_ghosts(
    cdir: Path, tracks: dict[int, pa.Table], ghost_ch: Any, tfiles: list[str], keep_from: float
) -> list[str]:
    """What a receive keeps: each ghost's reduced columns and its truth file (already written, computed on the
    whole track) from recording time keep_from on, the same rows in both. The real channels' columns are not kept:
    E3 reads the ghosts only, and the lock policy and verdict are taken from the tracks before this."""
    files = [e2._write(cdir, f"iw_ch{ch}.parquet", e4.reduced(_from(t, keep_from), ghost=True))
             for ch, t in sorted(tracks.items()) if ch in ghost_ch]  # fmt: skip
    for f in tfiles:
        e2._write(cdir, f, _from(pq.read_table(cdir / f), keep_from))
    return files + list(tfiles)


def receive_one(ctx: Context, u: e4.Unit, cfg: ReceiverConfig, src: Any, ds: list[Any], udir: Path) -> dict[str, Any]:
    """Unit u's twin received under one configuration: the ghosts' reduced columns, each ghost's truth on its own
    track, the stock lock verdict and the receiver's logs in units/<unit>/<config>/; the dumps go once read."""
    seg, spec = ctx.segments[u.segment], ctx.spec
    template = str(spec.get("template", "1C"))
    cdir = udir / cfg.name
    cdir.mkdir()
    name = receive_name(u, cfg)
    rx = receiver_spec(spec, template=template, extra=cfg.overrides(template))
    t0 = time.perf_counter()
    tw = receive(name, src, seg.channels, ctx.work, float(spec["timeout_s"]), rx, clock=seg.clock, warmup_s=ctx.warm,
                 t_int_s=cfg.t_s, expected_doppler_hz=seg.expected_doppler_hz,
                 lock_policy=LockPolicy(frozenset(seg.ghost_ch), int(spec.get("min_locked_real", 4))),
                 max_attempts=int(spec["rx_attempts"]), free_failed_dumps=True)  # fmt: skip
    set_aside_excluded(tw)
    tfiles, truths, _, rec = e4._truth(ctx, u, tw, ds, cdir)  # type: ignore[arg-type]
    onset, end, warm_abs = e4._times(seg, spec)
    files = keep_ghosts(cdir, tw.tracks, seg.ghost_ch, tfiles, onset - KEEP_BEFORE_ONSET_S)
    for ch, truth in truths.items():  # each kept record stands for one integration of this configuration's T
        rec["lost_ghost_s"][ch] = e4.lost_truth_s(truth, onset, end, t_int_s=cfg.t_s)
    rec["stock_lock_verdict"] = lock_report(tw.tracks, template, warm_abs)
    rec.update(config=cfg.name, loop=cfg.cell.name, alpha=cfg.alpha, t_s=cfg.t_s, bn_eff_hz=cfg.bn_eff_hz,
               overrides=cfg.overrides(template), config_sha256=tw.art.config_sha256, rx_wall_s=tw.art.wall_s,
               attempts=tw.attempts, unlocked=tw.unlocked, lock_ok=tw.lock_ok, warmup=tw.warmup,
               receive_s=time.perf_counter() - t0, files=files)  # fmt: skip
    ctx.runs.update(runs_of([tw]))
    e2._keep_unit_logs(ctx, name, cdir)  # the logs kept, the dumps of every attempt deleted
    return rec


def run_unit(ctx: Context, u: e4.Unit) -> None:
    """Inject unit u's twin once, receive it under every configuration, delete its bytes; unit.json and done.json."""
    udir = ctx.unit_dir(u.name)
    if e2.is_done(udir, ctx.describe):
        rec = json.loads((udir / "unit.json").read_text())
        if rec["unit"] != e4.unit_json(u) or list(rec["receives"]) != [c.name for c in ctx.configs]:
            raise RuntimeError(f"{u.name}: unit.json does not record this plan's unit and configurations")
        return
    require_free(ctx.run_dir, int(ctx.spec.get("pipelines", 1)) * unit_need(ctx, u))
    shutil.rmtree(udir, ignore_errors=True)
    udir.mkdir(parents=True)
    t_start = time.perf_counter()
    seg = ctx.segments[u.segment]
    ds = e4.disturbances(ctx.spec, seg, u)
    n_out = (seg.source.sample_end - seg.source.sample_start) // seg.clock.decim
    with e2.SHM_BUDGET.hold(4 * n_out, e2.shm_path(ctx, u.name)):
        for c in ctx.configs:
            for stale in [ctx.work / receive_name(u, c), *ctx.work.glob(f"{receive_name(u, c)}~*")]:
                shutil.rmtree(stale, ignore_errors=True)
        src, report = inject_twin(u.name, seg.source, ds, e2.front_end(ctx, u), ctx.work, seg.n0,
                                  workers=e2.inject_workers(ctx.spec, u.mode))  # fmt: skip
    receives: dict[str, Any] = {}
    try:
        for cfg in ctx.configs:
            receives[cfg.name] = receive_one(ctx, u, cfg, src, ds, udir)
    finally:
        src.path.unlink(missing_ok=True)
    files = [f"{c}/{f}" for c, r in receives.items() for f in r["files"]]
    rec = {"label": LABEL, "unit": e4.unit_json(u), "clock": asdict(seg.clock), "receives": receives,
           "injection": {"output_sha256": report.output_sha256, "clip_count": report.clip_count,
                         "achieved_db_hz": report.achieved_db_hz, "inject_s": report.timings_s.get("total")},
           "bytes": sum((udir / f).stat().st_size for f in files), "wall_s": time.perf_counter() - t_start}  # fmt: skip
    (udir / "unit.json").write_text(json.dumps(jsonable(rec), indent=1, sort_keys=True) + "\n")
    e2.mark_done(udir, ctx.describe, [*files, "unit.json"])


# ---------------------------------------------------------------------------------------- aggregation
def aggregate(ctx: Context, units: list[e4.Unit]) -> tuple[dict[str, Any], list[tuple[str, GateReport]]]:
    """Per configuration: G-warmup-lock (every unit's receive met the lock policy) and each failing unit's unlocked
    channels; per unit and configuration the truth lost after onset + settle; wall time and bytes."""
    by_cfg: dict[str, dict[str, Any]] = {c.name: {"failed": {}, "lost_ghost_s": {}} for c in ctx.configs}
    wall, kept = {}, {}
    for u in units:
        rec = json.loads((ctx.unit_dir(u.name) / "unit.json").read_text())
        wall[u.name], kept[u.name] = rec["wall_s"], rec["bytes"]
        for name, r in rec["receives"].items():
            if not r["lock_ok"]:
                by_cfg[name]["failed"][u.name] = r["unlocked"]
            by_cfg[name]["lost_ghost_s"][u.name] = r["lost_ghost_s"]
    gates = [(f"[{name}]", GateReport("G-warmup-lock", not v["failed"], {"failed_units": v["failed"]}))
             for name, v in by_cfg.items()]  # fmt: skip
    summary = {"label": LABEL, "units": [u.name for u in units], "configurations": by_cfg,
               "receivers": {c.name: {"loop": c.cell.name, "alpha": c.alpha, "t_s": c.t_s, "bn_eff_hz": c.bn_eff_hz,
                                      "overrides": c.overrides(str(ctx.spec.get("template", "1C")))}
                             for c in ctx.configs},
               "timing": {"wall_s_per_unit": wall, "wall_s_median": float(np.median(list(wall.values())))},
               "storage": {"bytes_per_unit": kept}}  # fmt: skip
    return summary, gates


def run_e3(spec: dict[str, Any], run_dir: Path) -> Outcome:
    refuse_heldout(spec)  # before anything is read
    check_spec(spec)
    try:
        first = json.loads((run_dir / "started.json").read_text())
    except FileNotFoundError:
        raise RuntimeError(
            f"{run_dir}: no started.json; E3 runs under `gnssaudit run`, which writes it first"
        ) from None
    confirmatory = bool(spec["confirmatory"]) or bool(first.get("confirmatory"))
    if confirmatory and spec["config_set"] == DEV_SET:
        raise ValueError(f"{run_dir}: E3-dev is development data and is never confirmatory")
    prereg = check_design(run_dir, spec) if confirmatory else None
    work = results_root() / f"{spec['id']}-work" / run_dir.name
    work.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(e2.SHM_ROOT / work.name, ignore_errors=True)
    template = str(spec.get("template", "1C"))
    ctx = Context(spec, run_dir, work, str(first["git_describe"]), receiver_spec(spec, template=template), {}, {}, {},
                  {}, configs=receive_configs(spec))  # fmt: skip
    try:
        for key in spec["segments"]:
            ctx.segments[key] = e2._segment_survey(ctx, key)
        surveys = {key: check_ghosts(spec, ctx.segments[key]) for key in spec["segments"]}
        units = [u for key in spec["segments"] for u in plan_e3(spec, ctx.segments[key])]
        ctx.plan = {u.name: u for u in units}
        require_free(results_root(), storage_need(ctx, units))
        e2._parallel(ctx, run_unit, units)
        summary, gates = aggregate(ctx, units)
    finally:
        shutil.rmtree(e2.SHM_ROOT / work.name, ignore_errors=True)
    summary["preregistered"] = prereg
    summary["survey_check"] = surveys
    summary["gates"] = {g.gate + sfx: {"passed": g.passed, **jsonable(g.details)} for sfx, g in gates}
    n_failed = finish_run(run_dir, work, summary, gates, spec.get("abort_on_gate_failure", False))
    inputs = [seg.source.path for seg in ctx.segments.values()]
    inputs += [e4.REPO / rel for rel in PREREGISTERED_E3.values()] if prereg is not None else []
    return Outcome(inputs=inputs, counts={"units": len(units), "receives": len(units) * len(ctx.configs),
                                          "gates_failed": n_failed}, summary=jsonable(summary))  # fmt: skip
