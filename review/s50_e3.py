"""s50, E3 scored: H2's reading, written before any E3 unit exists.

The ratio, per (cell, configuration, ghost): log10 r = log10(sigma_oracle^2 / sigma_th^2) (`review._e3_ratio.log10_r`),
on the realizations whose truth is kept there (`review._e3_run.E3Run.kept`), over the analysis epochs (onset plus
settle to the twin's end) snapped to the 20 ms grid with the configuration's own record spacing as tolerance (a 20 ms
record sits anywhere within its integration; `eval.ghost_scoring.grid_records`). sigma_th is B3's at each record's
C/N0: the reported one, or for M2 an offline estimate from the prompts (`cn0_series`).

The grid: the structured cells are the families of kind swept_cw and chirp at E3's level, the noise cells kind noise,
and M3's cells the CW families `spec["m3"]` names, placed on ghost 0's code lines. The reading is per ghost
(`ghost_reading`, `combine`), then H2's triple (`triple`, `outcome`). Beside, deciding nothing: the pooled reading
(both ghosts' r averaged per cell), every cell's log10 r under every configuration (the ridge maps), the B_n,eff
contrast (bn5-t20 against bn15-t20), M2-unsmoothed, and the reading as designed (`as_designed`, every intervention
deciding). Intervals are `review._setb_stats.interval` on bootstrap replicates that resample the realizations jointly
across every cell and configuration, K the realizations. s50 scores only from a clean tree whose analysis files are
those `registry/e3-analysis.yaml` records (`check_clean`, `check_analysis`).
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from gnssaudit.eval.ghost_scoring import GRID_S, grid_records
from gnssaudit.experiments import e3, e4
from gnssaudit.paths import results_root
from review import _common
from review import _setb_stats as st
from review._e3_cn0 import m2m4_unsmoothed_dbhz, nwpr_dbhz
from review._e3_ratio import log10_r, ridge_height, ridge_max
from review._e3_run import E3Run, load_e3_run
from review.s40_e4_cal import git_state

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

STUDY = "s50_e3"
CODE_PATHS = ("review/s50_e3.py", "review/_e3_run.py", "review/_e3_ratio.py", "review/_e3_cn0.py")
BASELINE = e3.config_name("bn15-t1", 0.002)  # the configuration that reads the ridge's existence
CONFIG_INTERVENTIONS = {"M1-alpha": e3.config_name("bn15-t1", 0.05), "M1-T": e3.config_name("bn15-t20", 0.002)}
CN0_INTERVENTIONS = ("M2-unsmoothed", "M2-NWPR")
BESIDE = {"Bn-eff (bn5-t20 vs bn15-t20)": (e3.config_name("bn15-t20", 0.002), e3.config_name("bn5-t20", 0.002))}
STRUCTURED = ("swept_cw", "chirp")
RIDGE_BAR, FLAT, BAND, ALPHA = 0.5, 0.15, (0.8, 1.25), 0.05
GHOST_BONFERRONI = 2  # each ghost read on its own
N_INTERVENTIONS = 5  # "at least one" of the five by Bonferroni x 5 on either ghost; M3 is read on ghost 0
# Read and reported, deciding nothing: the moments estimate over 20 prompts is noisy, and B3's variance is convex in
# C/N0, so its per-record mean sigma_th^2 rises with no mechanism behind it.
BESIDE_INTERVENTIONS = ("M2-unsmoothed",)
# The fewest kept realizations a part's log10 r is read on: with two, the oracle over pairs of distinct realizations
# reads the one pair whatever the bootstrap counts, so its interval has no spread.
MIN_K = 3
OUTCOME_NOTE = ("R-P4-7's reading before Holm (D-64); H2's docs/15 section 2.9 outcome is the dated re-run of set B's "
                "Holm with H2's triple (s53), where H2's adjusted p is at least its p")  # fmt: skip
M2M4_N = 20  # GNSS-SDR's cn0_samples
N_BIT = 20  # code periods per data bit
NWPR_M, NWPR_BLOCKS = 20, 50
N_BOOT = 2000
LABELS = (e4.LABEL, "design committed locally; no third-party timestamp")
REPO = Path(__file__).resolve().parents[1]
ANALYSIS = "registry/e3-analysis.yaml"  # E3's analysis record, one of e3.PREREGISTERED_E3
ANALYSIS_PATHS = ("review/__init__.py", "review/s50_e3.py", "review/_e3_run.py", "review/_e3_ratio.py",
                  "review/_e3_cn0.py", "review/_setb_stats.py", "review/_setb_oracle.py", "review/_e4_run.py",
                  "review/_common.py", "review/s40_e4_cal.py", "review/_e4_models.py", "src/gnssaudit",
                  "pyproject.toml", "uv.lock", "registry/intervals.yaml")  # fmt: skip


class AnalysisRefused(RuntimeError):
    """s50 does not score: its files are not those E3's analysis record pins."""


def _git(repo: Path, *args: str) -> bytes:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, timeout=120, check=False)
    if out.returncode != 0:
        raise AnalysisRefused(f"git {' '.join(args[:2])} failed in {repo}: {out.stderr.decode().strip()!r}")
    return out.stdout


def analysis_files(repo: Path, commit: str, paths: Sequence[str] = ANALYSIS_PATHS) -> dict[str, str]:
    """Path -> SHA-256 of every file the paths hold at `commit`, from git's own blobs, never the tree's files."""
    listed = _git(repo, "ls-tree", "-r", "-z", "--full-tree", f"{commit}^{{commit}}", "--", *paths)
    out = {}
    for entry in listed.split(b"\0")[:-1]:
        meta, path = entry.decode().split("\t", 1)
        mode, kind, oid = meta.split()
        if kind != "blob":
            raise AnalysisRefused(f"{path} at {commit} is a {kind}, not a file")
        out[path] = hashlib.sha256(_git(repo, "cat-file", "blob", oid)).hexdigest()
    missing = [p for p in paths if not any(f == p or f.startswith(p.rstrip("/") + "/") for f in out)]
    if missing:
        raise AnalysisRefused(f"{missing} hold no file at {commit}")
    return dict(sorted(out.items()))


def analysis_record(repo: Path, commit: str, paths: Sequence[str] = ANALYSIS_PATHS) -> dict[str, Any]:
    """The record `--write-analysis` writes: the analysis commit, the paths and every file's SHA-256 there."""
    full = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    return {"analysis_commit": full, "analysis_paths": list(paths), "analysis_files": analysis_files(repo, full, paths)}


def check_clean(repo: Path, paths: Sequence[str] = ANALYSIS_PATHS) -> None:
    """D-64: no uncommitted or untracked file under the analysis paths or the record, ignored files included; the
    files Python imports are those of the tree, so HEAD's blobs alone do not show what would run."""
    dirty = _git(repo, "status", "--porcelain", "-z", "--untracked-files=all", "--ignored=matching", "--",
                 *paths, ANALYSIS).decode()  # fmt: skip
    found = sorted({e[3:] for e in dirty.split("\0") if len(e) > 3 and not e.endswith("__pycache__/")
                    and "/__pycache__/" not in e and not e.endswith(".pyc")})  # fmt: skip
    if found:
        raise AnalysisRefused(f"uncommitted or untracked files under s50's analysis paths: {found[:10]}")


def check_analysis(repo: Path, paths: Sequence[str] = ANALYSIS_PATHS) -> dict[str, Any]:
    """The record committed at HEAD, its working copy equal, and the files at HEAD exactly those it records."""
    raw = _git(repo, "show", f"HEAD:{ANALYSIS}")
    if (repo / ANALYSIS).read_bytes() != raw:
        raise AnalysisRefused(f"{ANALYSIS}: the working copy differs from HEAD")
    rec = yaml.safe_load(raw)
    if not isinstance(rec, dict) or list(rec.get("analysis_paths", [])) != list(paths):
        raise AnalysisRefused(f"{ANALYSIS} does not pin s50's paths {list(paths)}")
    commit = str(rec.get("analysis_commit"))
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"], check=False,
                      capture_output=True).returncode != 0:  # fmt: skip
        raise AnalysisRefused(f"the analysis commit {commit} is not an ancestor of HEAD")
    got = analysis_files(repo, "HEAD", paths)
    want = rec.get("analysis_files")
    if analysis_files(repo, commit, paths) != want:
        raise AnalysisRefused(f"{ANALYSIS}'s files are not the analysis commit's own ({commit})")
    if got != want:
        want = want if isinstance(want, dict) else {}
        diff = sorted(p for p in set(got) | set(want) if got.get(p) != want.get(p))
        raise AnalysisRefused(f"the analysis files at HEAD differ from {ANALYSIS}'s: {diff[:10]}")
    return {"path": ANALYSIS, "sha256": hashlib.sha256(raw).hexdigest(), "analysis_commit": rec["analysis_commit"]}


# ------------------------------------------------------------------------------------------- matrices
def bit_edge(prompts: NDArray[np.complex128]) -> int:
    """The data bits' edge as a record phase in [0, N_BIT): where the in-phase part changes sign most often (NaN
    records count no change)."""
    s = np.sign(prompts.real)
    flips = (s[1:] != s[:-1]) & np.isfinite(s[1:]) & np.isfinite(s[:-1])
    return int(np.argmax(np.bincount(np.arange(1, s.size) % N_BIT, weights=flips, minlength=N_BIT)))


def cn0_series(t: FloatArray, prompts: NDArray[np.complex128], reported: FloatArray, kind: str,
               t_s: float) -> FloatArray:  # fmt: skip
    """Per record, the C/N0 that sigma_th reads: the receiver's, or M2's offline estimate from the prompts
    (`review._e3_cn0`). M2-unsmoothed is the moments estimator without its smoother over GNSS-SDR's 20 prompts;
    M2-NWPR the narrowband/wideband power ratio over 20-prompt blocks aligned to the data bits' edges (`bit_edge`:
    each block one bit), 50 blocks to an estimate. Each record sits on its own time index, so a gap leaves NaN, never
    a block across it."""
    if kind == "reported":
        return reported
    n = np.rint((t - t[0]) / t_s).astype(np.int64)
    dense = np.full(int(n[-1]) + 1, np.nan + 0j)
    dense[n] = prompts
    if kind == "M2-unsmoothed":
        return m2m4_unsmoothed_dbhz(dense, M2M4_N, t_s)[n]
    if kind == "M2-NWPR":
        o = bit_edge(dense)
        per = nwpr_dbhz(dense[o:], NWPR_M, t_s, NWPR_BLOCKS)
        out = np.full(dense.size, np.nan)
        span = NWPR_M * NWPR_BLOCKS
        out[o : o + per.size * span] = np.repeat(per, span)
        return out[n]
    raise ValueError(f"unknown C/N0 kind {kind!r}")


@dataclass(frozen=True)
class Matrix:
    err: FloatArray  # K x T, rad, NaN where a realization holds no kept record
    cn0: FloatArray
    present: tuple[bool, ...]  # per realization: its truth kept in this receive


def matrix(run: E3Run, units: Sequence[str], config: str, ch: int, kind: str = "reported",
           keep: Sequence[bool] | None = None) -> Matrix:  # fmt: skip
    """One (cell, configuration, ghost): every realization's analysis epochs on the 20 ms grid. A realization whose
    truth is not kept there, or that `keep` leaves out (paired contrasts), is a row of NaN."""
    t_s = run.receivers[config].t_s
    rows: list[tuple[FloatArray, FloatArray, FloatArray]] = []
    present = []
    for i, u in enumerate(units):
        ok = run.kept(u, config, ch) and (keep is None or keep[i])
        present.append(ok)
        if not ok:
            rows.append((np.empty(0), np.empty(0), np.empty(0)))
            continue
        s = run.series(u, config, ch)
        cn0 = cn0_series(s.t, s.prompts, s.cn0_dbhz, kind, t_s)
        sel = grid_records(s.t, GRID_S, t_s) & s.ok & (s.t >= run.analysis_start(u))
        rows.append((np.rint(s.t[sel] / GRID_S), s.err_rad[sel], cn0[sel]))
    keys = np.unique(np.concatenate([r[0] for r in rows])) if any(r[0].size for r in rows) else np.empty(0)
    err = np.full((len(units), keys.size), np.nan)
    c = np.full((len(units), keys.size), np.nan)
    for k, (g, e, n) in enumerate(rows):
        if g.size:
            idx = np.searchsorted(keys, g)
            err[k, idx], c[k, idx] = e, n
    return Matrix(err, c, tuple(present))


def draw_counts(k: int, n_boot: int, seed: int) -> IntArray:
    """B x K realization counts, multinomial over the K realizations; a draw of fewer than two distinct realizations
    is drawn again (a variance needs two)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, k), dtype=np.int64)
    for b in range(n_boot):
        while True:
            c = rng.multinomial(k, np.full(k, 1.0 / k))
            if np.count_nonzero(c) >= 2:
                out[b] = c
                break
    return out


@dataclass(frozen=True)
class Est:
    theta: float
    reps: FloatArray  # B
    k: int  # the realizations with data (a composite: the fewest of its parts)


def estimate(run: E3Run, m: Matrix, config: str, counts: IntArray) -> Est:
    rx = run.receivers[config]
    if counts.shape[1] != m.err.shape[0]:
        raise ValueError(f"{counts.shape[1]} counts per replicate for {m.err.shape[0]} realizations")
    k = int(sum(m.present))
    if k < MIN_K:  # no spread to read with two, no variance with fewer
        return Est(float("nan"), np.full(counts.shape[0], np.nan), k)
    theta = float(log10_r(m.err, m.cn0, rx.bn_eff_hz, rx.t_s))
    reps = np.asarray(log10_r(m.err, m.cn0, rx.bn_eff_hz, rx.t_s, counts), dtype=np.float64)
    return Est(theta, reps, k)


# --------------------------------------------------------------------------------------------- reading
def _cells(run: E3Run) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {"structured": [], "noise": [], "m3": []}
    m3 = {f for fams in run.spec.get("m3", {}).values() for f in fams}
    for cell in run.cells():
        fam = cell[0]
        kind = e4.family_kind(run.spec, fam)
        if fam in m3:
            out["m3"].append(cell)
        elif kind in STRUCTURED:
            out["structured"].append(cell)
        elif kind == "noise":
            out["noise"].append(cell)
    return out


def _iv(e: Est, level: float) -> st.Interval:
    """The interval on K = e.k; a replicate left without two drawn realizations of a part is empty and left out."""
    return st.interval(e.theta, e.reps, e.k, level, empty=~np.isfinite(e.reps))


def _two_sided_p(e: Est, c: float) -> float:
    iv = _iv(e, st.BOUND_LEVEL)
    return float(min(1.0, 2 * min(st.p_above(iv, c), st.p_below(iv, c))))


def _height(ests: Sequence[Est]) -> Est:
    """The ridge height: the 95th percentile over the cells."""
    reps = np.stack([e.reps for e in ests])
    with np.errstate(invalid="ignore"):
        rep = np.where(np.isfinite(reps).all(axis=0), np.percentile(reps, 95, axis=0, method="linear"), np.nan)
    return Est(ridge_height([e.theta for e in ests]), rep, min(e.k for e in ests))


def _maximum(ests: Sequence[Est]) -> Est:
    """The ridge's maximum over the cells, which existence reads."""
    reps = np.stack([e.reps for e in ests])
    return Est(ridge_max([e.theta for e in ests]), np.max(reps, axis=0), min(e.k for e in ests))


def _ratio(after: Est, before: Est) -> Est:
    with np.errstate(divide="ignore", invalid="ignore"):
        return Est(float(after.theta / before.theta), after.reps / before.reps, min(after.k, before.k))


def _interval_json(iv: st.Interval) -> dict[str, Any]:
    return {"theta": iv.theta, "lo": iv.lo, "hi": iv.hi}


def _theta_or_nan(e: Est) -> float:
    return e.theta if np.isfinite(e.theta) else float("nan")


def ghost_reading(run: E3Run, ch: int, ghost: int, counts_of: Callable[[int], IntArray]) -> dict[str, Any]:
    """H2's three clauses, flat and insensitive on one ghost.

    Existence: the maximum of log10 r over the structured cells at BASELINE has its 97.5 % lower end (Bonferroni x 2
    over the ghosts) at least RIDGE_BAR. Noise: each noise cell's log10 r within +-FLAT by TOST (90 %). Interventions,
    each a ratio of ridge heights (`_height`), after over before: M1-alpha and M1-T on the realizations kept in both
    configurations, M2-unsmoothed and M2-NWPR (offline C/N0 against reported) and, on ghost 0, M3 (on-line Doppler steps
    against off-line); one changes the height when its 1 - ALPHA / N_INTERVENTIONS interval excludes 1. Flat: every
    cell's log10 r at the baseline within +-FLAT by TOST (90 %). Insensitive: existence holds and every ratio's 90 %
    interval lies inside BAND. Not assessed without the baseline or with no structured cell kept in MIN_K realizations;
    a cell kept in fewer has no log10 r at that configuration, and flat and the noise clause fail on it."""
    cells = _cells(run)
    by_cell = run.cells()
    if BASELINE not in run.receivers:
        return {"assessed": False, "ghost": ghost, "reason": f"the baseline {BASELINE} is not in the run (R-P4-4)"}

    def est(cell: tuple[str, float], config: str, kind: str = "reported", keep: Sequence[bool] | None = None) -> Est:
        units = by_cell[cell]
        return estimate(run, matrix(run, units, config, ch, kind, keep), config, counts_of(len(units)))

    def height_ratio(after: Sequence[Est], before: Sequence[Est]) -> Est | None:
        both = [(a, b) for a, b in zip(after, before, strict=True) if np.isfinite(a.theta) and np.isfinite(b.theta)]
        if not both:
            return None
        return _ratio(_height([a for a, _ in both]), _height([b for _, b in both]))

    base = {cell: est(cell, BASELINE) for cell in cells["structured"] + cells["noise"]}
    measured = [base[c] for c in cells["structured"] if np.isfinite(base[c].theta)]
    if not measured:
        return {"assessed": False, "ghost": ghost, "reason": f"no structured cell keeps truth in {MIN_K} realizations "
                f"at the baseline {BASELINE}"}  # fmt: skip
    ridge = _maximum(measured)
    exist_iv = _iv(ridge, 1 - ALPHA / GHOST_BONFERRONI)
    exist = {"holds": bool(exist_iv.lo >= RIDGE_BAR), "p": st.p_above(_iv(ridge, st.BOUND_LEVEL), RIDGE_BAR),
             "maximum": ridge.theta, "k": ridge.k, "interval_97_5": _interval_json(exist_iv)}  # fmt: skip
    noise_ivs = {_cell_name(c): _iv(base[c], st.BAND_LEVEL) for c in cells["noise"]}
    noise = {"holds": bool(noise_ivs) and all(-FLAT < iv.lo and iv.hi < FLAT for iv in noise_ivs.values()),
             "p": max((st.p_band(iv, -FLAT, FLAT) for iv in noise_ivs.values()), default=1.0),
             "intervals_90": {_cell_name(c): {**_interval_json(noise_ivs[_cell_name(c)]), "k": base[c].k}
                              for c in cells["noise"]}}  # fmt: skip
    ratios: dict[str, Est | None] = {}
    for name, after_cfg in CONFIG_INTERVENTIONS.items():
        if after_cfg not in run.receivers:
            continue  # dropped by the pilot's fallback
        pairs = {c: [run.kept(u, BASELINE, ch) and run.kept(u, after_cfg, ch) for u in by_cell[c]]
                 for c in cells["structured"]}  # fmt: skip
        ratios[name] = height_ratio([est(c, after_cfg, keep=pairs[c]) for c in cells["structured"]],
                                    [est(c, BASELINE, keep=pairs[c]) for c in cells["structured"]])  # fmt: skip
    for name in CN0_INTERVENTIONS:
        ratios[name] = height_ratio([est(c, BASELINE, name) for c in cells["structured"]],
                                    [base[c] for c in cells["structured"]])  # fmt: skip
    m3 = run.spec.get("m3")
    if ghost == 0 and m3:
        on, off = ([est(c, BASELINE) for c in cells["m3"] if c[0] in m3[side]] for side in ("on", "off"))
        if any(np.isfinite(e.theta) for e in on) and any(np.isfinite(e.theta) for e in off):
            ratios["M3"] = _ratio(_height([e for e in on if np.isfinite(e.theta)]),
                                  _height([e for e in off if np.isfinite(e.theta)]))  # fmt: skip
    interv: dict[str, Any] = {}
    for name, e in ratios.items():
        if e is None:
            interv[name] = {"assessed": False, "decides": name not in BESIDE_INTERVENTIONS, "changes": False,
                            "insensitive": False, "p": 1.0}  # fmt: skip
            continue
        wide, band = _iv(e, 1 - ALPHA / N_INTERVENTIONS), _iv(e, st.BAND_LEVEL)
        interv[name] = {"assessed": True, "decides": name not in BESIDE_INTERVENTIONS, "ratio": e.theta, "k": e.k,
                        "changes": bool(wide.lo > 1 or wide.hi < 1),
                        "p": _two_sided_p(e, 1.0), "interval_bonferroni": _interval_json(wide),
                        "insensitive": bool(BAND[0] < band.lo and band.hi < BAND[1]),
                        "interval_90": _interval_json(band)}  # fmt: skip
    flat_ivs = [_iv(e, st.BAND_LEVEL) for e in base.values()]
    flat = bool(flat_ivs) and all(-FLAT < iv.lo and iv.hi < FLAT for iv in flat_ivs)
    read = combine(exist, noise, interv)
    per_family = {kind: ridge_height(th) if (th := [base[c].theta for c in cells["structured"]
                                                     if e4.family_kind(run.spec, c[0]) == kind
                                                     and np.isfinite(base[c].theta)]) else None
                  for kind in STRUCTURED}  # fmt: skip
    return {"assessed": True, "ghost": ghost, "channel": ch, "existence": exist, "noise": noise,
            "interventions": interv, "p": read["p"], "supported": read["supported"], "flat": flat,
            "insensitive": read["insensitive"], "as_designed": read["as_designed"],
            "cells": {_cell_name(c): _theta_or_nan(base[c]) for c in base},
            "beside": {"height_per_family": per_family}}  # fmt: skip


def combine(
    exist: Mapping[str, Any], noise: Mapping[str, Any], interv: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """One ghost's clauses combined over the interventions that decide (not BESIDE_INTERVENTIONS), at Bonferroni x
    N_INTERVENTIONS: supported when all three clauses hold; p the largest of the clauses' p (existence's `p_above`
    RIDGE_BAR, the noise cells' larger TOST p, min(1, n min_m p_m) over the two-sided p_m of the interventions).
    Beside, the reading as designed, every intervention deciding."""

    def read(names: Sequence[str]) -> dict[str, Any]:
        vs = [interv[n] for n in names]
        assessed = [v for v in vs if v["assessed"]]
        p_iv = min(1.0, N_INTERVENTIONS * min((v["p"] for v in vs), default=1.0))
        return {"supported": bool(exist["holds"] and noise["holds"] and any(v["changes"] for v in assessed)),
                "insensitive": bool(exist["holds"] and assessed and all(v["insensitive"] for v in assessed)),
                "p": max(exist["p"], noise["p"], p_iv)}  # fmt: skip

    return {**read([n for n in interv if n not in BESIDE_INTERVENTIONS]), "as_designed": read(list(interv))}


def _cell_name(cell: tuple[str, float]) -> str:
    return f"{cell[0]}@{cell[1]:g}"


def ridge_maps(run: E3Run) -> dict[str, Any]:
    """Every cell's log10 r under every configuration and ghost (point values: the ridge maps), deciding nothing."""
    out: dict[str, Any] = {}
    for config, rx in run.receivers.items():
        for ch, prn in run.ghosts:
            m = {}
            for cell, units in run.cells().items():
                mx = matrix(run, units, config, ch)
                m[_cell_name(cell)] = float(log10_r(mx.err, mx.cn0, rx.bn_eff_hz, rx.t_s))
            out[f"{config}/PRN{prn}"] = m
    return out


def pooled(per: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Beside, deciding nothing: per cell at the baseline, log10 of the two ghosts' mean r."""
    names = [set(r["cells"]) for r in per if r["assessed"]]
    if len(names) != len(per) or not names:
        return {}
    with np.errstate(invalid="ignore"):
        return {
            n: float(np.log10(np.mean([10 ** r["cells"][n] for r in per]))) for n in sorted(set.intersection(*names))
        }


def check_cells(run: E3Run) -> None:
    """Each cell's units are realizations 1 to K: the row of realization r is r's in every cell and configuration, so
    one draw resamples them jointly."""
    for cell, units in run.cells().items():
        got = [run.units[u].realization for u in units]
        if got != list(range(1, len(units) + 1)):
            raise ValueError(f"cell {_cell_name(cell)} holds realizations {got}, not 1 to {len(units)}")


def h2(run: E3Run, *, n_boot: int = N_BOOT, seed: int | None = None) -> dict[str, Any]:
    if run.experiment != "E3":
        raise ValueError("H2 is read on E3's run only, never on development data")
    check_cells(run)
    seed = int(run.spec["seed"]) if seed is None else seed
    drawn: dict[int, IntArray] = {}

    def counts_of(k: int) -> IntArray:
        if k not in drawn:
            drawn[k] = draw_counts(k, n_boot, seed)
        return drawn[k]

    per = [ghost_reading(run, ch, g, counts_of) for g, (ch, _) in enumerate(run.ghosts)]
    designed = [{**r, **r["as_designed"]} if r["assessed"] else r for r in per]
    return {"labels": list(LABELS), "n_boot": n_boot, "seed": seed, "per_ghost": per, "triple": triple(per),
            "outcome_note": OUTCOME_NOTE,
            "beside": {"pooled": pooled(per), "ridge_maps": ridge_maps(run), "contrasts": dict(BESIDE),
                       "triple_as_designed": triple(designed)}}  # fmt: skip


def triple(per: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """H2's triple from the ghosts' readings: falsified if both are flat or one is insensitive; the rule holds if one
    is supported; p = min(1, 2 min_g p_g). Not tested, at p = 1, if no ghost is assessed."""
    assessed = [r for r in per if r["assessed"]]
    if not assessed:
        return {"rule_holds": False, "falsified": False, "p": 1.0, "not_assessed": [r["reason"] for r in per]}
    falsified = (len(assessed) == len(per) and all(r["flat"] for r in assessed)) or any(
        r["insensitive"] for r in assessed)  # fmt: skip
    return {"rule_holds": any(r["supported"] for r in assessed), "falsified": bool(falsified),
            "p": float(min(1.0, GHOST_BONFERRONI * min(r["p"] for r in assessed)))}  # fmt: skip


def outcome(triple: Mapping[str, Any]) -> str:
    """The reading before Holm (OUTCOME_NOTE): falsified takes priority; supported when the rule holds and it is not
    falsified."""
    if triple.get("not_assessed"):
        return "not tested"
    if triple["falsified"]:
        return "falsified"
    return "supported" if triple["rule_holds"] else "inconclusive"


def external_record(result: Mapping[str, Any], day: str) -> dict[str, Any]:
    """registry/setb-external.yaml's form (s45.EXTERNAL_KEYS): H2's triple for the dated re-run of Holm. An H2 that
    was not tested has no triple to enter: set B's record already holds it at p = 1."""
    t = result["triple"]
    if t.get("not_assessed"):
        raise ValueError(f"H2 was not tested ({t['not_assessed']}): there is nothing to enter in Holm's re-run")
    return {"date": day, "label": "; ".join(result["labels"]),
            "tests": {"H2": {"rule_holds": bool(t["rule_holds"]), "falsified": bool(t["falsified"]),
                             "p": float(t["p"])}}}  # fmt: skip


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s50_e3", description="s50, H2 on E3's run")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", type=Path, help="E3's run: <results>/E3/<run id>")
    group.add_argument("--write-analysis", action="store_true", help=f"write {ANALYSIS} for HEAD (the design commit)")
    args = ap.parse_args(argv)
    code = git_state(CODE_PATHS)
    if code["dirty"]:
        raise RuntimeError(f"uncommitted changes under s50's paths: {code['dirty']}")
    if args.write_analysis:
        path = REPO / ANALYSIS
        head = (
            "# E3's analysis record (R-P4-9): written by `python -m review.s50_e3 --write-analysis`, never by hand.\n"
        )
        path.write_text(head + yaml.safe_dump(analysis_record(REPO, "HEAD"), sort_keys=False))
        print(f"wrote {path}")
        return path
    check_clean(REPO)
    analysis = check_analysis(REPO)
    run = load_e3_run(args.run_dir)
    result = h2(run)
    result["outcome"] = outcome(result["triple"])
    meta = {"provenance": {"run_dir": str(args.run_dir), "run_id": run.run_id, "describe": run.describe,
                           "confirmatory": run.confirmatory, "git_verified": run.git_verified,
                           "preregistered": run.preregistered, "results_root": str(results_root()), "code": code,
                           "analysis": analysis}}  # fmt: skip
    return _common.save(STUDY, result, meta)


if __name__ == "__main__":
    main()
