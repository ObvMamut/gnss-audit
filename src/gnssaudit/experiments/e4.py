"""E4 and E5 on sets A (calibration) and B (held out): the runner, on E2's machinery (its Context, survey, injection and
receiver, done-files, resume, `e2._parallel` and seed key `e2._cell`). Every result carries LABEL in its summary.

The plan (`plan_e4`): clean twins per ghost layout for realizations 1 to n and, per block, a jammed unit per cell
(family, level), mode and realization. Realization r takes the r-th of k ghost code offsets drawn once per run, the same
in every cell, mode and layout and in its clean twin. The layouts give the ghosts data bits on all (`data`), none
(`dataless`) or all but ghost 0 (`slow`). Truth reads each unit's own ghosts (`ghost_specs(ds)`), never seg.ghosts,
which would miss a phase screen (a `screen` family), a code offset or an `after_ghosts` phase.

A cell keeps its truth (`_cell_kept`) when the truth lost after onset + settle, check C-1 (the jammed track's truth
equals the clean twin's e_c + dPhi up to a constant) and the own-against-plain check pass; G-identity compares each
pair of twins before the onset. Before any unit the runner applies the held-out guard (`refuse_heldout`), checks its
survey against the reference the spec pins (`check_survey`), records a confirmatory start's pre-registered files and
checks the 40 GB storage reserve; under the spec's `lock_reserve`, a group of twins that missed the lock policy on a
ghost alone is received again on a reserve code phase (RESERVE_RULE). Output: the units' directories and summary.json.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from numpy.typing import NDArray

from gnssaudit.eval.ghost_scoring import WindowStats
from gnssaudit.experiments import Outcome, e2
from gnssaudit.experiments.e0b import DEFAULT_BW_HZ, SLIP_CYC, T_S, betz_loss_db, lock_report
from gnssaudit.experiments.twin import (
    Twin,
    finish_run,
    jsonable,
    receiver_spec,
    runs_of,
    sigma_disc_cyc,
    track_as_obs,
)
from gnssaudit.gates import IDENTITY_TOL, SYNC_MIN, GateReport, identity_gate
from gnssaudit.inject import ClipError, Disturbance, clean_twin, disturbance_seed
from gnssaudit.inject.families import (
    PHASE_KINDS,
    GhostSpec,
    after_ghosts,
    gate_start_s,
    ghost_chips_at,
    ghost_code_offsets_chips,
    ghost_code_reserves_chips,
    ghost_phase_rad,
    ghost_specs,
)
from gnssaudit.io.fairdata import require_free
from gnssaudit.io.fetch import commit_part
from gnssaudit.paths import results_root
from gnssaudit.provenance import run_id, sha256_file
from gnssaudit.registry import load_intervals
from gnssaudit.sim import despread
from gnssaudit.truth.ghost import NoAmbiguityWindow, ghost_truth
from gnssaudit.truth.rxtime import TwinClock
from gnssaudit.truth.twin import twin_difference
from gnssaudit.uq.loop import CarrierLoop
from gnssaudit.uq.prompts import block_series

REPO = e2.REPO
FloatArray = NDArray[np.float64]
LABEL = "conditional, exploratory; front-end premise unresolved"  # on every E4 and E5 result
# E4's seed blocks: configurations 100 x block + family index from 1000, above every configuration run 3 drew (0 ghosts,
# 1 grid, 2-8 K-study, 9 thermal, 800 dither, 900 floors), so no seed is one of run 3's
SEED_BLOCK_MIN = 10
CODE_CONFIG = 60  # the code offsets' configuration (realization 0, index = the ghost), drawn by no other run
RESERVE_CONFIG = 61  # the reserve code offsets' configuration (realization 0, index = the ghost), likewise
RESERVE_KEY = "lock_reserve"  # the spec key that turns the reserve rule on: {extra_entries: n}
RESERVE_DIR = "lock_reserve"  # in the run directory: each round's record (round_<n>.json), the units it retired
RESERVE_MISS = "ghost"  # the one lock-policy miss the reserve rule replaces: any ghost's, the real channels locked
RESERVE_RULE = (
    "D-57 (3), the reserve rule, with its 'scored ghost' read 'any ghost' (the owner's decision of 10 Nov 2026, item "
    "2): a group of twins (one segment, layout and realization, which share its code phase: every cell, mode and "
    "screen of it and its clean twin) in which a twin missed the lock policy within rx_attempts on its ghosts alone "
    "(one or more ghost channels unlocked after the last attempt, scored or not, and at least min_locked_real real "
    "channels locked) takes the next unused code-phase entry of its layout, and every unit of the group is received "
    "again on it, inside the run and before any scoring. A layout's entries are those of the k drawn that none of its "
    "realizations takes, then the extra_entries reserves. Round 1 reads every group, round n + 1 the groups round n "
    "replaced; a round's failing groups take the free entries in (segment, layout, realization) order. A group with a "
    "real-channel miss (fewer than min_locked_real real channels locked) is not replaced, nor one whose layout has no "
    "entry left: G-warmup-lock then fails"
)
FIT_MIN_RECORDS = 1000  # records before the first scored target a channel's bit-edge fit needs (1 s at T = 1 ms)
RAMP_S = 0.01  # every jammer's raised-cosine onset, as E2's
LAYOUTS = ("data", "dataless", "slow")  # data bits on every ghost; on none; on all but ghost 0 (the slow class)
SURVEY_LINE_FS_HZ = 4.092e6  # the despread check of a CW's code line: 4 samples per chip
PULSED_WINDOWS_S = (1.0, 2.0, 5.0)  # the pulsed CW's reading per IW window: the design grid, W in {1, 2, 5} s
PULSED_CW_READING = "pulsed_cw_reading.json"  # in the run directory, before any unit
CW_KINDS = ("cw", "pulsed_cw")
ADDITIVE = ("noise", "cw", "swept_cw", "chirp", "slow_noise", "pulsed_noise", "pulsed_cw")
SCREEN = "screen"  # a family that gives the ghosts a phase screen phi_g, not a disturbance of its own
KINDS = (*ADDITIVE, *PHASE_KINDS, SCREEN)
PULSED = ("pulsed_noise", "pulsed_cw")  # run only after the freeze
CONFIG_SETS = ("A", "B")  # A calibrates, B is held out
CONFIG_SET_ROOTS = {"A": 20261029, "B": 20261104}  # each set its own draws: ghosts, code phases and jammer seeds
DEV_SET = "dev"  # development data: a root of its own, never confirmatory
EXPERIMENT_IDS = {"A": "E4", "B": "E4", DEV_SET: "E4-dev"}  # a dev run is its own experiment: results/E4-dev/<run id>
SPECS_REL = "experiments"  # the committed specs (at HEAD), whose confirmatory roots the development set refuses
# A C-1 counts on at least this share of the records from onset + settle to the end: the lost-truth rule lets each of
# its three series lose 1 s, about 5 % of the 63 s scored, and 0.9 leaves room for dPhi's slip exclusions while
# refusing a check read on a part of the run
C1_MIN_FRACTION = 0.9
# Scored truth against plain truth plus (phi_g + after) / 2 pi (`own_vs_plain`): float64 rounding of phases near 1e6 rad
# is about 1e-10 cycle, E4's thermal error about 6e-3
OWN_VS_PLAIN_MAX_CYC = 1e-6
LOOP = CarrierLoop.gnsssdr(DEFAULT_BW_HZ, T_S)  # E4-cal's default carrier loop (35 Hz, T = 1 ms)
LEAK_DRIFT_HZ = 100.0  # Doppler margin around the survey's ghost-to-real offset (GPS Doppler rates under
LEAK_STEP_HZ = 5.0  # 1 Hz/s move it under 60 Hz between the warm-up and the onset), on a 5 Hz grid
IDENTITY_SCREEN_RULE = (
    "units whose ghosts carry a phase screen: the screen acts from sample 0 (it has no onset), so the twins' streams "
    "differ before the onset. On a real channel the difference is the ghosts' C/A cross-correlation leakage times "
    "(e^{j phi_g} - 1): its discriminator variance over thermal is at most, in expectation over the screen, sum_g c_g "
    "F(sigma_g), with c_g = (C/N0_g T) times the worst, over the survey's ghost-to-real offset +-100 Hz, of the code's "
    "|rho|^2 at its worst lag in the receiver's 1 ms prompt (the rules' reference form, 4 samples per chip) and "
    "the loop's error-transfer gain |1 / (1 + g)|^2 at that "
    "offset, and F(sigma) = 2 (1 - e^(-sigma^2 / 2)); G-identity checks the real channels' RMS against "
    f"sqrt({IDENTITY_TOL}^2 + sum_g c_g F(sigma_g)) (real_tol, per channel). The screened ghost channels carry the "
    "screen itself: there it checks only "
    f"that the twins integrate on the same samples (common fraction >= {SYNC_MIN}) and reports their RMS against "
    f"{IDENTITY_TOL}"
)
# Bytes kept per tracking record, measured on a smoke run (reduced IW columns 48.3 per ghost channel and 27.0 per real
# one, own-track truth 18.9 per ghost, full track 90.8 per channel, observables 7.5) times a 1.25 margin; GNSS-SDR's
# dumps per channel and record: the 112-byte tracking record and at most a 56-byte observables record.
KEPT_B_PER_RECORD = {"iw_ghost": 61, "iw_real": 34, "truth": 24, "track": 114, "obs": 10}
DUMP_B_PER_RECORD = 112 + 56
# The receiver dumps a unit holds on disk at once: the measured peak is one run's (a failed run's dumps are freed once
# its warm-up statistics are taken, before the next run starts), whatever the spec's rx_attempts, plus one run's of
# margin. The margin also holds what each attempt's run directory keeps until the unit finishes: pvt/ (1.34 MB) and the
# log (55 kB), measured on one receiver run of segment A: at most 42 MB under 30 attempts, against one run's 181 MB at
# 120,000 records and 9 channels.
DUMP_RUNS_AT_ONCE = 2
RX_ATTEMPTS_MAX = 50  # rx_attempts is an integer from 1 to this
HELD_OUT_RECORDINGS = frozenset({("fgi-jt2023", "JT23_16.1.1_L1_E1.iq")})  # segment B
PREREGISTRATION_FILE = "registry/preregistration.yaml"  # the pre-registration, frozen at D-20
S39_RESULT = "review/results/s39_e4_k_check_null.json"
RULES_DOC = "docs/12 Roadmap, Budget and Risks.md"
PREREGISTERED = {"rules": RULES_DOC, "s39": S39_RESULT}  # committed before started_utc
S39_SHA256 = "740462f1e727f99bd68d9ba76e5936858d1486526cabd3a024efd2047ed02697"  # the rules' pin
PINNED = {"s39": S39_SHA256}  # the committed file must be the one the rules pin
# D-20's public record, added in the commit after the freeze commit: its keys are the set B scorer's
# (review/_setb_guard.py, which cross-checks their values); the runner checks that it is committed with exactly these
# keys (`d20_exists`)
D20_FILE = "registry/d20.yaml"
D20_KEYS = ("d20_date", "freeze_commit", "note_sha256", "manifest_sha256", "e4_cal_run_id", "e4_cal_analysis_commit")
# Set B's start records set A's two files, the pre-registration note, the freeze's files, s46's null at segment B's
# layout (set B's K check), set B's analysis record and D-20's file (recorded, not pinned)
NOTE_FILE = "docs/15 Pre-registration H1–H5.md"
MANIFEST_FILE = "registry/heldout-manifest.yaml"
MANIFEST_SHA256 = "35f2d5168b42f6b0df1c8733dd29eb037a08f390beb939973bb5f0dbcbaa7044"  # preregistration.yaml cites it
SETB_ANALYSIS = "registry/setb-analysis.yaml"  # set B's analysis commit and the scorer's paths
S46_RESULT = "review/results/s46_setb_k_check_null.json"
# s46's null, committed after the freeze and D-20 and before set B
S46_SHA256 = "3c22f1dbb15537cd730e53be8911e284a8e18347fd95e9d960dfa2005f92244e"
PREREGISTERED_B = {"rules": RULES_DOC, "s39": S39_RESULT, "note": NOTE_FILE, "preregistration": PREREGISTRATION_FILE,
                   "manifest": MANIFEST_FILE, "s46": S46_RESULT, "setb_analysis": SETB_ANALYSIS,
                   "d20": D20_FILE}  # fmt: skip
PINNED_B = {"s39": S39_SHA256, "manifest": MANIFEST_SHA256, "s46": S46_SHA256}
IW_GHOST_COLUMNS = ("channel", "sys", "prn", "signal", "sample_count", "prompt_i", "prompt_q", "abs_e", "abs_l",
                    "abs_p", "code_err_chips", "cn0_dbhz", "lock_test")  # fmt: skip
IW_REAL_COLUMNS = ("channel", "sys", "prn", "signal", "sample_count", "prompt_i", "prompt_q", "cn0_dbhz", "lock_test")
EXCLUDED_EXTRA = ("dop_hz",)  # an excluded channel keeps its reduced columns and the Doppler the warm-up check reads


class SurveyRefused(ValueError):
    """E4's own survey is not run 3's survey A, or the CW criteria fail on it: the run does not start."""


class HeldOut(ValueError):
    """The spec reaches the held-out split, or a pulsed unit, before D-20 (the freeze, `d20_exists`) exists."""


class PreregistrationError(ValueError):
    """A confirmatory run whose pre-registered files are not committed before its start, or not the pinned ones."""


# ------------------------------------------------------------------------------------------------ the plan
@dataclass(frozen=True)
class Unit:
    """One twin of E4: its block, mode, ghost layout, realization (from 1), cell (family, level; no level for a phase
    process or a screen), jammer seed (0 for a clean twin), seed block, its clean twin (None: no pair), its ghosts'
    code offsets (one per ghost: the realization's entry, or the reserve entry the reserve rule gave its group,
    `lock_reserve`) and the ghosts its cell is scored and judged on (both, except in the slow class: ghost 0)."""

    name: str
    segment: str
    block: str  # a block tag of the spec, or "clean"
    mode: str  # A | B
    tau_s: float | None  # mode B's AGC time constant
    layout: str  # data | dataless | slow
    realization: int
    family: str | None
    level: float | None
    seed: int
    seed_block: int | None
    clean: str | None
    code_offsets_chips: tuple[float, ...]
    scored: tuple[int, ...]  # ghost indices


@dataclass
class Context(e2.Context):
    plan: dict[str, Unit] = field(default_factory=dict)  # every planned unit, by name (as the reserve rule leaves it)
    reserve: dict[str, Any] = field(default_factory=dict)  # a replaced unit's reserve record, by name
    rounds: list[dict[str, Any]] = field(default_factory=list)  # the reserve rule's rounds, as written


def family_kind(spec: Mapping[str, Any], family: str) -> str:
    """A family's disturbance kind: its `kind`, by default its name."""
    return str(spec["families"][family].get("kind", family))


def _realizations(block: Mapping[str, Any]) -> range:
    if "realizations" in block:
        first, last = (int(x) for x in block["realizations"])
        return range(first, last + 1)
    return range(1, int(block["K"]) + 1)


def check_spec(spec: Mapping[str, Any]) -> None:
    """Refuse (ValueError) a spec the runner cannot run as written. It checks the confirmatory flag, the seed (its
    configuration set's root; the development set: never confirmatory, on a root no confirmatory run draws from) and
    the id (E4 for sets A and B, E4-dev for the development set); the families, the blocks (seed block from
    SEED_BLOCK_MIN, layout, mode, scored ghosts, realizations within the code offsets drawn, levels within
    levels_db_hz, whose top level sets the int16 scale, as E2's grid) and the clean twins; rx_attempts; the reserve
    rule (`lock_reserve`: set B runs under it, E4-cal ran without it); and survey_check, its bounds included."""
    if not isinstance(spec.get("confirmatory"), bool):
        raise ValueError(f"confirmatory must be an explicit true or false, not {spec.get('confirmatory')!r}")
    n_rx = spec.get("rx_attempts")
    if isinstance(n_rx, bool) or not isinstance(n_rx, int) or not 1 <= n_rx <= RX_ATTEMPTS_MAX:
        raise ValueError(f"rx_attempts, the receiver runs a twin may take on its bytes, must be an integer from 1 to "
                         f"{RX_ATTEMPTS_MAX}, not {n_rx!r}")  # fmt: skip
    want = EXPERIMENT_IDS.get(str(spec.get("config_set")))
    if want is not None and spec.get("id") != want:
        raise ValueError(f"configuration set {spec.get('config_set')!r} runs as experiment {want}, not "
                         f"{spec.get('id')!r} (development data is its own experiment, "
                         f"{EXPERIMENT_IDS[DEV_SET]})")  # fmt: skip
    if spec.get("config_set") == DEV_SET:
        if spec["confirmatory"]:
            raise ValueError(dev_confirmatory("the spec's confirmatory: true"))
        if int(spec["seed"]) in confirmatory_roots():
            raise ValueError(f"the development set draws from a root of its own, not root {spec['seed']}, which a "
                             f"confirmatory run draws from (confirmatory_roots)")  # fmt: skip
    else:
        root = CONFIG_SET_ROOTS.get(str(spec.get("config_set")))
        if root is None or int(spec["seed"]) != root:
            raise ValueError(f"configuration set {spec.get('config_set')!r} draws from root {root}, not the spec's "
                             f"seed {spec['seed']} (each configuration set draws from its own root)")  # fmt: skip
    n_ghosts = len(spec["ghosts"]["doppler_hz"])
    k = int(spec["code_offsets"]["k"])
    if RESERVE_KEY in spec:
        lr = spec[RESERVE_KEY]
        n = lr.get("extra_entries") if isinstance(lr, Mapping) else None
        whole = isinstance(lr, Mapping) and set(lr) == {"extra_entries"}
        if not whole or isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"{RESERVE_KEY}, the reserve rule, is {{extra_entries: n}} with n an integer from 0, not "
                             f"{lr!r}")  # fmt: skip
        if (k + n) * float(spec["code_offsets"]["min_sep_chips"]) > 1023.0:
            raise ValueError(f"{RESERVE_KEY}: {k} code offsets and {n} reserves do not fit "
                             f"{spec['code_offsets']['min_sep_chips']} chips apart on 1023 chips")  # fmt: skip
    elif spec.get("config_set") == "B":
        raise ValueError(f"configuration set B runs under the reserve rule: its spec sets {RESERVE_KEY} "
                         f"(registry/heldout-manifest.yaml)")  # fmt: skip
    levels = {float(v) for v in spec["levels_db_hz"]}
    for fam, p in spec["families"].items():
        kind = str(p.get("kind", fam))
        if kind not in KINDS:
            raise ValueError(f"family {fam}: kind {kind!r} is not one of {', '.join(KINDS)}")
        if kind in CW_KINDS and ("f_hz" not in p or {"beat_hz", "beat_ghost"} & set(p)):
            raise ValueError(f"family {fam}: a CW is set by its f_hz, f_J = wrap(f_g + beat) as the rules fix it, not "
                             f"by a beat (an unwrapped beat hits another code line)")  # fmt: skip
    for tag, b in spec["blocks"].items():
        if tag == "clean":
            raise ValueError("a block may not be called clean: the clean twins' names use it")
        sb = b.get("seed_block")
        if not isinstance(sb, int) or sb < SEED_BLOCK_MIN:
            raise ValueError(f"block {tag}: seed_block {sb!r} must be an integer of at least {SEED_BLOCK_MIN}, above "
                             f"every configuration run 3 drew")  # fmt: skip
        if b.get("ghosts", "data") not in LAYOUTS:
            raise ValueError(f"block {tag}: ghost layout {b.get('ghosts')!r} is not one of {', '.join(LAYOUTS)}")
        scored = list(b.get("scored_ghosts", range(n_ghosts)))
        if not scored or len(set(scored)) != len(scored) or not set(scored) <= set(range(n_ghosts)):
            raise ValueError(f"block {tag}: scored_ghosts {scored} are not distinct ghosts of 0..{n_ghosts - 1}")
        mode = b.get("mode", "A")
        if mode not in ("A", "B") or (mode == "B" and "tau_s" not in spec.get("mode_b", {})):
            raise ValueError(f"block {tag}: mode {mode!r} (mode B needs mode_b.tau_s)")
        rs = _realizations(b)
        if not rs or rs[0] < 1 or rs[-1] > k:
            raise ValueError(f"block {tag}: realizations {list(rs)[:1]}..{list(rs)[-1:]} outside 1..{k}, the "
                             f"code_offsets drawn")  # fmt: skip
        for fam, lvs in b["cells"].items():
            if fam not in spec["families"]:
                raise ValueError(f"block {tag}: {fam!r} is not a family of the spec")
            additive = family_kind(spec, fam) in ADDITIVE
            if additive and not lvs:
                raise ValueError(f"block {tag}: {fam} is additive and needs its levels")
            if not additive and lvs is not None:
                raise ValueError(f"block {tag}: {fam} is a {family_kind(spec, fam)} cell and takes no level")
            for lv in lvs or []:
                if float(lv) not in levels:
                    raise ValueError(f"block {tag}: {fam} at {lv} dB-Hz is not in levels_db_hz {sorted(levels)}")
    sc = spec.get("survey_check")
    if not isinstance(sc, Mapping):
        raise ValueError("survey_check (run 3's survey A and the CW family it checks) is missing")
    cw = spec["families"].get(sc.get("cw_family"))
    if cw is None or str(cw.get("kind", sc["cw_family"])) != "cw":
        raise ValueError(f"survey_check: cw_family {sc.get('cw_family')!r} is not a CW family of the spec")
    if not float(sc["doppler_tol_hz"]) > 0:
        raise ValueError("survey_check: doppler_tol_hz must be positive")
    if "bounds" in sc:
        b = sc["bounds"]
        if not (isinstance(b, Mapping) and b and set(b) <= set(SURVEY_BOUNDS)
                and all(type(v) in (int, float) and np.isfinite(v) and v > 0 for v in b.values())):  # fmt: skip
            raise ValueError(f"survey_check: bounds amends {' or '.join(SURVEY_BOUNDS)}, each a positive finite "
                             f"number, and nothing else, not {b!r}")  # fmt: skip
    for key in spec["segments"]:
        ref = sc["reference"].get(key)
        if ref is None or len(ref["ghosts"]) != n_ghosts:
            raise ValueError(f"survey_check: segment {key} has no reference survey of {n_ghosts} ghosts")
    for layout, n in spec.get("clean", {}).items():
        if layout not in LAYOUTS:
            raise ValueError(f"clean twins: layout {layout!r} is not one of {', '.join(LAYOUTS)}")
        if not 0 <= int(n) <= k:
            raise ValueError(f"clean twins: {n} realizations of {layout}, beyond the {k} code_offsets drawn")


def _git_out(repo: Path, *args: str) -> str | None:
    """A git command's stdout in repo, None when it fails (no repository, no such object)."""
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=30, check=False)
    return r.stdout if r.returncode == 0 else None


def confirmatory_roots(repo: Path | None = None) -> frozenset[int]:
    """Every root a confirmatory run draws from, which the development set refuses, read from the specs committed at
    HEAD under experiments/ (an exploratory run may start on a dirty tree, so the working tree is not read): the
    configuration sets' roots (set B has no spec before D-20) and the `seed` of every committed spec with
    `confirmatory: true`. A spec that runs on another run's draws (`source_run: <id>/<run id>`, as E2K and E2post do)
    brings its source's root, the committed spec with that id and run id; a source run that is no committed spec is
    refused, since its root would be unknown. The guard fails closed: with no repository, no committed confirmatory
    spec, or none holding set A's root (E4-cal's), it refuses."""
    repo = REPO if repo is None else repo
    head = _git_out(repo, "rev-parse", "HEAD")
    if head is None:
        raise ValueError(f"{repo}: no git HEAD, so the committed specs cannot be read: the development set's root "
                         f"guard fails closed")  # fmt: skip
    return _confirmatory_roots(repo, head.strip())


@lru_cache(maxsize=16)
def _confirmatory_roots(repo: Path, head: str) -> frozenset[int]:
    # NUL-separated (-z): without it git quotes a name holding a non-ASCII character, a quote, a backslash or a control
    # character, and such a spec would be skipped, its root unrefused
    listing = _git_out(repo, "ls-tree", "-z", "--name-only", head, f"{SPECS_REL}/") or ""
    specs = []
    for name in sorted(n for n in listing.split("\0") if n.endswith(".yaml")):
        d = yaml.safe_load(_git_out(repo, "show", f"{head}:{name}") or "")
        if isinstance(d, dict) and "id" in d:
            specs.append(d)
    by_run = {f"{d['id']}/{run_id(d)}": d for d in specs}
    seeds: set[int] = set()
    confirmatory = [d for d in specs if d.get("confirmatory") is True]
    for d in confirmatory:
        src = d
        for _ in range(len(specs)):  # a source run may itself run on another's draws
            if "source_run" not in src:
                break
            found = by_run.get(str(src["source_run"]))
            if found is None:
                raise ValueError(f"{d['id']} runs on the source run {src['source_run']}, which is no spec committed "
                                 f"under {SPECS_REL}/ at {head[:12]}: its root is unknown")  # fmt: skip
            src = found
        if "seed" in src:
            seeds.add(int(src["seed"]))
    if not confirmatory:
        raise ValueError(f"{repo}: no confirmatory spec committed under {SPECS_REL}/ at {head[:12]}: the development "
                         f"set's root guard fails closed")  # fmt: skip
    if CONFIG_SET_ROOTS["A"] not in seeds:
        raise ValueError(f"{repo}: set A's root {CONFIG_SET_ROOTS['A']} is not among the committed confirmatory specs' "
                         f"seeds {sorted(seeds)} at {head[:12]}: the development set's root guard fails "
                         f"closed")  # fmt: skip
    return frozenset(seeds | set(CONFIG_SET_ROOTS.values()))


def dev_confirmatory(why: str) -> str:
    """The refusal of a confirmatory run on the development set."""
    return f"configuration set {DEV_SET} is development data and is never confirmatory ({why})"


def code_offsets(spec: Mapping[str, Any]) -> FloatArray:
    """(ghosts, k): per ghost i, k code offsets at least min_sep_chips apart from the seed
    disturbance_seed(root, CODE_CONFIG, 0, i); realization r takes column r - 1."""
    co = spec["code_offsets"]
    root, k, sep = int(spec["seed"]), int(co["k"]), float(co["min_sep_chips"])
    return np.stack([ghost_code_offsets_chips(disturbance_seed(root, CODE_CONFIG, 0, i), k, sep)
                     for i in range(len(spec["ghosts"]["doppler_hz"]))])  # fmt: skip


def code_reserves(spec: Mapping[str, Any]) -> FloatArray:
    """(ghosts, n): per ghost i, the reserve rule's n = lock_reserve.extra_entries further code offsets (none without
    the rule), entries k + 1 to k + n, from the seed disturbance_seed(root, RESERVE_CONFIG, 0, i), each at least
    min_sep_chips from the ghost's k offsets and from each other (`ghost_code_reserves_chips`). They are a draw of
    their own because ghost_code_offsets_chips at a larger k redraws all k: the k offsets stay as drawn."""
    offs = code_offsets(spec)
    n = int(spec[RESERVE_KEY]["extra_entries"]) if RESERVE_KEY in spec else 0
    root, sep = int(spec["seed"]), float(spec["code_offsets"]["min_sep_chips"])
    rows = [ghost_code_reserves_chips(disturbance_seed(root, RESERVE_CONFIG, 0, i), n, offs[i].tolist(), sep)
            for i in range(offs.shape[0])]  # fmt: skip
    return np.asarray(rows, dtype=np.float64).reshape(offs.shape[0], n)


def code_entries(spec: Mapping[str, Any]) -> FloatArray:
    """(ghosts, k + n): every code-phase entry, entry e (from 1) in column e - 1: the k drawn offsets (realization r
    takes entry r), then the reserve rule's n (`code_reserves`). Without the rule, code_offsets(spec)."""
    return np.concatenate([code_offsets(spec), code_reserves(spec)], axis=1)


def plan_e4(spec: Mapping[str, Any], seg: e2.Segment) -> list[Unit]:
    """Segment seg's units: the clean twins, then each block's cells by realization. Blocks sharing a seed block share
    draws; two units on one draw in one mode and layout are refused."""
    check_spec(spec)
    if float(spec["onset_s"]) + e2.SETTLE_S < FIT_MIN_RECORDS * T_S:
        raise ValueError(f"the first scored target, onset + {e2.SETTLE_S} s, leaves no {FIT_MIN_RECORDS} records for "
                         f"the bit-edge fit")  # fmt: skip
    offs = code_offsets(spec)
    if offs.shape[0] != len(seg.ghosts):
        raise ValueError(f"segment {seg.key}: {len(seg.ghosts)} ghosts, {offs.shape[0]} in the spec")

    def off(r: int) -> tuple[float, ...]:
        return tuple(float(x) for x in offs[:, r - 1])

    every = tuple(range(len(seg.ghosts)))
    units = [Unit(f"{seg.key}-clean-{layout}-r{r}", seg.key, "clean", "A", None, layout, r, None, None, 0, None, None,
                  off(r), every)
             for layout, n in sorted(spec.get("clean", {}).items()) for r in range(1, int(n) + 1)]  # fmt: skip
    cleans = {u.name for u in units}
    draws: dict[tuple[Any, ...], str] = {}
    for tag, b in sorted(spec["blocks"].items()):
        mode, layout, sb = str(b.get("mode", "A")), str(b.get("ghosts", "data")), int(b["seed_block"])
        tau = float(spec["mode_b"]["tau_s"]) if mode == "B" else None
        scored = tuple(int(i) for i in b.get("scored_ghosts", every))
        for fam, lvs in sorted(b["cells"].items()):
            for lv in [None] if lvs is None else [float(v) for v in lvs]:
                for r in _realizations(b):
                    seed = e2._cell(spec, fam, 0.0 if lv is None else lv, r, sb)
                    name = f"{seg.key}-{tag}-{fam}{'' if lv is None else f'-{lv:g}'}-{mode}{e2._tau_tag(tau)}-r{r}"
                    clean = f"{seg.key}-clean-{layout}-r{r}"
                    key = (seed, mode, tau, layout)
                    if key in draws:
                        raise ValueError(f"{name} and {draws[key]} would run the same draw in one mode and layout")
                    draws[key] = name
                    units.append(Unit(name, seg.key, tag, mode, tau, layout, r, fam, lv, seed, sb,
                                      clean if mode == "A" and clean in cleans else None, off(r), scored))  # fmt: skip
    return units


def ensembles(units: Sequence[Unit]) -> dict[str, list[tuple[int, str]]]:
    """The jammed units on shared draws across blocks (segment, seed block, family, level, mode, layout), as
    (realization, name) in realization order: the K = 51 oracle subset is main's noise-70 cell continued."""
    out: dict[str, list[tuple[int, str]]] = {}
    for u in units:
        if u.block == "clean":
            continue
        lv = "" if u.level is None else f"-{u.level:g}"
        key = f"{u.segment}-{u.seed_block}-{u.family}{lv}-{u.mode}{e2._tau_tag(u.tau_s)}-{u.layout}"
        out.setdefault(key, []).append((u.realization, u.name))
    return {k: sorted(v) for k, v in sorted(out.items())}


def planned_seeds(spec: Mapping[str, Any], units: Sequence[Unit]) -> dict[str, list[int]]:
    """Every integer seed the plan draws: the jammers', the ghosts' (psi_0, bits; e2's survey, configuration 0), the
    code offsets' and the mode B dither's (e2.front_end, configuration 800), and under the reserve rule the reserve
    code offsets' (`code_reserves`; a spec without the rule lists no such key). A screen's draw keys on its ghost's
    seed and the realization, no seed of its own."""
    root, n = int(spec["seed"]), len(spec["ghosts"]["doppler_hz"])
    out = {"jammer": sorted({u.seed for u in units if u.family is not None}),
           "ghost": [disturbance_seed(root, 0, 0, i) for i in range(n)],
           "code_offsets": [disturbance_seed(root, CODE_CONFIG, 0, i) for i in range(n)],
           "dither": [disturbance_seed(root, 800, 0, 0)] if any(u.mode == "B" for u in units) else []}  # fmt: skip
    if RESERVE_KEY in spec:
        out["code_reserves"] = [disturbance_seed(root, RESERVE_CONFIG, 0, i) for i in range(n)]
    return out


def disturbances(spec: Mapping[str, Any], seg: e2.Segment, u: Unit) -> list[Disturbance]:
    """Unit u's disturbance list (onsets on recording time): the segment's ghosts with the realization's code offsets,
    no data on the layout's dataless ghosts (every ghost on `dataless`, ghost 0 on `slow`) and a screen for a screen
    family, then its jammer or phase process at the family's params (a CW at its f_hz). A clean twin is the
    realization's ghosts alone, through `clean_twin`: it serves every cell of its realization and layout, so unlike
    E2's clean twin it carries no zero-gain copy of a cell's jammer."""
    fam = dict(spec["families"][u.family]) if u.family is not None else {}
    kind = family_kind(spec, u.family) if u.family is not None else None
    ghosts = []
    for i, g in enumerate(seg.ghosts):
        extra: dict[str, float] = {"code_offset_chips": u.code_offsets_chips[i]}
        if u.layout == "dataless" or (u.layout == "slow" and i == 0):
            extra["dataless"] = 1.0
        if kind == SCREEN:
            extra |= {k: float(v) for k, v in fam.items() if k.startswith("screen_")}
            extra["screen_seed"] = float(u.realization)
        ghosts.append(replace(g, params={**g.params, **extra}))
    if u.family is None:
        return clean_twin(ghosts)
    if kind == SCREEN:
        return ghosts
    params = {k: float(v) for k, v in fam.items() if k != "kind"}
    onset = seg.t0 + float(spec["onset_s"])
    level = 0.0 if kind in PHASE_KINDS else float(u.level or 0.0)  # a phase process has no level
    return [*ghosts, Disturbance(kind, params, onset, RAMP_S, level, u.seed)]  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------- the survey check
def wrap_hz(x: float) -> float:
    """A frequency folded onto the 1 kHz integrate-and-dump grid of a C/A prompt, [-500, 500) Hz."""
    return (x + 500.0) % 1000.0 - 500.0


def beat_hz(f_j_hz: float, doppler_hz: float) -> float:
    """The despread beat of a CW at f_J on a channel at Doppler f_D: wrap(f_J - f_D)."""
    return wrap_hz(f_j_hz - doppler_hz)


def line_power(prn: int, doppler_hz: float, f_j_hz: float) -> float:
    """E|eta|^2 of a unit-power CW at f_J despread against the ghost (sim.despread): the C/A code line it falls on
    (every line aliases onto the one beat, so four 1 ms blocks give it)."""
    d = despread.Despreader(prn=prn, fs_hz=SURVEY_LINE_FS_HZ, doppler_hz=doppler_hz)
    return float(np.mean(np.abs(d.despread(despread.cw(d.ns * 4, SURVEY_LINE_FS_HZ, f_j_hz, 1.0))) ** 2))


@dataclass(frozen=True)
class PulsedLine:
    """The pulsed CW's despread power on one scored ghost of one unit, and its Betz (C/N0)_eff
    (`pulsed_cw_line_power`). Per burst of the scored span: its start (recording time), its place in the ghost's code
    (chips, [0, 1023)) and rho, its pulse period's mean despread power over the steady CW's code line `line`. Per W of
    PULSED_WINDOWS_S, rho's mean over each of IW's windows (`iw_targets`), 100 W bursts each: a record (1 ms) holds
    the bursts that start in it, so a window's records hold its bursts."""

    unit: str
    ghost: int
    prn: int
    doppler_hz: float
    f_j_hz: float
    level_db_hz: float  # the cell's mean J/N0 at the injector's input
    cn0_db_hz: float  # the ghost's C/N0, set on the same floor
    start_s: float  # the train's drawn start (inject.families.gate_start_s)
    line: float  # L, the steady CW's E|eta|^2 on the ghost (line_power)
    burst_t_s: FloatArray = field(repr=False)
    burst_chip: FloatArray = field(repr=False)
    rho: FloatArray = field(repr=False)
    windows: dict[float, FloatArray] = field(repr=False)

    @property
    def span(self) -> float:
        """rho's mean over the scored span."""
        return float(np.mean(self.rho))

    def loss_db(self, rho: float) -> float:
        """The Betz loss at a mean line power rho: 10 log10(1 + (J/N0) L rho T), e0b.betz_loss_db with kappa = L rho T
        (sim.despread: white N0 gives E|eta|^2 = N0 / T, so a despread power P adds P T to N0)."""
        return betz_loss_db(self.level_db_hz, kappa_s=self.line * rho * T_S)

    def record(self) -> dict[str, Any]:
        """The design values a run records before any unit (PULSED_CW_READING) and in its summary: rho, the loss and
        (C/N0)_eff = C/N0 - loss over the span, per window, and for the steady CW (rho = 1)."""

        def reading(rho: float) -> dict[str, float]:
            loss = self.loss_db(rho)
            return {"rho": rho, "loss_db": loss, "cn0_eff_db_hz": self.cn0_db_hz - loss}

        windows = {}
        for w, means in self.windows.items():
            rows = [reading(float(x)) for x in means]
            windows[f"{w:g}"] = {k: [r[k] for r in rows] for k in ("rho", "loss_db", "cn0_eff_db_hz")}
        return {"unit": self.unit, "ghost": self.ghost, "prn": self.prn, "doppler_hz": self.doppler_hz,
                "f_j_hz": self.f_j_hz, "level_db_hz": self.level_db_hz, "cn0_db_hz": self.cn0_db_hz,
                "start_s": self.start_s, "line": self.line, "bursts": int(self.rho.size), "span": reading(self.span),
                "cw": reading(1.0), "windows": windows}  # fmt: skip


def pulsed_cw_line_power(spec: Mapping[str, Any], seg: e2.Segment, u: Unit, ghost: int) -> PulsedLine:
    """The pulsed CW's reading on scored ghost `ghost` of unit u: a design value, from the survey's ghost, the
    realization's code offset and the drawn start alone, recorded before any unit. A burst's despread power on a C/A
    ghost depends on where it falls in the code, so (C/N0)_eff is computed per realization, scored ghost and IW window.
    No E4-cal path calls it: E4-cal has no pulsed cell, and any unit but a pulsed CW's is refused. The bursts start at
    the drawn start plus whole pulse periods (`gate_start_s`), from onset + settle to the unit's end. A burst's place is
    the ghost's code phase at its start (`ghost_chips_at`: chip0 + code offset + 1.023 MHz x the start + the code
    Doppler slide 1.023 MHz x f_D t / f_L1, mod 1023). Its power is the gate's on-samples despread as `line_power`
    despreads the steady line, at SURVEY_LINE_FS_HZ on each code period it reaches; over its pulse period's integrations
    and the steady CW's line L, it is rho. The code Doppler within a burst (1e-4 chip) is left out, as sim.despread
    leaves it out. The loss is PulsedLine.loss_db, the Betz form with kappa = L rho T."""
    if u.family is None or family_kind(spec, u.family) != "pulsed_cw":
        raise ValueError(f"{u.name}: not a pulsed CW unit (the reading is the pulsed CW's; no E4-cal cell is one)")
    if ghost not in u.scored:
        raise ValueError(f"{u.name}: ghost {ghost} is not one of its scored ghosts {u.scored}")
    ds = disturbances(spec, seg, u)
    g = ghost_specs(ds)[ghost]
    (jam,) = [d for d in ds if d.kind == "pulsed_cw"]
    f_j, prf, duty = (float(jam.params[k]) for k in ("f_hz", "prf_hz", "duty"))
    fs = SURVEY_LINE_FS_HZ
    d = despread.Despreader(prn=g.prn, fs_hz=fs, doppler_hz=g.doppler_hz)
    ns, per_int = d.ns, round(1.0 / (prf * d.t_s))
    if per_int < 1 or abs(per_int * prf * d.t_s - 1.0) > 1e-9:
        raise ValueError(f"{u.name}: a pulse period of {1 / prf} s is not a whole number of {d.t_s} s integrations")
    onset, end, _ = _times(seg, spec)
    start = gate_start_s(jam)
    k = np.arange(np.floor((onset + e2.SETTLE_S - start) * prf), np.ceil((end - start) * prf) + 1)
    t = start + k / prf
    t = t[(t >= onset + e2.SETTLE_S) & (t < end)]
    if not t.size:
        raise ValueError(f"{u.name}: no burst from onset + settle to the unit's end")
    chip = np.asarray(ghost_chips_at(g, t), dtype=np.float64) % 1023.0
    s = chip * (fs / d.chip_rate_hz)
    lo, hi = np.ceil(s).astype(np.int64), np.ceil(s + duty * fs / prf).astype(np.int64)
    m = int(hi.max()) // ns + 1  # the code periods a burst reaches
    cs = np.concatenate([[0.0], np.cumsum(despread.cw(m * ns, fs, f_j, 1.0) * np.conj(d.replica(m)))])
    power = np.zeros(t.size)
    for j in range(m):  # each integration despreads its own part of the burst
        a, b = np.clip(lo, j * ns, (j + 1) * ns), np.clip(hi, j * ns, (j + 1) * ns)
        power += np.abs(cs[b] - cs[a]) ** 2
    line = line_power(g.prn, g.doppler_hz, f_j)
    rho = power / (duty * ns**2 * per_int * line)
    csum = np.concatenate([[0.0], np.cumsum(rho)])
    windows = {}
    for w in PULSED_WINDOWS_S:
        starts = iw_targets(onset, end, w)
        i, j = np.searchsorted(t, starts), np.searchsorted(t, starts + w)
        windows[w] = np.asarray((csum[j] - csum[i]) / (j - i), dtype=np.float64)
    return PulsedLine(u.name, ghost, g.prn, g.doppler_hz, f_j, float(jam.level_db_hz), g.cn0_db_hz, start, line, t,
                      chip, rho, windows)  # fmt: skip


def pulsed_cw_reading(
    spec: Mapping[str, Any], segments: Mapping[str, e2.Segment], units: Sequence[Unit]
) -> list[dict[str, Any]]:  # fmt: skip
    """A run's pulsed CW reading: the `PulsedLine.record()` of every pulsed CW unit and scored ghost, in plan order,
    on its segment's survey; [] for a plan without a pulsed CW unit."""
    return [pulsed_cw_line_power(spec, segments[u.segment], u, g).record() for u in units
            if u.family is not None and family_kind(spec, u.family) == "pulsed_cw" for g in u.scored]  # fmt: skip


SURVEY_BOUNDS = {"sat_clear_hz": 50.0, "line_tol_db": 3.0}  # the two CW criteria a spec's bounds may amend


def survey_refusals(
    reference: Sequence[tuple[int, float]], ghosts: Sequence[tuple[int, float]], sats: Mapping[int, float],
    f_j_hz: float, tol_hz: float, *, sat_clear_hz: float = 50.0, line_tol_db: float = 3.0,
) -> list[str]:  # fmt: skip
    """Why E4 must not start on this survey: its ghosts (PRN, Doppler) are not the reference survey's (another PRN, or
    a Doppler more than tol_hz away), or the CW criteria fail at f_J on it: a ghost beat within 400 Hz of the 500 Hz
    Nyquist, a real satellite within 50 Hz of zero beat, or a ghost's code line more than 3 dB from a C/A line's mean
    power 1/1023. Empty: it may start.

    sat_clear_hz and line_tol_db are those two bounds (SURVEY_BOUNDS, the frozen 50 Hz and 3 dB by default); a spec's
    survey_check.bounds gives others for its run (check_survey)."""
    out = []
    if len(ghosts) != len(reference) or any(p != p0 or abs(f - f0) > tol_hz
                                            for (p, f), (p0, f0) in zip(ghosts, reference, strict=False)):  # fmt: skip
        out.append("ghosts")
    if min(500 - abs(beat_hz(f_j_hz, f)) for _, f in ghosts) < 400:
        out.append("ghost beat within 400 Hz of the Nyquist")
    if min(abs(beat_hz(f_j_hz, f)) for f in sats.values()) < sat_clear_hz:
        out.append(f"real satellite within {sat_clear_hz:g} Hz of zero beat")
    if any(abs(line_db(p, f, f_j_hz)) > line_tol_db for p, f in ghosts):
        out.append("atypical code line")
    return out


def line_db(prn: int, doppler_hz: float, f_j_hz: float) -> float:
    """A ghost's code line at f_J (`line_power`) in dB over a C/A line's mean power 1/1023."""
    return float(10 * np.log10(line_power(prn, doppler_hz, f_j_hz) * 1023))


def check_survey(spec: Mapping[str, Any], seg: e2.Segment) -> dict[str, Any]:
    """E4's own survey of segment seg against the reference (run 3's, pinned in the spec's survey_check by SHA-256),
    before any unit: refused (SurveyRefused) when the reference file is present at its path and is not the pinned
    file, or on any survey_refusals reason; else its record (whether the file was verified, ghosts, f_J and every
    beat) for the summary.

    A spec's survey_check.bounds (check_spec) replaces the CW criteria's bounds it names for this run, an amendment of
    the frozen 50 Hz and 3 dB. The record then also holds the bounds used and each ghost's code line in dB over a C/A
    line's mean (`line_db`); without the key the bounds and the record's form are the frozen ones."""
    sc = spec["survey_check"]
    pinned = sc["reference"][seg.key]
    ref_path = Path(str(pinned["path"])) if pinned.get("path") else None
    state = "no path"
    if ref_path is not None and ref_path.is_file():
        if sha256_file(ref_path) != pinned["sha256"]:
            raise SurveyRefused(f"segment {seg.key}: the reference survey {ref_path} is not the file whose SHA-256 the "
                                f"spec pins ({pinned['sha256'][:12]}...)")  # fmt: skip
        state = "sha256 verified"
    elif ref_path is not None:
        state = "not present"
    ref = [(int(p), float(f)) for p, f in pinned["ghosts"]]
    ghosts = [(int(g.params["prn"]), float(g.params["doppler_hz"])) for g in seg.ghosts]
    sats = {int(seg.channels[ch][2]): float(seg.expected_doppler_hz[int(seg.channels[ch][2])]) for ch in seg.real}
    f_j = float(spec["families"][sc["cw_family"]]["f_hz"])
    bounds = {**SURVEY_BOUNDS, **{k: float(v) for k, v in sc.get("bounds", {}).items()}}
    why = survey_refusals(ref, ghosts, sats, f_j, float(sc["doppler_tol_hz"]), **bounds)
    if why:
        raise SurveyRefused(f"segment {seg.key}: {'; '.join(why)} (survey ghosts {ghosts} against {ref}, f_J {f_j} Hz; "
                            f"E4 runs on run 3's survey A)")  # fmt: skip
    rec = {"reference_sha256": pinned["sha256"], "reference_file": state, "ghosts": ghosts, "f_j_hz": f_j,
           "ghost_beats_hz": [beat_hz(f_j, f) for _, f in ghosts],
           "real_beats_hz": {p: beat_hz(f_j, f) for p, f in sorted(sats.items())}}  # fmt: skip
    if "bounds" in sc:  # an amended run records what it ran under; a run without the key keeps its record's form
        rec.update({"bounds": bounds, "ghost_lines_db": [line_db(p, f, f_j) for p, f in ghosts]})
    return rec


# ------------------------------------------------------------------------------------------- held out, D-20
def _committed(repo: Path, rel: str) -> bytes | None:
    """The bytes of `rel` at HEAD, None when it is not committed there (or repo is no git repository)."""
    r = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=repo, capture_output=True, timeout=30, check=False)
    return r.stdout if r.returncode == 0 else None


def _unedited(repo: Path, rel: str) -> bytes | None:
    """The bytes of `rel` at HEAD when its working copy is that commit's, else None."""
    path = repo / rel
    head = _committed(repo, rel)
    return head if head is not None and path.is_file() and path.read_bytes() == head else None


class UniqueKeyLoader(yaml.SafeLoader):
    """PyYAML's safe loader, refusing a mapping that repeats a key, which PyYAML otherwise reads as its last value:
    D-20's public record must read one way to every parser. The set B scorer's guard reads d20.yaml with it too."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    seen: list[Any] = []
    for key_node, _ in node.value:
        key = loader.construct_object(key_node)
        if key in seen:
            raise yaml.constructor.ConstructorError("while constructing a mapping", node.start_mark,
                                                    f"found duplicate key {key!r}", key_node.start_mark)  # fmt: skip
        seen.append(key)
    return loader.construct_mapping(node)


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def _d20_yaml(raw: bytes, rel: str, loader: type[yaml.SafeLoader]) -> Any:
    """One of D-20's files parsed; a file that does not parse closes the held-out split, by name (fail closed)."""
    try:
        return yaml.load(raw, Loader=loader)
    except yaml.YAMLError as exc:
        raise HeldOut(f"{rel} is not valid YAML, so D-20 cannot be read and the held-out split stays refused: "
                      f"{exc}") from exc  # fmt: skip


def d20_exists(repo: Path) -> bool:
    """D-20, the freeze, exists: registry/preregistration.yaml and registry/d20.yaml are both committed at HEAD with
    working copies that are that commit's; the preregistration says `status: frozen`, and d20.yaml is a mapping of
    exactly `D20_KEYS`, no key repeated (their values are the set B scorer's to check). A file only on disk, a draft,
    an edit since the commit, or the freeze commit alone (one commit before D-20) does not count. Either file present
    but not valid YAML raises HeldOut, naming it."""
    prereg, d20 = _unedited(repo, PREREGISTRATION_FILE), _unedited(repo, D20_FILE)
    if prereg is None or d20 is None:
        return False
    doc = _d20_yaml(prereg, PREREGISTRATION_FILE, yaml.SafeLoader)
    rec = _d20_yaml(d20, D20_FILE, UniqueKeyLoader)
    return (isinstance(doc, dict) and doc.get("status") == "frozen" and isinstance(rec, dict)
            and set(rec) == set(D20_KEYS))  # fmt: skip


def _on_held_out_recording(spec: Mapping[str, Any], intervals: Mapping[str, Any]) -> list[str]:
    """Each segment of the spec on the held-out recording (any interval of it), as a reason."""
    reasons = []
    for key, seg in sorted(spec["segments"].items()):
        iv = intervals[str(seg["interval"])]
        if (iv["dataset_id"], iv["file"]) in HELD_OUT_RECORDINGS:
            reasons.append(f"segment {key} ({seg['interval']}) is on the held-out recording {iv['file']}")
    return reasons


def is_set_b(spec: Mapping[str, Any]) -> bool:
    """Set B as the runner's start rule reads it: configuration set B, or any segment on the held-out recording. A
    pulsed family on another set is not set B."""
    return spec.get("config_set") == "B" or bool(_on_held_out_recording(spec, load_intervals()))


def refuse_heldout(spec: Mapping[str, Any], *, repo: Path | None = None) -> None:
    """Refuse (HeldOut), before anything is read, a spec on segment B (any interval of its recording), on
    configuration set B or with a pulsed family, while D-20 does not exist (`d20_exists`). The spec must name its
    configuration set; the development set is held out as set A is."""
    cs = spec.get("config_set")
    if cs not in (*CONFIG_SETS, DEV_SET):
        raise ValueError(f"config_set must be one of {', '.join((*CONFIG_SETS, DEV_SET))}, not {cs!r}")
    reasons = _on_held_out_recording(spec, load_intervals())
    if cs == "B":
        reasons.append("configuration set B is held out")
    pulsed = sorted(f for f in spec["families"] if family_kind(spec, f) in PULSED)
    if pulsed:
        reasons.append(f"pulsed families {pulsed} run only after the freeze")
    if reasons and not d20_exists(REPO if repo is None else repo):
        raise HeldOut("; ".join(reasons) + f": refused until D-20 exists ({D20_FILE} committed with its keys "
                      f"{', '.join(D20_KEYS)}, and {PREREGISTRATION_FILE} committed with status: frozen)")  # fmt: skip


# ------------------------------------------------------------------------------------------- set B's run spec
SETB_SPEC = "experiments/E4-heldout.yaml"  # written once, after D-20, by write_set_b_spec
SETB_SURVEY_KEYS = ("sha256", "ghosts")  # what set B's survey of segment B gives its spec (survey_check.reference.B)


def set_b_spec(
    manifest: Mapping[str, Any], survey: Mapping[str, Any], *, survey_bounds: Mapping[str, float] | None = None
) -> dict[str, Any]:  # fmt: skip
    """Set B's run spec: the held-out manifest's `spec` key for key, with only its rule-derived values filled in from
    `survey`, run 3's survey of segment B, {"sha256": survey.json's SHA-256, "ghosts": [[PRN, Doppler (Hz)] per ghost]}.
    Each CW family (kind cw or pulsed_cw) takes f_hz = wrap_hz(f_g0 + beat_hz) in place of its beat_hz, f_g0 ghost 0's
    Doppler on the survey (the rule that gives E4-cal's f_hz on run 3's survey A), and survey_check.reference.B takes
    the survey's sha256 and ghosts, which the manifest leaves null. survey_bounds, when given, is an amendment after the
    freeze, entered as survey_check.bounds; nothing else changes. The manifest is not edited, and the spec returned
    passes check_spec. Refused (ValueError): a spec not set B's on segment B alone, a CW not set by its beat or a beat
    on another family, a reference already filled, or a survey that is not a lowercase SHA-256 and one (PRN, finite
    Doppler) per ghost with distinct PRNs."""
    spec = copy.deepcopy(dict(manifest["spec"]))
    if spec.get("config_set") != "B" or list(spec.get("segments", {})) != ["B"]:
        raise ValueError("set_b_spec fills the held-out manifest's spec: configuration set B on segment B alone")
    if set(survey) != set(SETB_SURVEY_KEYS):
        raise ValueError(f"set B's survey gives its spec exactly sha256 and ghosts, not {sorted(survey)}")
    sha = survey["sha256"]
    if not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{64}", sha) is None:
        raise ValueError(f"survey.json's SHA-256 is 64 lowercase hex digits, not {sha!r}")
    n, rows = len(spec["ghosts"]["doppler_hz"]), survey["ghosts"]
    if not (isinstance(rows, (list, tuple)) and len(rows) == n
            and all(isinstance(g, (list, tuple)) and len(g) == 2 and type(g[0]) is int and g[0] >= 1
                    and type(g[1]) in (int, float) and np.isfinite(g[1]) for g in rows)
            and len({g[0] for g in rows}) == n):  # fmt: skip
        raise ValueError(f"set B's survey gives one ghost per ghost of the spec ({n}), each [PRN, Doppler (Hz)] with "
                         f"distinct PRNs and a finite Doppler, not {rows!r}")  # fmt: skip
    ref = spec["survey_check"]["reference"]["B"]
    if ref.get("sha256") is not None or ref.get("ghosts") is not None:
        raise ValueError("the manifest's survey_check.reference.B is already filled: its sha256 and ghosts are null "
                         "until set B's survey gives them, after D-20")  # fmt: skip
    f_g0 = float(rows[0][1])
    for name, fam in spec["families"].items():
        cw = family_kind(spec, name) in CW_KINDS
        if "f_hz" in fam or cw != ("beat_hz" in fam):
            raise ValueError(f"family {name}: the manifest sets every CW by its beat_hz on ghost 0 and no other family "
                             f"by a beat, so f_hz is filled by rule")  # fmt: skip
        if cw:
            spec["families"][name] = {("f_hz" if k == "beat_hz" else k): wrap_hz(f_g0 + float(v)) if k == "beat_hz"
                                      else v for k, v in fam.items()}  # fmt: skip
    ref.update({"sha256": sha, "ghosts": [[int(p), float(d)] for p, d in rows]})
    if survey_bounds is not None:  # numbers as floats; anything else as given, for check_spec to refuse
        numbers = all(type(v) in (int, float) for v in survey_bounds.values())
        spec["survey_check"]["bounds"] = {k: float(v) if numbers else v for k, v in survey_bounds.items()}
    check_spec(spec)
    return spec


def write_set_b_spec(
    manifest_path: Path,
    survey_done_json: Path | None = None,
    out: Path = REPO / SETB_SPEC,
    *,
    repo: Path = REPO,
    survey_elsewhere: bool = False,
    survey_bounds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Write set B's run spec once, after D-20, to `out` (created, never overwritten: FileExistsError) and return it,
    as yaml.safe_load reads the file back. The manifest must be the file PINNED_B pins (MANIFEST_SHA256), and
    refuse_heldout refuses its spec unless D-20 exists in repo, before anything of the survey is opened. set_b_spec
    then fills it from run 3's survey unit of segment B: survey.json's SHA-256 as that unit's done.json
    (survey_done_json, recording survey.json alone) records it, and the ghosts of the survey.json beside it, which must
    hash to that record. survey_done_json is by default the done.json beside survey_check.reference.B.path; any other
    path (compared as a string, nothing opened) is refused unless survey_elsewhere marks a stand-in (the tests).
    survey_bounds is set_b_spec's, and is named in the file's header. Refusals are ValueError."""
    raw = Path(manifest_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"{manifest_path} is not the held-out manifest PINNED_B pins (MANIFEST_SHA256 "
                         f"{MANIFEST_SHA256[:12]}...)")  # fmt: skip
    manifest = yaml.safe_load(raw)
    refuse_heldout(manifest["spec"], repo=repo)
    home = Path(manifest["spec"]["survey_check"]["reference"]["B"]["path"]).parent / "done.json"
    done_path = home if survey_done_json is None else Path(survey_done_json)
    if str(done_path) != str(home) and not survey_elsewhere:
        raise ValueError(f"{done_path} is not the manifest's survey unit of segment B, {home} (the done.json beside "
                         f"survey_check.reference.B.path); survey_elsewhere=True passes a stand-in")  # fmt: skip
    done = json.loads(done_path.read_text())
    files = done.get("files") if isinstance(done, dict) else None
    if not isinstance(files, dict) or set(files) != {"survey.json"}:
        raise ValueError(f"{done_path}: a survey unit's done.json records survey.json alone, not {files!r}")
    body = (done_path.parent / "survey.json").read_bytes()
    if hashlib.sha256(body).hexdigest() != files["survey.json"]:
        raise ValueError(f"{done_path.parent / 'survey.json'} is not the file its done.json records")
    ghosts = [[g["prn"], g["doppler_hz"]] for g in json.loads(body)["ghosts"]]
    spec = set_b_spec(manifest, {"sha256": files["survey.json"], "ghosts": ghosts}, survey_bounds=survey_bounds)
    f_g0 = spec["survey_check"]["reference"]["B"]["ghosts"][0][1]
    amended = () if survey_bounds is None else (
        "One key is not the manifest's: survey_check.bounds, an amendment after the freeze (docs/15 section 7.4). It",
        "gives the survey check's bounds for this run in place of the frozen 50 Hz and 3 dB: "
        + ", ".join(f"{k}: {v!r}" for k, v in spec["survey_check"]["bounds"].items()) + ".",
    )  # fmt: skip
    header = "".join(f"# {line}\n" for line in (
        "Set B's run spec (configuration set B on segment B): E4's held-out half, run in P5 after D-20 (docs/15",
        "section 4.4, the hand-off). Written by experiments.e4.write_set_b_spec, not by hand: the `spec` of",
        f"{MANIFEST_FILE} (SHA-256 {MANIFEST_SHA256})",
        "key for key, with only the rule-derived values filled in from run 3's survey of segment B: each CW family's",
        f"f_hz = e4.wrap_hz(f_g0 + beat_hz) in place of its beat_hz, f_g0 = {f_g0!r} Hz (ghost 0's Doppler on that",
        "survey), and survey_check.reference.B's sha256 (survey.json's, as its done.json records it) and ghosts (from",
        "that survey.json). tests/unit/test_heldout_manifest.py checks it",
        "(test_the_p5_run_spec_is_the_manifests_spec_with_only_the_rule_derived_values_filled).",
        *amended,
    ))  # fmt: skip
    text = header + yaml.safe_dump(spec, sort_keys=False, default_flow_style=None, width=120, allow_unicode=True)
    with Path(out).open("x", encoding="utf-8") as fh:  # the text first: a serialisation error leaves no file
        fh.write(text)
    return spec


# ------------------------------------------------------------------------------------------- pre-registration
def preregistered_for(spec: Mapping[str, Any]) -> tuple[Mapping[str, str], Mapping[str, str]]:
    """The files a confirmatory start records and the SHA-256s it pins: set B's eight (`PREREGISTERED_B`, `PINNED_B`)
    for set B as the start rule reads it (`is_set_b`: configuration set B, or any segment on the held-out recording),
    else set A's two, the very `PREREGISTERED` and `PINNED` E4-cal started with (the development set, never
    confirmatory, is held out as set A is)."""
    cs = spec.get("config_set")
    if cs not in (*CONFIG_SETS, DEV_SET):
        raise ValueError(f"config_set must be one of {', '.join((*CONFIG_SETS, DEV_SET))}, not {cs!r}")
    if cs == "B" or is_set_b(spec):
        return PREREGISTERED_B, PINNED_B
    return PREREGISTERED, PINNED


def committed_before(repo: Path, rel: str, started_utc: str) -> dict[str, str]:
    """One pre-registered file's record (path, commit, committed_utc, sha256), refused unless it exists, is committed
    at HEAD, its working copy is that commit's, and its last commit is strictly before started_utc."""
    path = repo / rel
    if not path.is_file():
        raise PreregistrationError(f"{rel} does not exist")
    head = _committed(repo, rel)
    if head is None:
        raise PreregistrationError(f"{rel} is not committed")
    if head != path.read_bytes():
        raise PreregistrationError(f"{rel} differs from its committed version")
    out = subprocess.run(["git", "log", "-1", "--format=%H %cI", "--", rel], cwd=repo, capture_output=True, text=True,
                         timeout=30, check=True).stdout.split()  # fmt: skip
    sha, when = out[0], datetime.fromisoformat(out[1])
    if not when < datetime.fromisoformat(started_utc):
        raise PreregistrationError(f"{rel} was last committed at {out[1]} ({sha[:12]}), not before the run's start "
                                   f"{started_utc}")  # fmt: skip
    return {"path": rel, "commit": sha, "committed_utc": when.astimezone(UTC).isoformat(), "sha256": sha256_file(path)}


def record_preregistration(
    run_dir: Path,
    *,
    repo: Path | None = None,
    files: Mapping[str, str] = PREREGISTERED,
    pins: Mapping[str, str] = PINNED,
) -> dict[str, dict[str, str]]:
    """A confirmatory run's start: every file of `files` committed before started.json's started_utc
    (`committed_before`; every failure reported at once), and each pinned one (`pins`: s39's JSON, the SHA-256 the
    rules fix) that very file; its record is added to started.json as `preregistered`. On a resume the records must
    be those started.json holds."""
    repo = REPO if repo is None else repo
    path = run_dir / "started.json"
    try:
        first = json.loads(path.read_text())
    except FileNotFoundError:
        raise PreregistrationError(
            "a confirmatory E4 run needs started.json's started_utc (gnssaudit run writes it)"
        ) from None
    rec: dict[str, dict[str, str]] = {}
    errors = []
    for key, rel in files.items():
        try:
            rec[key] = committed_before(repo, rel, str(first["started_utc"]))
        except PreregistrationError as exc:
            errors.append(f"{key}: {exc}")
    if errors:
        raise PreregistrationError("; ".join(errors) + " (committed before the run's start)")
    wrong = {key: rec[key]["sha256"] for key, sha in pins.items() if rec[key]["sha256"] != sha}
    if wrong:
        raise PreregistrationError(f"{wrong} is not the file the rules pin ({ {k: pins[k] for k in wrong} })")
    if "preregistered" in first:
        if first["preregistered"] != rec:
            raise PreregistrationError(f"the pre-registered files changed since the run started: {rec} against "
                                       f"{first['preregistered']}")  # fmt: skip
        return rec
    part = path.with_name("started.json.part")
    part.write_text(json.dumps({**first, "preregistered": rec}) + "\n")
    commit_part(part, path)
    return rec


# ------------------------------------------------------------------------------------- what a unit keeps
def reduced(track: pa.Table, *, ghost: bool) -> pa.Table:
    """The reduced IW columns of one channel's dump: IW_GHOST_COLUMNS on a ghost channel, IW_REAL_COLUMNS else."""
    return track.select(list(IW_GHOST_COLUMNS if ghost else IW_REAL_COLUMNS))


def excluded_files(udir: Path, tw: Twin, ghost_ch: Collection[int]) -> list[str]:
    """Each channel excluded after the last warm-up attempt (`Twin.excluded`): its reduced columns and its Doppler,
    as excluded_ch<ch>.parquet. Not an iw file, so nothing scores or pairs it; it keeps the excluded channel's record
    for the warm-up diagnosis, beside unit.json's per-attempt statistics."""
    return [e2._write(udir, f"excluded_ch{ch}.parquet",
                      t.select([*(IW_GHOST_COLUMNS if ch in ghost_ch else IW_REAL_COLUMNS), *EXCLUDED_EXTRA]))
            for ch, t in sorted(tw.excluded.items())]  # fmt: skip


def iw_input(udir: Path, ch: int, ghost_ch: Collection[int]) -> pa.Table:
    """Channel ch of an E4 unit as the witness reads it: the reduced columns with t_rx_s, from iw_ch<ch>.parquet and
    the unit's clock (bit for bit the dump's t_rx_s, `truth.rxtime.retime`), or from a clean twin's full track. The
    ghost channels are named (`ghost_ch`, the segment's): a full dump holds every column on every channel, so a clean
    twin's real channel gets the real columns, as a jammed unit's has. A stored file of the other kind is refused."""
    ghost = ch in ghost_ch
    path = udir / f"iw_ch{ch}.parquet"
    if not path.is_file():
        tab = pq.read_table(udir / f"track_ch{ch}.parquet")
        return reduced(tab, ghost=ghost).append_column("t_rx_s", tab.column("t_rx_s"))
    tab = pq.read_table(path)
    if tuple(tab.column_names) != (IW_GHOST_COLUMNS if ghost else IW_REAL_COLUMNS):
        raise ValueError(f"{path}: columns {tab.column_names} are not a {'ghost' if ghost else 'real'} channel's")
    clock = TwinClock(**json.loads((udir / "unit.json").read_text())["clock"])
    t = clock.file_time(tab.column("sample_count").to_numpy())
    return tab.append_column("t_rx_s", pa.array(t, pa.float64()))


def iw_targets(onset_s: float, end_s: float, window_s: float) -> FloatArray:
    """IW's target windows [t0 + j W, t0 + (j + 1) W), t0 = onset + settle on record time (the t0 score_windows
    uses), every window whole before end_s."""
    t0 = onset_s + e2.SETTLE_S
    n = int(np.floor((end_s - t0) / window_s + 1e-9))
    return np.asarray(t0 + window_s * np.arange(n), dtype=np.float64)


def check_sigma_constant(stats: WindowStats, model: str, rtol: float = 1e-9) -> None:
    """Refuse scored rows within which `model`'s sigma-hat varies (mean sigma^2 against mean sigma squared): IW's
    windows are then not the scorer's. No scored row at all is refused too: it shows nothing."""
    s1, s2 = stats.per_row("scale", model), stats.per_row("scale2", model)
    on = np.isfinite(s1)
    if not on.any():
        raise ValueError(f"{model}: no scored row, so nothing shows sigma-hat constant within rows")
    bad = np.flatnonzero(on)[np.abs(s2[on] - s1[on] ** 2) > rtol * s2[on]]
    if bad.size:
        raise ValueError(f"{model}: sigma-hat is not constant within {bad.size} of {int(on.sum())} scored rows: its "
                         f"windows are not the scorer's (onset + settle on record time)")  # fmt: skip


def fit_records(track: pa.Table, first_target_s: float) -> int:
    """A channel's blocks before its first scored target: the records its bit-edge fit can use."""
    return int(np.sum(block_series(track).t < first_target_s))


def lost_truth_s(truth: pa.Table, onset_s: float, end_s: float, *, t_int_s: float = T_S) -> float:
    """Ghost truth lost after onset + settle (E2's formula): the span less the valid, settled records, each standing
    for one integration of `t_int_s` (E4's 1 ms; E3 passes each configuration's T)."""
    t = truth.column("t_rx_s").to_numpy()
    ok = truth.column("valid").to_numpy(zero_copy_only=False) & ~truth.column("transient").to_numpy(
        zero_copy_only=False)  # fmt: skip
    kept = float(np.sum(ok & (t >= onset_s + e2.SETTLE_S))) * t_int_s
    return float(max(0.0, (end_s - onset_s - e2.SETTLE_S) - kept))


def unit_json(u: Unit) -> Any:
    return json.loads(json.dumps(jsonable(asdict(u))))


def check_recorded(udir: Path, u: Unit, reserve: Any = None) -> None:
    """A finished unit stands in for the planned one only if its unit.json records that very unit (names omit the
    seeds and the code offsets) and the reserve record its group has now (`reserve`: None, and none on disk, for a
    unit the rule did not replace)."""
    whole = json.loads((udir / "unit.json").read_text())
    rec = whole.get("unit")
    if rec != unit_json(u):
        raise RuntimeError(f"{u.name}: the finished unit on disk ({rec}) is not the planned unit; resume refused")
    if whole.get("reserve") != reserve:
        raise RuntimeError(f"{u.name}: the finished unit's reserve record ({whole.get('reserve')}) is not its group's "
                           f"({reserve}); resume refused")  # fmt: skip


def _times(seg: e2.Segment, spec: Mapping[str, Any]) -> tuple[float, float, float]:
    """(onset, end of the twin, end of the warm-up), recording time."""
    onset = seg.t0 + float(spec["onset_s"])
    end = seg.t0 + (seg.source.sample_end - seg.source.sample_start) / seg.source.fs_hz
    return onset, end, seg.t0 + float(spec["warmup_s"])


def plain(g: GhostSpec) -> GhostSpec:
    """The ghost without its screen and after-phase: the clean twin's ghost of the same realization and layout."""
    return replace(g, screen=None, after=())


def own_vs_plain(
    track: pa.Table, own_truth: pa.Table, plain_truth: pa.Table, own: GhostSpec, flat: GhostSpec, clock: TwinClock,
    t0_s: float,
) -> float | None:  # fmt: skip
    """Max over the records scored from t0_s (valid and settled in both truths) of |d - median d|, with d = own truth
    less plain truth plus (phi_g + after) / 2 pi, phi_g + after being the two ghosts' phase difference at each record
    (theta_own - theta_plain, as ghost_truth evaluates them): own truth is the plain truth less that phase up to one
    constant, so `_cell_kept` holds the result to OWN_VS_PLAIN_MAX_CYC. None when no record is scored in both."""
    native = np.rint(clock.native_index(track.column("sample_count").to_numpy().astype(np.int64))).astype(np.int64)
    extra = ghost_phase_rad(own, native, clock.fs_native_hz) - ghost_phase_rad(flat, native, clock.fs_native_hz)
    ok = own_truth.column("t_rx_s").to_numpy() >= t0_s
    for tab in (own_truth, plain_truth):
        ok &= tab.column("valid").to_numpy(zero_copy_only=False) & ~tab.column("transient").to_numpy(
            zero_copy_only=False)  # fmt: skip
    if not ok.any():
        return None
    d = (own_truth.column("e_cyc").to_numpy() - plain_truth.column("e_cyc").to_numpy() + extra / (2 * np.pi))[ok]
    return float(np.max(np.abs(d - np.median(d))))


def _truth(
    ctx: Context, u: Unit, tw: Twin, ds: Sequence[Disturbance], udir: Path
) -> tuple[list[str], dict[int, pa.Table], dict[int, pa.Table], dict[str, Any]]:
    """Each ghost's truth on the unit's own track, from its own ghosts (ghost_specs(ds)), written; the truth lost
    after onset + settle; on a screened or after-phase ghost, its plain truth (kept in memory for C-1) and the
    own-against-plain check; and every channel's fit set before the first scored target."""
    seg = ctx.segments[u.segment]
    onset, end, _ = _times(seg, ctx.spec)
    files: list[str] = []
    truths: dict[int, pa.Table] = {}
    plains: dict[int, pa.Table] = {}
    rec: dict[str, Any] = {"lost_ghost_s": {}, "truth": {}}
    after = any(after_ghosts(d) for d in ds)
    for ch, g, d in zip(seg.ghost_ch, ghost_specs(ds), [d for d in ds if d.kind == "ghost"], strict=True):
        flat = plain(g)
        carried = after or bool(d.params.get("screen_sigma_rad", 0.0))  # what the twin carries decides, not g
        if carried and g == flat:
            raise RuntimeError(f"{u.name}, channel {ch}: the unit's disturbances carry a screen or a phase after the "
                               f"ghosts, but its ghost for truth is plain (its truth would miss them)")  # fmt: skip
        if not carried and g != flat:
            raise RuntimeError(f"{u.name}, channel {ch}: its ghost for truth carries a screen or an after-phase that "
                               f"the unit's disturbances do not")  # fmt: skip
        if ch not in tw.tracks:
            rec["lost_ghost_s"][ch] = None
            rec["truth"][ch] = {"computed": False, "reason": "no track", "own_is_plain": g == flat}
            continue
        try:
            truth = ghost_truth(tw.tracks[ch], g, clock=seg.clock, converge_s=ctx.warm / 2, truth_id=u.name)
        except NoAmbiguityWindow as exc:
            rec["lost_ghost_s"][ch] = None
            rec["truth"][ch] = {"computed": False, "reason": str(exc), "own_is_plain": g == flat}
            continue
        files.append(e2._write(udir, f"ghost_truth_ch{ch}.parquet", truth))
        truths[ch] = truth
        rec["lost_ghost_s"][ch] = lost_truth_s(truth, onset, end)
        arcs = truth.column("arc_id").to_numpy()
        rec["truth"][ch] = {"computed": True, "arcs": int(np.unique(arcs).size), "own_is_plain": g == flat,
                            "valid": int(np.sum(truth.column("valid").to_numpy(zero_copy_only=False)))}  # fmt: skip
        if g != flat:
            try:
                plains[ch] = ghost_truth(tw.tracks[ch], flat, clock=seg.clock, converge_s=ctx.warm / 2,
                                         truth_id=u.name)  # fmt: skip
            except NoAmbiguityWindow:
                rec["truth"][ch]["own_vs_plain_max_cyc"] = None
            else:
                rec["truth"][ch]["own_vs_plain_max_cyc"] = own_vs_plain(tw.tracks[ch], truth, plains[ch], g, flat,
                                                                        seg.clock, onset + e2.SETTLE_S)  # fmt: skip
    first = onset + e2.SETTLE_S
    records = {ch: fit_records(t, first) for ch, t in sorted(tw.tracks.items())}
    rec["fit_set"] = {"first_target_s": first, "min_records": FIT_MIN_RECORDS, "records": records,
                      "short": [str(ch) for ch, n in records.items() if n < FIT_MIN_RECORDS]}  # fmt: skip
    return files, truths, plains, rec


def _core(g: GhostSpec) -> tuple[Any, ...]:
    return (g.prn, g.doppler_hz, g.doppler_rate_hzps, g.cn0_db_hz, g.chip0, g.seed, g.dataless, g.code_offset_chips)


def _c1(
    ctx: Context, u: Unit, ch: int, tw: Twin, clean: Twin, own: GhostSpec, ref: GhostSpec, truth: pa.Table | None,
    flat: pa.Table | None,
) -> dict[str, Any]:  # fmt: skip
    """Check C-1 on ghost channel ch: the jammed track's truth against the clean twin's ghost (its own truth when the
    two ghosts are one, its plain truth when that is the clean twin's ghost), e_c (the clean twin's truth file) and dPhi
    (e2.ghost_check), with n_min, the epochs it must be read on (C1_MIN_FRACTION of onset + settle to the end).
    A screen or an after-phase is in the jammed ghost only and dPhi (the twin difference) holds it, so C-1 then reads
    the jammed track's truth against the clean twin's ghost; `truth_ghost` records which ("own" or "clean")."""
    seg, spec = ctx.segments[u.segment], ctx.spec
    onset, end, warm_abs = _times(seg, spec)
    n_min = int(np.ceil(C1_MIN_FRACTION * (end - onset - e2.SETTLE_S) / T_S))
    cpath = ctx.unit_dir(u.clean or "") / f"ghost_truth_ch{ch}.parquet"
    if ch not in tw.tracks or ch not in clean.tracks:
        return {"computed": False, "reason": "no track in both twins"}
    if not cpath.is_file():
        return {"computed": False, "reason": "the clean twin has no truth on this channel"}
    same = own == ref
    if same and truth is not None:
        e_u = truth
    elif plain(own) == ref and flat is not None:
        e_u = flat
    else:
        try:
            e_u = ghost_truth(tw.tracks[ch], ref, clock=seg.clock, converge_s=ctx.warm / 2, truth_id=u.name)
        except NoAmbiguityWindow as exc:
            return {"computed": False, "reason": str(exc)}
    a = track_as_obs(clean.tracks[ch], source_id="e4", receiver_id="c")
    b = track_as_obs(tw.tracks[ch], source_id="e4", receiver_id="j")
    dphi, _, _ = twin_difference(a, b, onset_s=onset, pre_window_s=float(spec["pre_window_s"]), warmup_s=warm_abs,
                                 slip_size_cyc=SLIP_CYC[str(spec.get("template", "1C"))], tau_loop_s=0.03,
                                 truth_id=f"{u.name}-g{ch}")  # fmt: skip
    check = e2.ghost_check(e_u, pq.read_table(cpath), dphi, onset)
    return {**check, "n_min": n_min, "truth_ghost": "own" if same else "clean"}


def screen_factor(sigma_rad: float) -> float:
    """E|e^{j phi} - 1|^2 for Gaussian phi of SD sigma: 2 (1 - e^(-sigma^2 / 2))."""
    return float(2.0 * (1.0 - np.exp(-(sigma_rad**2) / 2.0)))


@lru_cache(maxsize=8192)
def max_cross2(ghost_prn: int, real_prn: int, df_hz: float) -> float:
    """The worst |rho|^2 over every code lag of a ghost's C/A code in a real channel's 1 ms prompt, the ghost at df_hz
    from the real channel's carrier, as the receiver integrates: over the real code's period, with the ghost's carrier
    continuous, (1/N) sum_k r(k) e^(j 2 pi df k / fs) c_g((k - lag) mod N), by circular correlation of
    x = r e^(j 2 pi df k / fs) with c_g, at SURVEY_LINE_FS_HZ (the block's magnitude is the same in every block). At
    df = 0 it is the C/A family's periodic bound (65/1023)^2; at kilohertz offsets it can exceed it. The exponential
    is taken on the real code's window: on the ghost's, its phase would jump where the ghost's code wraps, which
    agrees with the receiver only where df x 1 ms is whole."""
    ns = round(SURVEY_LINE_FS_HZ * 1e-3)
    k = np.arange(ns)
    idx = np.floor(k * 1.023e6 / SURVEY_LINE_FS_HZ).astype(np.int64) % 1023
    x = despread.ca_code(real_prn)[idx] * np.exp(2j * np.pi * df_hz * k / SURVEY_LINE_FS_HZ)
    c = despread.ca_code(ghost_prn)[idx]
    corr = np.fft.ifft(np.fft.fft(x) * np.conj(np.fft.fft(c))) / ns
    return float(np.max(np.abs(corr) ** 2))


def leakage(
    ghost_prn: int, ghost_doppler_hz: float, real_prn: int, real_doppler_hz: float, ghost_cn0_db_hz: float
) -> float:
    """c: a ghost's worst cross-correlation power in a real channel's discriminator over the thermal power, (C/N0_g T)
    times, over the survey's offset +- LEAK_DRIFT_HZ, the worst product of max_cross2 and the loop's error-transfer
    gain |1 / (1 + g)|^2 at that offset folded onto the 1 kHz block rate (the leaked term is a tone there; the 35 Hz
    loop's gain reaches 1.256 at 500 Hz) (IDENTITY_SCREEN_RULE)."""
    df0 = ghost_doppler_hz - real_doppler_hz
    offsets = df0 + np.arange(-LEAK_DRIFT_HZ, LEAK_DRIFT_HZ + LEAK_STEP_HZ / 2, LEAK_STEP_HZ)
    folded = (offsets + 500.0) % 1000.0 - 500.0
    gain = np.abs(LOOP.freq_response(2 * np.pi * folded * T_S, "disc")) ** 2
    worst = max(max_cross2(ghost_prn, real_prn, float(o)) * float(g) for o, g in zip(offsets, gain, strict=True))
    return float(10 ** (ghost_cn0_db_hz / 10) * T_S * worst)


def screened_tol(seg: e2.Segment, ghosts: Sequence[GhostSpec], ch: int) -> float:
    """G-identity's bound on real channel ch of a screened unit (IDENTITY_SCREEN_RULE): sqrt(IDENTITY_TOL^2 + sum over
    the unit's ghosts of c F(sigma)), with each ghost's screen SD (0 without one) and its own C/N0. A screen acts from
    sample 0 (an onset step of up to 0.6 rad would risk a slip), so a screened unit's twins differ before the onset
    by its cross-correlation leakage into the real channels: measured 0.075-0.111 thermal SDs RMS at a 0.6 rad screen,
    against 0.003-0.010 on unscreened units. A screen-specific fault of 1 thermal SD fails the bound; C-1 would not
    see it. A screen applied to the whole stream instead of the ghosts reaches the real channels only through the
    loop: by the loop model, 1.10-2.08 times their bounds at 0.6 rad (caught), 0.64-1.22 times at 0.1 rad (not
    reliably)."""
    prn = int(seg.channels[ch][2])
    f_r = float(seg.expected_doppler_hz[prn])
    var = sum(leakage(g.prn, g.doppler_hz, prn, f_r, g.cn0_db_hz) * screen_factor(g.screen.sigma if g.screen else 0.0)
              for g in ghosts)  # fmt: skip
    return float(np.sqrt(IDENTITY_TOL**2 + var))


def check_stamps(seg: e2.Segment, name: str, tracks: Mapping[int, pa.Table]) -> None:
    """Each track's t_rx_s is the clock's function of its sample_count, bit for bit (`truth.rxtime.retime`): a file that
    keeps sample_count, not t_rx_s (an iw file, an excluded channel's), gives it back from the clock (`iw_input`).
    Checked while the tracks exist, before anything is written; refused otherwise."""
    for ch, t in sorted(tracks.items()):
        if not np.array_equal(seg.clock.file_time(t.column("sample_count").to_numpy()), t.column("t_rx_s").to_numpy()):
            raise RuntimeError(f"{name}, channel {ch}: the dump's t_rx_s is not the clock's function of "
                               f"sample_count; the reduced columns could not give it back")  # fmt: skip


def reduce_e4_unit(ctx: Context, u: Unit, tw: Twin, ds: Sequence[Disturbance]) -> tuple[list[str], dict[str, Any]]:
    """A jammed twin (its tracks still in memory): the reduced IW columns per channel, each ghost's truth on its own
    track, the truth lost, the fit sets, the observables and the stock lock verdict; with a clean twin (realizations
    up to the clean twins'), the pairing check of the two twins' ghosts, G-identity per channel before the onset (on
    a screened unit, the screen-scaled bound on its real channels and sample sync on its ghosts: IDENTITY_SCREEN_RULE)
    and C-1 per ghost."""
    seg, spec = ctx.segments[u.segment], ctx.spec
    udir = ctx.unit_dir(u.name)
    onset, _, warm_abs = _times(seg, spec)
    check_stamps(seg, u.name, {**tw.tracks, **tw.excluded})  # the iw and excluded files keep sample_count only
    files = [e2._write(udir, f"iw_ch{ch}.parquet", reduced(t, ghost=ch in seg.ghost_ch))
             for ch, t in sorted(tw.tracks.items())]  # fmt: skip
    files += excluded_files(udir, tw, seg.ghost_ch)
    tfiles, truths, plains, rec = _truth(ctx, u, tw, ds, udir)
    files += tfiles
    if tw.obs is not None:
        files.append(e2._write(udir, "obs.parquet", tw.obs))
    rec["stock_lock_verdict"] = lock_report(tw.tracks, str(spec.get("template", "1C")), warm_abs)
    rec.update(identity={}, identity_rule=None, ghost_check=None)
    if u.clean is None:
        return files, rec
    clean_u, clean = ctx.plan[u.clean], ctx.cleans[u.clean]
    own = dict(zip(seg.ghost_ch, ghost_specs(ds), strict=True))
    ref = dict(zip(seg.ghost_ch, ghost_specs(disturbances(spec, seg, clean_u)), strict=True))
    for ch in seg.ghost_ch:
        if _core(own[ch]) != _core(ref[ch]):
            raise RuntimeError(f"{u.name} and its clean twin {clean_u.name} carry different ghosts on channel {ch}: "
                               f"{own[ch]} against {ref[ch]}")  # fmt: skip
    screened = any(own[ch].screen is not None for ch in seg.ghost_ch)  # IDENTITY_SCREEN_RULE
    rec["identity_rule"] = "screen_bound" if screened else "full"
    for ch in sorted(seg.channels):
        if ch not in tw.tracks or ch not in clean.tracks:
            continue
        rule, tol = "full", IDENTITY_TOL
        if screened:
            rule = "sync_only" if ch in seg.ghost_ch else "screen_bound"
            tol = IDENTITY_TOL if ch in seg.ghost_ch else screened_tol(seg, [own[c] for c in seg.ghost_ch], ch)
        cn0 = float(np.median(clean.tracks[ch].column("cn0_dbhz").to_numpy()))
        g = identity_gate(clean.tracks[ch], tw.tracks[ch], onset_s=onset, warmup_s=warm_abs,
                          sigma_th_cyc=sigma_disc_cyc(cn0, t_s=T_S), tol=tol)  # fmt: skip
        share = g.details["common_fraction"]
        synced = bool(share) and all(f >= SYNC_MIN for f in share.values())
        rec["identity"][ch] = {"passed": synced if rule == "sync_only" else g.passed, "rule": rule,
                               "rms_passed": g.passed, **jsonable(g.details)}  # fmt: skip
    rec["ghost_check"] = {ch: _c1(ctx, u, ch, tw, clean, own[ch], ref[ch], truths.get(ch), plains.get(ch))
                          for ch in seg.ghost_ch}  # fmt: skip
    return files, rec


def kept_bytes(*, clean: bool, records: int, channels: int, ghosts: int) -> int:
    """The bytes a unit is estimated to keep (KEPT_B_PER_RECORD): a clean twin's full tracks, or a jammed unit's
    reduced IW columns, plus each ghost's own-track truth and the observables. The attempts' logs copied into the unit
    (about 55 kB each) are not counted: they sit inside the x1.25 margin."""
    k = KEPT_B_PER_RECORD
    per = channels * k["track"] if clean else ghosts * k["iw_ghost"] + (channels - ghosts) * k["iw_real"]
    return records * (per + ghosts * k["truth"] + k["obs"])


def unit_bytes(seg: e2.Segment, u: Unit) -> tuple[int, int]:
    """(kept, dumps): unit u's estimated files, and the receiver dumps it holds on disk at once while it runs:
    DUMP_RUNS_AT_ONCE runs' (one run's measured and one run's margin)."""
    records = int(np.ceil((seg.source.sample_end - seg.source.sample_start) / seg.source.fs_hz / T_S))
    channels, ghosts = len(seg.channels), len(seg.ghost_ch)
    return (kept_bytes(clean=u.block == "clean", records=records, channels=channels, ghosts=ghosts),
            records * channels * DUMP_B_PER_RECORD * DUMP_RUNS_AT_ONCE)  # fmt: skip


def storage_need(ctx: Context, units: Sequence[Unit]) -> int:
    """What the run still writes to the results' file system: every unfinished unit's files and `pipelines` units'
    dumps at once."""
    sizes = [unit_bytes(ctx.segments[u.segment], u) for u in units
             if not (ctx.unit_dir(u.name) / "done.json").exists()]  # fmt: skip
    if not sizes:
        return 0
    return sum(k for k, _ in sizes) + int(ctx.spec.get("pipelines", 1)) * max(d for _, d in sizes)


def _room(ctx: Context, u: Unit) -> None:
    """Before unit u's injection: room above the 40 GB reserve for its files and dumps, once per pipeline (each
    pipeline checks only its own bytes)."""
    kept, dumps = unit_bytes(ctx.segments[u.segment], u)
    require_free(ctx.run_dir, int(ctx.spec.get("pipelines", 1)) * (kept + dumps))


def _finish(ctx: Context, u: Unit, tw: Twin, files: list[str], rec: dict[str, Any], t_start: float) -> None:
    """unit.json (the unit, its clock, the receiver and injection record, bytes and wall time; a unit the reserve rule
    replaced also its reserve record), logs, done.json."""
    udir = ctx.unit_dir(u.name)
    assert tw.report is not None
    rec.update(e2._unit_record(tw, tw.report))
    rec["unit"] = unit_json(u)
    if u.name in ctx.reserve:
        rec["reserve"] = ctx.reserve[u.name]
    rec["clock"] = asdict(ctx.segments[u.segment].clock)
    rec["bytes"] = sum((udir / f).stat().st_size for f in files)
    rec["wall_s"] = time.perf_counter() - t_start
    (udir / "unit.json").write_text(json.dumps(jsonable(rec), indent=1, sort_keys=True) + "\n")
    e2._keep_unit_logs(ctx, u.name, udir)
    e2.mark_done(udir, ctx.describe, [*files, "unit.json"])
    ctx.runs.update(runs_of([tw]))


def _inject(ctx: Context, u: Unit) -> tuple[Twin, list[Disturbance]]:
    """Inject u's own disturbance list and receive it up to the spec's rx_attempts times on the same bytes, stopping
    at the first run that meets the lock policy. The failures are the receiver's start-up (the 1 ms acquisition's
    Doppler bin lands more than 250 Hz off and the loop settles on the 500 Hz alias), and a re-run on the same bytes
    cannot select on the jammer or the screen. The acquisition bin and start epoch vary from run to run on the same
    bytes; the cause is not established. Each failed attempt's dumps are freed once its warm-up statistics are
    taken; the twin's bytes go at once (nothing reads them again)."""
    ds = disturbances(ctx.spec, ctx.segments[u.segment], u)
    tw, src = e2._inject_receive(ctx, u, ds=ds, max_attempts=int(ctx.spec["rx_attempts"]), free_failed_dumps=True)
    if src is not None:
        src.path.unlink(missing_ok=True)
    return tw, ds


def run_clean(ctx: Context, u: Unit) -> None:
    """A clean twin: its full tracks, each ghost's truth on its own track, its fit sets and observables."""
    udir = ctx.unit_dir(u.name)
    if e2.is_done(udir, ctx.describe):
        check_recorded(udir, u, ctx.reserve.get(u.name))
        ctx.cleans[u.name] = e2._load_twin(udir, u.name)
        return
    _room(ctx, u)
    shutil.rmtree(udir, ignore_errors=True)
    udir.mkdir(parents=True)
    t_start = time.perf_counter()
    tw, ds = _inject(ctx, u)
    check_stamps(ctx.segments[u.segment], u.name, tw.excluded)  # its full tracks keep t_rx_s; an excluded file does not
    files = [e2._write(udir, f"track_ch{ch}.parquet", t) for ch, t in sorted(tw.tracks.items())]
    files += excluded_files(udir, tw, ctx.segments[u.segment].ghost_ch)
    tfiles, _, _, rec = _truth(ctx, u, tw, ds, udir)
    files += tfiles
    if tw.obs is not None:
        files.append(e2._write(udir, "obs.parquet", tw.obs))
    _finish(ctx, u, tw, files, rec, t_start)
    ctx.cleans[u.name] = tw


def _clipped(ctx: Context, u: Unit, clip: ClipError, t_start: float) -> None:
    """A pulsed twin that clipped, recorded and not raised. The injector wrote no output (inject.pipeline.ClipError),
    so nothing was received: unit.json records the clip (ClipError's count of int16 values clipped and its first
    clipped output sample), every ghost's truth and C-1 as not computed, so that its cell keeps no truth
    (`_cell_kept`), and no lock check (lock_ok null: G-warmup-lock names the unit instead of judging it). The unit is
    done with unit.json alone; a resume keeps it."""
    seg = ctx.segments[u.segment]
    udir = ctx.unit_dir(u.name)
    onset, _, _ = _times(seg, ctx.spec)
    why = f"the twin clipped ({clip}), so it was not received"
    own = ghost_specs(disturbances(ctx.spec, seg, u))
    rec = {"clip": {"count": int(clip.count), "first_sample": int(clip.first_index)}, "clip_count": int(clip.count),
           "lost_ghost_s": dict.fromkeys(seg.ghost_ch),
           "truth": {ch: {"computed": False, "reason": why, "own_is_plain": g == plain(g)}
                     for ch, g in zip(seg.ghost_ch, own, strict=True)},
           "ghost_check": None if u.clean is None else {ch: {"computed": False, "reason": why} for ch in seg.ghost_ch},
           "identity": {}, "identity_rule": None, "stock_lock_verdict": None,
           "fit_set": {"first_target_s": onset + e2.SETTLE_S, "min_records": FIT_MIN_RECORDS, "records": {},
                       "short": []},
           "config_sha256": None, "rx_wall_s": None, "attempts": 0, "unlocked": [], "lock_ok": None, "warmup": [],
           "output_sha256": None, "achieved_db_hz": None, "inject_s": None,
           "unit": unit_json(u), "clock": asdict(seg.clock), "bytes": 0,
           "wall_s": time.perf_counter() - t_start}  # fmt: skip
    if u.name in ctx.reserve:
        rec["reserve"] = ctx.reserve[u.name]
    (udir / "unit.json").write_text(json.dumps(jsonable(rec), indent=1, sort_keys=True) + "\n")
    e2.mark_done(udir, ctx.describe, ["unit.json"])


def run_jammed(ctx: Context, u: Unit) -> None:
    udir = ctx.unit_dir(u.name)
    if e2.is_done(udir, ctx.describe):
        check_recorded(udir, u, ctx.reserve.get(u.name))
        return
    _room(ctx, u)
    shutil.rmtree(udir, ignore_errors=True)
    udir.mkdir(parents=True)
    t_start = time.perf_counter()
    try:
        tw, ds = _inject(ctx, u)
    except ClipError as clip:
        if u.family is None or family_kind(ctx.spec, u.family) not in PULSED:
            raise  # any other twin's clip fails its unit, as inject.pipeline has it
        _clipped(ctx, u, clip, t_start)  # a pulsed twin's is recorded
        return
    files, rec = reduce_e4_unit(ctx, u, tw, ds)
    _finish(ctx, u, tw, files, rec, t_start)


# ------------------------------------------------------------------------------------------- aggregation
def _median(xs: Sequence[float]) -> float | None:
    return float(np.median(xs)) if xs else None


def _cell_kept(
    recs: Sequence[Mapping[str, Any]],
    cleans: Sequence[Mapping[str, Any]],
    rules: Mapping[str, Any],
    scored: Collection[str] | None = None,
) -> dict[str, Any]:
    """Whether one cell keeps its truth, from its units' records and those of the clean twins they pair with, on its
    scored ghost channels (`scored`; all by default): per channel the largest truth lost (units and clean twins), the
    largest C-1 RMS over its units and the largest own-against-plain deviation. The cell keeps its truth when every
    truth lost is at most rules.lost_truth_max_s, every C-1 is read on at least n_min epochs and under
    rules.c1_rms_max_cyc, and every own-against-plain check is computed and within OWN_VS_PLAIN_MAX_CYC. The other
    ghosts' records are reported in each unit's, not judged. A cell with a clipped twin (a pulsed twin's clip, recorded
    by `run_jammed`) keeps no truth: it is undecided, and its record adds `clipped`, each such unit's clip; a cell
    without one has the four keys alone."""
    clipped = {str(r["unit"]["name"]): r["clip"] for r in [*recs, *cleans] if "clip" in r}
    lost: dict[str, list[float | None]] = {}
    c1: dict[str, list[float | None]] = {}
    flat: dict[str, list[float | None]] = {}

    def judged(ch: str) -> bool:
        return scored is None or ch in scored

    for r in [*recs, *cleans]:
        for ch, v in r["lost_ghost_s"].items():
            if judged(ch):
                lost.setdefault(ch, []).append(None if v is None else float(v))
        for ch, v in r["truth"].items():  # a screened or after-phase ghost's scored truth against its plain truth
            if judged(ch) and not v["own_is_plain"]:
                x = v.get("own_vs_plain_max_cyc")
                flat.setdefault(ch, []).append(None if x is None else float(x))
    for r in recs:
        for ch, v in (r["ghost_check"] or {}).items():  # a C-1 not computed, or on too few epochs, counts as failed
            if not judged(ch):
                continue
            ok = "rms_cyc" in v and int(v["n"]) >= int(v["n_min"])
            c1.setdefault(ch, []).append(float(v["rms_cyc"]) if ok else None)

    def worst(xs: dict[str, list[float | None]]) -> dict[str, float | None]:
        return {
            ch: None if any(x is None for x in vs) else max(x for x in vs if x is not None) for ch, vs in xs.items()
        }

    def within(xs: dict[str, list[float | None]], bar: float) -> bool:
        return all(x is not None and x <= bar for vs in xs.values() for x in vs)

    kept = (not clipped and within(lost, float(rules["lost_truth_max_s"]))
            and within(c1, float(rules["c1_rms_max_cyc"])) and within(flat, OWN_VS_PLAIN_MAX_CYC))  # fmt: skip
    out = {"lost_ghost_s_max": worst(lost), "c1_rms_max_cyc": worst(c1) or None,
           "own_vs_plain_max_cyc": worst(flat) or None, "truth_kept": kept}  # fmt: skip
    if clipped:
        out["clipped"] = dict(sorted(clipped.items()))
    return out


def _gates(ctx: Context, recs: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, GateReport]]:
    """Per segment: G-warmup-lock (every twin met its lock policy), G-phase-precision (its clean twins) and G-identity
    (every pair's channels before the onset; none at all does not pass, as E2's). A clipped pulsed twin was never
    received (`run_jammed`): G-warmup-lock names it (`units_clipped`, only when there is one) and does not judge it.
    Under the reserve rule it reads every twin's record as the rule left it (a replaced group's on its reserve entry)
    and names the segment's groups the rule replaced, those whose layout had no entry left and those it did not
    replace (`reserve`, only under the rule)."""
    out: list[tuple[str, GateReport]] = []
    for key in ctx.segments:
        mine = {n: r for n, r in recs.items() if ctx.plan[n].segment == key}
        failed = sorted(n for n, r in mine.items() if not r["lock_ok"] and "clip" not in r)
        unlocked = {n: r["unlocked"] for n, r in mine.items() if r["unlocked"]}
        lock: dict[str, Any] = {"units_failed": failed, "excluded_channels": unlocked}
        if clipped := sorted(n for n, r in mine.items() if "clip" in r):
            lock["units_clipped"] = clipped
        if RESERVE_KEY in ctx.spec:
            lock["reserve"] = reserve_outcome(ctx.rounds, key)
        out.append((f"[{key}]", GateReport("G-warmup-lock", not failed, lock)))
        precise = [e2._precision(t) for n, c in ctx.cleans.items() if ctx.plan[n].segment == key
                   for t in c.tracks.values()]  # fmt: skip
        if precise:
            out.append((f"[{key}]", e2._precision_gate(precise)))
        ident = [v["passed"] for r in mine.values() for v in (r.get("identity") or {}).values()]
        screened = {n: r["identity"] for n, r in sorted(mine.items()) if r.get("identity_rule") == "screen_bound"}
        stated = {n: {"real_tol": {ch: v["tol"] for ch, v in idn.items() if v["rule"] == "screen_bound"},
                      "ghost_channels_sync_only": [ch for ch, v in idn.items() if v["rule"] == "sync_only"]}
                  for n, idn in screened.items()}  # fmt: skip
        reported = sum(
            not v["rms_passed"] for idn in screened.values() for v in idn.values() if v["rule"] == "sync_only"
        )
        out.append((f"[{key}]", GateReport("G-identity", bool(ident) and all(ident),
                                           {"pairs": len(ident), "failed": len(ident) - sum(ident),
                                            "screened_units": stated, "screened_rule": IDENTITY_SCREEN_RULE,
                                            "ghost_rms_above_tol_reported": reported})))  # fmt: skip
    return out


UNIT_FIELDS = ("lost_ghost_s", "truth", "ghost_check", "identity_rule", "fit_set", "lock_ok", "unlocked",
               "attempts", "clip_count", "wall_s", "rx_wall_s", "inject_s", "bytes")  # fmt: skip


def aggregate(ctx: Context, units: Sequence[Unit]) -> tuple[dict[str, Any], list[tuple[str, GateReport]]]:
    """The summary (per unit, per cell, the shared-draw ensembles, storage and time per unit, the seeds, the label)
    and the gates, from the unit records on disk. The medians (`jammed_bytes_median`, `jammed_wall_s_median`) count a
    clipped pulsed twin too, with its 0 bytes and the short wall time of a unit never received: they size the runs and
    are no endpoint. Under the reserve rule `units` are the units as it left them (`lock_reserve`): a replaced unit's
    entry adds its reserve record, and the summary `lock_reserve` (`reserve_summary`); a run without the rule writes
    neither."""
    spec = ctx.spec
    recs = {u.name: json.loads((ctx.unit_dir(u.name) / "unit.json").read_text()) for u in units}
    summary: dict[str, Any] = {"label": LABEL, "segments": {}, "units": {}, "cells": {}}
    for key, seg in ctx.segments.items():
        summary["segments"][key] = {"channels": seg.channels, "ghost_ch": seg.ghost_ch,
                                    "ghosts": [dict(g.params) for g in seg.ghosts], "n0_per_hz": seg.n0,
                                    "scale": seg.scale, "clock": asdict(seg.clock)}  # fmt: skip
    for u in units:
        r = recs[u.name]
        summary["units"][u.name] = {"block": u.block, "family": u.family, "level": u.level, "mode": u.mode,
                                    "layout": u.layout, "realization": u.realization,
                                    **{k: r.get(k) for k in UNIT_FIELDS}}  # fmt: skip
        if "reserve" in r:
            summary["units"][u.name]["reserve"] = r["reserve"]
    cells: dict[str, list[Unit]] = {}
    for u in units:
        if u.block != "clean":
            cells.setdefault(u.name.rsplit("-r", 1)[0], []).append(u)
    for cell, us in sorted(cells.items()):
        cleans = sorted({u.clean for u in us if u.clean is not None})
        seg = ctx.segments[us[0].segment]
        scored = sorted({seg.ghost_ch[i] for u in us for i in u.scored})
        summary["cells"][cell] = {"realizations": sorted(u.realization for u in us), "units": [u.name for u in us],
                                  "clean_twins": cleans, "scored_ghost_ch": scored,
                                  **_cell_kept([recs[u.name] for u in us], [recs[c] for c in cleans],
                                               spec["rules"], {str(c) for c in scored})}  # fmt: skip
    summary["ensembles"] = ensembles(units)
    summary["short_fit_sets"] = {n: recs[n]["fit_set"]["short"] for n in recs if recs[n]["fit_set"]["short"]}
    jam = [u.name for u in units if u.block != "clean"]
    cln = [u.name for u in units if u.block == "clean"]
    summary["storage"] = {"bytes_per_unit": {n: recs[n]["bytes"] for n in recs},
                          "jammed_bytes_median": _median([recs[n]["bytes"] for n in jam]),
                          "clean_bytes_median": _median([recs[n]["bytes"] for n in cln])}  # fmt: skip
    summary["timing"] = {"wall_s_per_unit": {n: recs[n]["wall_s"] for n in recs},
                         "jammed_wall_s_median": _median([recs[n]["wall_s"] for n in jam]),
                         "clean_wall_s_median": _median([recs[n]["wall_s"] for n in cln])}  # fmt: skip
    summary["seeds"] = planned_seeds(spec, units)
    if RESERVE_KEY in spec:
        summary["lock_reserve"] = reserve_summary(spec, units, ctx.rounds)
    return summary, _gates(ctx, recs)


# ------------------------------------------------------------------------------------------- the reserve rule
def group_key(u: Unit) -> str:
    """A unit's reserve group, <segment>-<layout>-r<realization>: the units that share its realization's code phase
    in its layout (every cell, mode and screen, and the clean twin)."""
    return f"{u.segment}-{u.layout}-r{u.realization}"


def layout_reserves(spec: Mapping[str, Any], units: Sequence[Unit]) -> dict[str, list[int]]:
    """Per <segment>-<layout>, its reserve entries in the order the rule takes them: the entries of the k drawn that no
    realization of the layout takes (realization r takes entry r), then the rule's extra_entries (k + 1 on)."""
    n_all = int(spec["code_offsets"]["k"]) + int(spec[RESERVE_KEY]["extra_entries"])
    used: dict[str, set[int]] = {}
    for u in units:
        used.setdefault(f"{u.segment}-{u.layout}", set()).add(u.realization)
    return {key: [e for e in range(1, n_all + 1) if e not in rs] for key, rs in sorted(used.items())}


def lock_miss(rec: Mapping[str, Any], seg: e2.Segment, min_real: int) -> dict[str, Any]:
    """Why a twin's unit.json record missed the lock policy, as the reserve rule reads it, or {} when it met it or was
    never received (a clipped pulsed twin, which G-warmup-lock does not judge). From the channels unlocked after the
    last attempt (`unlocked`, what the twin keeps of twin.receive): `miss` is "real_channels" when fewer than min_real
    real channels locked, else RESERVE_MISS, "ghost": one or more ghost channels unlocked, scored or not, the one miss
    the rule replaces. With the attempts, the channels unlocked, the unlocked ghost channels, the real channels locked
    and the last attempt's warm-up check of each unlocked ghost."""
    if "clip" in rec or rec["lock_ok"]:
        return {}
    bad = {int(c) for c in rec["unlocked"]}
    real = [ch for ch in sorted(seg.channels) if int(seg.channels[ch][2]) > 0 and ch not in seg.ghost_ch]
    locked = sum(ch not in bad for ch in real)
    ghosts = sorted(bad & set(seg.ghost_ch))
    if locked < min_real:
        miss = "real_channels"
    elif not ghosts:
        raise RuntimeError(f"{rec['unit']['name']}: its record misses the lock policy with every ghost locked and "
                           f"{locked} real channels of {min_real}")  # fmt: skip
    else:
        miss = RESERVE_MISS
    last = rec["warmup"][-1] if rec.get("warmup") else {}
    return {"miss": miss, "attempts": int(rec["attempts"]), "unlocked": sorted(bad), "ghost_unlocked": ghosts,
            "real_locked": locked, "min_locked_real": int(min_real),
            "last_attempt": {str(ch): last.get(str(ch)) for ch in ghosts}}  # fmt: skip


def reserve_round(
    number: int, failing: Mapping[str, Mapping[str, Any]], reserves: Mapping[str, Sequence[int]],
    taken: Mapping[str, Sequence[int]],
) -> dict[str, Any]:  # fmt: skip
    """Round `number` of the reserve rule, decided from its failing groups alone (`failing`: by group, its segment,
    layout, realization, entry now and each missing unit's `lock_miss`), its layouts' reserve entries (`reserves`) and
    those earlier rounds took (`taken`), so that it depends on nothing the scheduling or the pipelines' order sets.
    In (segment, layout, realization) order: a group with any miss but RESERVE_MISS is not replaced; one whose layout
    has a free entry takes the first (`from_entry` its entry now); one whose layout has none is exhausted."""
    used = {k: list(v) for k, v in taken.items()}
    out: dict[str, Any] = {"round": int(number), "replaced": [], "exhausted": [], "not_replaced": []}
    order = sorted(failing.items(), key=lambda kv: (str(kv[1]["segment"]), str(kv[1]["layout"]),
                                                     int(kv[1]["realization"])))  # fmt: skip
    for name, g in order:
        base = {"group": name, "segment": g["segment"], "layout": g["layout"], "realization": int(g["realization"]),
                "entry": int(g["entry"]), "misses": dict(g["misses"])}  # fmt: skip
        if any(m["miss"] != RESERVE_MISS for m in g["misses"].values()):
            out["not_replaced"].append(base)
            continue
        lay = f"{g['segment']}-{g['layout']}"
        free = [e for e in reserves.get(lay, ()) if e not in used.get(lay, ())]
        if not free:
            out["exhausted"].append(base)
            continue
        used.setdefault(lay, []).append(free[0])
        out["replaced"].append({**base, "from_entry": int(g["entry"]), "entry": free[0]})
    return out


def _taken(rounds: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for rd in rounds:
        for g in rd["replaced"]:
            out.setdefault(f"{g['segment']}-{g['layout']}", []).append(int(g["entry"]))
    return out


def _with_entry(u: Unit, table: FloatArray, entry: int) -> Unit:
    return replace(u, code_offsets_chips=tuple(float(x) for x in table[:, entry - 1]))


def _round(
    spec: Mapping[str, Any], segments: Mapping[str, e2.Segment], planned: Sequence[Unit], table: FloatArray,
    reserves: Mapping[str, Sequence[int]], rounds: Sequence[Mapping[str, Any]], failing: Mapping[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """The next round's record (`reserve_round`), each replaced group with its units, its new entry's code offsets
    (one per ghost) and its pulsed CW units' readings on them (`pulsed_cw_reading`, [] without one), as JSON has
    it."""
    rec = reserve_round(len(rounds) + 1, failing, reserves, _taken(rounds))
    for g in rec["replaced"]:
        us = [_with_entry(u, table, int(g["entry"])) for u in planned if group_key(u) == g["group"]]
        g["units"] = [u.name for u in us]
        g["code_offsets_chips"] = [float(x) for x in table[:, int(g["entry"]) - 1]]
        g["pulsed_cw_reading"] = pulsed_cw_reading(spec, segments, us)
    return json.loads(json.dumps(jsonable(rec)))


def _recorded_failing(rec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """A written round's failing groups as reserve_round read them."""
    out = {}
    for part in ("replaced", "exhausted", "not_replaced"):
        for g in rec[part]:
            entry = g["from_entry"] if part == "replaced" else g["entry"]
            out[str(g["group"])] = {"segment": g["segment"], "layout": g["layout"], "realization": g["realization"],
                                    "entry": entry, "misses": g["misses"]}  # fmt: skip
    return out


def _read_rounds(ctx: Context, planned: Sequence[Unit], table: FloatArray,
                 reserves: Mapping[str, Sequence[int]]) -> list[dict[str, Any]]:  # fmt: skip
    """The rounds a start or a resume finds (RESERVE_DIR/round_<n>.json, n = 1, 2, ...), each refused unless it is the
    rule's round on its own recorded misses after the rounds before it."""
    d = ctx.run_dir / RESERVE_DIR
    names = sorted(p.name for p in d.glob("round_*.json")) if d.is_dir() else []
    want = [f"round_{n}.json" for n in range(1, len(names) + 1)]
    if sorted(names) != sorted(want):
        raise RuntimeError(f"{d}: rounds {names}, not round_1.json to round_{len(names)}.json; resume refused")
    rounds: list[dict[str, Any]] = []
    for name in want:
        rec = json.loads((d / name).read_text())
        if rec != _round(ctx.spec, ctx.segments, planned, table, reserves, rounds, _recorded_failing(rec)):
            raise RuntimeError(f"{d / name} is not the reserve rule's round on its recorded misses; resume "
                               f"refused")  # fmt: skip
        rounds.append(rec)
    return rounds


def _enter(ctx: Context, planned: Sequence[Unit], rounds: Sequence[Mapping[str, Any]], table: FloatArray) -> list[Unit]:
    """The units as the rounds leave them (each replaced group on its latest entry), set as the context's plan, with
    each replaced unit's reserve record (its group, realization, entry, round and every entry it replaced, with the
    misses that retired it); and every replaced unit on disk at an earlier entry moved to
    RESERVE_DIR/round_<n>/<name>, n the round that retired it (on a resume too)."""
    latest: dict[str, tuple[int, int]] = {}
    history: dict[str, list[dict[str, Any]]] = {}
    for rd in rounds:
        for g in rd["replaced"]:
            was = {"entry": int(g["from_entry"]), "round": int(rd["round"]), "misses": g["misses"]}
            history.setdefault(str(g["group"]), []).append(was)
            latest[str(g["group"])] = (int(g["entry"]), int(rd["round"]))
    units: list[Unit] = []
    reserve: dict[str, Any] = {}
    for p in planned:
        key = group_key(p)
        u = p
        if key in latest:
            entry, number = latest[key]
            u = _with_entry(p, table, entry)
            reserve[u.name] = {"rule": "D-57 (3)", "group": key, "realization": u.realization, "entry": entry,
                               "round": number, "replaced": history[key]}  # fmt: skip
            _retire(ctx, p, u, history[key], table)
        units.append(u)
    ctx.plan = {u.name: u for u in units}
    ctx.reserve = json.loads(json.dumps(jsonable(reserve)))
    ctx.rounds = [dict(rd) for rd in rounds]
    return units


def _retire(ctx: Context, planned: Unit, now: Unit, history: Sequence[Mapping[str, Any]], table: FloatArray) -> None:
    """Move unit `now`'s directory aside when its unit.json records it at an entry its group has left."""
    udir = ctx.unit_dir(now.name)
    if not (udir / "unit.json").is_file():
        return
    rec = json.loads((udir / "unit.json").read_text()).get("unit")
    if rec == unit_json(now):
        return
    for h in history:
        if rec == unit_json(_with_entry(planned, table, int(h["entry"]))):
            dst = ctx.run_dir / RESERVE_DIR / f"round_{h['round']}" / now.name
            if dst.exists():
                raise RuntimeError(f"{now.name}: {dst} exists beside the unit it retires; resume refused")
            dst.parent.mkdir(parents=True, exist_ok=True)
            udir.rename(dst)
            return


def _failing(ctx: Context, units: Sequence[Unit], candidates: Collection[str]) -> dict[str, dict[str, Any]]:
    """The candidate groups with a twin that missed its lock policy, each with its entry now and every miss."""
    entries = {str(r["group"]): int(r["entry"]) for r in ctx.reserve.values()}
    groups: dict[str, list[Unit]] = {}
    for u in units:
        if group_key(u) in candidates:
            groups.setdefault(group_key(u), []).append(u)
    min_real = int(ctx.spec.get("min_locked_real", 4))
    out = {}
    for key, us in sorted(groups.items()):
        seg = ctx.segments[us[0].segment]
        misses = {
            u.name: m
            for u in us
            if (m := lock_miss(json.loads((ctx.unit_dir(u.name) / "unit.json").read_text()), seg, min_real))
        }
        if misses:
            u0 = us[0]
            out[key] = {"segment": u0.segment, "layout": u0.layout, "realization": u0.realization,
                        "entry": entries.get(key, u0.realization), "misses": dict(sorted(misses.items()))}  # fmt: skip
    return out


def _write_round(ctx: Context, rec: Mapping[str, Any]) -> None:
    path = ctx.run_dir / RESERVE_DIR / f"round_{rec['round']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f"{path} exists: a round is written once")
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    commit_part(part, path)


def lock_reserve(
    ctx: Context, planned: Sequence[Unit], run: Callable[[Context, Sequence[Unit]], None]
) -> list[Unit]:  # fmt: skip
    """The reserve rule (RESERVE_RULE), around `run` (each unit's injection and receiver; clean twins first): without
    the spec's lock_reserve, `run` on the plan and the plan returned. Under it: the rounds already written (a resume)
    are checked and entered, and `run` takes every unit not done on its entry; then, while a round's candidates hold a
    group that missed its lock policy, the next round is decided (`reserve_round`) from its failing groups' recorded
    misses alone, so that no scheduling order changes it, and written before any unit of it runs; its replaced groups'
    units on their earlier entry are moved aside, and `run` takes those groups' units on their new entry. Round 1's
    candidates are every group, round n + 1's the groups round n replaced. Returns the units as the rule left them."""
    if RESERVE_KEY not in ctx.spec:
        run(ctx, planned)
        return list(planned)
    spec = ctx.spec
    table = code_entries(spec)
    reserves = layout_reserves(spec, planned)
    rounds = _read_rounds(ctx, planned, table, reserves)
    units = _enter(ctx, planned, rounds, table)
    run(ctx, units)
    candidates = {group_key(u) for u in units} if not rounds else {str(g["group"]) for g in rounds[-1]["replaced"]}
    while candidates and (failing := _failing(ctx, units, candidates)):
        rec = _round(spec, ctx.segments, planned, table, reserves, rounds, failing)
        _write_round(ctx, rec)
        rounds.append(rec)
        units = _enter(ctx, planned, rounds, table)
        candidates = {str(g["group"]) for g in rec["replaced"]}
        if candidates:
            run(ctx, [u for u in units if group_key(u) in candidates])
    return units


def reserve_outcome(rounds: Sequence[Mapping[str, Any]], segment: str | None = None) -> dict[str, Any]:
    """What the rounds did (on one segment, or all): each replaced group's latest entry, and the groups exhausted (no
    entry left in their layout) and not replaced (another miss), each with the round that found it."""
    replaced: dict[str, int] = {}
    exhausted: dict[str, int] = {}
    not_replaced: dict[str, int] = {}
    for rd in rounds:
        for part, into in (("replaced", replaced), ("exhausted", exhausted), ("not_replaced", not_replaced)):
            for g in rd[part]:
                if segment is None or g["segment"] == segment:
                    into[str(g["group"])] = int(g["entry"]) if part == "replaced" else int(rd["round"])
    return {"replaced": dict(sorted(replaced.items())), "exhausted_in_round": dict(sorted(exhausted.items())),
            "not_replaced_in_round": dict(sorted(not_replaced.items()))}  # fmt: skip


def reserve_summary(
    spec: Mapping[str, Any], units: Sequence[Unit], rounds: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The summary's lock_reserve: the rule, its extra entries, every layout's reserve entries in order, the rounds as
    written and what they did (`reserve_outcome`)."""
    return {"rule": RESERVE_RULE, "extra_entries": int(spec[RESERVE_KEY]["extra_entries"]),
            "reserves": layout_reserves(spec, units), "rounds": [dict(rd) for rd in rounds],
            **reserve_outcome(rounds)}  # fmt: skip


def reading_after(reading: Sequence[Mapping[str, Any]], rounds: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The pulsed CW reading of the units as they ran: `reading` (PULSED_CW_READING, written before any unit), each
    entry of a replaced unit taken from the latest round that replaced its group, which recorded it before that unit
    ran. Refused (ValueError) when a round reads a (unit, ghost) the reading does not."""
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    for rd in rounds:
        for g in rd["replaced"]:
            for r in g["pulsed_cw_reading"]:
                latest[(str(r["unit"]), int(r["ghost"]))] = dict(r)
    have = {(str(r["unit"]), int(r["ghost"])) for r in reading}
    if set(latest) - have:
        raise ValueError(f"the reserve rounds read {sorted(set(latest) - have)}, which the pulsed CW reading does not")
    return [latest.get((str(r["unit"]), int(r["ghost"])), dict(r)) for r in reading]


# ------------------------------------------------------------------------------------------------ the runner
def record_pulsed_cw_reading(ctx: Context, units: Sequence[Unit]) -> list[Any] | None:
    """The pulsed CW's reading, written before any unit. On set B (`is_set_b`), and on any run that plans a pulsed CW
    unit, PULSED_CW_READING in the run directory holds `pulsed_cw_reading` on the run's survey, an explicit [] without
    a pulsed CW unit, and the same list is returned for the summary. Any other run, E4-cal among them, writes nothing
    and gets None. A resume recomputes it and keeps the file only if it is that text; a file that differs, or none
    while a planned unit's directory exists, is refused (the reading is a design value, fixed before every unit)."""
    spec = ctx.spec
    pulsed_cw = any(u.family is not None and family_kind(spec, u.family) == "pulsed_cw" for u in units)
    if not (is_set_b(spec) or pulsed_cw):
        return None
    text = json.dumps(jsonable(pulsed_cw_reading(spec, ctx.segments, units)), indent=2, sort_keys=True) + "\n"
    path = ctx.run_dir / PULSED_CW_READING
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"{path} is not this run's pulsed CW reading (pulsed_cw_line_power on its survey), "
                               f"which is fixed before any unit: resume refused")  # fmt: skip
        return json.loads(text)
    ran = sorted(u.name for u in units if ctx.unit_dir(u.name).exists())
    if ran:
        raise RuntimeError(f"{ctx.run_dir}: {len(ran)} units, first {ran[0]}, exist without {PULSED_CW_READING}, "
                           f"which is recorded before any unit: resume refused")  # fmt: skip
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    commit_part(part, path)
    return json.loads(text)


def run_units(ctx: Context, units: Sequence[Unit]) -> None:
    """Every unit not done, the clean twins first (a jammed twin reads its clean twin's tracks)."""
    e2._parallel(ctx, run_clean, [u for u in units if u.block == "clean"])
    e2._parallel(ctx, run_jammed, [u for u in units if u.block != "clean"])


def run_e4(spec: dict[str, Any], run_dir: Path) -> Outcome:
    refuse_heldout(spec)  # before anything is read
    check_spec(spec)
    try:
        first = json.loads((run_dir / "started.json").read_text())
    except FileNotFoundError:
        msg = f"{run_dir}: no started.json; E4 runs under `gnssaudit run`, which writes it first"
        raise RuntimeError(msg) from None
    if not isinstance(first.get("confirmatory"), bool):
        raise RuntimeError(f"{run_dir}/started.json records no confirmatory flag (an older CLI started it): no E4 run "
                           f"or resume from it")  # fmt: skip
    describe = str(first["git_describe"])
    confirmatory = bool(spec["confirmatory"]) or bool(first["confirmatory"])  # the spec's key or the CLI's flag
    # The development set: check_spec refused the spec's key; here the CLI's --confirmatory or a confirmatory start's
    # resume, from started.json, before anything is read
    if confirmatory and spec["config_set"] == DEV_SET:
        raise ValueError(dev_confirmatory(f"{run_dir}/started.json records a confirmatory start"))
    # Set B runs only confirmatory, so its started.json always records PREREGISTERED_B and s46's pin applies: refused
    # here, with the effective flag known and before the pre-registration, the survey or any unit is read
    if is_set_b(spec) and not confirmatory:
        raise ValueError(f"{run_dir}: configuration set B and the held-out recording run only as a confirmatory start "
                         f"(`gnssaudit run --confirmatory`, or the spec's confirmatory: true), so that started.json "
                         f"records set B's pre-registered files and s46's pin: set B is read once")  # fmt: skip
    files, pins = preregistered_for(spec)  # set A's two, or set B's eight
    prereg = record_preregistration(run_dir, files=files, pins=pins) if confirmatory else None
    work = results_root() / f"{spec['id']}-work" / run_dir.name  # E4-work, or E4-dev-work for development data
    work.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(e2.SHM_ROOT / work.name, ignore_errors=True)  # twins a killed start left (a SIGKILL skips `finally`)
    rx = receiver_spec(spec, template=str(spec.get("template", "1C")))
    ctx = Context(spec, run_dir, work, describe, rx, {}, {}, {}, {})
    try:
        for key in spec["segments"]:
            ctx.segments[key] = e2._segment_survey(ctx, key)
        surveys = {key: check_survey(spec, ctx.segments[key]) for key in spec["segments"]}  # before any unit
        units = [u for key in spec["segments"] for u in plan_e4(spec, ctx.segments[key])]
        ctx.plan = {u.name: u for u in units}
        reading = record_pulsed_cw_reading(ctx, units)  # set B's, on its survey and before any unit; set A: None
        require_free(results_root(), storage_need(ctx, units))  # every unit's files and the dumps, above the reserve
        units = lock_reserve(ctx, units, run_units)  # the reserve rule under the spec's lock_reserve; else the plan
        summary, gates = aggregate(ctx, units)
    finally:
        shutil.rmtree(e2.SHM_ROOT / work.name, ignore_errors=True)
    summary["preregistered"] = prereg
    if reading is not None:  # the file's list; a run that records none (set A) keeps its summary as it was
        summary["pulsed_cw_reading"] = reading_after(reading, ctx.rounds)  # a replaced unit's from its round
    summary["survey_check"] = surveys
    summary["receivers"] = {"overrides": dict(rx.overrides), "image": rx.image, "patch_id": rx.patch_id}
    summary["gates"] = {g.gate + sfx: {"passed": g.passed, **jsonable(g.details)} for sfx, g in gates}
    # dumps and the jammed units' full tracks go; units stay
    n_failed = finish_run(run_dir, work, summary, gates, spec.get("abort_on_gate_failure", True))
    inputs = [seg.source.path for seg in ctx.segments.values()]
    inputs += [REPO / rel for rel in files.values()] if prereg is not None else []
    return Outcome(inputs=inputs, counts={"units": len(units), "gates_failed": n_failed},
                   summary=jsonable(summary))  # fmt: skip
