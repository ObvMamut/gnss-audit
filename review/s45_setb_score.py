"""s45: set B's scorer. It writes review/results/s45_setb_score.json, every result labelled `e4.LABEL`.

It decides set B's four hypotheses (H1b, H3, H4, H5a) through their own modules (review/_setb_*.py) and enters them in a
Holm family of seven, H1a, H1a′ and H2 at p = 1. **The order** (every refusal before any run file is opened):
1. `_setb_guard.require_frozen(repo)`: registry/d20.yaml and the frozen preregistration, before `main` names the run.
2. registry/setb-analysis.yaml, committed at HEAD (`read_analysis`): the analysis commit, `scorer_files` and s46's null.
3. The tree (`check_tree`): nothing uncommitted under SCORER_PATHS or the two records, and the files SCORER_PATHS
   matches at HEAD exactly `scorer_files` (and, where docs/ is present, the own files of the analysis commit, an
   ancestor of HEAD); the `gnssaudit` package Python loaded is this checkout's src/gnssaudit (`own_package`).
4. The optional later test of H1a, H1a′ or H2 (registry/setb-external.yaml): None when absent.
5. E4-cal's pinned JSONs, then the run (`load_setb_run`); a run whose gate failed enters the four as (False, False, 1).
**The scoring** (`score`): set B's K check on s46's null (unless it passes, H3.1's variance arm and H3.3 are
exploratory), H1b, H3 (it holds if H3.1 to H3.4 all hold, is falsified by any, p their maximum), H4, H5a (a full reading
whose geometry cannot be built is "not computed", and the decision goes on from the ghost rows), and C4, outside the
family, with `_setb_c4.wording`'s attribution.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

import gnssaudit
from gnssaudit.experiments import e4
from gnssaudit.paths import results_root
from review import _common
from review import _e4_models as em
from review import _e4_run as er
from review import _setb_c4 as c4m
from review import _setb_decide as dc
from review import _setb_design as design
from review import _setb_frozen as fz
from review import _setb_guard as guard
from review import _setb_h1b as h1bm
from review import _setb_h3 as h3m
from review import _setb_h3_phi as phi
from review import _setb_h3_score as h3s
from review import _setb_h4 as h4m
from review import _setb_h5a as h5
from review import _setb_run as sr
from review import s46_setb_k_check_null as s46

S46_REL = f"review/results/{s46.STUDY}.json"  # s46.RESULT_JSON, relative to the repository
STUDY = "s45_setb_score"
REPO = Path(__file__).resolve().parent.parent
LABEL = e4.LABEL  # on every result
SETB_ANALYSIS = "registry/setb-analysis.yaml"  # the record of set B's analysis commit
EXTERNAL = "registry/setb-external.yaml"  # a later test of H1a, H1a′ or H2, when one exists
ANALYSIS_KEYS = ("analysis_commit", "scorer_paths", "scorer_files", "reviewed", "s46_sha256")
EXTERNAL_KEYS = ("date", "label", "tests")
TRIPLE_KEYS = ("rule_holds", "falsified", "p")
# Every repository file the scorer runs or reads that no other pin covers: set B's modules, this one and s46, every
# review module importing this one loads (s02 to s44 among them; tests/unit/test_s45_setb_score.py checks the list
# against the imports), E4-cal's shared code, the package and its lock, and the two files the code reads from its own
# checkout: registry/intervals.yaml (segment B's interval: the loader's run id, s46's layout) and segment B's admission
# spec (H5a's sky: the navigation file and the day). The files pinned by content elsewhere are not listed: E4-cal's
# JSONs and the freeze's files (set B's guard), the held-out manifest (registry/d20.yaml's SHA-256), s39's and s46's
# results (their pins) and the run (its record). A git pathspec each; the record of set B's analysis commit lists
# exactly these and pins the files they match.
SCORER_PATHS = (
    "review/__init__.py", "review/_setb_*.py", "review/s45_setb_score.py", "review/s46_setb_k_check_null.py",
    "review/s02_window_and_p5.py", "review/s08_gate_bias.py", "review/s10_statistics.py",
    "review/s28_twin_pair_quantisation.py", "review/s30_k_rule_null.py", "review/s32_g3_rerun_forecast.py",
    "review/s33_front_end_prediction.py", "review/s34_front_end_acceptance.py", "review/s37_iw_default_loop.py",
    "review/s38_e4_design_inputs.py", "review/s39_e4_k_check_null.py", "review/s40_e4_cal.py", "review/s41_e5_cal.py",
    "review/s42_segment_a_clean_structure.py", "review/s43_e4_beside.py", "review/s44_e4_attribution.py",
    "review/_common.py", "review/_e4_models.py", "review/_e4_run.py",
    "src/gnssaudit", "pyproject.toml", "uv.lock",
    "registry/intervals.yaml", "experiments/admit-fgi-jt2023-JT23_16.1.1-B.yaml",
)  # fmt: skip
H3_PARTS = ("H3.1", "H3.2", "H3.3", "H3.4")
NOT_ASSESSED: dc.Triple = (False, False, 1.0)  # missing data or a component not tested, at p = 1
ITEM37 = "docs/15 section 4.5 item 37: C4 attributes a gain only where H3.2 shows one"
DOCS15 = {
    "order": "docs/15 section 4.5 items 2 to 4 and 47 (set B's analysis commit, D-20 in code, E4-cal's inputs by "
             "content, the scorer's files by content)",
    "pin": "docs/15 section 4.5 item 47 (it implements item 2): the files the scorer's paths match at HEAD are "
           "scorer_files'; in the development repository the analysis commit is an ancestor of HEAD and they are its "
           "own files, and in the public snapshot that check is unavailable",
    "k_check": "docs/15 section 12 and section 4.5 items 17 and 24 (set B's own K check; the plan's D15)",
    "h3": "docs/15 section 2.5 and section 2.9's row for H3: supported if each of H3.1 to H3.4 is supported, falsified "
          "if any is; its p the maximum (section 7.1)",
    "h5a": "docs/15 section 2.7; a geometry the full reading cannot build leaves that reading beside not computed, and "
           "the decision goes on from the ghost rows (section 4.5 items 38 and 39)",
    "holm": "docs/15 section 7.1 (Holm over the seven at familywise alpha 0.05) and section 4.5 item 19 (H1a, H1a′ and "
            "H2 at p = 1; that Holm is the record)",
    "rerun": "docs/15 section 4.5 item 19: a later test gives a dated, labelled re-run of Holm, reported beside the "
             "record and never replacing it",
    "h4_vs_e5_cal": "docs/15 section 2.6 (H4 is tested on set B whatever E5-cal gives); the plan's D17",
    "g4": "docs/15 section 5 (both G4 verdicts in one sentence) and section 2.5 (C4's framing, D24)",
    "failed_gate": "docs/15 section 7.1 (m = 7 whatever is tested; an untested hypothesis enters with p = 1) and "
                   "section 7.2 (gate failures in the held-out run are reported, not re-run): each of set B's four "
                   "enters Holm as (False, False, 1), inconclusive",
}  # fmt: skip
_HEX40, _HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
_GIT_TIMEOUT_S = 120
_FILE_MODES = ("100644", "100755")  # git's modes for a file; a link or a submodule under the scorer's paths refuses


class AnalysisRefused(RuntimeError):
    """Set B is not scored: its analysis record, its tree or a later test's file is refused."""


class ScorerDefect(RuntimeError):
    """The scorer stops on an internal contradiction: a module's record disagrees with itself, or with what this
    module reads from it. A defect to fix, never a result."""


# ------------------------------------------------------------------------------------------------ git and files
def _git(repo: Path, *args: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(["git", *args], cwd=repo, input=stdin, capture_output=True, timeout=_GIT_TIMEOUT_S,
                              check=False)  # fmt: skip
    except (OSError, subprocess.SubprocessError) as exc:
        raise AnalysisRefused(f"git could not be run in {repo}: {exc}") from exc


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _committed(repo: Path, rel: str) -> bytes | None:
    """`rel` at HEAD, its working copy equal; None when neither HEAD nor the tree holds it."""
    head = _git(repo, "show", f"HEAD:{rel}")
    path = repo / rel
    if head.returncode != 0:
        if os.path.lexists(path):
            raise AnalysisRefused(f"{rel} is in the tree but not committed at HEAD")
        return None
    if not path.is_file() or path.read_bytes() != head.stdout:
        raise AnalysisRefused(f"{rel}: the working copy differs from HEAD, an uncommitted edit")
    return head.stdout


def _mapping(raw: bytes, rel: str, keys: tuple[str, ...]) -> dict[str, Any]:
    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise AnalysisRefused(f"{rel} is not valid YAML: {exc}") from None
    if not isinstance(doc, dict):
        raise AnalysisRefused(f"{rel} holds no mapping")
    if set(doc) != set(keys):
        raise AnalysisRefused(f"{rel}: keys {sorted(map(str, doc))}, not exactly {list(keys)}")
    return doc


# ------------------------------------------------------------------------------------------------ the scorer's files
def scorer_files(repo: Path, commit: str) -> dict[str, str]:
    """Path -> SHA-256 of every file SCORER_PATHS matches at `commit`, sorted by path, hashed from git's own blobs,
    never the tree's files (docs/15 section 4.5 item 47). Task 20 writes `scorer_files(repo, analysis_commit)` into
    registry/setb-analysis.yaml as `scorer_files`; `check_tree` compares HEAD's with it. The paths are matched by git's
    pathspecs, as `git status` matches them in `check_tree`."""
    empty = _git(repo, "hash-object", "-t", "tree", "--stdin")  # git's empty tree, in the repository's hash
    listed = empty if empty.returncode != 0 else _git(
        repo, "diff-tree", "-r", "-z", "--no-renames", "--no-abbrev", empty.stdout.decode().strip(),
        f"{commit}^{{commit}}", "--", *SCORER_PATHS)  # fmt: skip
    if listed.returncode != 0:
        raise AnalysisRefused(f"the scorer's files at {commit} cannot be listed in {repo}: "
                              f"{listed.stderr.decode().strip()!r}")  # fmt: skip
    fields = listed.stdout.split(b"\0")[:-1]  # ":<mode> <mode> <oid> <oid> <status>", then the path, per file
    blobs: list[tuple[str, str]] = []
    for meta, path in zip(fields[::2], fields[1::2], strict=True):
        _, mode, _, oid, status = meta.decode()[1:].split()
        if status != "A" or mode not in _FILE_MODES:
            raise AnalysisRefused(f"{path.decode()} at {commit}: git mode {mode}, not a file; the scorer's paths hold "
                                  "files only")  # fmt: skip
        blobs.append((path.decode(), oid))
    batch = _git(repo, "cat-file", "--batch", stdin="".join(f"{oid}\n" for _, oid in blobs).encode())
    if batch.returncode != 0:
        raise AnalysisRefused(f"git cat-file failed in {repo}: {batch.stderr.decode().strip()!r}")
    out, data, at = {}, batch.stdout, 0
    for path, oid in blobs:  # "<oid> blob <size>\n<content>\n" per blob, in the order asked
        end = data.index(b"\n", at)
        head = data[at:end].decode().split()
        if head[:2] != [oid, "blob"]:
            raise AnalysisRefused(f"{path} at {commit}: git gave {head!r} for its blob {oid}")
        size = int(head[2])
        out[path] = _sha256(data[end + 1 : end + 1 + size])
        at = end + 1 + size + 1
    return dict(sorted(out.items()))


def files_digest(files: Mapping[str, str]) -> str:
    """The SHA-256 of a scorer_files map as sha256sum prints its files: "<SHA-256>  <path>" lines, sorted by path."""
    return _sha256("".join(f"{files[p]}  {p}\n" for p in sorted(files)).encode())


def _differ(pinned: Mapping[str, str], found: Mapping[str, str]) -> dict[str, list[str]]:
    """Where `found` is not `pinned`: the paths changed, added (found only) and removed (pinned only), none empty."""
    out = {"changed": sorted(p for p in pinned.keys() & found.keys() if pinned[p] != found[p]),
           "added": sorted(found.keys() - pinned.keys()), "removed": sorted(pinned.keys() - found.keys())}  # fmt: skip
    return {k: v for k, v in out.items() if v}


# ------------------------------------------------------------------------------------------------ the analysis record
def read_analysis(repo: Path) -> dict[str, Any]:
    """registry/setb-analysis.yaml at HEAD, checked (module docstring, step 2)."""
    raw = _committed(repo, SETB_ANALYSIS)
    if raw is None:
        raise AnalysisRefused(f"{SETB_ANALYSIS} is not committed: set B is scored only at its recorded analysis "
                              "commit")  # fmt: skip
    doc = _mapping(raw, SETB_ANALYSIS, ANALYSIS_KEYS)
    commit, paths, files, reviewed, s46_sha = (doc[k] for k in ANALYSIS_KEYS)
    if not (isinstance(commit, str) and _HEX40.fullmatch(commit)):
        raise AnalysisRefused(f"{SETB_ANALYSIS}: analysis_commit {commit!r} is not 40 lowercase hex")
    if not (isinstance(paths, list) and all(isinstance(p, str) for p in paths) and len(set(paths)) == len(paths)
            and set(paths) == set(SCORER_PATHS)):  # fmt: skip
        raise AnalysisRefused(f"{SETB_ANALYSIS}: scorer_paths {paths!r} are not the scorer's SCORER_PATHS "
                              f"{list(SCORER_PATHS)}")  # fmt: skip
    if not (isinstance(files, dict) and files and all(isinstance(p, str) and isinstance(h, str) and _HEX64.fullmatch(h)
                                                      for p, h in files.items())):  # fmt: skip
        raise AnalysisRefused(f"{SETB_ANALYSIS}: scorer_files ({type(files).__name__}) is not a non-empty mapping of "
                              "path to SHA-256, as scorer_files() writes it")  # fmt: skip
    if not ((isinstance(reviewed, str) and reviewed) or (isinstance(reviewed, dict) and reviewed)):
        raise AnalysisRefused(f"{SETB_ANALYSIS}: reviewed {reviewed!r} names no review")
    if not (isinstance(s46_sha, str) and _HEX64.fullmatch(s46_sha)):
        raise AnalysisRefused(f"{SETB_ANALYSIS}: s46_sha256 {s46_sha!r} is not 64 lowercase hex")
    s46_raw = _committed(repo, S46_REL)
    if s46_raw is None or _sha256(s46_raw) != s46_sha:
        got = None if s46_raw is None else _sha256(s46_raw)
        raise AnalysisRefused(f"{SETB_ANALYSIS}: s46_sha256 {s46_sha} is not the committed {S46_REL}'s ({got})")
    return {"path": SETB_ANALYSIS, "sha256": _sha256(raw), "analysis_commit": commit, "scorer_paths": list(paths),
            "scorer_files": dict(sorted(files.items())), "reviewed": reviewed, "s46_sha256": s46_sha}  # fmt: skip


def check_tree(repo: Path, analysis: Mapping[str, Any]) -> dict[str, Any]:
    """The tree is committed under the scorer's paths and its records, and the files the paths match at HEAD are
    exactly the record's scorer_files; where docs/ is present, the analysis commit is an ancestor of HEAD and they are
    its own files (module docstring, step 3; docs/15 section 4.5 items 2 and 47). Returns HEAD and the paths, as s40's
    `git_state` records its code, and what was compared (`unchanged_since`)."""
    paths = [*SCORER_PATHS, SETB_ANALYSIS, EXTERNAL]
    status = _git(repo, "status", "--porcelain", "--untracked-files=all", "--", *paths)
    if status.returncode != 0:
        raise AnalysisRefused(f"git status failed in {repo}: {status.stderr.decode().strip()!r}")
    dirty = [ln for ln in status.stdout.decode().splitlines() if ln]
    if dirty:
        raise AnalysisRefused(f"uncommitted changes under the scorer's paths or its records: {dirty}; set B is scored "
                              "from a commit")  # fmt: skip
    commit, pinned = str(analysis["analysis_commit"]), dict(analysis["scorer_files"])
    docs = (repo / guard.DOCS_DIR).is_dir()  # the development repository, as set B's guard tells it
    at_head = _differ(pinned, scorer_files(repo, "HEAD"))
    if at_head:
        raise AnalysisRefused(f"{SETB_ANALYSIS}: the scorer's files at HEAD are not its scorer_files, changed since set "
                              f"B's analysis commit {commit[:12]} was recorded (docs/15 section 4.5 item 47, which "
                              f"implements item 2): {at_head}")  # fmt: skip
    commit_check: bool | str = "unavailable"  # the public snapshot holds no development commit (item 47)
    if docs:
        if _git(repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            raise AnalysisRefused(f"{SETB_ANALYSIS}: analysis_commit {commit} is not a commit of {repo}")
        if _git(repo, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
            raise AnalysisRefused(f"{SETB_ANALYSIS}: analysis_commit {commit} is not an ancestor of HEAD")
        at_commit = _differ(pinned, scorer_files(repo, commit))
        if at_commit:
            raise AnalysisRefused(f"{SETB_ANALYSIS}: scorer_files are not the analysis commit's own files at "
                                  f"{commit[:12]}, as scorer_files() writes them there (docs/15 section 4.5 item 47): "
                                  f"{at_commit}")  # fmt: skip
        commit_check = True
    head = _git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    compared = {"analysis_commit": commit, "head": head, "paths": list(SCORER_PATHS), "files": len(pinned),
                "scorer_files_sha256": files_digest(pinned), "commit_check": commit_check,
                "docs15": DOCS15["pin"]}  # fmt: skip
    return {"head": head, "paths": list(SCORER_PATHS), "dirty": [], "unchanged_since": compared}


_CHECKOUT = Path(__file__).resolve().parent.parent  # this file's own checkout, whatever a test patches REPO to


def own_package(loaded: str | None, checkout: Path = _CHECKOUT) -> Path:
    """The `gnssaudit` package Python loaded (`loaded`, its __file__) is `checkout`'s own src/gnssaudit, the files
    `check_tree` pins (module docstring, step 3; docs/15 section 4.5 item 47). review/ is tied to this file, the
    package to the environment: with another checkout's environment active, every pin holds while other code runs.
    Refuses otherwise; it opens no file."""
    want = (checkout / "src" / "gnssaudit").resolve()
    got = None if loaded is None else Path(loaded).resolve().parent
    if got != want:
        raise AnalysisRefused(f"the gnssaudit package loaded is {got}, not this checkout's src/gnssaudit ({want}): "
                              "set B is scored by the pinned files; run the scorer in its own checkout's "
                              "environment (uv run, there)")  # fmt: skip
    return want


# ------------------------------------------------------------------------------------------------ a later test
def _flag(v: Any, what: str) -> bool:
    if not isinstance(v, bool):
        raise AnalysisRefused(f"{EXTERNAL}: {what} is {v!r}, not a bool")
    return v


def read_external(repo: Path) -> dict[str, Any] | None:
    """A later test of H1a, H1a′ or H2: None when the file is absent; otherwise its date, its label and each test's
    (rule_holds, falsified, p), checked, with the file's SHA-256."""
    raw = _committed(repo, EXTERNAL)
    if raw is None:
        return None
    doc = _mapping(raw, EXTERNAL, EXTERNAL_KEYS)
    day, label, tests = (doc[k] for k in EXTERNAL_KEYS)
    try:
        when = day if isinstance(day, dt.date) else dt.date.fromisoformat(str(day))
    except ValueError:
        raise AnalysisRefused(f"{EXTERNAL}: date {day!r} is not an ISO date") from None
    if not (isinstance(label, str) and label.strip()):
        raise AnalysisRefused(f"{EXTERNAL}: label {label!r} is not a non-empty string")
    if not (isinstance(tests, dict) and tests):
        raise AnalysisRefused(f"{EXTERNAL}: tests {tests!r} hold no later test; with none the file is absent")
    out: dict[str, dc.Triple] = {}
    for name, t in tests.items():
        if name not in dc.TAKEN_AS_INPUT:
            raise AnalysisRefused(f"{EXTERNAL}: {name!r} is not one of {dc.TAKEN_AS_INPUT}, the hypotheses set B takes "
                                  "at p = 1")  # fmt: skip
        if not (isinstance(t, dict) and set(t) == set(TRIPLE_KEYS)):
            raise AnalysisRefused(f"{EXTERNAL}: {name}'s test {t!r} is not exactly {list(TRIPLE_KEYS)}")
        p = t["p"]
        if isinstance(p, bool) or not isinstance(p, int | float) or not 0.0 <= float(p) <= 1.0:
            raise AnalysisRefused(f"{EXTERNAL}: {name}'s p {p!r} is not a number in [0, 1]")
        out[str(name)] = (_flag(t["rule_holds"], f"{name}'s rule_holds"), _flag(t["falsified"], f"{name}'s falsified"),
                          float(p))  # fmt: skip
    return {"path": EXTERNAL, "sha256": _sha256(raw), "date": when.isoformat(), "label": label, "tests": out}


# ------------------------------------------------------------------------------------------------ the K check
def k_branch_of(k_check_cal: str, rec: Mapping[str, Any]) -> fz.KBranch:
    """The K check's branch on set B, from E4-cal's reading and set B's own check (s46.setb_k_check's record), by
    `_setb_frozen.k_branch`; "not computed" passes its reason. A record whose `passes` disagrees with its reading
    stops the scorer (ScorerDefect)."""
    reading = rec.get("reading")
    reason = rec.get("reason") if reading == "not computed" else None
    kb = fz.k_branch(k_check_cal, str(reading), reason)
    if rec.get("passes") is not (not kb.oracle_exploratory):
        raise ScorerDefect(f"set B's K check reads {reading!r} with passes {rec.get('passes')!r}: only a computed pass "
                           "passes (docs/15 section 4.5 items 17 and 24)")  # fmt: skip
    return kb


def k_check(run: er.E4Run, frozen: fz.Frozen, repo: Path) -> tuple[dict[str, Any], fz.KBranch]:
    """Set B's own K check at the frozen W, on s46's null at the run's pin, and its branch."""
    rec = s46.setb_k_check(run, s46.pinned_bars(run, repo / S46_REL), window_s=frozen.iw.window_s)
    kb = k_branch_of(frozen.k_check_cal, rec)
    return {"label": LABEL, "decides": rec["decides"], "docs15": DOCS15["k_check"],
            "e4_cal": {"reading": frozen.k_check_cal, "k_label": frozen.k_label}, "set_b": rec,
            "branch": dataclasses.asdict(kb)}, kb  # fmt: skip


# ------------------------------------------------------------------------------------------------ H3, H5a and C4
def h3_decision(parts: Mapping[str, Mapping[str, Any]], kb: fz.KBranch) -> dict[str, Any]:
    """H3 over its four properties, each needed whatever happens (module docstring): its triple, its components, and
    the four records."""
    h31, h32, h33, h34 = (parts[n] for n in H3_PARTS)
    if bool(h33["tested"]) is kb.oracle_exploratory:
        raise ScorerDefect(f"H3.3 is {'tested' if h33['tested'] else 'not tested'} against set B's K check: "
                           f"{kb.reason}")  # fmt: skip
    comps = [h3m.component("H3.1", h31),
             dc.Component("H3.2", float(h32["p"]), bool(h32["rule_holds"]), bool(h32["falsified"])),
             phi.component(h33), h3m.component("H3.4", h34)]  # fmt: skip
    rule, falsified, p = dc.every_needed(comps, "any")
    return {"label": LABEL, "hypothesis": "H3", "docs15": DOCS15["h3"], "triple": (rule, falsified, p),
            "rule_holds": rule, "falsified": falsified, "p": p,
            "components": [{"name": c.name, "p": c.p, "holds": c.holds, "falsifies": c.falsifies} for c in comps],
            "k_check": kb.reason, **{n: parts[n] for n in H3_PARTS}}  # fmt: skip


def h5a_reading(run: er.E4Run, frozen: fz.Frozen, sky: h5.Sky | None = None) -> tuple[dict[str, Any], dc.Triple]:
    """H5a's record and triple (`_setb_h5a.h5a`): a geometry the full reading cannot build leaves that reading beside
    not computed and the decision on the ghost rows (module docstring)."""
    rec = h5.h5a(run, frozen, sky=sky)
    t = h5.triple(rec)
    return {**rec, "rule_holds": t[0], "falsified": t[1], "p": t[2]}, t


def c4_reading(run: er.E4Run, frozen: fz.Frozen, records: Mapping[str, Mapping[str, Any]], *, c_i: float,
               windows: Mapping[str, Any] | None, h32: Mapping[str, Any],
               b1_fit: Mapping[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """C4's comparison (`_setb_c4.c4`) on H3.2's B1 constant and IW windows, whole, and beside it the attribution
    `_setb_c4.wording` gives from it and H3.2's record (a gain only where H3.2 shows one). A key of the comparison it
    would overwrite stops it (ScorerDefect)."""
    comparison = c4m.c4(run, frozen, records, c_i=c_i, b1_fit=b1_fit, windows=windows)
    added = {"label": LABEL, "attribution": c4m.wording(comparison, frozen, h32), "attribution_rule": ITEM37}
    clash = sorted(k for k, v in added.items() if k in comparison and comparison[k] != v)
    if clash:
        raise ScorerDefect("the scorer adds item 37's attribution beside C4's record and overwrites nothing of it: C4's "
                           f"comparison already holds {clash} with other values")  # fmt: skip
    return {**comparison, **added}


# ------------------------------------------------------------------------------------------------ Holm
def decide(raw: Mapping[str, dc.Triple], external: Mapping[str, Any] | None
           ) -> tuple[dict[str, dc.Decision], dict[str, dc.Decision] | None]:  # fmt: skip
    """The record, `decide_family(raw)`, and the re-run with a later test beside it (None without one)."""
    record = dc.decide_family(raw)
    rerun = None if external is None else dc.decide_family(raw, external["tests"])
    return record, rerun


def holm_record(decisions: Mapping[str, dc.Decision]) -> dict[str, Any]:
    return {"label": LABEL, "m": len(decisions), "alpha": dc.ALPHA, "family": list(decisions),
            "p": {h: d.p for h, d in decisions.items()}, "p_holm": {h: d.p_holm for h, d in decisions.items()},
            "docs15": DOCS15["holm"]}  # fmt: skip


def _decisions(decisions: Mapping[str, dc.Decision]) -> dict[str, dict[str, Any]]:
    return {h: {**dataclasses.asdict(d), "label": LABEL} for h, d in decisions.items()}


def _flags(rec: Mapping[str, Any]) -> dc.Triple:
    return bool(rec["rule_holds"]), bool(rec["falsified"]), float(rec["p"])


def not_scored(fg: er.FailedGates) -> dict[str, Any]:
    """A run whose gate failed: nothing is scored, and each of set B's four enters Holm as (False, False, 1)."""
    return {"label": LABEL, "verdict": "not scored: " + ", ".join(fg.failed), "gates": dict(fg.gates),
            "raw": dict.fromkeys(dc.SETB, NOT_ASSESSED), "docs15": DOCS15["failed_gate"]}  # fmt: skip


# ------------------------------------------------------------------------------------------------ provenance
def _run_record(out: er.E4Run | er.FailedGates) -> dict[str, Any]:
    started = _sha256((out.run_dir / "started.json").read_bytes())
    summary = _sha256((out.run_dir / "summary.json").read_bytes())
    if isinstance(out, er.E4Run) and summary != out.summary_sha256:
        raise er.RunRefused(f"{out.run_dir}/summary.json changed since the loader verified it")
    prereg = out.preregistered if isinstance(out, er.E4Run) else out.started.get("preregistered") or {}
    return {"run_id": out.run_id, "run_dir": str(out.run_dir), "experiment": out.experiment,
            "confirmatory": bool(out.started.get("confirmatory")), "git_verified": out.git_verified,
            "started_json_sha256": started, "summary_json_sha256": summary,
            "spec_sha256": out.spec_sha256 if isinstance(out, er.E4Run) else None,
            "preregistered": {str(k): dict(v) for k, v in prereg.items()}}  # fmt: skip


def provenance(repo: Path, freeze: guard.Freeze, frozen: fz.Frozen, analysis: Mapping[str, Any],
               code: Mapping[str, Any], external: Mapping[str, Any] | None,
               out: er.E4Run | er.FailedGates) -> dict[str, Any]:  # fmt: skip
    d20 = _committed(repo, guard.D20_FILE)  # the file require_frozen verified, read again with git's exit checked
    if d20 is None:
        raise AnalysisRefused(f"{guard.D20_FILE} is not committed at HEAD: the provenance records the file the freeze "
                              "guard verified")  # fmt: skip
    return {
        "label": LABEL, "docs15": DOCS15["order"], "freeze": dataclasses.asdict(freeze),
        "d20": {"path": guard.D20_FILE, "sha256": _sha256(d20), "commit": freeze.d20_commit},
        "inputs": dict(frozen.inputs),
        "iw": {"configuration": em.config_json(frozen.iw), "source": frozen.iw_source},
        "setb_analysis": {**{k: v for k, v in analysis.items() if k != "scorer_files"}, "head": code["head"],
                          "unchanged_since": dict(code["unchanged_since"])},  # the map stays the record's, pinned
        "s46": {"path": S46_REL, "sha256": analysis["s46_sha256"]},
        "external": None if external is None else {k: external[k] for k in ("path", "sha256", "date", "label")},
        "run": _run_record(out), "code": {k: code[k] for k in ("head", "paths", "dirty")},
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------ the scorer
def score(run: er.E4Run, frozen: fz.Frozen, repo: Path, sky: h5.Sky | None) -> dict[str, Any]:
    """Set B's four hypotheses, the K check and C4 on a loaded run (module docstring, "The scoring")."""
    k_rec, kb = k_check(run, frozen, repo)
    windows: dict[str, Any] = {}  # each unit's IW windows at the frozen configuration, computed once by the assessment
    records = h3m.assessed(run, frozen, cache=windows)
    c_i, b1 = em.fit_b1_constant(run)  # one constant for H3.1, H3.2, H3.3 and C4
    h1b = h1bm.h1b(run, frozen, design.design_cn0(run, frozen.iw.window_s))
    # A non-finite constant stops nothing: B1 leaves the models present, and each reading reports it
    parts = {"H3.1": h3m.h31(run, frozen, records, kb, c_i=c_i, b1_fit=b1, windows=windows),
             "H3.2": h3s.h32(run, frozen, records, c_i=c_i, b1_fit=b1, windows=windows),
             "H3.3": phi.h33(run, frozen, records, kb, c_i=c_i, b1_fit=b1), "H3.4": h3m.h34(run, frozen)}  # fmt: skip
    h3 = h3_decision(parts, kb)
    h4 = h4m.h4(run, frozen)
    h5a, t5 = h5a_reading(run, frozen, sky)
    c4 = c4_reading(run, frozen, records, c_i=c_i, b1_fit=b1, windows=windows, h32=parts["H3.2"])
    return {"raw": {"H1b": _flags(h1b), "H3": h3["triple"], "H4": _flags(h4), "H5a": t5}, "b1": b1,
            "hypotheses": {"H1b": h1b, "H3": h3, "H4": h4, "H5a": h5a}, "k_check": k_rec, "c4": c4}  # fmt: skip


def analyse(run_dir: Path, *, repo: Path, sky: h5.Sky | None = None) -> dict[str, Any]:
    """Set B's record from its run at run_dir, in the repository repo (module docstring). `sky` is H5a's (set B's
    broadcast ephemerides by default)."""
    repo = Path(repo)
    freeze = guard.require_frozen(repo)
    analysis = read_analysis(repo)
    code = check_tree(repo, analysis)
    own_package(gnssaudit.__file__)
    external = read_external(repo)
    frozen = fz.read_frozen(freeze, repo)
    out = sr.load_setb_run(Path(run_dir), freeze=freeze, repo=repo)
    if isinstance(out, er.FailedGates):
        ns = not_scored(out)
        raw = ns.pop("raw")
        body: dict[str, Any] = {"verdict": ns["verdict"], "not_scored": ns}
    else:
        sc = score(out, frozen, repo, sky)
        raw = sc.pop("raw")
        body = {"verdict": "scored", **sc}
    record, rerun = decide(raw, external)
    beside: dict[str, Any] = {
        "g4": {"label": LABEL, "decides": "nothing", "docs15": DOCS15["g4"], "sentence": frozen.g4_sentence,
               "framing": frozen.c4_framing, "amended_passes": frozen.g4_pass,
               "original_passes": frozen.g4_original_pass},
        "h4_vs_e5_cal": {"label": LABEL, "decides": "nothing", "docs15": DOCS15["h4_vs_e5_cal"],
                         "lambda_dropped": frozen.lambda_dropped, "h4_outcome": record["H4"].outcome,
                         "reading": fz.h4_vs_e5_cal(frozen.lambda_dropped, record["H4"].outcome)},
    }  # fmt: skip
    rerun_rec = None
    if rerun is not None and external is not None:
        rerun_rec = {"label": LABEL, "decides": "nothing", "docs15": DOCS15["rerun"], "date": external["date"],
                     "test_label": external["label"], "external": {k: external[k] for k in ("path", "sha256")},
                     "decisions": _decisions(rerun), "holm": holm_record(rerun)}  # fmt: skip
    return {"label": LABEL, "study": STUDY, **body, "decisions": _decisions(record), "holm": holm_record(record),
            "beside": beside, "rerun": rerun_rec,
            "provenance": provenance(repo, freeze, frozen, analysis, code, external, out)}  # fmt: skip


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s45_setb_score", description="s45, set B's scorer")
    ap.add_argument("--run-dir", type=Path, default=None, help="set B's run (default: results/E4/<the committed set B "
                    "spec's run id>)")  # fmt: skip
    args = ap.parse_args(argv)
    repo = REPO
    guard.require_frozen(repo)  # before any path is named, the run's among them
    run_dir = args.run_dir or results_root() / sr.SETB_EXPERIMENT / sr.setb_run_id(repo)
    return _common.save(STUDY, analyse(run_dir, repo=repo))


if __name__ == "__main__":
    main()
