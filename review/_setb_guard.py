"""Set B's freeze guard: the scorer refuses to run before the freeze is recorded.

Set B opens only if both hold (`status: frozen` alone would open it at the freeze commit, before its record exists):
1. `registry/d20.yaml`, the freeze record, is committed at HEAD, unedited since, and holds exactly six keys: `d20_date`
   (an ISO date), `freeze_commit` (the commit that set registry/preregistration.yaml to `status: frozen`),
   `note_sha256` (the pre-registration note's SHA-256 at it), `manifest_sha256` (registry/heldout-manifest.yaml's),
   `e4_cal_run_id` ("E4/" and 12 lowercase hex) and `e4_cal_analysis_commit` (s40, s41 and s43, each to its commit);
2. `registry/preregistration.yaml` is committed at HEAD, unedited, and reads `status: frozen`.

Both are cross-checked with each other and the manifest at HEAD. Where docs/ is present (the development repository) the
history is read too: the freeze commit is the first whose preregistration says frozen, an ancestor of HEAD, and the
preregistration is unedited since; the note and the manifest at it hash as recorded; each analysis commit precedes the
freeze; and docs/6 holds the one matching row. Without docs/ (the public snapshot) only the files are checked, so
nothing there binds the preregistration to the freeze commit's bytes. `require_frozen(repo)`, reading only registry/ and
docs/ through git, returns the `Freeze` it verified or raises `FreezeRefused`."""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

from gnssaudit.experiments import e4

D20_FILE = "registry/d20.yaml"
MANIFEST_FILE = "registry/heldout-manifest.yaml"
DOCS_DIR = "docs"
DOCS15_FILE = "docs/15 Pre-registration H1–H5.md"  # the fallback; the preregistration's `note` key names it
DOCS6_FILE = "docs/6 System Architecture.md"
D20_KEYS = ("d20_date", "freeze_commit", "note_sha256", "manifest_sha256", "e4_cal_run_id", "e4_cal_analysis_commit")
E4_CAL_STUDIES = ("s40", "s41", "s43")  # the freeze record holds each one's analysis commit
_ROW = re.compile(r"^\| D-20 \| (\d{4}-\d{2}-\d{2}) \|", re.M)
_GIT_TIMEOUT_S = 30


class FreezeRefused(RuntimeError):
    """Set B is not open: the freeze record and the frozen preregistration are not both in place, or they disagree."""


@dataclass(frozen=True)
class Freeze:
    d20_date: str
    freeze_commit: str
    d20_commit: str  # the commit that added registry/d20.yaml
    note_sha256: str
    manifest_sha256: str
    e4_cal_run_id: str
    e4_cal_analysis_commit: dict[str, str]  # each of E4_CAL_STUDIES to its commit


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, timeout=_GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FreezeRefused(f"git could not be run in {repo}: {exc}") from exc


def _show(repo: Path, rev: str, rel: str) -> bytes | None:
    r = _git(repo, "show", f"{rev}:{rel}")
    return r.stdout if r.returncode == 0 else None


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _committed(repo: Path, rel: str, why: str) -> bytes:
    """The bytes of `rel` at HEAD, which the working copy must equal: a file only on disk or edited since does not count
    (the rule of `experiments.e4.d20_exists`)."""
    head = _show(repo, "HEAD", rel)
    if head is None:
        raise FreezeRefused(f"{rel} is not committed at HEAD ({why})")
    path = repo / rel
    if not path.is_file() or path.read_bytes() != head:
        raise FreezeRefused(f"{rel}: the working copy differs from HEAD, an uncommitted edit ({why})")
    return head


def _mapping(raw: bytes, rel: str, loader: type[yaml.SafeLoader] = yaml.SafeLoader) -> dict[str, Any]:
    try:
        doc = yaml.load(raw, Loader=loader)
    except yaml.YAMLError as exc:
        raise FreezeRefused(f"{rel} is not valid YAML: {exc}") from exc
    if not isinstance(doc, dict):
        raise FreezeRefused(f"{rel} is not a mapping")
    return doc


def _hex(doc: dict[str, Any], key: str, n: int) -> str:
    v = doc[key]
    if not (isinstance(v, str) and re.fullmatch(f"[0-9a-f]{{{n}}}", v)):
        raise FreezeRefused(f"{D20_FILE}: {key} must be {n} lowercase hex digits, not {v!r}")
    return v


def _day(doc: dict[str, Any]) -> str:
    v = doc["d20_date"]
    if isinstance(v, date) and not isinstance(v, datetime):  # YAML reads an unquoted ISO day as a date
        return v.isoformat()
    if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        try:
            return date.fromisoformat(v).isoformat()
        except ValueError:
            pass
    raise FreezeRefused(f"{D20_FILE}: d20_date must be an ISO date (YYYY-MM-DD), not {v!r}")


def _run_id(doc: dict[str, Any]) -> str:
    v = doc["e4_cal_run_id"]
    if not (isinstance(v, str) and re.fullmatch(r"E4/[0-9a-f]{12}", v)):
        raise FreezeRefused(f"{D20_FILE}: e4_cal_run_id must be 'E4/' and 12 lowercase hex digits, not {v!r}")
    return v


def _analysis_commits(doc: dict[str, Any]) -> dict[str, str]:
    """E4-cal's analysis commits: a mapping of exactly E4_CAL_STUDIES, each to 40 lowercase hex digits (one commit for
    all three is refused)."""
    v = doc["e4_cal_analysis_commit"]
    if not (isinstance(v, dict) and sorted(map(str, v)) == sorted(E4_CAL_STUDIES)):
        raise FreezeRefused(f"{D20_FILE}: e4_cal_analysis_commit must map exactly {', '.join(E4_CAL_STUDIES)}, each to "
                            f"the commit it ran at, not {v!r}")  # fmt: skip
    out: dict[str, str] = {}
    for study in E4_CAL_STUDIES:
        c = v[study]
        if not (isinstance(c, str) and re.fullmatch("[0-9a-f]{40}", c)):
            raise FreezeRefused(
                f"{D20_FILE}: e4_cal_analysis_commit.{study} must be 40 lowercase hex digits, not {c!r}"
            )
        out[study] = c
    return out


def read_d20(repo: Path) -> dict[str, Any]:
    """`registry/d20.yaml` as committed at HEAD, schema-checked: exactly `D20_KEYS`, a valid date and lowercase hex of
    the stated lengths (40 for the commits, 64 for the two SHA-256s), a run id of the form E4/<12 hex>, and the
    analysis commits as `_analysis_commits` reads them. Returns them as strings, the analysis commits as a dict of
    study to commit."""
    doc = _mapping(_committed(repo, D20_FILE, "set B opens only with the freeze record"), D20_FILE, e4.UniqueKeyLoader)
    missing = [k for k in D20_KEYS if k not in doc]
    if missing:
        raise FreezeRefused(f"{D20_FILE}: missing {', '.join(missing)}")
    extra = sorted(str(k) for k in doc if k not in D20_KEYS)
    if extra:
        raise FreezeRefused(f"{D20_FILE}: unknown keys {', '.join(extra)}")
    return {"d20_date": _day(doc), "freeze_commit": _hex(doc, "freeze_commit", 40),
            "note_sha256": _hex(doc, "note_sha256", 64), "manifest_sha256": _hex(doc, "manifest_sha256", 64), "e4_cal_run_id": _run_id(doc),
            "e4_cal_analysis_commit": _analysis_commits(doc)}  # fmt: skip


def _preregistration(repo: Path) -> dict[str, Any]:
    """The preregistration at HEAD, which must read `status: frozen`. The runner's own test
    (`experiments.e4.d20_exists`) must agree; the reasons it cannot give are named here."""
    raw = _committed(repo, e4.PREREGISTRATION_FILE, "set B opens only on a committed status: frozen")
    doc = _mapping(raw, e4.PREREGISTRATION_FILE)
    if doc.get("status") != "frozen":
        raise FreezeRefused(f"{e4.PREREGISTRATION_FILE} says status: {doc.get('status')!r}, not frozen")
    if not e4.d20_exists(repo):  # pragma: no cover - read_d20 passed and the status is frozen: the readings agree
        raise FreezeRefused(f"{e4.PREREGISTRATION_FILE}: the runner's d20_exists does not read it as frozen")
    return doc


def _at_freeze_note(doc: dict[str, Any]) -> str | None:
    at = doc.get("at_freeze")
    v = at.get("note_sha256") if isinstance(at, dict) else None
    return v if isinstance(v, str) else None


def _manifest_cited(doc: dict[str, Any]) -> str | None:
    hm = doc.get("heldout_manifest")
    v = hm.get("sha256") if isinstance(hm, dict) else None
    return v if isinstance(v, str) else None


def _front_status(text: str) -> object:
    parts = text.split("---")
    if len(parts) < 3 or parts[0].strip():
        return None
    try:
        front = yaml.safe_load(parts[1])
    except yaml.YAMLError:
        return None
    return front.get("status") if isinstance(front, dict) else None


def _history(repo: Path, d20: dict[str, Any], prereg: dict[str, Any]) -> None:
    """The checks that need the repository's own history (the private repository, where docs/ is present)."""
    freeze = d20["freeze_commit"]
    if _git(repo, "rev-parse", "--verify", "--quiet", f"{freeze}^{{commit}}").returncode != 0:
        raise FreezeRefused(f"{D20_FILE}: freeze_commit {freeze} is not a commit of this repository")
    if _git(repo, "merge-base", "--is-ancestor", freeze, "HEAD").returncode != 0:
        raise FreezeRefused(f"{D20_FILE}: freeze_commit {freeze} is not an ancestor of HEAD")
    for study, analysis in d20["e4_cal_analysis_commit"].items():
        key = f"e4_cal_analysis_commit.{study}"
        if _git(repo, "rev-parse", "--verify", "--quiet", f"{analysis}^{{commit}}").returncode != 0:
            raise FreezeRefused(f"{D20_FILE}: {key} {analysis} is not a commit of this repository")
        for name, tip in (("HEAD", "HEAD"), ("freeze_commit", freeze)):
            if _git(repo, "merge-base", "--is-ancestor", analysis, tip).returncode != 0:
                raise FreezeRefused(f"{D20_FILE}: {key} {analysis} is not an ancestor of {name} (the analyses precede "
                                    f"the freeze)")  # fmt: skip
    at = _show(repo, freeze, e4.PREREGISTRATION_FILE)
    if at is None or _mapping(at, e4.PREREGISTRATION_FILE).get("status") != "frozen":
        raise FreezeRefused(f"{e4.PREREGISTRATION_FILE} at freeze_commit {freeze} does not say status: frozen")
    if _show(repo, "HEAD", e4.PREREGISTRATION_FILE) != at:
        raise FreezeRefused(f"{e4.PREREGISTRATION_FILE} at HEAD is not its bytes at freeze_commit {freeze}: it was "
                            f"edited since the freeze")  # fmt: skip
    parent = _show(repo, f"{freeze}^", e4.PREREGISTRATION_FILE)
    if parent is not None and _mapping(parent, e4.PREREGISTRATION_FILE).get("status") == "frozen":
        raise FreezeRefused(f"freeze_commit {freeze} is not the commit that set the status to frozen: its first parent "
                            f"already reads frozen")  # fmt: skip
    cited = prereg.get("note")
    note_rel = cited if isinstance(cited, str) else DOCS15_FILE
    note = _show(repo, freeze, note_rel)
    if note is None:
        raise FreezeRefused(f"{note_rel} is absent at freeze_commit {freeze}")
    if _sha256(note) != d20["note_sha256"]:
        raise FreezeRefused(f"{D20_FILE}: note_sha256 is not the SHA-256 of {note_rel} at freeze_commit {freeze} "
                            f"({_sha256(note)})")  # fmt: skip
    status = _front_status(note.decode("utf-8", "replace"))
    if status != "frozen":
        raise FreezeRefused(f"docs/15 ({note_rel}) at the freeze commit still says status: {status}, not frozen")
    manifest = _show(repo, freeze, MANIFEST_FILE)
    if manifest is None or _sha256(manifest) != d20["manifest_sha256"]:
        raise FreezeRefused(f"{D20_FILE}: manifest_sha256 is not the SHA-256 of {MANIFEST_FILE} at freeze_commit")
    _docs6_row(repo, d20)


def _docs6_row(repo: Path, d20: dict[str, Any]) -> None:
    docs6 = _show(repo, "HEAD", DOCS6_FILE)
    if docs6 is None:
        raise FreezeRefused(f"docs/ is present but {DOCS6_FILE} is not committed at HEAD: it must hold D-20's row")
    lines = docs6.decode("utf-8", "replace").splitlines()
    rows = [ln for ln in lines if _ROW.match(ln)]
    if len(rows) != 1:
        raise FreezeRefused(
            f"{DOCS6_FILE} holds {len(rows)} D-20 rows, not one (the placeholder sentence is not a row)"
        )
    (row,) = rows
    dated = _ROW.match(row)
    assert dated is not None
    if dated.group(1) != d20["d20_date"]:
        raise FreezeRefused(f"{DOCS6_FILE}: the D-20 row is dated {dated.group(1)}, not {d20['d20_date']}")
    want = {"freeze commit": d20["freeze_commit"], "manifest SHA-256": d20["manifest_sha256"],
            "note SHA-256": d20["note_sha256"], "E4-cal run id": d20["e4_cal_run_id"],
            **{f"E4-cal analysis commit ({s})": c for s, c in d20["e4_cal_analysis_commit"].items()}}  # fmt: skip
    wrong = [name for name, v in want.items() if v not in row]
    if wrong:
        raise FreezeRefused(f"{DOCS6_FILE}: the D-20 row does not carry {', '.join(wrong)} as {D20_FILE} states")


def require_frozen(repo: Path) -> Freeze:
    """Return the verified freeze, or raise `FreezeRefused`. Call it before any set B run file is opened."""
    d20 = read_d20(repo)
    prereg = _preregistration(repo)
    manifest = _committed(repo, MANIFEST_FILE, "the manifest registry/d20.yaml hashes")
    if _sha256(manifest) != d20["manifest_sha256"]:
        raise FreezeRefused(f"{D20_FILE}: manifest_sha256 is not the SHA-256 of {MANIFEST_FILE} ({_sha256(manifest)})")
    if _manifest_cited(prereg) != d20["manifest_sha256"]:
        raise FreezeRefused(f"{e4.PREREGISTRATION_FILE}: heldout_manifest.sha256 is not {D20_FILE}'s manifest_sha256")
    if _at_freeze_note(prereg) != d20["note_sha256"]:
        raise FreezeRefused(f"{D20_FILE}: note_sha256 is not {e4.PREREGISTRATION_FILE}'s at_freeze.note_sha256")
    if (repo / DOCS_DIR).is_dir():
        _history(repo, d20, prereg)
    added = _git(repo, "log", "--diff-filter=A", "--reverse", "--format=%H", "--", D20_FILE).stdout.split()
    if not added:
        raise FreezeRefused(f"{D20_FILE}: no commit of HEAD's history adds it")
    return Freeze(d20_date=d20["d20_date"], freeze_commit=d20["freeze_commit"], d20_commit=added[0].decode(),
                  note_sha256=d20["note_sha256"], manifest_sha256=d20["manifest_sha256"],
                  e4_cal_run_id=d20["e4_cal_run_id"],
                  e4_cal_analysis_commit=dict(d20["e4_cal_analysis_commit"]))  # fmt: skip
