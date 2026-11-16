"""Set B's frozen inputs and its five data-dependent branches.

`read_frozen(freeze, repo)` runs after `review._setb_guard.require_frozen`, before any set B run file is opened. It
reads the tree, never git, so its pins hold in the public snapshot too: the frozen registry/preregistration.yaml (with
the freeze record's `note_sha256`), registry/heldout-manifest.yaml (at its `manifest_sha256`) and E4-cal's four JSONs,
each at the SHA-256 `at_freeze.e4_cal_results` records, never through a symlink or outside the repository. Each JSON
must be E4-cal's run and scored, s40's, s41's and s43's at their analysis commit on a clean tree; s43 and s44 must have
read the pinned s40 JSON, and s43's configuration be s40's.

It returns `Frozen`, five branches each chosen by a frozen value (the code's labels): D2, the IW configuration, s40's
`selection.chosen` or s40.DEFAULT when s40 fell back (`iw_real`: amp off); D15, the K check, s43's reading joined with
set B's own by `k_branch`; D17, Lambda dropped by s41's rule, for H4 (`h4_vs_e5_cal`); D24, both G4 verdicts, recomputed
from s40's upper table (`g4_pair`), held to s40's, and setting C4's framing; D25, the classes, controls and families the
frozen manifest still holds, any other `D25_REASON`. A missing key, an unknown value, a file off its pin, or two inputs
that disagree raise `FrozenRefused`; nothing defaults. `Frozen.pinned` holds the four parsed JSONs, read-only.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, NoReturn, cast, get_args

import yaml

from gnssaudit.experiments import e4
from gnssaudit.uq.iw import IWConfig
from review import _e4_models as em
from review import s40_e4_cal as s40
from review import s41_e5_cal as s41
from review import s43_e4_beside as s43
from review import s44_e4_attribution as s44
from review._setb_guard import MANIFEST_FILE, Freeze, FreezeRefused, _sha256

PREREG = e4.PREREGISTRATION_FILE
E4_CAL_RESULTS = {name: f"review/results/{mod.STUDY}.json" for name, mod in
                  (("s40", s40), ("s41", s41), ("s43", s43), ("s44", s44))}  # fmt: skip
CHOSEN_KEYS = frozenset(em.config_json(s40.DEFAULT))  # selection.chosen's keys (em.config_json)
KReading = Literal["pass", "fail", "not computed"]
K_READINGS: tuple[str, ...] = get_args(KReading)
H4_OUTCOMES = ("supported", "falsified", "inconclusive", "not tested")  # review._setb_decide's outcomes
EXPLORATORY_WITHOUT_K = ("H3.1 variance arm", "H3.3")  # exploratory when set B's K check does not pass
SETB_CLASSES = {**s40.CLASS_FAMILIES, "pulsed_noise": ("pulsed", ("pulsed_noise",)),
                "pulsed_cw": ("pulsed", ("pulsed_cw",))}  # each pulsed family its own class  # fmt: skip
SETB_CONTROLS = dict(s40.CONTROL_FAMILIES)  # the chirp and the 0.1 Hz cell, reported beside
D25_REASON = "not assessed: removed before the freeze (D25)"
BLIND_CELL = "slow_cw_0p1"
BLIND_SOURCE = "s43 oracle.controls.slow_cw_0p1"
FRAMING = {True: "as written", False: "reframed as an identifiability finding"}  # C4's framing
CITATION = {True: "none beyond C4 as written (docs/15 section 2.5)",
            False: "P5 and P7 as docs/14 states them at the freeze, with the blind cell's measured phi / phi_pred "
                   f"({BLIND_SOURCE})"}  # fmt: skip
_NONFINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}  # review._common._jsonable writes str(x)
NEEDS_VERDICT = {"s40": True, "s41": False, "s43": True, "s44": True}  # s41 writes a verdict only when not scored
ANALYSIS_KEYS = {"s40": ("provenance.code.head", "provenance.code.dirty", []),
                 "s43": ("provenance.code.head", "provenance.code.dirty", []),
                 "s41": ("meta.provenance.analysis.commit", "meta.provenance.analysis.dirty", False)}  # fmt: skip


class FrozenRefused(FreezeRefused):
    """A frozen input is missing, does not match its pin, or holds a value no branch names."""


@dataclass(frozen=True)
class KBranch:
    """D15 on set B: E4-cal's reading joined with set B's own K check."""

    k11_beside: bool  # E4-cal's check failed or was not computed: the K = 11 reading beside on set B
    oracle_exploratory: bool  # set B's own check did not pass
    exploratory: tuple[str, ...]  # the components that become exploratory: EXPLORATORY_WITHOUT_K, or none
    reason: str


@dataclass(frozen=True)
class Frozen:
    """What set B reads from the freeze: the five branches' values and the files they came from (path -> SHA-256)."""

    iw: IWConfig  # D2
    iw_source: str
    iw_real: IWConfig  # D2: amp off on real channels, which keep no code error
    k_check_cal: KReading  # D15
    k_label: str
    lambda_dropped: bool  # D17
    lambda_reason: str
    e5_mean: float | None
    c4_keeps_lambda: bool
    g4_pass: bool  # D24: the amended rule, which decides
    g4_original_pass: bool  # the original rule, reported beside
    g4_assessed: Mapping[str, bool]
    g4_sentence: str
    c4_framing: str
    c4_citation: str
    blind_cell: Mapping[str, Any]
    classes: tuple[str, ...]  # D25: set B's classes in the frozen manifest, in the pre-registration's order
    controls: tuple[str, ...]
    families: Mapping[str, tuple[str, ...]]  # each class and control present -> its families present
    absent: Mapping[str, str]  # each class or control removed -> D25_REASON
    absent_families: Mapping[str, str]  # each family of a class or control removed -> D25_REASON
    inputs: Mapping[str, str]  # every file read -> its SHA-256
    pinned: Mapping[str, Mapping[str, Any]]  # s40, s41, s43, s44 -> its parsed JSON, read-only


def _refuse(msg: str) -> NoReturn:
    raise FrozenRefused(msg)


def _at(doc: Any, keys: str, where: str) -> Any:
    cur = doc
    for k in keys.split("."):
        if not isinstance(cur, Mapping) or k not in cur:
            _refuse(f"{where}: no key {keys}")
        cur = cur[k]
    return cur


def _bool(v: Any, what: str) -> bool:
    if not isinstance(v, bool):
        _refuse(f"{what} is {v!r}, not a bool")
    return v


def _verbatim(a: Any, b: Any) -> bool:
    """The same value: bools as bools, numbers as numbers (int or float), strings, null, and the same structure."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(_verbatim(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_verbatim(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def _read(repo: Path, rel: str) -> bytes:
    path = repo / rel
    if path.is_symlink() or not path.resolve().is_relative_to(repo.resolve()):
        _refuse(f"{rel} is a symlink or resolves outside {repo}: the reader opens no path outside the repository")
    try:
        return path.read_bytes()
    except OSError as exc:
        _refuse(f"{rel} cannot be read from the tree: {exc}")


def _json(raw: bytes, rel: str) -> dict[str, Any]:
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        _refuse(f"{rel} is not valid JSON: {exc}")
    if not isinstance(doc, dict):
        _refuse(f"{rel} is not a JSON object")
    return doc


# ------------------------------------------------------------------------------------------------ the pins
def _pins(at: Mapping[str, Any]) -> dict[str, str]:
    """at_freeze.e4_cal_results, schema-checked: exactly s40, s41, s43 and s44, each {path, sha256} at its writer's
    path. Returns name -> SHA-256."""
    where = f"{PREREG}: at_freeze.e4_cal_results"
    pins = at.get("e4_cal_results")
    if not isinstance(pins, Mapping):
        _refuse(f"{where} is absent or not a mapping (the freeze enters it)")
    names = sorted(str(n) for n in pins)
    if names != sorted(E4_CAL_RESULTS):
        _refuse(f"{where} holds {names}, not exactly {sorted(E4_CAL_RESULTS)}")
    out = {}
    for name, rel in E4_CAL_RESULTS.items():
        e = pins[name]
        if not isinstance(e, Mapping) or sorted(str(k) for k in e) != ["path", "sha256"]:
            keys = sorted(str(k) for k in e) if isinstance(e, Mapping) else e
            _refuse(f"{where}.{name}: {keys!r}, not exactly path and sha256")
        if e["path"] != rel:
            _refuse(f"{where}.{name}.path is {e['path']!r}, not {rel!r}, where {name} writes its JSON")
        if not (isinstance(e["sha256"], str) and re.fullmatch("[0-9a-f]{64}", e["sha256"])):
            _refuse(f"{where}.{name}.sha256 is {e['sha256']!r}, not 64 lowercase hex digits")
        out[name] = e["sha256"]
    return out


def _pinned(repo: Path, name: str, want: str) -> tuple[dict[str, Any], str]:
    """E4-cal's JSON `name` from the tree, refused unless its bytes hash to the pin. Returns it and its SHA-256."""
    rel = E4_CAL_RESULTS[name]
    raw = _read(repo, rel)
    got = _sha256(raw)
    if got != want:
        _refuse(f"{rel}: its SHA-256 {got} is not at_freeze.e4_cal_results.{name}.sha256 {want}")
    return _json(raw, rel), got


def _scored(doc: Mapping[str, Any], rel: str, *, needs_verdict: bool = True) -> None:
    """s40, s43 and s44 write verdict "scored" or "not scored: <gates>"; s41 writes a verdict only when not scored."""
    if "verdict" not in doc and not needs_verdict:
        return
    v = _at(doc, "verdict", rel)
    if isinstance(v, str) and v.startswith("not scored"):
        _refuse(f"{rel}: verdict {v!r}: E4-cal's gates failed, so nothing was frozen")
    if v != "scored" or not needs_verdict:
        _refuse(f"{rel}: verdict {v!r} is not one its writer gives")


def _all_scored(docs: Mapping[str, Mapping[str, Any]]) -> None:
    for name, rel in E4_CAL_RESULTS.items():
        _scored(docs[name], rel, needs_verdict=NEEDS_VERDICT[name])


def _run(doc: Mapping[str, Any], keys: str, rel: str, freeze: Freeze) -> None:
    p = _at(doc, keys, rel)
    if not isinstance(p, Mapping):
        _refuse(f"{rel}: {keys} is {p!r}, not a mapping")
    got = f"{p.get('experiment')}/{p.get('run_id')}"
    if got != freeze.e4_cal_run_id:
        _refuse(f"{rel}: {keys} names run {got}, not E4-cal's {freeze.e4_cal_run_id} (registry/d20.yaml)")


def _analysis_commit(doc: Mapping[str, Any], name: str, rel: str, freeze: Freeze) -> None:
    head_key, dirty_key, clean = ANALYSIS_KEYS[name]
    head = _at(doc, head_key, rel)
    want = freeze.e4_cal_analysis_commit.get(name)  # each study's own
    if head != want:
        _refuse(f"{rel}: {head_key} {head!r} is not registry/d20.yaml's e4_cal_analysis_commit.{name} {want}: each "
                f"study runs at its own recorded commit")  # fmt: skip
    dirty = _at(doc, dirty_key, rel)
    if not _verbatim(dirty, clean):
        _refuse(f"{rel}: {dirty_key} is {dirty!r}, not {clean!r}: {name} ran with uncommitted changes")  # fmt: skip


# ------------------------------------------------------------------------------------------------ D2
def _iw(s40_doc: Mapping[str, Any], rel: str, at: Mapping[str, Any]) -> tuple[IWConfig, str]:
    chosen = _at(s40_doc, "selection.chosen", rel)
    fallback = _at(s40_doc, "selection.fallback", rel)
    if not isinstance(chosen, Mapping) or set(chosen) != CHOSEN_KEYS:
        keys = sorted(chosen) if isinstance(chosen, Mapping) else chosen
        _refuse(f"{rel}: selection.chosen holds {keys!r}, not em.config_json's keys {sorted(CHOSEN_KEYS)}")
    try:
        cfg = em.config_from_json(chosen)
        s40.config_simplicity(cfg)
    except (ValueError, TypeError) as exc:
        _refuse(f"{rel}: selection.chosen is no configuration of s40's design grid: {exc}")
    if not _verbatim(em.config_json(cfg), chosen):
        _refuse(f"{rel}: selection.chosen {dict(chosen)} does not read back as itself ({em.config_json(cfg)})")
    if not _verbatim(at.get("iw_defaults"), chosen):
        _refuse(f"{PREREG}: at_freeze.iw_defaults {at.get('iw_defaults')!r} is not s40's selection.chosen "
                f"{dict(chosen)} verbatim")  # fmt: skip
    if fallback is None:
        return cfg, "s40 selection.chosen (R-P3-3's design study)"
    if not (isinstance(fallback, str) and fallback):
        _refuse(f"{rel}: selection.fallback {fallback!r} is neither null nor s40's reason")
    if cfg != s40.DEFAULT:
        _refuse(f"{rel}: selection.fallback is set but selection.chosen is {em.config_key(cfg)}, not s40.DEFAULT "
                f"({em.config_key(s40.DEFAULT)})")  # fmt: skip
    return s40.DEFAULT, f"s40.DEFAULT, R-P3-3's fallback: {fallback}"


# ------------------------------------------------------------------------------------------------ D15
def _k_check(s43_doc: Mapping[str, Any], rel: str) -> tuple[KReading, str]:
    reading = _at(s43_doc, "k_check.reading", rel)
    if not (isinstance(reading, str) and reading in K_READINGS):
        _refuse(f"{rel}: k_check.reading {reading!r} is none of {K_READINGS}")
    label = _at(s43_doc, "k_check.k_label", rel)
    computed = _bool(_at(s43_doc, "k_check.computed", rel), f"{rel}: k_check.computed")
    if computed != (reading != "not computed"):
        _refuse(f"{rel}: k_check.computed is {computed} with the reading {reading!r}")
    if reading == "pass":
        ok = label == ""
    elif reading == "fail":
        ok = label in (s43.K_LABELS["fail"], s43.K_LABELS["acf"])
    else:
        reason = _at(s43_doc, "k_check.reason", rel)
        ok = isinstance(reason, str) and label == s43.k_not_computed_label(reason)
    if not (isinstance(label, str) and ok):
        _refuse(f"{rel}: k_check.k_label {label!r} is not the label s43 gives the reading {reading!r}")
    return cast(KReading, reading), label


def k_branch(k_check_cal: str, k_check_b: str, reason_b: str | None = None) -> KBranch:
    """D15 on set B: E4-cal's reading (`Frozen.k_check_cal`) and set B's own K check, each "pass", "fail" or "not
    computed"; anything else refuses. Set B's check not computed reads as a failure, and its reason `reason_b` (one of
    s43's `k_not_computed` reasons) is reported: it is required then and refused otherwise."""
    for name, v in (("E4-cal's K check (s43 k_check.reading)", k_check_cal), ("set B's own K check", k_check_b)):
        if not (isinstance(v, str) and v in K_READINGS):
            _refuse(f"{name}: {v!r} is none of {K_READINGS}")
    if (k_check_b == "not computed") != (reason_b is not None):
        _refuse(f"set B's own K check is {k_check_b!r} with the reason {reason_b!r}: a reason is given "
                f"exactly when it is not computed")  # fmt: skip
    if reason_b is not None and not (isinstance(reason_b, str) and reason_b):
        _refuse(f"set B's own K check: the reason {reason_b!r} is not a non-empty string")
    k11 = k_check_cal != "pass"
    expl = k_check_b != "pass"
    items = "items 17 and 24" if k_check_b == "not computed" else "item 17"
    reason = (f"E4-cal's K check: {k_check_cal}" + ("; the K = 11 reading is reported beside on set B" if k11 else "")
              + f". Set B's own K check: {k_check_b}" + (f" ({reason_b})" if reason_b is not None else "")
              + ("; H3.1's variance arm and H3.3 are exploratory (docs/15 section 12): they are not assessed, H3.3 is "
                 f"not tested and H3 cannot be supported (section 4.5 {items})" if expl else ""))  # fmt: skip
    return KBranch(k11_beside=k11, oracle_exploratory=expl, exploratory=EXPLORATORY_WITHOUT_K if expl else (),
                   reason=reason)  # fmt: skip


# ------------------------------------------------------------------------------------------------ D17
def _lambda(s41_doc: Mapping[str, Any], rel: str) -> tuple[bool, str, float | None]:
    value = _at(s41_doc, "endpoint.mean.value", rel)
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
    ):
        _refuse(f"{rel}: endpoint.mean.value {value!r} is neither null nor a finite number")
    dropped = _bool(_at(s41_doc, "endpoint.drop_rule.dropped", rel), f"{rel}: endpoint.drop_rule.dropped")
    reason = _at(s41_doc, "endpoint.drop_rule.reason", rel)
    if not isinstance(reason, str):
        _refuse(f"{rel}: endpoint.drop_rule.reason {reason!r} is not a string")
    mean = None if value is None else float(value)
    if dropped != s41.lambda_dropped(mean):
        _refuse(f"{rel}: endpoint.drop_rule.dropped is {dropped} but the mean {mean} gives {not dropped} under the "
                f"drop rule (dropped if the mean is missing or below {s41.DROP_BELOW})")  # fmt: skip
    return dropped, reason, mean


def h4_vs_e5_cal(lambda_dropped: bool, outcome: str) -> str:
    """D17: set B's H4 outcome read against E5-cal's drop rule (beside; H4 is tested either way)."""
    if not isinstance(lambda_dropped, bool):
        _refuse(f"lambda_dropped {lambda_dropped!r} is not a bool")
    if outcome not in H4_OUTCOMES:
        _refuse(f"H4's outcome {outcome!r} is none of {H4_OUTCOMES}")
    if not lambda_dropped:
        return "tested as frozen: E5-cal kept Lambda, and C4 keeps it (D17)"
    if outcome == "falsified":
        return "replication: H4 falsified on set B replicates E5-cal's drop of Lambda from the method claims (D17)"
    if outcome == "supported":
        return "reversal: H4 supported on set B reverses E5-cal's drop of Lambda from the method claims (D17)"
    return f"neither a replication nor a reversal of E5-cal's drop of Lambda: H4 is {outcome} on set B (D17)"


# ------------------------------------------------------------------------------------------------ D24
def _upper(v: Any, where: str) -> float | None:
    if v is None:
        return None
    if isinstance(v, int | float) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str) and v in _NONFINITE:
        return _NONFINITE[v]
    _refuse(f"{where}: {v!r} is not an interval end as s40 writes one (a number, null, or 'nan', 'inf', '-inf')")


def _upper_table(raw: Any, where: str) -> dict[str, dict[str, float | None]]:
    if not isinstance(raw, Mapping):
        _refuse(f"{where} is not a mapping")
    unknown = sorted(str(c) for c in raw if c not in s40.CLASSES)
    if unknown:
        _refuse(f"{where}: classes {unknown} are not G4's {s40.CLASSES}")
    out: dict[str, dict[str, float | None]] = {}
    for c, row in raw.items():
        if not isinstance(row, Mapping) or set(row) != set(s40.BASELINES):
            got = sorted(str(b) for b in row) if isinstance(row, Mapping) else row
            _refuse(f"{where}.{c}: baselines {got!r}, not s40's {s40.BASELINES}")
        out[str(c)] = {b: _upper(row[b], f"{where}.{c}.{b}") for b in s40.BASELINES}
    return out


def g4_pair(upper_table: Mapping[str, Any]) -> tuple[bool, bool]:
    """(the original G4 rule's verdict, the amended rule's) by s40.g4_verdicts from s40's JSON
    `g4.verdicts.upper_table.classes`, its non-finite ends as `_common._jsonable` writes them."""
    return s40.g4_verdicts(_upper_table(upper_table, "g4.verdicts.upper_table.classes"))


def g4_sentence(amended: bool, original: bool) -> str:
    """Both verdicts in one sentence at equal prominence, the deciding rule stated as chosen after a forecast showed
    it would pass, with the label both carry (s40.RULE_LABEL) after a colon."""
    w = {True: "passes", False: "fails"}
    return (f"G4 {w[amended]} under R-P3-4 as amended, the rule that decides, and {w[original]} under the original "
            f"R-P3-4, reported beside; the amended rule was chosen after a simulated forecast showed it would pass: "
            f"{s40.RULE_LABEL}.")  # fmt: skip


def _g4_entry(s40_doc: Mapping[str, Any], rel: str) -> dict[str, Any]:
    """at_freeze.g4 (at_freeze_entries' schema): s40's g4 verdicts and assessment, as s40 recorded them."""
    rec_am = _bool(_at(s40_doc, "g4.verdicts.amended.passes", rel), f"{rel}: g4.verdicts.amended.passes")
    rec_or = _bool(_at(s40_doc, "g4.verdicts.original.passes", rel), f"{rel}: g4.verdicts.original.passes")
    assessment = _at(s40_doc, "g4.assessment", rel)
    if not isinstance(assessment, Mapping) or set(assessment) != set(s40.CLASSES):
        _refuse(f"{rel}: g4.assessment does not hold exactly G4's classes {s40.CLASSES}")
    return {"verdicts": {"g4": _at(s40_doc, "g4.verdicts.g4", rel),
                         "consequence": _at(s40_doc, "g4.verdicts.consequence", rel),
                         "amended": {"passes": rec_am}, "original": {"passes": rec_or}},
            "assessment": {c: {"assessed": _bool(_at(assessment, f"{c}.assessed", rel),
                                                 f"{rel}: g4.assessment.{c}.assessed")}
                           for c in s40.CLASSES}}  # fmt: skip


def _g4(s40_doc: Mapping[str, Any], rel: str, at: Mapping[str, Any]) -> tuple[bool, bool, dict[str, bool]]:
    upper = _upper_table(
        _at(s40_doc, "g4.verdicts.upper_table.classes", rel), f"{rel}: g4.verdicts.upper_table.classes"
    )
    original, amended = s40.g4_verdicts(upper)
    want = s40.verdicts(upper, {})
    entry = _g4_entry(s40_doc, rel)
    v = entry["verdicts"]
    rec_g4, rec_cons, rec_am, rec_or = v["g4"], v["consequence"], v["amended"]["passes"], v["original"]["passes"]
    if (rec_am, rec_or) != (amended, original):
        _refuse(f"{rel}: g4.verdicts give amended {rec_am} and original {rec_or}, but g4_verdicts on "
                f"g4.verdicts.upper_table.classes gives amended {amended} and original {original} "
                f"(s40.g4_verdicts)")  # fmt: skip
    if (rec_g4, rec_cons) != (want["g4"], want["consequence"]):
        _refuse(f"{rel}: g4.verdicts.g4 {rec_g4!r} with consequence {rec_cons!r} is not the amended rule's "
                f"({want['g4']!r}, {want['consequence']!r})")  # fmt: skip
    assessed = {c: a["assessed"] for c, a in entry["assessment"].items()}
    if {c for c, a in assessed.items() if a} != set(upper):
        _refuse(f"{rel}: g4.assessment's assessed classes {sorted(c for c, a in assessed.items() if a)} are not "
                f"g4.verdicts.upper_table.classes {sorted(upper)}")  # fmt: skip
    if not _verbatim(at.get("g4"), entry):
        _refuse(f"{PREREG}: at_freeze.g4 {at.get('g4')!r} is not s40's g4 entry, {entry}")  # fmt: skip
    return amended, original, assessed


def _number_or_none(v: Any, what: str) -> float | None:
    if v is None:
        return None
    if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v):
        return float(v)
    _refuse(f"{what} is {v!r}, neither null nor a finite number (s43's _f)")


def _blind_cell(s43_doc: Mapping[str, Any], rel: str) -> dict[str, Any]:
    """The 0.1 Hz cell's measured phi and phi / phi_pred (s43 oracle.controls.slow_cw_0p1), or why it is absent."""
    controls = _at(s43_doc, "oracle.controls", rel)
    absent = _at(s43_doc, "oracle.controls_absent", rel)
    if not (isinstance(controls, Mapping) and isinstance(absent, Mapping)):
        _refuse(f"{rel}: oracle.controls and oracle.controls_absent must be mappings")
    if BLIND_CELL in controls:
        rec = controls[BLIND_CELL]
        where = f"{rel}: oracle.controls.{BLIND_CELL}"
        computed = _bool(_at(rec, "computed", where), f"{where}.computed")
        phi = _number_or_none(_at(rec, "phi", where), f"{where}.phi") if computed else None
        ratio = (
            _number_or_none(_at(rec, "phi_over_phi_pred", where), f"{where}.phi_over_phi_pred") if computed else None
        )
        return {"source": BLIND_SOURCE, "computed": computed, "phi": phi, "phi_over_phi_pred": ratio, "absent": None}
    if BLIND_CELL in absent and isinstance(absent[BLIND_CELL], str):
        return {"source": BLIND_SOURCE, "computed": False, "phi": None, "phi_over_phi_pred": None,
                "absent": absent[BLIND_CELL]}  # fmt: skip
    _refuse(f"{rel}: oracle holds {BLIND_CELL} neither under controls nor, with a reason, under controls_absent")


# ------------------------------------------------------------------------------------------------ D25
def setb_classes(
    manifest: Mapping[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]], dict[str, str], dict[str, str]]:
    """(classes, controls, families present per class and control, removed classes and controls -> D25_REASON,
    removed families -> D25_REASON) from the frozen manifest's spec.blocks."""
    blocks = _at(manifest, "spec.blocks", MANIFEST_FILE)
    if not isinstance(blocks, Mapping):
        _refuse(f"{MANIFEST_FILE}: spec.blocks is not a mapping")
    named: dict[str, set[str]] = {}
    for block, fams in (*SETB_CLASSES.values(), *SETB_CONTROLS.values()):
        named.setdefault(block, set()).update(fams)
    present: dict[str, set[str]] = {}
    for block, fams in named.items():
        if block not in blocks:
            present[block] = set()
            continue
        b = blocks[block]
        cells = b.get("cells") if isinstance(b, Mapping) else None
        if not isinstance(cells, Mapping):
            _refuse(f"{MANIFEST_FILE}: spec.blocks.{block} holds no cells mapping")
        mode = str(b.get("mode", "A"))
        if mode != "A":
            _refuse(f"{MANIFEST_FILE}: spec.blocks.{block} is mode {mode}; set B's classes read mode A")
        unknown = sorted(str(f) for f in cells if f not in fams)
        if unknown:
            _refuse(f"{MANIFEST_FILE}: spec.blocks.{block} holds {unknown}, which no class or control "
                    f"of set B names")  # fmt: skip
        present[block] = {str(f) for f, levels in cells.items() if levels != []}  # null: e4's one cell, no level
    classes: list[str] = []
    controls: list[str] = []
    families: dict[str, tuple[str, ...]] = {}
    absent: dict[str, str] = {}
    absent_families: dict[str, str] = {}
    for table, out in ((SETB_CLASSES, classes), (SETB_CONTROLS, controls)):
        for name, (block, fams) in table.items():
            here = tuple(f for f in fams if f in present[block])
            absent_families.update({f: D25_REASON for f in fams if f not in here})
            if here:
                out.append(name)
                families[name] = here
            else:
                absent[name] = D25_REASON
    return tuple(classes), tuple(controls), families, absent, absent_families


# ------------------------------------------------------------------------------------------------ the reader
def _preregistration(repo: Path, freeze: Freeze) -> tuple[dict[str, Any], str]:
    raw = _read(repo, PREREG)
    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        _refuse(f"{PREREG} is not valid YAML: {exc}")
    if not isinstance(doc, dict):
        _refuse(f"{PREREG} is not a mapping")
    if doc.get("status") != "frozen":
        _refuse(f"{PREREG} says status: {doc.get('status')!r}, not frozen")
    at = doc.get("at_freeze")
    if not isinstance(at, dict):
        _refuse(f"{PREREG}: at_freeze is not a mapping")
    if at.get("note_sha256") != freeze.note_sha256:
        _refuse(f"{PREREG}: at_freeze.note_sha256 is not registry/d20.yaml's note_sha256 {freeze.note_sha256}: not "
                f"the preregistration require_frozen verified")  # fmt: skip
    return at, _sha256(raw)


def _manifest(repo: Path, freeze: Freeze) -> tuple[dict[str, Any], str]:
    raw = _read(repo, MANIFEST_FILE)
    got = _sha256(raw)
    if got != freeze.manifest_sha256:
        _refuse(f"{MANIFEST_FILE}: its SHA-256 {got} is not registry/d20.yaml's manifest_sha256 "
                f"{freeze.manifest_sha256}")  # fmt: skip
    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        _refuse(f"{MANIFEST_FILE} is not valid YAML: {exc}")
    if not isinstance(doc, dict):
        _refuse(f"{MANIFEST_FILE} is not a mapping")
    return doc, got


def at_freeze_entries(repo: Path) -> dict[str, Any]:
    """The three at_freeze entries the freeze writes into registry/preregistration.yaml, from E4-cal's JSONs at `repo`:

        e4_cal_results: {s40|s41|s43|s44: {path: <E4_CAL_RESULTS[name]>, sha256: <64 lowercase hex>}}
        iw_defaults:    s40's selection.chosen, verbatim (as `_verbatim` compares it)
        g4:             {verdicts: {g4, consequence, amended: {passes}, original: {passes}},
                         assessment: {noise|cw|swept_cw|slow: {assessed}}}

    This docstring is the entries' only schema. A JSON not scored refuses; `read_frozen` on the freeze candidate
    checks the rest."""
    raw = {name: _read(repo, rel) for name, rel in E4_CAL_RESULTS.items()}
    docs = {name: _json(b, E4_CAL_RESULTS[name]) for name, b in raw.items()}
    _all_scored(docs)
    rel = E4_CAL_RESULTS["s40"]
    return {"e4_cal_results": {name: {"path": E4_CAL_RESULTS[name], "sha256": _sha256(b)} for name, b in raw.items()},
            "iw_defaults": _at(docs["s40"], "selection.chosen", rel), "g4": _g4_entry(docs["s40"], rel)}  # fmt: skip


def read_frozen(freeze: Freeze, repo: Path) -> Frozen:
    """Set B's frozen inputs from the tree at `repo` (module docstring), after `require_frozen(repo)` returned
    `freeze`. Raises `FrozenRefused` on the first failed condition."""
    at, prereg_sha = _preregistration(repo, freeze)
    manifest, manifest_sha = _manifest(repo, freeze)
    pins = _pins(at)
    docs: dict[str, dict[str, Any]] = {}
    inputs: dict[str, str] = {}
    for name, rel in E4_CAL_RESULTS.items():
        docs[name], inputs[rel] = _pinned(repo, name, pins[name])
    inputs[PREREG], inputs[MANIFEST_FILE] = prereg_sha, manifest_sha
    rel = E4_CAL_RESULTS
    _all_scored(docs)
    for name in ("s40", "s43", "s44"):
        _run(docs[name], "provenance", rel[name], freeze)
    _run(docs["s41"], "meta.provenance", rel["s41"], freeze)
    for name in ANALYSIS_KEYS:
        _analysis_commit(docs[name], name, rel[name], freeze)
    for name in ("s43", "s44"):
        if _at(docs[name], "provenance.s40_json.sha256", rel[name]) != pins["s40"]:
            _refuse(f"{rel[name]}: provenance.s40_json.sha256 is not the pinned s40 JSON's: {name} read another s40 "
                    f"JSON")  # fmt: skip
    iw, iw_source = _iw(docs["s40"], rel["s40"], at)
    if not _verbatim(_at(docs["s43"], "configuration", rel["s43"]), _at(docs["s40"], "selection.chosen", rel["s40"])):
        _refuse(f"{rel['s43']}: configuration is not s40's selection.chosen")
    k_reading, k_label = _k_check(docs["s43"], rel["s43"])
    dropped, lambda_reason, e5_mean = _lambda(docs["s41"], rel["s41"])
    amended, original, assessed = _g4(docs["s40"], rel["s40"], at)
    blind = _blind_cell(docs["s43"], rel["s43"])
    classes, controls, families, absent, absent_families = setb_classes(manifest)
    return Frozen(
        iw=iw, iw_source=iw_source, iw_real=replace(iw, amp="off"), k_check_cal=k_reading, k_label=k_label,
        lambda_dropped=dropped, lambda_reason=lambda_reason, e5_mean=e5_mean, c4_keeps_lambda=not dropped,
        g4_pass=amended, g4_original_pass=original, g4_assessed=MappingProxyType(assessed),
        g4_sentence=g4_sentence(amended, original), c4_framing=FRAMING[amended], c4_citation=CITATION[amended],
        blind_cell=MappingProxyType(blind), classes=classes, controls=controls, families=MappingProxyType(families),
        absent=MappingProxyType(absent), absent_families=MappingProxyType(absent_families),
        inputs=MappingProxyType(inputs), pinned=MappingProxyType({n: MappingProxyType(d) for n, d in docs.items()}),
    )  # fmt: skip
