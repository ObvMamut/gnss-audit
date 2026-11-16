"""Set B's components, its Holm family of seven and the four outcomes.

A Component is one comparison a hypothesis reads (a class, baseline, model, arm, property or comparator): its p, whether
its own rule holds, and whether it falsifies. holds None is "not assessed": the component enters neither the rule nor
the p of a rule read over every assessed class or family (`every_assessed`; with none assessed, (False, False, 1.0)),
and never falsifies. A component needed whatever happens (H3's four properties, H5a's comparators, H1b's two arms:
`every_needed`, `all_of`) is never None: one not tested holds False at p = 1, since left out it would let the others
support a hypothesis that cannot be supported. `any_of` (Bonferroni) and `arms_holm` read H1a's models and arms.

`decide_family` applies Holm (eval.multiplicity.holm) to FAMILY, {H1a, H1a′, H1b, H2, H3, H4, H5a}, at familywise
alpha = 0.05, m = 7 whatever is tested, an untested one entering at p = 1. Outcomes: falsified (its criterion holds; not
adjusted), supported (its rule holds and its Holm-adjusted p is at most 0.05), inconclusive otherwise, and not tested.
The record is decide_family(raw), raw holding exactly set B's four (H1b, H3, H4, H5a); a later test of H1a, H1a′ or H2
gives a re-run beside it, decide_family(raw, external), whose every Decision has rerun True. A name outside FAMILY, a p
not finite in [0, 1], a malformed triple, and a triple whose rule holds while it is falsified are refused.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from gnssaudit.eval.multiplicity import holm

Outcome = Literal["supported", "falsified", "inconclusive", "not tested"]
Falsifier = Literal["any", "every", "majority"]
Triple = tuple[bool, bool, float]  # (rule_holds, falsified, p)

ALPHA = 0.05  # the familywise level
FAMILY = ("H1a", "H1a′", "H1b", "H2", "H3", "H4", "H5a")  # in the pre-registration's order; "H1a′" is U+2032
SETB = ("H1b", "H3", "H4", "H5a")  # the four set B decides
TAKEN_AS_INPUT = ("H1a", "H1a′", "H2")  # at p = 1 in the record


def _is_flag(x: object) -> bool:
    return isinstance(x, bool | np.bool_)


def _probability(p: object, what: str) -> float:
    """p as a float, refused unless a finite number in [0, 1] (a bool is not a p)."""
    if _is_flag(p) or not isinstance(p, int | float | np.integer | np.floating):
        raise TypeError(f"{what}: a p-value is a real number, got {p!r}")
    x = float(p)
    if not (math.isfinite(x) and 0.0 <= x <= 1.0):
        raise ValueError(
            f"{what}: a p-value must be finite and in [0, 1], got {x!r} (a non-finite statistic gives p = 1 upstream)"
        )
    return x


@dataclass(frozen=True)
class Component:
    """One comparison of a hypothesis. holds None: not assessed, outside a rule over every assessed component, and
    never falsifying."""

    name: str
    p: float
    holds: bool | None
    falsifies: bool

    def __post_init__(self) -> None:
        what = f"component {self.name!r}"
        object.__setattr__(self, "p", _probability(self.p, what))
        if not (self.holds is None or _is_flag(self.holds)):
            raise TypeError(f"{what}: holds is a bool, or None for not assessed, got {self.holds!r}")
        if not _is_flag(self.falsifies):
            raise TypeError(f"{what}: falsifies is a bool, got {self.falsifies!r}")
        if self.holds is not None:
            object.__setattr__(self, "holds", bool(self.holds))
        object.__setattr__(self, "falsifies", bool(self.falsifies))
        if self.holds is None and self.falsifies:
            raise ValueError(f"{what}: a component not assessed never falsifies")


@dataclass(frozen=True)
class Decision:
    """One hypothesis of the family: its rule and falsification as given, its p, its Holm-adjusted p and its outcome.
    rerun: False in the record, True in a re-run with a later test of H1a, H1a′ or H2."""

    name: str
    rule_holds: bool
    falsified: bool
    p: float
    p_holm: float
    outcome: Outcome
    rerun: bool


def _refuse_not_assessed(cs: Iterable[Component | float], what: str) -> None:
    """A component a hypothesis needs whatever happens is never None."""
    for c in cs:
        if isinstance(c, Component) and c.holds is None:
            raise ValueError(
                f"{what}: component {c.name!r} is not assessed (holds None), but it is needed whatever happens. One not"
                " tested holds False at p = 1, so the hypothesis cannot be supported; only every_assessed (classes,"
                " families) and any_of and arms_holm (H1a's models, arms) leave out one not assessed"
            )


def all_of(cs: Iterable[Component | float]) -> float:
    """Components a hypothesis needs all of (classes, baselines, models, arms, properties): the maximum p; 1 with none.
    A component not assessed is refused: classes and families not assessed are left out by every_assessed, before this
    is reached."""
    cs = list(cs)
    _refuse_not_assessed(cs, "all_of")
    ps = [c.p if isinstance(c, Component) else _probability(c, "all_of") for c in cs]
    return max(ps) if ps else 1.0


def _assessed(cs: Iterable[Component], what: str) -> list[Component]:
    """The assessed components, in order; a bare p is refused, as it carries no rule."""
    out: list[Component] = []
    for c in cs:
        if not isinstance(c, Component):
            raise TypeError(
                f"{what}: takes Components, got {c!r}. Its p comes from a component whose own rule holds, and a bare"
                " p carries no rule"
            )
        if c.holds is not None:
            out.append(c)
    return out


def any_of(cs: Iterable[Component]) -> float:
    """Components any one of which suffices (H1a's models within an arm): Bonferroni, min(1, n p_min), n the number
    assessed and p_min the smallest p over those whose own rule holds (a model's rule can fail on a condition with no
    p); 1 when none holds."""
    assessed = _assessed(cs, "any_of")
    held = [c.p for c in assessed if c.holds]
    return min(1.0, len(assessed) * min(held)) if held else 1.0


def arms_holm(cs: Iterable[Component]) -> float:
    """H1a's confirmatory arms: Holm across every assessed arm, an arm whose rule fails entering at its p, then the
    minimum adjusted p over the arms whose rule holds; 1 when none holds."""
    arms = _assessed(cs, "arms_holm")
    if not arms:
        return 1.0
    adjusted = holm([c.p for c in arms], ALPHA).p_adjusted
    held = [float(a) for c, a in zip(arms, adjusted, strict=True) if c.holds]
    return min(held) if held else 1.0


def _read(assessed: list[Component], falsified_by: Falsifier) -> Triple:
    """(rule_holds, falsified, p) over assessed components: every one holds; falsified by the quantifier; the maximum
    p. With none: (False, False, 1.0)."""
    if falsified_by not in get_args(Falsifier):
        raise ValueError(f"falsified_by is one of {get_args(Falsifier)}, got {falsified_by!r}")
    if not assessed:
        return False, False, 1.0
    n, n_false = len(assessed), sum(c.falsifies for c in assessed)
    falsified = {"any": n_false >= 1, "every": n_false == n, "majority": 2 * n_false > n}[falsified_by]
    return all(bool(c.holds) for c in assessed), falsified, all_of(assessed)


def every_assessed(cs: Iterable[Component], falsified_by: Falsifier) -> Triple:
    """A rule read over every assessed class or family: (rule_holds, falsified, p), p the maximum over the assessed.
    The falsification is read over the assessed by the hypothesis's quantifier: "any", "every" or "majority" (strict).
    With none assessed: (False, False, 1.0), never true by default. Not for components needed whatever happens:
    every_needed reads those. One Component per class or family: read a class's needed parts (baselines, models)
    first with every_needed, and pass that class as one Component, None only when the class is not assessed; a
    flattened classes x parts list would drop a part marked None without notice."""
    return _read([c for c in cs if c.holds is not None], falsified_by)


def every_needed(cs: Iterable[Component], falsified_by: Falsifier) -> Triple:
    """A rule over components needed whatever happens (H3's four properties, H5a's comparators, H1b's two arms):
    every_assessed's triple, with a component not assessed refused, never left out. One not tested enters as holds
    False at p = 1."""
    needed = list(cs)
    _refuse_not_assessed(needed, "every_needed")
    return _read(needed, falsified_by)


def _triple(name: str, t: object) -> Triple:
    """(rule_holds, falsified, p), checked: two flags then a p, and not both flags."""
    if not (isinstance(t, tuple) and len(t) == 3):
        raise TypeError(f"{name}: expected (rule_holds, falsified, p), got {t!r}")
    rule, falsified, p = t
    for flag, field in ((rule, "rule_holds"), (falsified, "falsified")):
        if not _is_flag(flag):
            raise TypeError(f"{name}: {field} is a bool, got {flag!r}; the triple is (rule_holds, falsified, p)")
    x = _probability(p, name)
    if rule and falsified:
        raise ValueError(
            f"{name}: its rule holds and it is falsified, both. Only H2's rules allow this, and set B's rules exclude"
            " it: a caller's defect, not decided here"
        )
    return bool(rule), bool(falsified), x


def _outcome(rule_holds: bool, falsified: bool, p_holm: float) -> Outcome:
    """Falsification is not adjusted; support needs the rule and the adjusted p at most 0.05."""
    if falsified:
        return "falsified"
    if rule_holds and p_holm <= ALPHA:
        return "supported"
    return "inconclusive"


def decide_family(raw: Mapping[str, Triple], external: Mapping[str, Triple] | None = None) -> dict[str, Decision]:
    """The family's seven decisions, in FAMILY's order. raw: set B's own tests (H1b, H3, H4, H5a), each
    (rule_holds, falsified, p). Without external this is the record, with H1a, H1a′ and H2 at p = 1; each of the four
    is present, missing data as (False, False, 1.0). external: a later test of H1a, H1a′ or H2, the same triple; the
    result is then the dated, labelled re-run beside the record, never the record, and every Decision in it has rerun
    True. One of those three absent from external is not tested, at p = 1."""
    if external is not None and not external:
        raise ValueError(
            "external is empty: a re-run holds a later test of H1a, H1a′ or H2; the record is decide_family(raw),"
            " external=None"
        )
    rerun = external is not None
    ext: Mapping[str, Triple] = {} if external is None else external
    unknown = sorted((set(raw) | set(ext)) - set(FAMILY))
    if unknown:
        raise ValueError(f"not a hypothesis of the family {FAMILY}: {unknown}")
    early = [h for h in TAKEN_AS_INPUT if h in raw]
    if early:
        raise ValueError(
            f"{early} enter set B's Holm at p = 1, and that Holm is the record; a later test of them goes in external,"
            " the re-run beside it"
        )
    own = [h for h in SETB if h in ext]
    if own:
        raise ValueError(f"external holds a later test of {TAKEN_AS_INPUT} only; {own} are set B's own, in raw")
    missing = [h for h in SETB if h not in raw]
    if missing:
        raise ValueError(
            f"raw holds each of set B's four {SETB}; {missing} absent. Missing data reaches decide_family as"
            " (False, False, 1.0), inconclusive at p = 1, never as not tested"
        )
    tested = {h: _triple(h, t) for h, t in (*raw.items(), *ext.items())}
    ps = [tested[h][2] if h in tested else 1.0 for h in FAMILY]
    adjusted = holm(ps, ALPHA).p_adjusted
    out: dict[str, Decision] = {}
    for h, p, a in zip(FAMILY, ps, adjusted, strict=True):
        p_holm = float(a)
        if h in tested:
            rule_holds, falsified, _ = tested[h]
            out[h] = Decision(h, rule_holds, falsified, p, p_holm, _outcome(rule_holds, falsified, p_holm), rerun)
        else:
            out[h] = Decision(h, False, False, 1.0, p_holm, "not tested", rerun)
    return out
