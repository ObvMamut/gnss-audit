"""s53, the dated re-run of set B's Holm with a later test beside set B's record, written before s50 scored H2.

Set B's Holm, s45's record, holds H1a, H1a′ and H2 at p = 1, and that Holm is the record. A later test of any of them
gives a dated, labelled re-run of Holm, reported beside the record and never replacing it. This study builds that
re-run and nothing else.

It reads s45's committed record, `review/results/s45_setb_score.json` at HEAD (set B's own four triples H1b, H3, H4
and H5a, each (rule_holds, falsified, p), and the record's decisions and Holm, copied unchanged), and the later test,
`registry/setb-external.yaml` at HEAD, through s45's own reader (`s45.read_external`: its date, its label and each
test's triple; for H2, s50's `external_record`). It never opens set B, its run or any unit, and it scores nothing. It
checks that the record's decisions and Holm are `_setb_decide.decide_family` of its own four triples (so the triples
read are the record's), and that the record holds no re-run.

It writes `review/results/s53_holm_rerun.json`: the record as s45 wrote it, and beside it the re-run
(`decide_family(raw, external)`, every decision marked rerun), the outcomes that differ, the later test's file with
its SHA-256, and s45's JSON's SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from review import _common
from review import _setb_decide as dc
from review import s45_setb_score as s45
from review.s40_e4_cal import git_state

STUDY = "s53_holm_rerun"
CODE_PATHS = ("review/s53_holm_rerun.py",)
S45_JSON = "review/results/s45_setb_score.json"
RERUN_LABEL = "a dated re-run of Holm beside set B's record, never replacing it (docs/15 section 4.5 item 19)"
REPO = Path(__file__).resolve().parents[1]


class RerunRefused(RuntimeError):
    """s53 does not build the re-run: its inputs are not set B's committed record and a committed later test."""


def check_record(record: Mapping[str, Any]) -> dict[str, dc.Triple]:
    """Set B's own four triples, after checking that the record's decisions and Holm are decide_family of them."""
    if record.get("rerun") is not None:
        raise RerunRefused(f"{S45_JSON} already holds a re-run; the record is read here, never re-run in place")
    hyps = record["hypotheses"]
    raw = {h: (hyps[h]["rule_holds"], hyps[h]["falsified"], hyps[h]["p"]) for h in dc.SETB}
    again = dc.decide_family(raw)  # checks each triple's types (_setb_decide._triple)
    want = record["decisions"]
    if list(want) != list(dc.FAMILY):
        raise RerunRefused(f"the record's decisions are {list(want)}, not the family {list(dc.FAMILY)}")
    for h, d in again.items():
        w = want[h]
        got = (d.rule_holds, d.falsified, d.p, d.p_holm, d.outcome, False)
        if (w["rule_holds"], w["falsified"], w["p"], w["p_holm"], w["outcome"], w["rerun"]) != got:
            raise RerunRefused(f"{h}: the record's decision {w} is not decide_family of its own triples ({got})")
    if record["holm"]["p_holm"] != {h: d.p_holm for h, d in again.items()}:
        raise RerunRefused("the record's Holm is not decide_family of its own triples")
    return raw


def rerun(record: Mapping[str, Any], external: Mapping[str, Any]) -> dict[str, Any]:
    """The record unchanged, and beside it the re-run with the later test."""
    raw = check_record(record)
    decisions = dc.decide_family(raw, external["tests"])
    old = record["decisions"]
    changed = {h: {"record": old[h]["outcome"], "rerun": d.outcome} for h, d in decisions.items()
               if d.outcome != old[h]["outcome"]}  # fmt: skip
    return {"label": s45.LABEL, "labels": [s45.LABEL, str(external["label"]), RERUN_LABEL],
            "date": external["date"],
            "external": {"path": external["path"], "sha256": external["sha256"], "date": external["date"],
                         "label": external["label"], "tests": {h: list(t) for h, t in external["tests"].items()}},
            "record": {"source": S45_JSON, "decisions": record["decisions"], "holm": record["holm"]},
            "rerun": {"decisions": s45._decisions(decisions), "holm": s45.holm_record(decisions)},
            "changed": changed}  # fmt: skip


def main(argv: Sequence[str] | None = None) -> Path:
    argparse.ArgumentParser(prog="python -m review.s53_holm_rerun", description="s53, Holm re-run").parse_args(argv)
    code = git_state(CODE_PATHS)
    if code["dirty"]:
        raise RuntimeError(f"uncommitted changes under s53's paths: {code['dirty']}")
    raw_json = s45._committed(REPO, S45_JSON)
    if raw_json is None:
        raise RerunRefused(f"{S45_JSON} is not committed at HEAD")
    external = s45.read_external(REPO)
    if external is None:
        raise RerunRefused(f"{s45.EXTERNAL} is absent: no later test, so set B's record stands alone")
    payload = rerun(json.loads(raw_json), external)
    digest = hashlib.sha256(raw_json).hexdigest()
    payload["record"]["sha256"] = digest
    meta = {"provenance": {"code": code, "s45_json_sha256": digest, "external_sha256": external["sha256"]}}
    return _common.save(STUDY, payload, meta)


if __name__ == "__main__":
    main()
