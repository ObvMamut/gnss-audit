"""s53: set B's committed record (s45's JSON) is the Holm decision of its own four triples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from review import _setb_decide as dc
from review import s53_holm_rerun as s53

REPO = Path(__file__).resolve().parents[2]
RECORD: dict[str, Any] = json.loads((REPO / s53.S45_JSON).read_text())


def test_the_committed_record_is_decide_family_of_its_own_four_triples() -> None:
    raw = s53.check_record(RECORD)
    assert set(raw) == set(dc.SETB)
    assert {h: d.outcome for h, d in dc.decide_family(raw).items()} == {
        h: RECORD["decisions"][h]["outcome"] for h in dc.FAMILY
    }
