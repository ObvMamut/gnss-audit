"""The exclusion of E4-cal's units whose scored ghost never locked at the warm-up (`review._e4_run.EXCLUSIONS`, its
entry `D57`), checked against E4-cal's pinned gate record (run-summaries/E4/632fbcf2cf02/summary.json)."""

from __future__ import annotations

from pathlib import Path

from review import _e4_run as er
from tests.helpers import read_json

REPO = Path(__file__).resolve().parents[2]
PINNED = REPO / "run-summaries" / "E4" / "632fbcf2cf02" / "summary.json"  # E4-cal's summary, byte for byte


def test_the_exclusion_is_e4_cal_s_gate_record() -> None:
    """D57 names E4-cal's run id and, as its units, the units_failed of the one failed gate in its pinned summary."""
    assert er.D57.run_id == er.e4_cal_run_id() and set(er.EXCLUSIONS) == {er.D57.run_id}
    gates = read_json(PINNED)["gates"]
    assert sorted(n for n, g in gates.items() if not g["passed"]) == [er.D57.gate] == ["G-warmup-lock[A]"]
    assert sorted(gates[er.D57.gate]["units_failed"]) == sorted(er.D57.units)
    assert er.D57.label == ("post-data exclusion of one realization whose scored ghost never locked at the warm-up, "
                            "decided by the owner on 10 Nov 2026 before any score was read (D-57)")  # fmt: skip
    assert er.D57.preregistered_verdict == "not scored: G-warmup-lock[A]"
