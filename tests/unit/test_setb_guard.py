"""Set B's freeze guard (review/_setb_guard.py): it takes only a repository, and it accepts this repository's own
registry/d20.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml

from review import _setb_guard
from review._setb_guard import D20_FILE, require_frozen

REPO = Path(__file__).resolve().parents[2]


def test_the_guard_takes_only_a_repository_so_it_runs_before_any_run_file() -> None:
    import inspect

    assert list(inspect.signature(require_frozen).parameters) == ["repo"]
    assert _setb_guard.__doc__


# ------------------------------------------------------------------------------------------------ this repository
def test_this_repository_is_at_d20_and_the_guard_accepts_it() -> None:
    """It returns the freeze and analysis commits d20.yaml names, and d20.yaml's own commit, made after the freeze."""
    f = require_frozen(REPO)
    d20 = yaml.safe_load((REPO / D20_FILE).read_text())
    assert (f.d20_date, f.freeze_commit, f.e4_cal_run_id) == ("2026-11-10", d20["freeze_commit"], "E4/632fbcf2cf02")
    assert f.e4_cal_analysis_commit == d20["e4_cal_analysis_commit"] and f.d20_commit != f.freeze_commit
