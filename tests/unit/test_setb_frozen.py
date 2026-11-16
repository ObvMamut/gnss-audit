"""Set B's frozen inputs (review/_setb_frozen.py), in this repository's own freeze: registry/preregistration.yaml's
at_freeze holds what E4-cal's four committed JSONs give, and names the run and analysis commits registry/d20.yaml
names."""

from __future__ import annotations

from pathlib import Path

import yaml

from review import _setb_frozen as fz
from review._setb_guard import require_frozen

REPO = Path(__file__).resolve().parents[2]
PREREG = "registry/preregistration.yaml"
RUN = "632fbcf2cf02"  # run_dir.name, as the loader records it (review/_e4_run.py)
RUN_ID = f"E4/{RUN}"  # the form of registry/d20.yaml's e4_cal_run_id


def test_the_repositorys_freeze_holds_the_entries_e4_cals_jsons_give():
    """preregistration.yaml's at_freeze holds e4_cal_results, iw_defaults and g4 exactly as at_freeze_entries gives them
    from the four JSONs in this tree. read_frozen checks the same at set B's run; this checks the committed freeze."""
    doc = yaml.safe_load((REPO / PREREG).read_text())
    entries = fz.at_freeze_entries(REPO)
    assert doc["status"] == "frozen" and set(entries) == {"e4_cal_results", "iw_defaults", "g4"}
    assert fz._verbatim({k: doc["at_freeze"][k] for k in entries}, entries)  # read_frozen's comparison


def test_the_repositorys_d20_and_at_freeze_name_the_same_run_and_analysis_commits():
    """The guard reads the run and the analysis commits from d20.yaml alone, so at_freeze is compared here. read_frozen,
    the loader set B's scorer calls, then accepts this repository: each JSON's provenance head is d20.yaml's commit."""
    freeze = require_frozen(REPO)
    at = yaml.safe_load((REPO / PREREG).read_text())["at_freeze"]
    assert at["analysis_commit"] == freeze.e4_cal_analysis_commit
    assert at["e4_cal_run"]["run_id"] == freeze.e4_cal_run_id == RUN_ID
    fz.read_frozen(freeze, REPO)
