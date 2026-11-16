"""s34: the run it judges is the run of experiments/E2-v3.yaml, the spec run 3 ran (its comments are not in the id)."""

from pathlib import Path

import yaml

import review.s34_front_end_acceptance as s34
from gnssaudit.provenance import run_id


def test_run3_id_is_the_run_id_of_e2_v3() -> None:
    spec = yaml.safe_load((Path(__file__).resolve().parents[2] / "experiments" / "E2-v3.yaml").read_text())
    assert run_id(spec) == s34.RUN3_ID == "9650dc00e766"
