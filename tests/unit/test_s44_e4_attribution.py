"""s44: its CW beat frequencies are E4-cal's, from experiments/E4-cal.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gnssaudit.experiments import e4
from review import s44_e4_attribution as s44

REPO = Path(__file__).resolve().parents[2]


def test_the_beats_are_e4_cals():
    """E4_CW_BEATS_HZ: e4.beat_hz of the cw family's frequency and survey reference A's ghost Dopplers (E4-cal.yaml)."""
    spec = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
    f_j = float(spec["families"]["cw"]["f_hz"])
    ghosts = spec["survey_check"]["reference"]["A"]["ghosts"]
    assert tuple(float(e4.beat_hz(f_j, float(dop))) for _, dop in ghosts) == pytest.approx(s44.E4_CW_BEATS_HZ, abs=1e-9)
