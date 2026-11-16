"""s47, E6 on the calibration split: the module never imports set B's loader, and its sky is segment A's admission
spec's. Every test runs under the open-refusal fixture (tests/unit/setb_synth.py).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from gnssaudit.io.rinex import gps_seconds
from review import _setb_h5a as h5
from review import s47_e6_cal as s47
from tests.unit import setb_synth as sb

refuse_outside = sb.refuse_outside  # the fixture, registered in this module by name
pytestmark = pytest.mark.usefixtures("refuse_outside")


# ------------------------------------------------------------------------------------------------ the guard
def test_the_module_never_imports_set_bs_loader():
    """E6-cal reads through E4-cal's loader, which refuses held-out material, freeze or not."""
    tree = ast.parse(Path(s47.__file__).read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert "_setb_run" not in names and "review._setb_run" not in names
    assert not hasattr(s47, "sr")


# ------------------------------------------------------------------------------------------------ the sky
def test_the_sky_is_segment_as_admission_spec_and_day():
    nav, day = s47.segment_a_nav()
    spec = yaml.safe_load((s47.REPO / s47.SKY_SPEC).read_text())
    assert nav == spec["sky"]["nav"] and "2023261" in nav
    assert day == gps_seconds(2023, 9, 18, 0, 0, 0.0)
    assert s47.SKY_SPEC != h5.ADMISSION_SPEC  # segment B's spec is not the one read
    assert nav != h5.segment_b_nav()[0]
