"""s48, E3's design inputs: the two-filter law against s06's form at one tone and s19's with data bits, and the module
reads no run and no result of another study."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from gnssaudit.uq.loop import CarrierLoop
from review import s48_e3_design_inputs as s48
from review.s06_mismatch_law import predict_tone
from review.s19_data_bits_p6 import predict_tone_p6

CN0 = 10**4.5


def tone(f_b: float, power: float, n: int = 1 << 16) -> np.ndarray:
    return np.sqrt(power) * np.exp(2j * np.pi * f_b * np.arange(n) * 1e-3)


def test_p6_reproduces_s06_at_one_tone():
    loop = CarrierLoop.gnsssdr(15.0, 1e-3)
    for f_b, power in ((5.0, 0.02), (40.0, 0.05), (200.0, 0.05)):
        want = predict_tone(loop, f_b, power, 0.5, CN0)
        got = s48.two_filter(tone(f_b, power), loop, CN0, data=False, bias_db=0.5)
        assert got["sigma_i2"] == pytest.approx(want["sigma_i2"], rel=0.01)
        assert got["cn0_rep_dbhz"] == pytest.approx(want["cn0_rep_dbhz"], abs=0.01)
        assert got["r"] == pytest.approx(want["r_corrected"], rel=0.01)


def test_with_data_bits_it_is_s19s_form():
    loop = CarrierLoop.gnsssdr(15.0, 1e-3)
    for f_b in (2.0, 30.0):
        want = predict_tone_p6(loop, f_b, 0.05, CN0, 0.5, True)
        got = s48.two_filter(tone(f_b, 0.05), loop, CN0, data=True, bias_db=0.5)
        assert got["r"] == pytest.approx(want["r"], rel=0.02)


def test_no_input_is_an_e3_or_e4_cal_result():
    """Its imports are within a short list, and its text names no results folder and no call that reads a file."""
    src = Path(s48.__file__).read_text()
    allowed = {"__future__", "collections.abc", "functools", "math",
        "sys",
        "gnssaudit.sim.correlator", "typing", "numpy", "scipy", "scipy.signal",
               "gnssaudit.experiments.e0b", "gnssaudit.sim", "gnssaudit.sim.despread", "gnssaudit.uq.baselines",
               "gnssaudit.uq.loop", "review._common", "review._setb_stats"}  # fmt: skip
    seen = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            seen |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            seen.add(node.module or "")
    assert seen <= allowed, seen - allowed
    for word in ("results_root", "data_root", "GNSSAUDIT_RESULTS", "read_text", "open(", "json.load", "parquet"):
        assert word not in src, word
