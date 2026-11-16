"""s33's front-end prediction where it runs s28's and review/_common.py's code: every jammed chain equals its clean twin
at zero jammer, the cell statistics hold every ratio s34 reads keyed by tau, and `_common.save` writes the meta inputs
into the result's meta."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from gnssaudit.inject import requantise
from review import _common
from review import s33_front_end_prediction as s33
from review.s28_twin_pair_quantisation import FGI, FS

SIGMA = 1.5


# ------------------------------------------------------------------------------------------------ the chains
def piece(lo: int, n: int, n0: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([5, lo])
    x0 = SIGMA * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    t = np.arange(lo, lo + n) / FS
    return x0, math.sqrt(10**4.5 * n0) * np.exp(2j * np.pi * 1510.0 * t)


N0 = 1.8e-7


def test_at_zero_jammer_every_jammed_twin_is_its_clean_twin() -> None:
    tc = s33.make_true_cell("A", "noise", -math.inf, N0, 1.5, SIGMA)
    x0, g = piece(0, 1 << 16, N0)
    ys = dict(s33.chains(tc, 0, x0, g, N0))
    assert set(ys) == set(s33.CHAINS)
    for clean, jammed in s33.PAIRS.values():
        np.testing.assert_array_equal(ys[jammed], ys[clean])
    np.testing.assert_array_equal(ys["truth_clean"], requantise(x0 + g, FGI))


# ------------------------------------------------------------------------------------------------ statistics
def fake_z(n: int, seed: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z_ref = 1000.0
    base = z_ref * (1 + 0.01 * rng.standard_normal(n + 1)) + 1j * z_ref * 0.01 * rng.standard_normal(n + 1)
    z = {}
    for i, k in enumerate(s33.CHAINS):
        jam = 0.0 if k.endswith("clean") else 0.005 * (1 + 0.1 * i)
        z[k] = base + 1j * z_ref * jam * rng.standard_normal(n + 1)
    return z


def test_cell_stats_hold_every_ratio_s34_reads_keyed_by_tau() -> None:
    n = 2000
    st = s33.cell_stats(fake_z(n), 1000.0, n)
    taus = ["0.001", "0.01", "0.1"]
    for key in ("ratio_TA", "ratio_TA_se", "slope_TA", "b_over_truth", "b_over_truth_se"):
        assert list(st[key]) == taus
    for key in ("ratio_B", "ratio_B_se", "slope_B", "ratio_TA_stationary", "ratio_TA_stationary_se",
                "slope_TA_stationary", "n_windows", "length_s"):  # fmt: skip
        assert key in st
    assert st["n_windows"] == n
    assert all(math.isfinite(v) for v in st["ratio_TA"].values())


def test_meta_inputs_go_into_the_results_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_common, "RESULTS", tmp_path)
    path = _common.save("sxx", {"cells": {}}, meta_extra={"inputs": {"run2": {"summary_sha256": "ab"}}})
    meta = json.loads(path.read_text())["meta"]
    assert meta["study"] == "sxx" and meta["inputs"] == {"run2": {"summary_sha256": "ab"}}
    path = _common.save("syy", {"cells": {}})  # every other study's call: the meta it always had, nothing added
    meta = json.loads(path.read_text())["meta"]
    assert set(meta) == {"study", "generated", "python", "platform", "numpy", "packages"}
