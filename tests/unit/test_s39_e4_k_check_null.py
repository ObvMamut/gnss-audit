"""s39, the null of E4's K check, against its committed JSON: s30's kurtosis debiased, the inputs' pins, the first
replicates the module draws now, the deciding bars, the ACF condition and the split of power from sensitivity. The
slow test re-runs the base null in full and checks its SHA-256s and bars."""

import hashlib
import json

import numpy as np
import pytest

from review import s39_e4_k_check_null as s39
from review.s39_e4_k_check_null import s30_debiased_kurtosis, simulate

PER_ROW = 0  # the per-row statistic's column in simulate's output


def test_s30s_kurtosis_debiased_by_its_own_gaussian_null() -> None:
    """s30's -0.1127 is its per-row standardised estimator (ddof 1, E2K's validity pattern), whose Gaussian median over
    s30's 400 replications is -0.1190; debiased it is +0.0064, slightly heavier tails than a Gaussian's, SE the Gaussian
    replications' SD 0.0033."""
    s30 = json.loads(s39.S30_JSON.read_text())
    out = s30_debiased_kurtosis(s30)
    k = s30["e2k"]["realized_pattern"]["excess_kurtosis_post_onset"]
    assert out["observed"] == k["observed"] == pytest.approx(-0.11269, abs=1e-5)
    assert out["gaussian_median"] == k["gaussian_same_pattern_reps"]["median"] == pytest.approx(-0.11904, abs=1e-5)
    assert out["value"] == pytest.approx(0.00635, abs=1e-5) and out["value"] > 0
    assert out["se"] == k["gaussian_same_pattern_reps"]["sd"] == pytest.approx(0.00326, abs=1e-5)


# ------------------------------------------------------------------------------------------------ the JSON
def result() -> dict:
    return json.loads(s39.RESULT_JSON.read_text())


def test_the_json_pin_reproduces() -> None:
    """The JSON's inputs are the pinned ones (s30's by repository path); the module still draws its first replicates."""
    r = result()
    assert r["inputs"]["s30"]["sha256"] == s39.S30_SHA256
    assert hashlib.sha256(s39.S30_JSON.read_bytes()).hexdigest() == s39.S30_SHA256
    assert r["inputs"]["s30"]["path"] == "review/results/s30_k_rule_null.json"
    assert r["inputs"]["run3"]["pins"] == s39.PINS
    assert r["inputs"]["e2_v3"]["sha256"] == hashlib.sha256(s39.E2V3_YAML.read_bytes()).hexdigest()
    base = s39.base_design()
    assert base.acf is not None
    assert r["design"]["seed"] == s39.SEED
    assert r["design"]["acf_head"] == pytest.approx(base.acf[: len(r["design"]["acf_head"])], rel=0, abs=1e-15)
    for name, design in (("iid", s39.iid_design()), ("correlated", base)):
        now = simulate(design, reps=3, seed=s39.SEED, workers=1)
        assert now[:, PER_ROW].tolist() == r["nulls"][name]["per_row"]["first_replicates"][:3]
        for j, w in enumerate(s39.WINDOWS_S, start=1):
            assert now[:, j].tolist() == r["nulls"][name]["T_W"][f"{w:g}"]["first_replicates"][:3]


def test_the_json_names_the_deciding_bars_per_window_length() -> None:
    """The deciding bar of E4's W is at bars.T_W["<W>"].value; the per-row bar is a diagnostic."""
    r = result()
    assert r["bars"]["deciding"].startswith("T_W")
    assert sorted(r["bars"]["T_W"]) == ["1", "2", "5"]
    for w in ("1", "2", "5"):
        bar = r["bars"]["T_W"][w]
        assert bar["value"] == r["nulls"]["correlated"]["T_W"][w]["quantiles"]["99"]
        assert bar["percentile"] == 99.0 and bar["bootstrap_se"] > 0
    assert r["bars"]["per_row"]["value"] == r["nulls"]["correlated"]["per_row"]["quantiles"]["99"]
    assert "diagnostic" in r["bars"]["per_row"]["decides"]
    assert "bar" not in r  # no single top-level bar: no reader can take the per-row bar to decide


def test_the_json_pre_registers_the_acf_condition_and_splits_power_from_sensitivity() -> None:
    """The ACF rows exist, slow-component rows among them; the tolerance per W is the F_W of a simulated ACF row, and
    every ACF row at or below it keeps the W's size at or below 2 %; power holds the alternatives (realization scale)
    only, one of them at a stronger ACF; assumption 5 is a condition on F_W, with the JSON value governing."""
    r = result()
    tol = r["acf_tolerance"]
    names = ("ar1_0.25", "ar1_0.35", "loop_25hz", "loop_20hz", "slow_0.999_0.04", "slow_0.99_0.02", "slow_0.9999_0.01")
    for name in names:
        assert name in r["sensitivity"]["rows"] and name in r["nulls"]
    rows = {row["name"]: row for row in tol["rows"]}
    for w in ("1", "2", "5"):
        f_max = tol["f_max"][w]
        assert f_max == rows[tol["at"][w]["row"]]["f_w"][w]
        assert all(row["size"][w] <= tol["size_max"] for row in rows.values() if row["f_w"][w] <= f_max)
    assert set(r["power"]["rows"]) == {"scale_sd_10pct", "scale_sd_20pct", "scale_var_10pct", "scale_sd_10pct_ar1_0.35"}
    assert not set(r["power"]["rows"]) & set(r["sensitivity"]["rows"])
    a5 = r["assumptions_for_task7"][4]
    assert a5.startswith("Serial correlation (a condition)") and "not interpretable" in a5
    assert "F_W" in a5 and "the JSON value governs" in a5 and "assumption 1" in a5 and "S5" not in a5
    assert "coverage" in tol and "s5_max" not in tol
    # no interpolated between-window excess: the condition is not read as a test
    assert "between_window" not in tol and "points over the fast rows" not in a5 and "MC error" not in a5
    assert (
        "not interpretable as a test" in a5 and "K unverified" in a5 and "not interpretable as a test" in tol["reading"]
    )
    assert "1.90" in a5 and "2.02" in a5  # the W = 1 s edge's fragility, both rows with their SEs
    assert "slow_0.999_0.04" in a5 and "at that row" in a5
    assert "nuisance" in r["sensitivity"]["note"] and "realization-level variance component" in r["sensitivity"]["note"]


@pytest.mark.slow
def test_the_base_null_and_its_bars_reproduce_in_full() -> None:
    r = result()
    vals = simulate(s39.base_design(), reps=s39.REPS, seed=s39.SEED, workers=None)
    per_row = np.ascontiguousarray(vals[:, PER_ROW])
    assert hashlib.sha256(per_row.tobytes()).hexdigest() == r["nulls"]["correlated"]["per_row"]["sha256_float64"]
    assert float(np.percentile(per_row, s39.BAR_PERCENTILE)) == r["bars"]["per_row"]["value"]
    for j, w in enumerate(s39.WINDOWS_S, start=1):
        col = np.ascontiguousarray(vals[:, j])
        assert hashlib.sha256(col.tobytes()).hexdigest() == r["nulls"]["correlated"]["T_W"][f"{w:g}"]["sha256_float64"]
        assert float(np.percentile(col, s39.BAR_PERCENTILE)) == r["bars"]["T_W"][f"{w:g}"]["value"]
