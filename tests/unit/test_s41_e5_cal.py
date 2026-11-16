"""s41, E5-cal's Lambda AUC (review/s41_e5_cal.py): its constants against the rules and their reference forms in
tests/unit/test_p3_rules.py, its cells and pairs against experiments/E4-cal.yaml, and the s42 numbers it reports
beside, against s42's committed JSON at the rules' pin.

CELLS, BLOCKS and UNLOCKED are the E5-shaped synthetic run (tests/unit/e4_synth.py) on which the slow test of
tests/unit/test_figures_e4cal.py runs s41."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from scipy import stats

from gnssaudit.experiments import e4
from gnssaudit.provenance import sha256_file
from review import s41_e5_cal as s41
from tests.unit import e4_synth as synth
from tests.unit import test_p3_rules as rules

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------ the rules' values and forms
def test_the_constants_are_the_rules():
    """Lambda's window and NW, alpha, the drop line, coh_high's one-sided 1 % in SD, the bootstrap's B and seed, E4's
    label, s42's JSON at the SHA-256 the rules pin."""
    assert (s41.W_S, s41.NW, s41.ALPHA, s41.DROP_BELOW, s41.COH_Z) == (2.0, 4.0, 0.05, 0.75, 2.326)
    assert s41.COH_Z == pytest.approx(stats.norm.ppf(0.99), abs=4e-4)  # the rules' rounding of z(0.99)
    assert (s41.N_BOOT, s41.SEED) == (2000, 20261029)
    assert s41.LABEL == e4.LABEL == "conditional, exploratory; front-end premise unresolved"
    assert s41.S42_SHA256 == rules.S42_SHA256 == sha256_file(s41.S42_JSON)
    assert s41.LOCK_RULE.carrier_lock_th == 0.7 and s41.LOCK_RULE.cn0_min_dbhz == 25.0  # GNSS-SDR v0.0.22's stock
    assert s41.NULL_REALIZATIONS == (1, 2, 3, 4, 5) and s41.NULL_LAYOUT == "data"


def test_the_e5_cells_and_pairs_are_the_ones_e4_cal_yaml_runs():
    """E5-cal's cells as E4-cal.yaml runs them, and its pairs: P1 and P3 with noise at 60 (E4's main noise-60 cell,
    realizations 1-21, both ghosts, and the slow-envelope cell at a mean 60 dB-Hz, ghost 0), P2 and P4 with N50; the
    nearest allowed level in Delta Var(d) (test_p3_rules.py's `test_e5_matched_levels_...`)."""
    spec = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
    fam, blocks = spec["families"], spec["blocks"]
    assert s41.PAIRS == (("P1", "N60"), ("P3", "N60"), ("P2", "N50"), ("P4", "N50"))
    want = {"P1": [("e5", "p1_screen", None, (0, 1))], "P2": [("e5", "p2_screen", None, (0, 1))],
            "P3": [("e5", "p3_clock", None, (0, 1))], "P4": [("e5", "p4_clock", None, (0, 1))],
            "N60": [("main", "noise", 60.0, (0, 1)), ("slow", "slow_envelope", 60.0, (0,))],
            "N50": [("e5", "noise", 50.0, (0, 1))]}  # fmt: skip
    assert {k: [(c.block, c.family, c.level, c.ghosts) for c in v] for k, v in s41.GROUPS.items()} == want
    for side, cells in s41.GROUPS.items():
        for c in cells:
            b = blocks[c.block]
            levels = b["cells"][c.family]
            assert (levels is None) if c.level is None else (c.level in levels), (side, c)
            assert b.get("mode", "A") == "A"
            assert tuple(b.get("scored_ghosts", (0, 1))) == c.ghosts  # the rule's ghosts are the cell's scored ones
    assert blocks["e5"]["K"] == 10 and blocks["main"]["K"] == 21 and blocks["slow"]["K"] == 21
    assert blocks["slow"]["ghosts"] == "slow" and blocks.get("e5", {}).get("ghosts", "data") == "data"
    assert {k: fam[k]["screen_sigma_rad"] for k in ("p1_screen", "p2_screen")} == {"p1_screen": 0.6, "p2_screen": 0.1}
    assert all(fam[k]["screen_fc_hz"] == 1.0 and fam[k]["screen_p"] == 2.5 for k in ("p1_screen", "p2_screen"))
    assert {k: fam[k]["sigma_rad"] for k in ("p3_clock", "p4_clock")} == {"p3_clock": 0.875, "p4_clock": 0.146}
    clocks = ("p3_clock", "p4_clock")
    assert all(fam[k]["alpha"] == 3.0 and fam[k]["fc_hz"] == 1.0 and fam[k]["after_ghosts"] for k in clocks)
    assert spec["clean"]["data"] == 5  # the null's clean twins, realizations 1-5 in the main layout
    kinds = {k: s41.true_class(e4.family_kind(spec, k)) for k in ("p1_screen", "p3_clock", "noise", "slow_envelope")}
    assert kinds == {"p1_screen": "per-satellite phase", "p3_clock": "common-mode phase", "noise": "additive",
                     "slow_envelope": "additive"}  # fmt: skip


# ------------------------------------------------------------------ the synthetic run of test_figures_e4cal's slow test
# An E5-shaped synthetic run (`CellSpec`): E5's cells with E4's own processes (P1 and P2 ghost screens, P3 and P4 a
# common-mode phase after the ghosts) and its noise-50 cell; the matched negatives (main noise-60, the slow envelope
# with its a(t) on ghost 0) at run 3's shares; main noise-65 at noise-60's white ratio, an identical class; clean twins
# of realizations 1-5 in the main layout and 1-2 in the slow layout; and one real channel excluded at the warm-up in
# one unit, so that its coherence set differs from its clean twin's.
CELLS: dict[tuple[str, float | None], float | synth.CellSpec] = {
    ("p1_screen", None): synth.CellSpec(block="e5"),
    ("p2_screen", None): synth.CellSpec(block="e5"),
    ("p3_clock", None): synth.CellSpec(block="e5"),
    ("p4_clock", None): synth.CellSpec(block="e5"),
    ("noise", 50.0): synth.CellSpec(ratio=0.033, block="e5"),  # s38 q2_shares, about
    ("noise", 60.0): 0.31,
    ("noise", 65.0): 0.31,  # noise-60's white ratio: the same class, its own draws
    ("slow_envelope", 60.0): synth.CellSpec(ratio=0.31, envelope=True, block="slow"),
}
BLOCKS = {"slow": {"ghosts": "slow", "scored_ghosts": [0]}}
UNLOCKED = {"A-main-noise-60-A-r2": [1]}


def dotted(d: Any, key: str) -> Any:
    for part in key.split("."):
        d = d[part]
    return d


PINNED_BESIDE = 38  # test_p3_rules.S42_VALUES under the keys s41 copies beside: 31, plus the ghosts' pooled null's 7


def test_s42s_other_numbers_are_reported_beside_deciding_nothing():
    """The numbers (the band rule aside): the front-end clock's level as a multiple of thermal (headline `clock_*_r45`),
    the real satellites' common amplitude (`common_amplitude_*`) and its removal (`iw_loo`, what IW's leave-one-out
    common-mode step removes per channel), and Lambda's measured clean null against C/N0 on each real channel. Each is
    copied from s42's JSON at the rules' pin, labelled, and equal to every value test_p3_rules.py pins under it."""
    got = s41.s42_beside()
    doc = json.loads(s41.S42_JSON.read_bytes())
    head = doc["headline"]
    clock = sorted(f"headline.{k}" for k in head if k.startswith("clock_") and k.endswith("_r45"))
    amp = sorted(f"headline.{k}" for k in head if k.startswith("common_amplitude_"))
    assert clock == [f"headline.clock_{p}_r45" for p in ("ghost_ghost", "ghost_real", "real_real")]
    assert amp == [f"headline.common_amplitude_{p}" for p in ("ghost_ghost", "ghost_real", "real_real")]
    chans = sorted((ch for ch, v in head["lambda_null"].items() if "role" in v), key=int)
    assert [ch for ch in chans if head["lambda_null"][ch]["role"] == "real"] == list(rules.REAL_CHANNELS_A)
    nulls = [f"headline.lambda_null.{ch}" for ch in rules.REAL_CHANNELS_A]
    whole = [f"headline.lambda_null.{ch}" for ch in chans] + ["headline.lambda_null.ghosts_pooled"]
    assert list(got["values"]) == [*clock, *amp, "headline.iw_loo", *whole]  # Lambda's null whole
    assert {k: got["values"][k]["value"] for k in whole} == {k: dotted(doc, k) for k in whole}
    pooled = got["values"]["headline.lambda_null.ghosts_pooled"]["value"]
    assert pooled["cn0_eff_dbhz"] == pytest.approx(42.63, abs=0.01)  # the rules' "effective C/N0 42.6"
    assert got["label"] == e4.LABEL and got["decides"] == "nothing (R-P3-7, docs/12:855)"
    assert got["source"] == {"path": "review/results/s42_segment_a_clean_structure.json", "sha256": rules.S42_SHA256}
    pinned = 0
    for key, entry in got["values"].items():
        assert entry["label"] == e4.LABEL and entry["decides"] == "nothing (R-P3-7, docs/12:855)", key
        assert entry["value"] == dotted(doc, key) and entry["what"], key
        for pin, value in rules.S42_VALUES.items():
            if pin.startswith(f"{key}."):
                assert dotted(entry["value"], pin.removeprefix(f"{key}.")) == value, pin
                pinned += 1
    assert all(got["values"][k]["value"]["role"] == "real" for k in nulls)
    assert pinned == PINNED_BESIDE  # the clock's 9, the amplitudes' 2, iw_loo's 8, the real channels' mean and C/N0
