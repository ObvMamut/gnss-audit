"""E4/E5 runner: the plan of every block kind, each unit's own disturbance list and ghosts, the seeds against run 3's,
the held-out refusal, the pre-registration check at the start, the reduced IW columns, IW's windows against the
scorer's, and a fake run end to end (own-track truth, C-1, the truth kept, resume). The twins are fakes: tracks drawn
from each unit's own ghosts, no receiver. Other E4 tests import SPEC, FakeRx, fake_world, segment, started and
unit_json_rec from here."""

import dataclasses
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from gnssaudit.cli.main import main
from gnssaudit.eval.ghost_scoring import score_windows
from gnssaudit.experiments import REGISTRY, e2, e4
from gnssaudit.experiments.twin import SHM_MARGIN, Twin, jsonable, sigma_disc_cyc, track_as_obs
from gnssaudit.inject import Disturbance, InjectionReport, IQSource, clean_twin, disturbance_seed, ghost_phase_rad
from gnssaudit.inject.families import PHASE_KINDS, GhostSpec, ghost_specs
from gnssaudit.io.fairdata import RESERVE_BYTES, StorageGuardError
from gnssaudit.io.schemas import TRACK_STREAM, build
from gnssaudit.provenance import run_id
from gnssaudit.sdr import RunArtifacts, SourceSpec
from gnssaudit.sdr.images import PATCH_ID
from gnssaudit.sim import despread
from gnssaudit.truth.rxtime import TwinClock
from gnssaudit.uq.baselines import Flag, IWModel
from gnssaudit.uq.iw import IWConfig, iw_windows_multi
from gnssaudit.uq.loop import CarrierLoop
from gnssaudit.uq.prompts import block_series
from tests.helpers import Reached, git
from tests.unit.test_twin_runs import RUN_KEPT, DumpingRx

REPO = Path(__file__).resolve().parents[2]
FS, DECIM = 40_000.0, 4  # 10 kHz out: a 1 ms record is 10 output samples
CLOCK = TwinClock(fs_native_hz=FS, sample_start=0, decim=DECIM, delay=0.0)
N_REC = 25_000  # 25 s of 1 ms records; scored from onset + settle = 15 s
SEGMENT_A = {"interval": "fgi-jt2023-JT23_4.1.5_L1_E1-clean", "item_type": "ibyte", "fs_hz": FS}
SEGMENT_B = {"interval": "fgi-jt2023-JT23_16.1.1_L1_E1-clean", "item_type": "ibyte", "fs_hz": FS}
D34 = {"Tracking_1C.max_carrier_lock_fail": "1000000", "Tracking_1C.enable_fll_pull_in": "true"}
SPEC: dict[str, Any] = {
    "id": "E4",
    "config_set": "A",
    "confirmatory": False,
    "segments": {"A": SEGMENT_A},
    "template": "1C",
    "decim": DECIM,
    "fir_taps": 1,
    "frontend_bw_hz": 2.0e4,
    "quant": {"max_level": 4, "zero_level": False},
    "seed": 20261029,
    "max_channels": 4,
    "min_locked_real": 1,
    "rx_attempts": 30,  # E4-cal's
    "warmup_s": 2.0,
    "pre_window_s": 5.0,
    "onset_s": 13.0,
    "ghosts": {"cn0_db_hz": 45.0, "doppler_hz": [1500.0, -2500.0]},
    "code_offsets": {"k": 8, "min_sep_chips": 2.0},
    "levels_db_hz": [60.0, 70.0],
    "families": {
        "noise": {"bw_hz": 2.0e4},
        "swept_cw": {"span_hz": 1.0e4, "period_s": 0.01},
        "beat": {"kind": "cw", "f_hz": -489.8},  # wrap(ghost 0's 1510 Hz + 0.2 Hz): a 0.2 Hz beat on ghost 0
        "cw": {"f_hz": -483.0},  # a 7 Hz beat on ghost 0: wrap(1510 + 7) Hz
        "envelope": {"kind": "slow_noise", "bw_hz": 2.0e4, "env_sd_db": 3.0, "env_fc_hz": 0.5},
        "clock": {"kind": "phase_noise", "sigma_rad": 0.3, "fc_hz": 1.0, "alpha": 2.0, "after_ghosts": 1.0},
        "scint": {"kind": "screen", "screen_sigma_rad": 0.1, "screen_fc_hz": 0.1, "screen_p": 2.5},
    },
    "mode_b": {"tau_s": 0.01},
    "blocks": {
        "main": {"seed_block": 10, "K": 4, "cells": {"noise": [60.0, 70.0], "swept_cw": [70.0]}},
        "oracle": {"seed_block": 10, "realizations": [5, 8], "cells": {"noise": [70.0]}},
        "modeb": {"seed_block": 10, "K": 2, "mode": "B", "cells": {"noise": [70.0]}},
        "slow": {
            "seed_block": 11,
            "K": 3,
            "ghosts": "slow",
            "scored_ghosts": [0],
            "cells": {"beat": [70.0], "envelope": [60.0]},
        },
        "e5": {"seed_block": 12, "K": 3, "cells": {"noise": [60.0], "clock": None, "scint": None}},
    },
    "clean": {"data": 2, "slow": 2},
    "rules": {"lost_truth_max_s": 1.0, "c1_rms_max_cyc": 1.0e-3},
    "survey_check": {
        "cw_family": "cw",
        "doppler_tol_hz": 1.0,
        "reference": {"A": {"sha256": "0" * 64, "ghosts": [[32, 1510.0], [31, -2440.0]]}},
    },
    "pipelines": 1,
    "timeout_s": 60,
    "abort_on_gate_failure": False,
    "receiver_overrides": D34,
}
DOPPLER = (1510.0, -2440.0)


def segment(tmp: Path, spec: dict[str, Any] = SPEC) -> e2.Segment:
    """A surveyed segment as e2._segment_survey returns it: two real satellites and the two ghosts."""
    path = tmp / "recording.iq"
    if not path.exists():
        with path.open("wb") as fh:
            fh.truncate(2 * N_REC * 10 * DECIM)  # sparse: never read, IQSource checks its length only
    src = IQSource(path=path, item_type="ibyte", fs_hz=FS, sample_start=0, sample_end=N_REC * 10 * DECIM)
    seed = int(spec["seed"])
    ghosts = [Disturbance("ghost", {"prn": float(p), "doppler_hz": d, "doppler_rate_hzps": 0.0,
                                    "chip0": 17.3 + 101 * i}, 0.0, 0.0, 45.0, disturbance_seed(seed, 0, 0, i))
              for i, (p, d) in enumerate(zip((32, 31), DOPPLER, strict=True))]  # fmt: skip
    channels = {0: ("G", "1C", 4), 1: ("G", "1C", 9), 2: ("G", "1C", 32), 3: ("G", "1C", 31)}
    return e2.Segment("A", src, CLOCK, 1.77e-7, 2.08, 2.16, 1.5, channels, [2, 3], ghosts, 76.6, 0.0,
                      {4: -2002.5, 9: -112.1, 32: DOPPLER[0], 31: DOPPLER[1]})  # fmt: skip


def plan(tmp: Path, spec: dict[str, Any] = SPEC) -> dict[str, e4.Unit]:
    return {u.name: u for u in e4.plan_e4(spec, segment(tmp, spec))}


def with_blocks(**blocks: Any) -> dict[str, Any]:
    return {**SPEC, "blocks": {**SPEC["blocks"], **blocks}}


# ------------------------------------------------------------------------------------------------- the plan
def test_e4_is_registered() -> None:
    assert REGISTRY["E4"] is e4.run_e4


def test_the_plan_holds_every_block_kind(tmp_path: Path) -> None:
    """Units are named <segment>-<block>-<family>[-<level>]-<mode>-r<r>; a phase process or a screen has no level."""
    units = plan(tmp_path)
    clean = {n for n, u in units.items() if u.block == "clean"}
    assert clean == {"A-clean-data-r1", "A-clean-data-r2", "A-clean-slow-r1", "A-clean-slow-r2"}
    assert {f"A-main-{c}-A-r{r}" for c in ("noise-60", "noise-70", "swept_cw-70") for r in range(1, 5)} <= set(units)
    assert {f"A-oracle-noise-70-A-r{r}" for r in range(5, 9)} <= set(units)
    assert {"A-modeb-noise-70-B10-r1", "A-modeb-noise-70-B10-r2"} <= set(units)
    assert {"A-slow-beat-70-A-r3", "A-slow-envelope-60-A-r1", "A-e5-clock-A-r2", "A-e5-scint-A-r3"} <= set(units)
    assert len(units) == 4 + 12 + 4 + 2 + 6 + 9
    assert units["A-e5-clock-A-r2"].level is None and units["A-slow-beat-70-A-r3"].layout == "slow"
    assert units["A-modeb-noise-70-B10-r1"].mode == "B" and units["A-modeb-noise-70-B10-r1"].tau_s == 0.01


def test_a_jammed_unit_pairs_with_the_clean_twin_of_its_realization_and_layout(tmp_path: Path) -> None:
    """Clean twins exist for realizations 1 to n of a layout (here 2; E4-cal 1 to 5); later realizations and mode B
    units have none (no C-1, no identity pair)."""
    units = plan(tmp_path)
    assert units["A-main-noise-60-A-r1"].clean == "A-clean-data-r1"
    assert units["A-e5-scint-A-r2"].clean == "A-clean-data-r2"
    assert units["A-main-noise-60-A-r3"].clean is None
    assert units["A-slow-envelope-60-A-r2"].clean == "A-clean-slow-r2"
    assert units["A-slow-envelope-60-A-r3"].clean is None
    assert units["A-modeb-noise-70-B10-r1"].clean is None


def test_each_realization_has_its_own_code_phase_and_keeps_it_across_cells(tmp_path: Path) -> None:
    """Per ghost, k code offsets at least 2 chips apart; realization r takes the r-th in every cell, layout and mode."""
    units = plan(tmp_path)
    offsets = e4.code_offsets(SPEC)
    assert offsets.shape == (2, 8)
    for g in offsets:
        gaps = np.diff(np.sort(g))
        assert min(*gaps, 1023.0 - (g.max() - g.min())) >= 2.0
    for u in units.values():
        assert u.code_offsets_chips == tuple(float(x) for x in offsets[:, u.realization - 1])
    assert not np.allclose(offsets[0], offsets[1])  # each ghost its own draw


def test_the_oracle_subset_continues_the_main_cell_on_its_draws(tmp_path: Path) -> None:
    """The oracle subset (E4-cal: K = 51) is nested: main's noise-70 (r 1-4) and the oracle block (r 5-8) are one
    ensemble of 8 draws."""
    units = plan(tmp_path)
    cell = [units[f"A-main-noise-70-A-r{r}"] for r in range(1, 5)] + [units[f"A-oracle-noise-70-A-r{r}"]
                                                                       for r in range(5, 9)]  # fmt: skip
    assert [u.seed for u in cell] == [e2._cell(SPEC, "noise", 70.0, r, 10) for r in range(1, 9)]
    assert len({u.seed for u in cell}) == 8
    ens = e4.ensembles(list(units.values()))
    assert [n for _, n in ens["A-10-noise-70-A-data"]] == [u.name for u in cell]


def test_two_units_on_one_draw_in_one_mode_are_refused(tmp_path: Path) -> None:
    """An oracle block that repeats main's realizations would run the same twin twice under two names."""
    with pytest.raises(ValueError, match="same draw"):
        plan(tmp_path, with_blocks(oracle={"seed_block": 10, "realizations": [4, 8], "cells": {"noise": [70.0]}}))


def test_mode_b_runs_on_mode_as_draws(tmp_path: Path) -> None:
    units = plan(tmp_path)
    for r in (1, 2):
        assert units[f"A-modeb-noise-70-B10-r{r}"].seed == units[f"A-main-noise-70-A-r{r}"].seed


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"blocks": {"x": {"seed_block": 9, "K": 1, "cells": {"noise": [60.0]}}}}, "seed_block"),
        ({"blocks": {"x": {"seed_block": 10, "K": 1, "cells": {"noise": [65.0]}}}}, "levels_db_hz"),
        ({"blocks": {"x": {"seed_block": 10, "K": 9, "cells": {"noise": [60.0]}}}}, "code_offsets"),
        ({"blocks": {"x": {"seed_block": 10, "K": 1, "cells": {"noise": None}}}}, "additive"),
        ({"blocks": {"x": {"seed_block": 10, "K": 1, "cells": {"clock": [60.0]}}}}, "no level"),
        ({"blocks": {"x": {"seed_block": 10, "K": 1, "ghosts": "pilot", "cells": {"noise": [60.0]}}}}, "layout"),
        ({"blocks": {"x": {"seed_block": 10, "K": 1, "cells": {"nope": [60.0]}}}}, "not a family"),
        ({"families": {"odd": {"kind": "hum"}}}, "kind"),
        ({"clean": {"data": 9}}, "code_offsets"),
    ],
)
def test_a_spec_that_could_draw_like_run_3_or_cannot_run_is_refused(change: dict[str, Any], match: str) -> None:
    spec = {**SPEC, **{k: {**SPEC[k], **v} if k == "families" else v for k, v in change.items()}}
    with pytest.raises(ValueError, match=match):
        e4.check_spec(spec)


MISSING = object()


@pytest.mark.parametrize(("key", "value"), [
    *(pytest.param("rx_attempts", v, id=f"rx_attempts-{'missing' if v is MISSING else repr(v)}")
      for v in (MISSING, None, 0, -1, 51, 1000, 30.0, "30", True)),
    *(pytest.param("confirmatory", v, id=f"confirmatory-{'missing' if v is MISSING else repr(v)}")
      for v in (MISSING, "yes", 1, None)),
])  # fmt: skip
def test_a_spec_whose_receiver_attempt_count_or_confirmatory_flag_is_missing_or_malformed_is_refused(
    key: str, value: Any
) -> None:
    """rx_attempts is an integer from 1 to 50 (no float, string or boolean); confirmatory is an explicit boolean."""
    spec = {k: v for k, v in SPEC.items() if k != key}
    if value is not MISSING:
        spec[key] = value
    with pytest.raises(ValueError, match=key):
        e4.check_spec(spec)


@pytest.mark.parametrize("value", [1, 30, 50])
def test_a_receiver_attempt_count_from_1_to_50_is_accepted(value: int) -> None:
    e4.check_spec({**SPEC, "rx_attempts": value})


# ------------------------------------------------------------------------------------- each unit's disturbances
def ds_of(tmp: Path, name: str) -> list[Disturbance]:
    units = plan(tmp)
    return e4.disturbances(SPEC, segment(tmp), units[name])


def test_a_main_unit_injects_its_realizations_ghosts_and_its_jammer(tmp_path: Path) -> None:
    u = plan(tmp_path)["A-main-noise-60-A-r2"]
    ds = ds_of(tmp_path, u.name)
    assert [d.kind for d in ds] == ["ghost", "ghost", "noise"]
    seg = segment(tmp_path)
    for i, g in enumerate(ghost_specs(ds)):
        plain = GhostSpec.of(seg.ghosts[i])
        assert g == dataclasses.replace(plain, code_offset_chips=u.code_offsets_chips[i])
    noise = ds[2]
    assert (noise.level_db_hz, noise.onset_s, noise.seed, dict(noise.params)) == (60.0, 13.0, u.seed, {"bw_hz": 2.0e4})


def test_a_slow_unit_has_ghost_0_dataless_ghost_1_with_data_and_a_cw_beating_with_ghost_0(tmp_path: Path) -> None:
    """Ghost 0 is scored, ghost 1 reported only; the CW at f_hz = wrap(f_g0 + beat) despreads on ghost 0 to the beat."""
    ds = ds_of(tmp_path, "A-slow-beat-70-A-r1")
    assert [g.dataless for g in ghost_specs(ds)] == [True, False]
    cw = ds[2]
    assert cw.kind == "cw" and cw.params == {"f_hz": -489.8}
    assert e4.beat_hz(cw.params["f_hz"], DOPPLER[0]) == pytest.approx(0.2)
    assert plan(tmp_path)["A-slow-beat-70-A-r1"].scored == (0,) and plan(tmp_path)["A-main-noise-60-A-r1"].scored == (
        0,
        1,
    )


def test_an_after_ghost_phase_is_in_the_ghosts_truth_but_not_in_their_modulation(tmp_path: Path) -> None:
    """The ghosts carry a common-mode phase applied after them (truth includes it: ghost_specs); B1's despread must take
    the ghost without it (GhostSpec.of), since interference() is unrotated."""
    ds = ds_of(tmp_path, "A-e5-clock-A-r1")
    phase = [d for d in ds if d.kind in PHASE_KINDS]
    assert len(phase) == 1 and phase[0].params["after_ghosts"] == 1.0 and phase[0].onset_s == 13.0
    assert all(g.after == tuple(phase) for g in ghost_specs(ds))
    assert all(GhostSpec.of(d).after == () for d in ds if d.kind == "ghost")


def test_a_screen_unit_draws_a_screen_per_realization_that_its_clean_twin_lacks(tmp_path: Path) -> None:
    a, b = ds_of(tmp_path, "A-e5-scint-A-r1"), ds_of(tmp_path, "A-e5-scint-A-r3")
    assert [d.kind for d in a] == ["ghost", "ghost"]  # no jammer: the screen is the disturbance
    ga, gb = ghost_specs(a), ghost_specs(b)
    assert ga[0].screen is not None and gb[0].screen is not None
    assert ga[0].screen.key == (1,) and gb[0].screen.key == (3,) and ga[0].screen.sigma == 0.1
    t = np.arange(0, 20.0, 0.01)
    assert np.std(ga[0].screen.at(t) - gb[0].screen.at(t)) > 0.02
    assert all(g.screen is None for g in ghost_specs(clean_twin(a)))


def test_a_clean_twin_is_its_realizations_ghosts_alone(tmp_path: Path) -> None:
    """One clean twin serves every cell of its realization and layout, so it holds no zero-gain jammer (unlike E2's)."""
    clean = ds_of(tmp_path, "A-clean-data-r1")
    main = ds_of(tmp_path, "A-main-noise-60-A-r1")
    assert [d.kind for d in clean] == ["ghost", "ghost"]
    assert ghost_specs(clean) == ghost_specs(main)


def test_an_e4_unit_cannot_reach_e2s_injection_without_its_own_list(tmp_path: Path) -> None:
    ctx = e4.Context(SPEC, tmp_path, tmp_path / "work", "x", None, {"A": segment(tmp_path)}, {}, {}, {})
    with pytest.raises(TypeError, match="disturbance list"):
        e2._inject_receive(ctx, plan(tmp_path)["A-main-noise-60-A-r1"])


# ------------------------------------------------------------------------------------------------- the seeds
def run3_seeds() -> set[int]:
    """Every seed run 3 (experiments/E2-v3.yaml) could have drawn: its grids, tau side cells and every K-study and
    thermal block at every ceiling its plan allows, the thermal floors, the mode B dither and the ghosts."""
    v3 = yaml.safe_load((REPO / "experiments" / "E2-v3.yaml").read_text())
    root = int(v3["seed"])
    out: set[int] = set()
    for key in v3["segments"]:
        out |= {u.seed for u in e2.plan_grid(v3, key) if u.family is not None}
        for lv in [*v3["levels_db_hz"], None]:
            ceiling = dict.fromkeys(v3["families"], lv)
            out |= {u.seed for u in e2.plan_oracle(v3, key, ceiling) if u.family is not None}
    out |= {disturbance_seed(root, 900, r, 2) for r in range(int(v3["thermal"]["K"]))}
    out |= {disturbance_seed(root, 800, 0, 0)} | {disturbance_seed(root, 0, 0, i) for i in range(2)}
    return out


def test_no_seed_of_e4_cal_is_one_of_run_3s(tmp_path: Path) -> None:
    """Root 20261029 and seed blocks from 10, above every configuration run 3 drew (1 grid, 2-4 K-study, 9 thermal,
    0 ghosts, 800 dither, 900 floors)."""
    cal = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
    units = e4.plan_e4(cal, segment(tmp_path, cal))
    seeds = e4.planned_seeds(cal, units)
    assert seeds["jammer"] and seeds["ghost"] and seeds["code_offsets"] and seeds["dither"]
    mine = set().union(*map(set, seeds.values()))
    assert not mine & run3_seeds()
    assert min(b["seed_block"] for b in cal["blocks"].values()) >= e4.SEED_BLOCK_MIN == 10


# ------------------------------------------------------------------------------------------------ E4-cal.yaml
# The design E4-cal.yaml must hold: its families, blocks, clean twins and size. A change to the YAML fails here.
RULES_FAMILIES = {
    "noise": {"bw_hz": 2.0e6},  # E2-v3's families as run
    "swept_cw": {"span_hz": 1.0e6, "period_s": 0.01},
    "chirp": {"span_hz": 1.0e7, "period_s": 1.0e-5},
    "cw": {"kind": "cw", "f_hz": -483.0},  # f_J = wrap(f_g0 + 7 Hz)
    "slow_cw_0p1": {"kind": "cw", "f_hz": -489.9},  # the slow class: the blind-band cell
    "slow_cw_2": {"kind": "cw", "f_hz": -488.0},  # the identifiable cell
    "slow_envelope": {"kind": "slow_noise", "bw_hz": 2.0e6, "env_sd_db": 3.0, "env_fc_hz": 0.1, "env_p": 2.0},
    "p1_screen": {"kind": "screen", "screen_sigma_rad": 0.6, "screen_fc_hz": 1.0, "screen_p": 2.5},  # E5's P1
    "p2_screen": {"kind": "screen", "screen_sigma_rad": 0.1, "screen_fc_hz": 1.0, "screen_p": 2.5},  # P2
    "p3_clock": {"kind": "phase_noise", "sigma_rad": 0.875, "fc_hz": 1.0, "alpha": 3.0, "after_ghosts": 1.0},  # P3
    "p4_clock": {"kind": "phase_noise", "sigma_rad": 0.146, "fc_hz": 1.0, "alpha": 3.0, "after_ghosts": 1.0},  # P4
}
RULES_BLOCKS = {  # (realizations, mode, layout, scored ghosts, cells: family -> levels or None)
    "main": ((1, 21), "A", "data", (0, 1), {"noise": [60.0, 65.0, 70.0], "swept_cw": [60.0, 65.0, 70.0],
                                            "cw": [50.0, 55.0, 60.0]}),  # the main cells, the CW at its own levels
    "chirp": ((1, 21), "A", "data", (0, 1), {"chirp": [70.0]}),  # the chirp at 70, a near-null control
    "oracle": ((22, 51), "A", "data", (0, 1), {"noise": [70.0]}),  # the K = 51 subset, nested: 22-51 added
    "mode_b": ((1, 5), "B", "data", (0, 1), {"noise": [70.0], "cw": [60.0], "swept_cw": [70.0]}),  # the CW at 60
    "slow": ((1, 21), "A", "slow", (0,), {"slow_cw_0p1": [50.0], "slow_cw_2": [50.0], "slow_envelope": [60.0]}),
    "e5": ((1, 10), "A", "data", (0, 1), {"p1_screen": None, "p2_screen": None, "p3_clock": None, "p4_clock": None,
                                          "noise": [50.0]}),  # E5: P1-P4 and N50, K = 10 each
}  # fmt: skip
RULES_CLEAN = {"data": 5, "slow": 5}  # realizations 1-5 in the main and the slow layout
RULES_SIZE = {"main": 189, "chirp": 21, "oracle": 30, "slow": 63, "mode_b": 15, "clean": 10, "e5": 50}  # units
RUN3_SURVEY_A = "/srv/gnss/results/E2/9650dc00e766/units/survey-A/survey.json"  # segment A only (B is held out)
RUN3_SURVEY_A_SHA256 = "3804b47b5cddfbec65a9fb1dfd8820bd2cd50e3bcec5fe81931913151da989dc"


def test_e4_cal_holds_every_block_family_clean_twin_and_its_size(tmp_path: Path) -> None:
    """E4-cal.yaml holds RULES_* above, E2-v3's receiver, front end and timing, and the check on run 3's survey A."""
    text = (REPO / "experiments" / "E4-cal.yaml").read_text()
    cal = yaml.safe_load(text)
    v3 = yaml.safe_load((REPO / "experiments" / "E2-v3.yaml").read_text())
    assert cal["id"] == "E4" and cal["config_set"] == "A" and cal["seed"] == 20261029 and cal["confirmatory"] is True
    assert cal["segments"] == {"A": v3["segments"]["A"]}
    for k in ("template", "decim", "fir_taps", "frontend_bw_hz", "quant", "receiver_patch", "max_channels",
              "min_locked_real", "min_cn0_dbhz", "survey_channels", "warmup_s", "pre_window_s", "onset_s", "ghosts",
              "receiver_overrides", "timeout_s"):  # fmt: skip
        assert cal[k] == v3[k], k
    assert cal["receiver_patch"] == PATCH_ID and cal["mode_b"] == {"tau_s": v3["mode_b"]["tau_s"]}
    assert cal["code_offsets"] == {"k": 51, "min_sep_chips": 2.0}
    assert cal["levels_db_hz"] == [50.0, 55.0, 60.0, 65.0, 70.0]  # every level a block uses; 70 sets the scale
    assert {k: dict(v) for k, v in cal["families"].items()} == RULES_FAMILIES
    assert {k: v for k, v in v3["families"].items()} == {k: RULES_FAMILIES[k] for k in v3["families"]}
    assert set(cal["blocks"]) == set(RULES_BLOCKS)
    for tag, (rs, mode, layout, scored, cells) in RULES_BLOCKS.items():
        b = cal["blocks"][tag]
        got = (tuple(b["realizations"]) if "realizations" in b else (1, int(b["K"])), b.get("mode", "A"),
               b.get("ghosts", "data"), tuple(b.get("scored_ghosts", (0, 1))), b["cells"])  # fmt: skip
        assert got == (rs, mode, layout, scored, cells), tag
    seed_blocks = {tag: b["seed_block"] for tag, b in cal["blocks"].items()}
    assert seed_blocks["oracle"] == seed_blocks["mode_b"] == seed_blocks["main"]  # nested and on mode A's draws
    assert len({seed_blocks[t] for t in ("main", "chirp", "slow", "e5")}) == 4  # their own blocks
    assert cal["clean"] == RULES_CLEAN
    sc = cal["survey_check"]
    assert sc["reference"]["A"]["sha256"] == RUN3_SURVEY_A_SHA256 and sc["doppler_tol_hz"] == 1.0
    assert sc["reference"]["A"]["ghosts"] == [[32, 1510.0], [31, -2440.0]] and sc["cw_family"] == "cw"
    assert sc["reference"]["A"]["path"] == RUN3_SURVEY_A  # its SHA-256 checked at runtime where present
    assert not re.search(r"\bl\.\s?\d", text)  # no citation by line number, which moves
    for fam, beat in (
        ("cw", 7.0),
        ("slow_cw_0p1", 0.1),
        ("slow_cw_2", 2.0),
    ):  # f_J = wrap(f_g0 + beat)
        assert cal["families"][fam]["f_hz"] == pytest.approx(e4.wrap_hz(1510.0 + beat), abs=1e-9)
        assert e4.beat_hz(cal["families"][fam]["f_hz"], 1510.0) == pytest.approx(beat, abs=1e-9)
    assert "NOT COMPLETE" not in text  # every block is in
    units = e4.plan_e4(cal, segment(tmp_path, cal))
    by_block = {tag: sum(u.block == tag for u in units) for tag in (*RULES_BLOCKS, "clean")}
    assert by_block == RULES_SIZE and len(units) == 328 + 50
    e4.check_spec(cal)


@pytest.mark.data
def test_the_survey_reference_is_run_3s_survey_a() -> None:
    """E4-cal.yaml's pinned copy against run 3's survey file, by SHA-256 and value; skipped where the file is absent."""
    path = Path(RUN3_SURVEY_A)
    if not path.is_file():
        pytest.skip("run 3's results are not on this machine")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == RUN3_SURVEY_A_SHA256
    survey = json.loads(path.read_text())
    ref = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())["survey_check"]["reference"]["A"]
    assert [[g["prn"], g["doppler_hz"]] for g in survey["ghosts"]] == ref["ghosts"]


# --------------------------------------------------------------------------------------------- the survey check
GHOSTS_A = ((32, 1510.0), (31, -2440.0))
SATS_A = {4: -2002.482177734375, 6: -2779.141357421875, 7: 3458.1865234375, 9: -112.07771301269531,
          11: -176.279541015625, 16: 2406.192626953125, 26: -117.80834197998047}  # fmt: skip


def test_survey_refusals_agree_with_the_rules_reference_form() -> None:
    """survey_refusals on test_p3_rules.py's cases, at f_J = wrap(1510 + 7) = -483 Hz; 10 Hz is choose_ghost's grid."""
    f_j = e4.wrap_hz(1510.0 + 7.0)
    assert f_j == pytest.approx(-483.0)
    assert e4.beat_hz(f_j, 1510.0) == pytest.approx(7.0) and e4.beat_hz(f_j, -2440.0) == pytest.approx(-43.0)
    assert e4.survey_refusals(GHOSTS_A, GHOSTS_A, SATS_A, f_j, 1.0) == []
    moved = ((32, 1520.0), GHOSTS_A[1])
    assert e4.survey_refusals(GHOSTS_A, moved, SATS_A, f_j, 1.0) == ["ghosts"]
    assert "ghosts" in e4.survey_refusals(GHOSTS_A, ((30, 1510.0), GHOSTS_A[1]), SATS_A, f_j, 1.0)  # another PRN
    near_zero = {**SATS_A, 7: f_j - 40.0}
    assert e4.survey_refusals(GHOSTS_A, GHOSTS_A, near_zero, f_j, 1.0) == ["real satellite within 50 Hz of zero beat"]
    assert e4.survey_refusals(GHOSTS_A, GHOSTS_A, {**SATS_A, 7: SATS_A[7] + 0.4}, f_j, 1.0) == []
    assert "ghost beat within 400 Hz of the Nyquist" in e4.survey_refusals(GHOSTS_A, GHOSTS_A, SATS_A, 0.0, 1.0)
    # only the code line fails: f_J = +1517 Hz gives the same beats as -483 Hz (wrap), on PRN 32's weak k = 0 line
    assert e4.survey_refusals(GHOSTS_A, GHOSTS_A, SATS_A, 1517.0, 1.0) == ["atypical code line"]
    # the 1 Hz Doppler tolerance at its edge: 0.9 Hz off passes, 1.5 Hz off refuses
    assert e4.survey_refusals(GHOSTS_A, ((32, 1510.9), GHOSTS_A[1]), SATS_A, f_j, 1.0) == []
    assert e4.survey_refusals(GHOSTS_A, ((32, 1511.5), GHOSTS_A[1]), SATS_A, f_j, 1.0) == ["ghosts"]
    db = {p: 10 * np.log10(e4.line_power(p, f, f_j)) for p, f in GHOSTS_A}
    assert db[32] == pytest.approx(-28.79, abs=0.02) and db[31] == pytest.approx(-31.97, abs=0.02)
    assert 10 * np.log10(e4.line_power(32, 1510.0, 1517.0)) < 10 * np.log10(1 / 1023) - 25  # the unwrapped line


@pytest.mark.parametrize(("ghost0", "sat9", "cw_hz", "why"), [(1520.0, -112.1, -483.0, "ghosts"),
                                                              (1510.0, -483.0 - 40.0, -483.0, "zero beat"),
                                                              (1510.0, -112.1, 1517.0, "atypical code line")],
                         ids=["a-ghost-moved", "a-satellite-near-zero-beat", "an-atypical-code-line"])  # fmt: skip
def test_run_e4_refuses_a_survey_that_moves_a_ghost_or_breaks_the_cw_criteria(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ghost0: float, sat9: float, cw_hz: float, why: str
) -> None:
    """Checked before any unit. The CW at +1517 Hz (the unwrapped 7 Hz form) keeps every beat of -483 Hz but falls on
    PRN 32's line about 25 dB below 1/1023: the code-line criterion alone."""
    seg = segment(tmp_path)
    g = seg.ghosts[0]
    ghosts = [dataclasses.replace(g, params={**g.params, "doppler_hz": ghost0}), seg.ghosts[1]]
    moved = dataclasses.replace(seg, ghosts=ghosts, expected_doppler_hz={**seg.expected_doppler_hz, 9: sat9,
                                                                          32: ghost0})  # fmt: skip
    rx = FakeRx(moved)
    run_dir = tmp_path / "results" / "E4" / "x"
    started(run_dir, "2026-11-07T08:00:00+00:00")
    fake_world(monkeypatch, tmp_path, rx)
    spec = {**SMALL, "families": {**SMALL["families"], "cw": {"f_hz": cw_hz}}}
    with pytest.raises(e4.SurveyRefused, match=why):
        e4.run_e4(spec, run_dir)
    assert rx.calls == []


GHOSTS_B = ((30, 1430.0), (29, -2620.0))  # run 3's survey of segment B (survey-B/survey.json)
SATS_B = {1: -3053.8994140625, 2: -3120.1865234375, 3: 927.0399169921875, 17: -1257.2662353515625,
          19: 482.710205078125, 28: 1617.554931640625, 32: -2829.1845703125}  # fmt: skip
AMENDMENT_1 = {"sat_clear_hz": 45.0, "line_tol_db": 4.0}  # the amended CW-criteria bounds set B starts under


def test_segment_b_fails_two_cw_criteria_as_frozen_and_passes_amendment_1s_bounds() -> None:
    """At f_J = wrap(1430 + 7) = 437 Hz on run 3's survey of segment B, real PRN 19 beats 45.7 Hz from zero and ghost
    0's line is 3.83 dB above a C/A line's mean: the frozen criteria (50 Hz, 3 dB) refuse and the amended bounds (45 Hz,
    4 dB) admit exactly that survey."""
    f_j = e4.wrap_hz(GHOSTS_B[0][1] + 7.0)
    assert f_j == 437.0
    assert e4.beat_hz(f_j, SATS_B[19]) == pytest.approx(-45.71, abs=0.01)
    lines = [10 * np.log10(e4.line_power(p, f, f_j) * 1023) for p, f in GHOSTS_B]
    assert lines == pytest.approx([3.83, -1.46], abs=0.01)
    frozen = ["real satellite within 50 Hz of zero beat", "atypical code line"]
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0) == frozen
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0, **e4.SURVEY_BOUNDS) == frozen
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0, **AMENDMENT_1) == []
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0, sat_clear_hz=45.0) == ["atypical code line"]
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0, line_tol_db=4.0) == frozen[:1]
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0, sat_clear_hz=45.8, line_tol_db=4.0) == [
        "real satellite within 45.8 Hz of zero beat"]  # fmt: skip
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0, sat_clear_hz=45.0, line_tol_db=3.8) == [
        "atypical code line"]  # fmt: skip
    near = {**SATS_B, 19: f_j + 44.0}
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, near, f_j, 1.0, **AMENDMENT_1) == [
        "real satellite within 45 Hz of zero beat"]  # fmt: skip
    # at a bound itself the survey passes, as under the frozen rule ("within", "more than")
    at_45 = {**SATS_B, 19: f_j + 45.0}
    assert e4.beat_hz(f_j, at_45[19]) == -45.0
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, at_45, f_j, 1.0, **AMENDMENT_1) == []
    line = abs(e4.line_db(*GHOSTS_B[0], f_j))
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0, sat_clear_hz=45.0, line_tol_db=line) == []
    assert e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, f_j, 1.0, sat_clear_hz=45.0,
                              line_tol_db=float(np.nextafter(line, 0.0))) == ["atypical code line"]  # fmt: skip
    moved = ((30, 1440.0), GHOSTS_B[1])
    assert "ghosts" in e4.survey_refusals(GHOSTS_B, moved, SATS_B, f_j, 1.0, **AMENDMENT_1)
    assert "ghost beat within 400 Hz of the Nyquist" in e4.survey_refusals(GHOSTS_B, GHOSTS_B, SATS_B, 1430.0 + 450.0,
                                                                           1.0, **AMENDMENT_1)  # fmt: skip


def with_bounds(bounds: Any, spec: dict[str, Any] = SPEC) -> dict[str, Any]:
    return {**spec, "survey_check": {**spec["survey_check"], "bounds": bounds}}


def test_the_survey_check_takes_a_specs_bounds_and_records_them_with_the_lines(tmp_path: Path) -> None:
    """A spec's survey_check.bounds replaces the CW criteria's bounds it names; the record then holds the bounds used
    and each ghost's code line, in dB over a C/A line's mean. A real satellite 40 Hz from zero beat refuses at the
    frozen 50 Hz and at 41, and passes at 39. Without the key: the frozen bounds, and neither field."""
    seg = segment(tmp_path)
    f_j = float(SPEC["families"]["cw"]["f_hz"])
    near = dataclasses.replace(seg, expected_doppler_hz={**seg.expected_doppler_hz, 9: f_j - 40.0})
    with pytest.raises(e4.SurveyRefused, match="within 50 Hz of zero beat"):
        e4.check_survey(SPEC, near)
    with pytest.raises(e4.SurveyRefused, match="within 41 Hz of zero beat"):
        e4.check_survey(with_bounds({"sat_clear_hz": 41.0}), near)
    rec = e4.check_survey(with_bounds({"sat_clear_hz": 39.0}), near)
    assert rec["bounds"] == {"sat_clear_hz": 39.0, "line_tol_db": 3.0}
    want = [10 * np.log10(e4.line_power(int(g.params["prn"]), float(g.params["doppler_hz"]), f_j) * 1023)
            for g in seg.ghosts]  # fmt: skip
    assert rec["ghost_lines_db"] == pytest.approx(want, abs=1e-12) and all(abs(x) < 3.0 for x in want)
    plain = e4.check_survey(SPEC, seg)
    assert "bounds" not in plain and "ghost_lines_db" not in plain
    assert {k: v for k, v in e4.check_survey(with_bounds({"line_tol_db": 4.0}), seg).items() if k in plain} == plain


@pytest.mark.parametrize("bad", [{}, [], "45", {"sat_clear_hz": 0.0}, {"sat_clear_hz": -1.0}, {"line_tol_db": "4"},
                                 {"line_tol_db": float("nan")}, {"line_tol_db": float("inf")}, {"sat_clear_hz": True},
                                 {"nyquist_hz": 300.0}, {"sat_clear_hz": 45.0, "ghosts": 2.0}])  # fmt: skip
def test_a_spec_with_bounds_that_are_not_the_cw_criterias_is_refused(bad: Any) -> None:
    """survey_check.bounds names sat_clear_hz or line_tol_db, each a positive finite number: the ghosts' place and
    their distance from the Nyquist are never amended."""
    with pytest.raises(ValueError, match="survey_check: bounds"):
        e4.check_spec(with_bounds(bad))
    e4.check_spec(with_bounds(dict(AMENDMENT_1)))
    e4.check_spec(with_bounds({"sat_clear_hz": 45}))


@pytest.mark.parametrize("state", ["absent", "matches", "differs"])
def test_the_pinned_survey_is_checked_by_sha256_when_its_file_is_present(tmp_path: Path, state: str) -> None:
    """A present file with another SHA-256 is refused; an absent one (the public tree) is recorded as not checked."""
    path = tmp_path / "survey.json"
    if state != "absent":
        path.write_text('{"ghosts": []}\n' if state == "matches" else '{"ghosts": [1]}\n')
    sha = hashlib.sha256(b'{"ghosts": []}\n').hexdigest()
    sc = {**SPEC["survey_check"], "reference": {"A": {"path": str(path), "sha256": sha,
                                                       "ghosts": [[32, 1510.0], [31, -2440.0]]}}}  # fmt: skip
    spec = {**SPEC, "survey_check": sc}
    seg = segment(tmp_path)
    if state == "differs":
        with pytest.raises(e4.SurveyRefused, match="SHA-256"):
            e4.check_survey(spec, seg)
        return
    rec = e4.check_survey(spec, seg)
    assert rec["reference_file"] == ("not present" if state == "absent" else "sha256 verified")


def test_a_spec_without_the_survey_check_or_with_an_unwrapped_cw_is_refused() -> None:
    with pytest.raises(ValueError, match="survey_check"):
        e4.check_spec({k: v for k, v in SPEC.items() if k != "survey_check"})
    for bad in ({"kind": "cw", "beat_hz": 0.2, "beat_ghost": 0}, {"kind": "cw"}):
        with pytest.raises(ValueError, match="f_hz"):
            e4.check_spec({**SPEC, "families": {**SPEC["families"], "beat": bad}})


# ----------------------------------------------------------------------------------------------------- held out
def new_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    return repo


def commit(repo: Path, rel: str, text: str, date: str) -> str:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(text)
    git(repo, "add", rel)
    git(repo, "commit", "-q", "-m", f"add {rel}", date=date)
    return git(repo, "rev-parse", "HEAD").strip()


FROZEN = "status: frozen\nd20: the pre-registration\n"
D20_YAML = yaml.safe_dump({"d20_date": "2026-11-20", "freeze_commit": "0" * 40, "note_sha256": "0" * 64,
                           "manifest_sha256": "0" * 64, "e4_cal_run_id": "E4/632fbcf2cf02",
                           "e4_cal_analysis_commit": "0" * 40})  # fmt: skip


def enter_d20(repo: Path, date: str) -> None:
    """Enter the freeze (d20): the preregistration committed frozen, then registry/d20.yaml."""
    commit(repo, e4.PREREGISTRATION_FILE, FROZEN, date)
    commit(repo, e4.D20_FILE, D20_YAML, date)


@pytest.mark.parametrize("state", ["absent", "untracked", "draft", "modified", "frozen"])
def test_d20_exists_only_as_a_committed_frozen_preregistration(tmp_path: Path, state: str) -> None:
    """The freeze (d20) is registry/preregistration.yaml committed at HEAD, unchanged in the working tree, with status:
    frozen. registry/d20.yaml is in place throughout (its own states: test_e4_preregistered_b.py)."""
    repo = new_repo(tmp_path)
    commit(repo, e4.D20_FILE, D20_YAML, "2026-11-01T10:00:00+00:00")
    rel = e4.PREREGISTRATION_FILE
    if state == "untracked":
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(FROZEN)
    elif state != "absent":
        commit(repo, rel, "status: draft\n" if state == "draft" else FROZEN, "2026-11-02T10:00:00+00:00")
    if state == "modified":
        (repo / rel).write_text(FROZEN + "extra: 1\n")
    assert e4.d20_exists(repo) is (state == "frozen")


def b_spec(kind: str) -> dict[str, Any]:
    if kind == "segment B":
        return {**SPEC, "segments": {"A": SEGMENT_B}}
    if kind == "B recording":
        return {**SPEC, "segments": {"A": {**SEGMENT_A, "interval": "fake-on-b"}}}
    if kind == "set B":
        return {**SPEC, "config_set": "B", e4.RESERVE_KEY: {"extra_entries": 2}}  # set B runs under the reserve rule
    return {**SPEC, "families": {**SPEC["families"], "burst": {"kind": "pulsed_noise", "bw_hz": 2.0e4, "prf_hz": 10.0,
                                                               "duty": 0.1}}}  # fmt: skip


HELD = ["segment B", "B recording", "set B", "pulsed"]


@pytest.fixture
def b_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second interval on segment B's recording (any interval on it is held out, not only the registered one)."""
    real = e4.load_intervals()
    fake = {**real["fgi-jt2023-JT23_16.1.1_L1_E1-clean"], "interval_id": "fake-on-b", "sample_end": 1000}
    monkeypatch.setattr(e4, "load_intervals", lambda: {**real, "fake-on-b": fake})


@pytest.mark.parametrize("kind", HELD)
def test_the_held_out_split_and_pulsed_units_are_refused_before_the_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, b_interval: None, kind: str
) -> None:
    """Segment B (any interval of its recording), set B and any pulsed family; run_e4 refuses before the survey."""
    repo = new_repo(tmp_path)
    with pytest.raises(e4.HeldOut):
        e4.refuse_heldout(b_spec(kind), repo=repo)
    monkeypatch.setattr(e4, "REPO", repo)
    monkeypatch.setattr(e2, "_segment_survey", lambda ctx, key: pytest.fail("the recording was read"))
    run_dir = tmp_path / "results" / "E4" / "x"
    run_dir.mkdir(parents=True)
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    with pytest.raises(e4.HeldOut):
        e4.run_e4(b_spec(kind), run_dir)


@pytest.mark.parametrize("kind", HELD)
def test_after_the_freeze_the_held_out_split_is_allowed(tmp_path: Path, b_interval: None, kind: str) -> None:
    repo = new_repo(tmp_path)
    enter_d20(repo, "2026-11-20T10:00:00+00:00")
    e4.refuse_heldout(b_spec(kind), repo=repo)
    e4.refuse_heldout(SPEC, repo=repo)


def test_a_spec_must_name_its_configuration_set(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    with pytest.raises(ValueError, match="config_set"):
        e4.refuse_heldout({k: v for k, v in SPEC.items() if k != "config_set"}, repo=repo)
    with pytest.raises(ValueError, match="config_set"):
        e4.refuse_heldout({**SPEC, "config_set": "C"}, repo=repo)


# --------------------------------------------------------------------------------------------- pre-registration
RULES_AT, S39_AT = "2026-11-05T10:00:00+00:00", "2026-11-06T10:00:00+00:00"


def prereg_repo(tmp: Path) -> tuple[Path, dict[str, str]]:
    repo = new_repo(tmp)
    shas = {"rules": commit(repo, e4.RULES_DOC, "# R-P3-0 to R-P3-9\n", RULES_AT),
            "s39": commit(repo, e4.S39_RESULT, '{"bar": 0.1}\n', S39_AT)}  # fmt: skip
    return repo, shas


def started(run_dir: Path, when: str, *, confirmatory: bool = False) -> None:
    """started.json as `gnssaudit run` writes it: the code version, the start and the effective confirmatory flag."""
    run_dir.mkdir(parents=True, exist_ok=True)
    rec = {"git_describe": "abc", "started_utc": when, "confirmatory": confirmatory}
    (run_dir / "started.json").write_text(json.dumps(rec) + "\n")


@pytest.mark.parametrize(
    ("when", "late"),
    [
        ("2026-11-05T12:00:00+00:00", "s39"),
        ("2026-11-06T10:00:00+00:00", "s39"),
        ("2026-11-04T12:00:00+00:00", "rules"),
    ],
)
def test_a_confirmatory_e4_refuses_a_late_s39_or_late_rules(tmp_path: Path, when: str, late: str) -> None:
    """s39's null and the rules must be committed strictly before started_utc: a commit in the same second is late."""
    repo, _ = prereg_repo(tmp_path)
    started(tmp_path / "run", when)
    path = e4.S39_RESULT if late == "s39" else e4.RULES_DOC
    with pytest.raises(e4.PreregistrationError, match=path.split("/")[-1].split(" ")[0]):
        e4.record_preregistration(tmp_path / "run", repo=repo)


def test_a_confirmatory_e4_records_both_commits_and_hashes_in_started_json(tmp_path: Path) -> None:
    repo, shas = prereg_repo(tmp_path)
    run = tmp_path / "run"
    started(run, "2026-11-07T08:00:00+00:00")
    rec = e4.record_preregistration(run, repo=repo, pins={})
    for key, rel in (("s39", e4.S39_RESULT), ("rules", e4.RULES_DOC)):
        assert rec[key]["path"] == rel and rec[key]["commit"] == shas[key]
        assert rec[key]["sha256"] == hashlib.sha256((repo / rel).read_bytes()).hexdigest()
    assert rec["s39"]["committed_utc"] == S39_AT
    first = json.loads((run / "started.json").read_text())
    assert first == {"git_describe": "abc", "started_utc": "2026-11-07T08:00:00+00:00", "confirmatory": False,
                     "preregistered": rec}  # fmt: skip
    assert e4.record_preregistration(run, repo=repo, pins={}) == rec  # a resume checks again and changes nothing
    assert json.loads((run / "started.json").read_text()) == first


@pytest.mark.parametrize("state", ["missing", "untracked", "modified"])
def test_a_confirmatory_e4_refuses_an_s39_that_is_not_its_commit(tmp_path: Path, state: str) -> None:
    repo = new_repo(tmp_path)
    commit(repo, e4.RULES_DOC, "# rules\n", RULES_AT)
    if state == "modified":
        commit(repo, e4.S39_RESULT, '{"bar": 0.1}\n', S39_AT)
        (repo / e4.S39_RESULT).write_text('{"bar": 0.2}\n')
    elif state == "untracked":
        (repo / e4.S39_RESULT).parent.mkdir(parents=True)
        (repo / e4.S39_RESULT).write_text('{"bar": 0.1}\n')
    started(tmp_path / "run", "2026-11-07T08:00:00+00:00")
    with pytest.raises(e4.PreregistrationError, match="s39"):
        e4.record_preregistration(tmp_path / "run", repo=repo)


def test_a_resume_refuses_preregistered_files_that_changed_since_the_start(tmp_path: Path) -> None:
    repo, _ = prereg_repo(tmp_path)
    run = tmp_path / "run"
    started(run, "2026-11-07T08:00:00+00:00")
    rec = e4.record_preregistration(run, repo=repo, pins={})
    first = json.loads((run / "started.json").read_text())
    first["preregistered"]["s39"]["sha256"] = "0" * 64
    (run / "started.json").write_text(json.dumps(first))
    with pytest.raises(e4.PreregistrationError, match="since the run started"):
        e4.record_preregistration(run, repo=repo, pins={})
    assert rec["s39"]["sha256"] != "0" * 64


def test_s39s_pin_is_the_rules_and_the_committed_jsons() -> None:
    """One pin, test_p3_rules.py's S39_SHA256, and the s39 JSON in the tree hashes to it."""
    from tests.unit.test_p3_rules import S39_SHA256

    assert e4.S39_SHA256 == S39_SHA256 and e4.PINNED == {"s39": S39_SHA256}
    s39 = REPO / e4.S39_RESULT
    assert hashlib.sha256(s39.read_bytes()).hexdigest() == S39_SHA256


def test_a_confirmatory_start_refuses_an_s39_that_is_not_the_rules_pin(tmp_path: Path) -> None:
    """An s39 committed in time but not the pinned JSON; it passes under its own pin, so the refusal is the pin's."""
    repo, _ = prereg_repo(tmp_path)
    run = tmp_path / "run"
    started(run, "2026-11-07T08:00:00+00:00")
    with pytest.raises(e4.PreregistrationError, match="pin"):
        e4.record_preregistration(run, repo=repo)
    own = hashlib.sha256((repo / e4.S39_RESULT).read_bytes()).hexdigest()
    assert e4.record_preregistration(run, repo=repo, pins={"s39": own})["s39"]["sha256"] == own


def test_run_e4_checks_the_preregistration_before_any_unit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = prereg_repo(tmp_path)
    monkeypatch.setattr(e4, "REPO", repo)
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e2, "_segment_survey", lambda ctx, key: pytest.fail("a unit ran"))
    run_dir = tmp_path / "results" / "E4" / "x"
    started(run_dir, "2026-11-06T09:00:00+00:00")
    with pytest.raises(e4.PreregistrationError, match="s39"):
        e4.run_e4({**SPEC, "confirmatory": True}, run_dir)


# ------------------------------------------------------------------------------------------------ fake twins
A_I = 4.0e4


def fake_tracks(seg: e2.Segment, u: e4.Unit, ds: list[Disturbance], *, junk: bool = False,
                reset_at: float | None = None, reset_ghost: int = 0, start_at: float | None = None,
                real_jitter_cyc: float = 0.0) -> dict[int, pa.Table]:  # fmt: skip
    """Per channel a TRACK_STREAM dump on the segment's clock, each ghost's phase from the unit's own ghosts
    (ghost_specs(ds)): reported phase = theta + 2 pi e. e is a thermal part drawn per (layout, realization, channel),
    the same in a jammed twin and its clean twin, plus after the onset a jammer part drawn from the unit's seed. With
    `junk`, every column the reduced set leaves out holds noise; `reset_at` puts a 0.7-cycle phase step (a new arc) in
    ghost `reset_ghost`; `start_at` starts the first real channel's records there; `real_jitter_cyc` adds white noise
    of that SD to every real channel's discriminator (its real channels no longer equal the clean twin's)."""
    specs = dict(zip(seg.ghost_ch, ghost_specs(ds), strict=True))
    onset = seg.t0 + 13.0
    k = np.arange(1, N_REC + 1)
    out = {}
    for ch, (_, _, prn) in seg.channels.items():
        stamps = (10 * k + 2 * ch).astype(np.uint64)
        t = CLOCK.file_time(stamps)
        rng = np.random.default_rng([u.realization, ch, 0 if u.layout == "data" else 1])
        e = 0.002 * rng.standard_normal(k.size)
        m, d = 0.05 * rng.standard_normal(k.size), 0.05 * rng.standard_normal(k.size)
        bits = np.repeat(np.where(rng.random(k.size // 20 + 1) < 0.5, -1.0, 1.0), 20)[: k.size]
        if u.block != "clean":
            e = e + (t >= onset) * 0.004 * np.random.default_rng([u.seed % 2**32, ch]).standard_normal(k.size)
        if reset_at is not None and ch == seg.ghost_ch[reset_ghost]:
            e = e + 0.7 * (t >= reset_at)
        if ch in specs:
            theta = ghost_phase_rad(specs[ch], np.rint(CLOCK.native_index(stamps)).astype(np.int64), FS)
            if specs[ch].dataless:
                bits = np.ones(k.size)
        else:
            theta = 2 * np.pi * 100.0 * t
        p = A_I * bits * (1 + m) * np.exp(1j * d)
        dip = (t >= 19.0) & (t < 21.0)  # a real channel's and a ghost's lock under GNSS-SDR's 0.7, one window
        lock = np.where(dip & (ch in (0, 3)), 0.5, 0.95)
        noise = np.random.default_rng([u.realization, ch, 7]).standard_normal(k.size) if junk else np.zeros(k.size)
        jitter_sd = 0.0 if ch in specs else real_jitter_cyc
        jitter = jitter_sd * np.random.default_rng([u.realization, ch, 9]).standard_normal(k.size)
        n = k.size
        cols = {name: None for name in TRACK_STREAM.names} | {
            "run_id": [u.name] * n, "channel": np.full(n, ch), "sys": ["G"] * n, "prn": np.full(n, prn),
            "signal": ["1C"] * n, "k": k, "sample_count": stamps, "t_rx_s": t, "abs_e": 0.5 * np.abs(p),
            "abs_p": np.abs(p), "abs_l": 0.5 * np.abs(p), "abs_ve": noise, "abs_vl": noise, "prompt_i": p.real,
            "prompt_q": p.imag, "acc_phase_rad": -(theta + 2 * np.pi * e), "acc_phase_rad_f32": noise,
            "dop_hz": np.full(n, seg.expected_doppler_hz[prn]), "dop_rate_hzps": noise, "code_freq_chips": noise,
            "carr_err": d / (2 * np.pi) + jitter, "carr_err_filt": noise,
            "code_err_chips": 0.01 * rng.standard_normal(n),
            "code_err_filt": noise, "cn0_dbhz": np.full(n, 45.0), "lock_test": lock,
            "t_int_s": np.full(n, 1e-3),
        }  # fmt: skip
        tab = build(TRACK_STREAM, cols, n)
        if start_at is not None and ch == seg.real[0]:
            tab = tab.filter(pa.array(t >= start_at))
        out[ch] = tab
    return out


class FakeRx:
    """e2._inject_receive replaced: a Twin of fake_tracks for the unit's own disturbance list, recorded per unit."""

    def __init__(self, seg: e2.Segment, **special: dict[str, Any]) -> None:
        self.seg, self.special, self.calls = seg, special, []

    def __call__(self, ctx: e2.Context, u: Any, *, keep: Path | None = None, ds: Any = None, max_attempts: int = 0,
                 free_failed_dumps: bool = False) -> tuple[Twin, None]:  # fmt: skip
        assert ds is not None and keep is None
        assert max_attempts == ctx.spec["rx_attempts"] and free_failed_dumps
        self.calls.append((u.name, list(ds)))
        tracks = fake_tracks(self.seg, u, list(ds), **self.special.get(u.name, {}))
        obs = track_as_obs(tracks[0], source_id="e4", receiver_id=u.name)
        report = InjectionReport(1.0, {}, 0, hashlib.sha256(u.name.encode()).hexdigest(), "", N_REC * 10, (),
                                 {"total": 0.25})  # fmt: skip
        art = RunArtifacts(ctx.work / u.name, "cfg", ctx.work / "log", 0, {}, None, 0.5)
        return Twin(u.name, report, art, tracks, obs), None


SMALL = {**SPEC, "code_offsets": {"k": 3, "min_sep_chips": 2.0}, "clean": {"data": 2, "dataless": 1, "slow": 1},
         "blocks": {"main": {"seed_block": 10, "K": 3, "cells": {"noise": [70.0]}},
                    "slow": {"seed_block": 11, "K": 1, "ghosts": "dataless", "cells": {"envelope": [60.0]}},
                    "mixed": {"seed_block": 14, "K": 1, "ghosts": "slow", "scored_ghosts": [0],
                              "cells": {"envelope": [60.0]}},
                    "e5": {"seed_block": 12, "K": 2, "cells": {"clock": None, "scint": None}}}}  # fmt: skip


def fake_world(mp: pytest.MonkeyPatch, root: Path, rx: FakeRx) -> None:
    """The results root, /dev/shm, the survey and the injection-and-receiver of a fake run under `root`, with ample
    free space on its file system (the 40 GB reserve is checked against shutil.disk_usage; tests set it lower)."""
    disk_free(mp, 10**15)
    mp.setenv("GNSSAUDIT_RESULTS", str(root / "results"))
    mp.setattr(e2, "SHM_ROOT", root / "shm")
    mp.setattr(e2, "_segment_survey", lambda ctx, key: rx.seg)
    mp.setattr(e2, "_inject_receive", rx)


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, FakeRx, dict[str, Any]]:
    """run_e4 on SMALL with fake twins: main noise-70 r1-3 (r1, r2 with clean twins), a dataless slow unit with its
    clean twin, and E5's after-ghost phase and screen on r1-2. main r2's first ghost resets at 18 s (truth lost); main
    r3's first real channel starts 0.5 s before the first target (a short fit set). The fakes are in place for the
    run only."""
    root = tmp_path_factory.mktemp("e4")
    rx = FakeRx(segment(root, SMALL),
                **{"A-main-noise-70-A-r2": {"reset_at": 18.0}, "A-main-noise-70-A-r3": {"start_at": 14.5},
                   "A-mixed-envelope-60-A-r1": {"reset_at": 18.0, "reset_ghost": 1}})  # fmt: skip
    run_dir = root / "results" / "E4" / "fake"
    started(run_dir, "2026-11-07T08:00:00+00:00")
    with pytest.MonkeyPatch.context() as mp:
        fake_world(mp, root, rx)
        out = e4.run_e4(dict(SMALL), run_dir)
    return run_dir, rx, out.summary


def test_a_run_writes_reduced_columns_own_truth_and_obs_and_no_jammed_tracks(
    fake_run: tuple[Path, FakeRx, dict[str, Any]],
) -> None:
    run_dir, rx, s = fake_run
    names = {n for n, _ in rx.calls}
    assert names == set(s["units"]) and len(names) == 4 + 3 + 1 + 1 + 4
    for name in names:
        udir = run_dir / "units" / name
        files = set(json.loads((udir / "done.json").read_text())["files"])
        assert {"obs.parquet", "unit.json", "ghost_truth_ch2.parquet", "ghost_truth_ch3.parquet"} <= files
        if "-clean-" in name:  # clean twins keep their full tracks, as E2's do
            assert {f"track_ch{ch}.parquet" for ch in range(4)} <= files
            continue
        assert not any(f.startswith("track_ch") for f in files)
        for ch in range(4):
            cols = pq.read_schema(udir / f"iw_ch{ch}.parquet").names
            assert tuple(cols) == (e4.IW_GHOST_COLUMNS if ch in (2, 3) else e4.IW_REAL_COLUMNS)
        rec = json.loads((udir / "unit.json").read_text())
        assert rec["wall_s"] > 0 and rec["bytes"] == sum((udir / f).stat().st_size for f in files - {"unit.json"})
        assert rec["clock"] == {"fs_native_hz": FS, "sample_start": 0, "decim": DECIM, "delay": 0.0}


def test_truth_is_each_units_own_and_includes_the_after_ghost_phase(
    fake_run: tuple[Path, FakeRx, dict[str, Any]],
) -> None:
    """The fake's reported phase is the own ghost's theta (with the after-phase, 0.3 rad RMS, about 0.05 cycle) plus e:
    own truth equals e up to its ambiguity constant, to 1e-9 cycle; truth from seg.ghosts would be off by the
    after-phase."""
    run_dir, rx, _ = fake_run
    ds = dict(rx.calls)["A-e5-clock-A-r1"]
    seg = rx.seg
    u = e4.plan_e4(SMALL, seg)
    unit = next(x for x in u if x.name == "A-e5-clock-A-r1")
    tracks = fake_tracks(seg, unit, ds)
    for ch, g in zip(seg.ghost_ch, ghost_specs(ds), strict=True):
        truth = pq.read_table(run_dir / "units" / unit.name / f"ghost_truth_ch{ch}.parquet")
        stamps = tracks[ch].column("sample_count").to_numpy()
        e = -tracks[ch].column("acc_phase_rad").to_numpy() - ghost_phase_rad(g, stamps.astype(np.int64) * DECIM, FS)
        diff = truth.column("e_cyc").to_numpy() - e / (2 * np.pi)
        assert np.std(diff) < 1e-9
        plain = ghost_phase_rad(GhostSpec.of(seg.ghosts[seg.ghost_ch.index(ch)]), stamps.astype(np.int64) * DECIM, FS)
        after = ghost_phase_rad(g, stamps.astype(np.int64) * DECIM, FS) - plain
        assert np.std(after[truth.column("t_rx_s").to_numpy() > 15.0]) / (2 * np.pi) > 0.01  # the trap is visible


def test_c1_holds_where_a_clean_twin_exists_even_with_a_screen_or_an_after_phase(
    fake_run: tuple[Path, FakeRx, dict[str, Any]],
) -> None:
    """A screen or an after-phase is in the jammed ghost only, so C-1 reads the jammed track's truth against the clean
    twin's ghost (what the twin difference cancels), recorded so."""
    _, _, s = fake_run
    for name in ("A-main-noise-70-A-r1", "A-e5-clock-A-r2", "A-e5-scint-A-r1", "A-slow-envelope-60-A-r1"):
        c1 = s["units"][name]["ghost_check"]
        assert set(c1) == {"2", "3"}
        for v in c1.values():
            assert v["rms_cyc"] < 1e-9 and v["n"] > 9000, (name, v)
    assert s["units"]["A-e5-scint-A-r1"]["ghost_check"]["2"]["truth_ghost"] == "clean"
    assert s["units"]["A-main-noise-70-A-r1"]["ghost_check"]["2"]["truth_ghost"] == "own"
    assert s["units"]["A-main-noise-70-A-r3"]["ghost_check"] is None
    assert s["units"]["A-e5-scint-A-r1"]["identity_rule"] == "screen_bound"  # the screen runs from t = 0


def test_lost_truth_and_short_fit_sets_decide_and_flag_cells(fake_run: tuple[Path, FakeRx, dict[str, Any]]) -> None:
    """A cell keeps its truth with at most 1.0 s lost per ghost and unit: the reset at 18 s loses about 7 s on main r2.
    A channel with under 1 000 records before the first target for its bit-edge fit is flagged (here 500)."""
    _, _, s = fake_run
    assert s["units"]["A-main-noise-70-A-r2"]["lost_ghost_s"]["2"] == pytest.approx(7.0, abs=0.01)
    assert s["units"]["A-main-noise-70-A-r1"]["lost_ghost_s"]["2"] < 0.01
    main = s["cells"]["A-main-noise-70-A"]
    assert main["truth_kept"] is False and main["realizations"] == [1, 2, 3]
    assert s["cells"]["A-e5-clock-A"]["truth_kept"] is True
    fit = s["units"]["A-main-noise-70-A-r3"]["fit_set"]
    assert (
        fit["records"]["0"] == 500 and fit["short"] == ["0"] and s["short_fit_sets"] == {"A-main-noise-70-A-r3": ["0"]}
    )
    assert s["units"]["A-main-noise-70-A-r1"]["fit_set"]["short"] == []


def test_the_summary_holds_gates_ensembles_storage_and_the_label(fake_run: tuple[Path, FakeRx, dict[str, Any]]) -> None:
    run_dir, _, s = fake_run
    assert s["label"] == "conditional, exploratory; front-end premise unresolved"
    gates = s["gates"]
    assert {g.split("[")[0] for g in gates} == {"G-warmup-lock", "G-identity", "G-phase-precision"}
    assert all(g["passed"] for g in gates.values()), gates
    assert [n for _, n in s["ensembles"]["A-10-noise-70-A-data"]] == [f"A-main-noise-70-A-r{r}" for r in (1, 2, 3)]
    assert s["storage"]["jammed_bytes_median"] > 0 and s["timing"]["jammed_wall_s_median"] > 0
    assert set(s["seeds"]) >= {"jammer", "ghost", "code_offsets", "dither"}
    assert s["preregistered"] is None  # not confirmatory
    assert json.loads((run_dir / "summary.json").read_text())["label"] == s["label"]


def test_a_resume_redoes_nothing_and_refuses_a_changed_plan(
    fake_run: tuple[Path, FakeRx, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, rx, s = fake_run
    fake_world(monkeypatch, run_dir.parents[2], rx)
    calls = len(rx.calls)
    again = e4.run_e4(dict(SMALL), run_dir).summary
    assert len(rx.calls) == calls and again["cells"] == s["cells"]
    other = {**SMALL, "code_offsets": {"k": 3, "min_sep_chips": 3.0}}  # every name kept, every code phase changed
    with pytest.raises(RuntimeError, match="resume refused"):
        e4.run_e4(other, run_dir)


def test_reduced_columns_give_the_same_iw_as_full_ones(fake_run: tuple[Path, FakeRx, dict[str, Any]]) -> None:
    """The reduced columns (ghosts: prompt I/Q, abs E/L/P, code_err, C/N0, lock, sample_count; real channels: prompt
    I/Q, sample_count, C/N0, lock) hold every input of iw_windows_multi that E4 scores: against full tracks with noise
    in every column they leave out, the witness is bit-identical, on the ghosts under every option and on every channel
    without the amplitude step. iw_input re-derives t_rx_s from the unit's clock. A real channel carries no code_err,
    so the amplitude step on it is refused, not silently skipped."""
    run_dir, rx, _ = fake_run
    unit = next(x for x in e4.plan_e4(SMALL, rx.seg) if x.name == "A-clean-data-r1")
    full = fake_tracks(rx.seg, unit, dict(rx.calls)["A-clean-data-r1"], junk=True)
    rdir = run_dir.parent / "reduced-check"
    rdir.mkdir(exist_ok=True)
    (rdir / "unit.json").write_text((run_dir / "units" / unit.name / "unit.json").read_text())
    red = {}
    for ch, tab in full.items():
        pq.write_table(e4.reduced(tab, ghost=ch in rx.seg.ghost_ch), rdir / f"iw_ch{ch}.parquet")
        red[ch] = e4.iw_input(rdir, ch, rx.seg.ghost_ch)
        assert red[ch].column("t_rx_s").to_numpy().tobytes() == tab.column("t_rx_s").to_numpy().tobytes()
    loop = CarrierLoop.gnsssdr(35.0, 1e-3)
    targets = e4.iw_targets(13.0, 25.0, 2.0)
    ghosts = rx.seg.ghost_ch
    for cfg, outputs in ((IWConfig(), None), (IWConfig(dyn="pospart", common_mode="loo", causal=True), None),
                         (IWConfig(dyn="pospart", amp="code_err", common_mode="loo"), ghosts),
                         (IWConfig(causal=True, amp="code_err", common_mode="loo", fg_mult=8.0), ghosts)):  # fmt: skip
        a = iw_windows_multi({c: block_series(t) for c, t in full.items()}, targets, loop, cfg, outputs=outputs)
        b = iw_windows_multi({c: block_series(t) for c, t in red.items()}, targets, loop, cfg, outputs=outputs)
        assert a.num_rows == len(outputs or full) * targets.size
        for name in a.column_names:
            np.testing.assert_array_equal(a.column(name).to_numpy(zero_copy_only=False),
                                          b.column(name).to_numpy(zero_copy_only=False), err_msg=name)  # fmt: skip
        flagged = a.filter(pa.array((a.column("flags").to_numpy() & Flag.ASSUMPTION) > 0))
        assert set(flagged.column("channel").to_pylist()) == ({0, 3} if outputs is None else {3})  # lock is read
    with pytest.raises(ValueError, match="code_err"):
        iw_windows_multi({c: block_series(t) for c, t in red.items()}, targets, loop, IWConfig(amp="code_err"))


def test_a_jammed_unit_whose_dump_stamps_are_not_its_clocks_is_refused(tmp_path: Path) -> None:
    """A jammed unit keeps sample_count, not t_rx_s: iw_input gives t_rx_s back from the unit's clock, and the scorer
    joins predictions to ghost truth on the dump's t_rx_s exactly. So one ulp off on one real channel is refused when
    the unit is reduced, before anything is written."""
    seg = segment(tmp_path, SMALL)
    units = {u.name: u for u in e4.plan_e4(SMALL, seg)}
    u = units["A-main-noise-70-A-r3"]  # no clean twin
    ds = e4.disturbances(SMALL, seg, u)
    tracks = fake_tracks(seg, u, ds)
    ctx = e4.Context(SMALL, tmp_path / "run", tmp_path / "work", "x", None, {"A": seg}, {}, {}, {}, plan=units)
    udir = ctx.unit_dir(u.name)
    udir.mkdir(parents=True)
    files, _ = e4.reduce_e4_unit(ctx, u, Twin(u.name, None, None, tracks, None), ds)  # type: ignore[arg-type]
    assert {f"iw_ch{ch}.parquet" for ch in tracks} <= set(files)
    for f in udir.iterdir():
        f.unlink()
    ch = seg.real[0]
    tracks[ch] = one_ulp_off(tracks[ch])
    with pytest.raises(RuntimeError, match=f"channel {ch}: .*t_rx_s"):
        e4.reduce_e4_unit(ctx, u, Twin(u.name, None, None, tracks, None), ds)  # type: ignore[arg-type]
    assert not any(udir.iterdir())


def one_ulp_off(track: pa.Table, i: int = 777) -> pa.Table:
    """The track with record i's t_rx_s one ulp above the clock's."""
    t = track.column("t_rx_s").to_numpy()
    k = track.schema.get_field_index("t_rx_s")
    return track.set_column(k, "t_rx_s", pa.array(np.where(np.arange(t.size) == i, np.nextafter(t, 1e9), t)))


def test_iw_on_e4s_targets_keeps_sigma_constant_within_each_scored_row(
    fake_run: tuple[Path, FakeRx, dict[str, Any]],
) -> None:
    """IW's windows start at onset + settle on record time, the t0 score_windows uses, so a scored row's sigma-hat is
    one window's; check_sigma_constant guards it and refuses windows a second off."""
    run_dir, _, _ = fake_run
    udir = run_dir / "units" / "A-clean-data-r1"
    tracks = {ch: pq.read_table(udir / f"track_ch{ch}.parquet") for ch in range(4)}
    truth = pa.concat_tables([pq.read_table(udir / f"ghost_truth_ch{ch}.parquet") for ch in (2, 3)])
    obs = pa.concat_tables([track_as_obs(tracks[ch], source_id="e4", receiver_id="x") for ch in (2, 3)])
    loop = CarrierLoop.gnsssdr(35.0, 1e-3)
    series = {ch: block_series(e4.iw_input(udir, ch, (2, 3))) for ch in range(4)}
    for shift, ok in ((0.0, True), (1.0, False)):
        targets = e4.iw_targets(13.0 + shift, 25.0, 2.0)
        windows = iw_windows_multi(series, targets, loop, IWConfig(), outputs=[2, 3])
        stats = score_windows(IWModel(windows).predict(obs), truth, onset_s=13.0, settle_s=e2.SETTLE_S, window_s=2.0,
                              realization=1)  # fmt: skip
        if ok:
            e4.check_sigma_constant(stats, "IW")
        else:
            with pytest.raises(ValueError, match="not constant"):
                e4.check_sigma_constant(stats, "IW")


def test_iw_targets_are_whole_windows_from_onset_plus_settle() -> None:
    np.testing.assert_allclose(e4.iw_targets(55.0, 120.0, 2.0), 57.0 + 2.0 * np.arange(31))
    assert e4.iw_targets(55.0, 120.0, 5.0)[-1] == 112.0


def test_the_shm_guard_holds_each_e4_twin_in_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """E4 injects through e2._inject_receive: with less than one twin and SHM_MARGIN free, nothing is injected."""
    seg = segment(tmp_path)
    ctx = e4.Context(SPEC, tmp_path, tmp_path / "work", "x", None, {"A": seg}, {}, {}, {})
    u = plan(tmp_path)["A-main-noise-60-A-r1"]
    twin = 4 * ((seg.source.sample_end - seg.source.sample_start) // DECIM)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage._replace(free=SHM_MARGIN + twin - 1))
    monkeypatch.setattr(e2, "inject_twin", lambda *a, **k: pytest.fail("a twin was injected past the guard"))
    with pytest.raises(StorageGuardError, match="/dev/shm"):
        e2._inject_receive(ctx, u, ds=e4.disturbances(SPEC, seg, u))


# ---------------------------------------------------------- the confirmatory flag, storage and the cell's truth
def test_a_cli_confirmatory_run_checks_the_preregistration_whatever_the_spec_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI records the effective flag in started.json and E4 checks the pre-registration from it (s39 absent)."""
    repo = new_repo(tmp_path)
    commit(repo, e4.RULES_DOC, "# R-P3-0 to R-P3-9\n", RULES_AT)
    monkeypatch.setattr(e4, "REPO", repo)
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e2, "_segment_survey", lambda ctx, key: pytest.fail("the recording was read"))
    path = tmp_path / "e4.yaml"
    path.write_text(yaml.safe_dump(SPEC))
    with pytest.raises(e4.PreregistrationError, match="s39"):
        main(["run", "--confirmatory", str(path)], repo=repo)
    (run_dir,) = (tmp_path / "results" / "E4").iterdir()
    assert json.loads((run_dir / "started.json").read_text())["confirmatory"] is True


def test_e4_reads_the_clis_confirmatory_flag_from_started_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`gnssaudit run` writes started.json with the effective flag: a run directory without the file or the flag is
    refused before the recording is read."""
    monkeypatch.setenv("GNSSAUDIT_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e2, "_segment_survey", lambda ctx, key: pytest.fail("the recording was read"))
    run_dir = tmp_path / "results" / "E4" / "x"
    run_dir.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="started.json"):
        e4.run_e4(dict(SPEC), run_dir)
    (run_dir / "started.json").write_text(json.dumps({"git_describe": "abc", "started_utc": RULES_AT}))
    with pytest.raises(RuntimeError, match="confirmatory"):
        e4.run_e4(dict(SPEC), run_dir)


def disk_free(mp: pytest.MonkeyPatch, free: int) -> None:
    """shutil.disk_usage replaced: `free` bytes on every file system but /dev/shm, which has ample room."""
    real = shutil.disk_usage(Path.home())

    def usage(p: Any) -> Any:
        return real._replace(free=10**15 if Path(p) == Path("/dev/shm") else free)

    mp.setattr(shutil, "disk_usage", usage)


def test_e4_refuses_to_start_without_room_for_its_planned_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the plan and before any unit, the results' file system needs room above the 40 GB reserve for every
    unfinished unit's files and `pipelines` units' receiver dumps (storage_need)."""
    rx = FakeRx(segment(tmp_path, SMALL))
    run_dir = tmp_path / "results" / "E4" / "x"
    started(run_dir, "2026-11-07T08:00:00+00:00")
    fake_world(monkeypatch, tmp_path, rx)
    ran: list[str] = []
    monkeypatch.setattr(e4, "run_clean", lambda ctx, u: ran.append(u.name))
    monkeypatch.setattr(e4, "run_jammed", lambda ctx, u: ran.append(u.name))
    monkeypatch.setattr(e4, "aggregate", lambda ctx, units: ({"label": e4.LABEL}, []))
    units = e4.plan_e4(SMALL, rx.seg)
    ctx = e4.Context(SMALL, run_dir, tmp_path / "w", "x", None, {"A": rx.seg}, {}, {}, {})
    need = e4.storage_need(ctx, units)
    assert need > 0
    disk_free(monkeypatch, RESERVE_BYTES + need - 1)
    with pytest.raises(StorageGuardError):
        e4.run_e4(dict(SMALL), run_dir)
    assert ran == [] and rx.calls == []
    disk_free(monkeypatch, RESERVE_BYTES + need)
    e4.run_e4(dict(SMALL), run_dir)
    assert sorted(ran) == sorted(u.name for u in units)


def test_each_unit_needs_room_on_disk_before_its_injection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Before its injection a unit needs room for its own files and receiver dumps, for each pipeline (the others in
    flight check only their own), above the 40 GB reserve; one byte short, nothing is injected."""
    seg = segment(tmp_path, SMALL)
    units = {u.name: u for u in e4.plan_e4(SMALL, seg)}
    u = units["A-main-noise-70-A-r3"]  # no clean twin
    rx = FakeRx(seg)
    fake_world(monkeypatch, tmp_path, rx)
    ctx = e4.Context(SMALL, tmp_path / "run", tmp_path / "work", "x", None, {"A": seg}, {}, {}, {}, plan=units)
    ctx.run_dir.mkdir()
    kept, dump = e4.unit_bytes(seg, u)
    need = int(SMALL["pipelines"]) * (kept + dump)
    disk_free(monkeypatch, RESERVE_BYTES + need - 1)
    with pytest.raises(StorageGuardError):
        e4.run_jammed(ctx, u)
    assert rx.calls == []
    disk_free(monkeypatch, RESERVE_BYTES + need)
    e4.run_jammed(ctx, u)
    assert [n for n, _ in rx.calls] == [u.name]


def test_the_storage_estimate_covers_what_the_smoke_units_kept() -> None:
    """The bytes per record behind storage_need cover what the E4 smoke run kept (8 channels, 2 ghosts, about
    120 000 records): a jammed unit 35.92 MB, a clean twin 90.47 MB at most."""
    assert e4.kept_bytes(clean=False, records=120_000, channels=8, ghosts=2) >= 35.92e6
    assert e4.kept_bytes(clean=True, records=120_000, channels=8, ghosts=2) >= 90.47e6


def test_the_starts_storage_check_counts_the_pipelines_dumps(tmp_path: Path) -> None:
    """storage_need is every unfinished unit's kept files plus the receiver dumps `pipelines` units hold on disk at
    once, each two runs' of 168 bytes per record and channel; a finished unit's files drop out, the dumps stay."""
    seg = segment(tmp_path, SMALL)
    units = e4.plan_e4(SMALL, seg)
    dumps = 2 * N_REC * len(seg.channels) * (112 + 56)
    assert dumps > 0 and all(e4.unit_bytes(seg, u)[1] == dumps for u in units)
    kept = sum(e4.unit_bytes(seg, u)[0] for u in units)
    needs = {}
    for pipelines in (1, 2, 5):
        ctx = e4.Context({**SMALL, "pipelines": pipelines}, tmp_path / "run", tmp_path / "w", "x", None, {"A": seg},
                         {}, {}, {})  # fmt: skip
        needs[pipelines] = e4.storage_need(ctx, units)
        assert needs[pipelines] == kept + pipelines * dumps
    assert needs[2] - needs[1] == dumps and needs[5] - needs[2] == 3 * dumps
    done = units[0]
    ctx.unit_dir(done.name).mkdir(parents=True)
    (ctx.unit_dir(done.name) / "done.json").write_text("{}\n")
    assert e4.storage_need(ctx, units) == kept - e4.unit_bytes(seg, done)[0] + 5 * dumps


C1_OK = {"rms_cyc": 1e-4, "n": 9500, "n_min": 9000, "truth_ghost": "own"}
RULES = {"lost_truth_max_s": 1.0, "c1_rms_max_cyc": 1e-3}


def unit_rec(*, lost: float | None = 0.1, c1: dict[str, Any] | None = C1_OK, plain: float | None = None,
             differs: bool = False) -> dict[str, Any]:  # fmt: skip
    """A unit record as _truth and reduce_e4_unit write it, for one ghost channel."""
    truth: dict[str, Any] = {"computed": True, "own_is_plain": not differs}
    if differs:
        truth["own_vs_plain_max_cyc"] = plain
    return {"lost_ghost_s": {"2": lost}, "truth": {"2": truth}, "ghost_check": None if c1 is None else {"2": c1}}


@pytest.mark.parametrize(
    ("recs", "cleans", "kept"),
    [
        ([unit_rec()], [unit_rec(c1=None)], True),
        ([unit_rec(c1={**C1_OK, "n": 9000})], [unit_rec(c1=None)], True),
        ([unit_rec(c1={**C1_OK, "n": 8999})], [unit_rec(c1=None)], False),  # C-1 on too few epochs
        ([unit_rec()], [unit_rec(lost=1.5, c1=None)], False),  # its clean twin lost truth
        ([unit_rec()], [unit_rec(lost=None, c1=None)], False),
        ([unit_rec(differs=True, plain=1e-9)], [unit_rec(c1=None)], True),
        ([unit_rec(differs=True, plain=2e-6)], [unit_rec(c1=None)], False),  # own truth is not plain's + phi
        ([unit_rec(differs=True, plain=None)], [unit_rec(c1=None)], False),
        ([unit_rec(c1=None, differs=True, plain=1e-9)], [], True),  # no clean twin: no C-1 to hold
    ],
)
def test_a_cell_keeps_its_truth_only_on_enough_c1_epochs_its_clean_twins_and_own_truth(
    recs: list[dict[str, Any]], cleans: list[dict[str, Any]], kept: bool
) -> None:
    """C-1 counts only on at least C1_MIN_FRACTION of the records after onset + settle (n_min); a clean twin that lost
    more than lost_truth_max_s fails every cell it serves; and a screened or after-phase ghost's scored truth must equal
    its plain truth less (phi_g + after) / 2 pi, up to one constant, within OWN_VS_PLAIN_MAX_CYC."""
    assert e4._cell_kept(recs, cleans, RULES)["truth_kept"] is kept


def test_the_runs_truth_records_hold_the_new_checks(fake_run: tuple[Path, FakeRx, dict[str, Any]]) -> None:
    """Every C-1 records its n_min (C1_MIN_FRACTION of onset + settle to the end, 10 s here); a screened or after-phase
    ghost records its own-against-plain check, a plain ghost none."""
    _, _, s = fake_run
    assert e4.C1_MIN_FRACTION == 0.9 and e4.OWN_VS_PLAIN_MAX_CYC == 1e-6
    for ch, v in s["units"]["A-main-noise-70-A-r1"]["ghost_check"].items():
        assert v["n_min"] == 9000 and v["n"] >= v["n_min"], (ch, v)
    for name in ("A-e5-clock-A-r1", "A-e5-scint-A-r2"):
        for v in s["units"][name]["truth"].values():
            assert v["own_is_plain"] is False and v["own_vs_plain_max_cyc"] < 1e-9, (name, v)
    assert all(v["own_is_plain"] and "own_vs_plain_max_cyc" not in v
               for v in s["units"]["A-main-noise-70-A-r1"]["truth"].values())  # fmt: skip


def test_own_vs_plain_sees_a_scored_truth_that_is_not_the_plain_truth_plus_the_phase(tmp_path: Path) -> None:
    """On an after-phase unit's track, own truth less plain truth plus (phi_g + after) / 2 pi is one constant; a plain
    truth one record off by 1e-5 cycle is seen."""
    seg = segment(tmp_path, SMALL)
    u = {x.name: x for x in e4.plan_e4(SMALL, seg)}["A-e5-clock-A-r1"]
    ds = e4.disturbances(SMALL, seg, u)
    tracks = fake_tracks(seg, u, ds)
    ch, own = seg.ghost_ch[0], ghost_specs(ds)[0]
    plain = dataclasses.replace(own, screen=None, after=())
    from gnssaudit.truth.ghost import ghost_truth

    e_own, e_plain = (ghost_truth(tracks[ch], g, clock=CLOCK, converge_s=1.0, truth_id="x") for g in (own, plain))
    good = e4.own_vs_plain(tracks[ch], e_own, e_plain, own, plain, CLOCK, 15.0)
    assert good is not None and good < 1e-9
    e = e_plain.column("e_cyc").to_numpy().copy()
    e[16_000] += 1e-5
    bad = e_plain.set_column(e_plain.schema.get_field_index("e_cyc"), "e_cyc", pa.array(e))
    assert e4.own_vs_plain(tracks[ch], e_own, bad, own, plain, CLOCK, 15.0) == pytest.approx(1e-5, rel=1e-3)


def test_iw_input_gives_a_clean_twins_real_channels_the_real_columns(
    fake_run: tuple[Path, FakeRx, dict[str, Any]],
) -> None:
    """A full dump holds code_err on every channel, so the ghost channels are named, not inferred: a clean twin and a
    jammed unit give a real channel the same columns. A stored file whose columns are not its kind's is refused."""
    run_dir, rx, _ = fake_run
    for name in ("A-clean-data-r1", "A-main-noise-70-A-r1"):
        for ch in range(4):
            cols = e4.iw_input(run_dir / "units" / name, ch, rx.seg.ghost_ch).column_names
            assert tuple(cols) == (*(e4.IW_GHOST_COLUMNS if ch in rx.seg.ghost_ch else e4.IW_REAL_COLUMNS), "t_rx_s")
    with pytest.raises(ValueError, match="columns"):
        e4.iw_input(run_dir / "units" / "A-main-noise-70-A-r1", 0, [0, 2, 3])


def test_check_sigma_constant_refuses_when_no_row_is_scored(fake_run: tuple[Path, FakeRx, dict[str, Any]]) -> None:
    """No finite row is no evidence that sigma-hat is constant within rows."""
    run_dir, _, _ = fake_run
    udir = run_dir / "units" / "A-clean-data-r1"
    truth = pa.concat_tables([pq.read_table(udir / f"ghost_truth_ch{ch}.parquet") for ch in (2, 3)])
    obs = pa.concat_tables([track_as_obs(pq.read_table(udir / f"track_ch{ch}.parquet"), source_id="e4",
                                         receiver_id="x") for ch in (2, 3)])  # fmt: skip
    series = {ch: block_series(e4.iw_input(udir, ch, (2, 3))) for ch in range(4)}
    windows = iw_windows_multi(series, e4.iw_targets(13.0, 25.0, 2.0), CarrierLoop.gnsssdr(35.0, 1e-3), IWConfig(),
                               outputs=[2, 3])  # fmt: skip
    stats = score_windows(IWModel(windows).predict(obs), truth, onset_s=13.0, settle_s=e2.SETTLE_S, window_s=2.0,
                          realization=1)  # fmt: skip
    e4.check_sigma_constant(stats, "IW")
    with pytest.raises(ValueError, match="no scored row"):
        e4.check_sigma_constant(stats.take(np.zeros(stats.rows, dtype=bool)), "IW")


@pytest.mark.parametrize(("config_set", "seed", "ok"), [("A", 20261029, True), ("B", 20261104, True),
                                                         ("B", 20261029, False), ("A", 20261104, False),
                                                         ("A", 20261024, False), ("A", 20261106, False),
                                                         ("dev", 20261106, True), ("dev", 20261029, False),
                                                         ("dev", 20261104, False), ("dev", 20261024, False),
                                                         ("dev", 23, False), ("dev", 11, False)])  # fmt: skip
def test_each_configuration_set_draws_from_its_own_root(config_set: str, seed: int, ok: bool) -> None:
    """Set A draws from root 20261029 and set B from 20261104. The development set takes a root no confirmatory run
    draws from: not run 3's 20261024 (E2-v3), 23 (E2-A, run 2) or 11 (E0b)."""
    spec = {**SPEC, "config_set": config_set, "seed": seed, "id": "E4-dev" if config_set == "dev" else "E4"}
    if config_set == "B":
        spec[e4.RESERVE_KEY] = {"extra_entries": 2}  # set B runs under the reserve rule
    if ok:
        e4.check_spec(spec)
    else:
        with pytest.raises(ValueError, match="root"):
            e4.check_spec(spec)


def test_set_b_shares_no_draw_with_set_a(tmp_path: Path) -> None:
    a = e4.plan_e4(SPEC, segment(tmp_path))
    spec_b = {**SPEC, "config_set": "B", "seed": 20261104, e4.RESERVE_KEY: {"extra_entries": 2}}
    b = e4.plan_e4(spec_b, segment(tmp_path, spec_b))
    seeds_a = set().union(*map(set, e4.planned_seeds(SPEC, a).values()))
    seeds_b = set().union(*map(set, e4.planned_seeds(spec_b, b).values()))
    assert e4.planned_seeds(spec_b, b)["code_reserves"] and not seeds_a & seeds_b
    assert not np.any(np.isclose(e4.code_offsets(SPEC)[:, :, None], e4.code_entries(spec_b)[:, None, :]))


# ------------------------------------------------------------------------------------------ the development set
DEV = {**SPEC, "id": "E4-dev", "config_set": "dev", "seed": 20261106}  # development data, its own experiment and root
RUNNER_SURVEY = {"sats": [4, 9],
                 "ghosts": [{"prn": 32, "doppler_hz": DOPPLER[0]}, {"prn": 31, "doppler_hz": DOPPLER[1]}],
                 "in_view": {"4": -2002.5, "9": -112.1}, "cn0": {"4": 44.5, "9": 46.3}, "n0": 1.77e-7,
                 "line_excess_db": 2.08, "agc_rms": 2.16, "analog_sd": 1.5, "scale": 76.6}  # fmt: skip


def runner_segment(tmp: Path, spec: dict[str, Any], mp: pytest.MonkeyPatch) -> e2.Segment:
    """Segment A as the runner itself builds it (`e2._segment_survey` on its cached survey; the recording replaced by
    the fake's): the ghosts, and their seeds, come from the runner's own ghost path, not from a formula here."""
    fake = segment(tmp, spec)
    mp.setattr(e2, "recording_source", lambda seg_spec: (fake.source, fake.clock))
    ctx = e2.Context(spec, tmp / f"run-{spec['config_set']}-{spec['seed']}", tmp / "w", "x", None, {}, {}, {}, {})
    udir = ctx.unit_dir("survey-A")
    udir.mkdir(parents=True)
    (udir / "survey.json").write_text(json.dumps(RUNNER_SURVEY))
    e2.mark_done(udir, "x", ["survey.json"])
    return e2._segment_survey(ctx, "A")


def test_the_dev_set_shares_no_draw_with_set_a_set_b_or_run_3_over_the_full_e4_cal_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E4-cal's whole plan (378 units) on the dev root shares no jammer, ghost, code-offset or dither seed, and no code
    offset, with the same plan on set A's root or set B's, nor any seed with run 3. The ghost seeds are the runner's
    own (its survey path). On run 3's root (20261024) a dev spec would draw run 3's ghost and dither seeds, and it is
    refused (`confirmatory_roots`)."""
    cal = yaml.safe_load((REPO / "experiments" / "E4-cal.yaml").read_text())
    specs = {"A": cal, "B": {**cal, "config_set": "B", "seed": 20261104, e4.RESERVE_KEY: {"extra_entries": 30}},
             "dev": {**cal, "id": "E4-dev", "config_set": "dev", "seed": 20261106, "confirmatory": False}}  # fmt: skip
    seeds, offsets = {}, {}
    for cs, spec in specs.items():
        seg = runner_segment(tmp_path, spec, monkeypatch)
        units = e4.plan_e4(spec, seg)
        assert len(units) == 378, cs
        per_kind = e4.planned_seeds(spec, units)
        assert per_kind["ghost"] == [g.seed for g in seg.ghosts], cs  # planned_seeds names the runner's ghost seeds
        per_kind["ghost"] = [g.seed for g in seg.ghosts]
        assert all(per_kind.values()), (cs, per_kind.keys())
        seeds[cs] = set().union(*map(set, per_kind.values()))
        offsets[cs] = e4.code_entries(spec)  # set B's reserve entries too
    for other in ("A", "B"):
        assert not seeds["dev"] & seeds[other], other
        assert not np.any(np.isclose(offsets["dev"][:, :, None], offsets[other][:, None, :])), other
    assert not seeds["dev"] & run3_seeds()
    v3_root = int(yaml.safe_load((REPO / "experiments" / "E2-v3.yaml").read_text())["seed"])
    on_run3 = {**specs["dev"], "seed": v3_root}
    ghosts = runner_segment(tmp_path, on_run3, monkeypatch).ghosts
    hole = {g.seed for g in ghosts} | {disturbance_seed(v3_root, 800, 0, 0)}
    assert hole <= run3_seeds()  # what the rule prevents: run 3's ghosts and its mode B dither
    assert v3_root in e4.confirmatory_roots()
    with pytest.raises(ValueError, match="root"):
        e4.check_spec(on_run3)


def test_the_dev_set_refuses_every_root_a_committed_confirmatory_spec_draws_from() -> None:
    """The refused roots are read from the committed specs under experiments/, not a hand list: every `confirmatory:
    true` spec's seed (E2-v3's 20261024, run 3; E2-v2's and E2-A's 23, runs 2 and 1, whose draws E2K and E2post reuse;
    E0b's 11 and 13; E4-cal's 20261029) and set B's 20261104 (no spec before the freeze)."""
    roots = e4.confirmatory_roots()
    assert {20261024, 23, 11, 13, 20261029, 20261104} <= roots and 20261106 not in roots
    listed = git(REPO, "ls-tree", "-z", "--name-only", "HEAD", "experiments/").split("\0")
    for name in [n for n in listed if n.endswith(".yaml")]:  # filtered before parsing; NUL-split, as the guard reads
        d = yaml.safe_load(git(REPO, "show", f"HEAD:{name}"))
        if isinstance(d, dict) and d.get("confirmatory") is True and "seed" in d:
            assert int(d["seed"]) in roots, name
    for root in sorted(roots):
        with pytest.raises(ValueError, match="root"):
            e4.check_spec({**DEV, "seed": root})


SET_A_SPEC = {"id": "E4", "config_set": "A", "seed": 20261029, "confirmatory": True}  # E4-cal's root, as committed


def spec_repo(tmp: Path, specs: dict[str, dict[str, Any]], *, name: str = "repo") -> Path:
    """A git repository whose HEAD holds the given specs under experiments/ (none: no experiments/ at all)."""
    repo = tmp / name
    repo.mkdir()
    git(repo, "init", "-q")
    commit(repo, "README", "x\n", "2026-11-01T10:00:00+00:00")
    for stem, d in specs.items():
        commit(repo, f"experiments/{stem}.yaml", yaml.safe_dump(d), "2026-11-02T10:00:00+00:00")
    return repo


def test_confirmatory_roots_follow_a_source_run_and_skip_exploratory_specs(tmp_path: Path) -> None:
    """A confirmatory spec on another run's draws (`source_run: <id>/<run id>`, as E2K and E2post) brings its source's
    root, found among the specs by run id, even when that source spec is exploratory; an exploratory spec brings none;
    a source run that is no spec there is refused (its root would be unknown)."""
    parent = {"id": "E2", "seed": 4242, "confirmatory": False}
    specs = {"parent": parent, "child": {"id": "E2K", "source_run": f"E2/{run_id(parent)}", "confirmatory": True},
             "scratch": {"id": "E0b", "seed": 99, "confirmatory": False},
             "own": {"id": "E0b", "seed": 7, "confirmatory": True}, "cal": SET_A_SPEC}  # fmt: skip
    good = spec_repo(tmp_path, specs, name="good")
    assert e4.confirmatory_roots(good) == {4242, 7, *e4.CONFIG_SET_ROOTS.values()}
    orphan = spec_repo(tmp_path, {"x": {"id": "E2post", "source_run": "E2/000000000000", "confirmatory": True},
                                  "cal": SET_A_SPEC}, name="orphan")  # fmt: skip
    with pytest.raises(ValueError, match="source run"):
        e4.confirmatory_roots(orphan)


@pytest.mark.parametrize(("case", "why"), [("no experiments", "no confirmatory spec committed"),
                                          ("exploratory only", "no confirmatory spec committed"),
                                          ("no set A root", "set A's root 20261029 is not among"),
                                          ("no git repository", "no git HEAD")])  # fmt: skip
def test_the_dev_root_guard_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, why: str) -> None:
    """The guard refuses, naming why, rather than fall back to the sets' roots alone, which would accept a dev spec on
    run 3's 20261024. Set A's root is E4-cal's, which every checkout holds."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))  # git looks for no repository above tmp_path
    if case == "no git repository":
        repo = tmp_path / "plain"
        (repo / "experiments").mkdir(parents=True)
        (repo / "experiments" / "cal.yaml").write_text(yaml.safe_dump(SET_A_SPEC))
    else:
        specs = {"no experiments": {}, "exploratory only": {"e0b": {"id": "E0b", "seed": 7, "confirmatory": False}},
                 "no set A root": {"v3": {"id": "E2", "seed": 20261024, "confirmatory": True}}}[case]  # fmt: skip
        repo = spec_repo(tmp_path, specs)
    with pytest.raises(ValueError, match=f"{why}.*fails closed"):
        e4.confirmatory_roots(repo)
    monkeypatch.setattr(e4, "REPO", repo)
    with pytest.raises(ValueError, match="fails closed"):
        e4.check_spec({**DEV, "seed": 20261024})


@pytest.mark.parametrize("stem", ["café", 'quote"d', "back\\slash", "tab\tbed"])
def test_a_confirmatory_spec_whose_name_git_quotes_still_has_its_root_refused(tmp_path: Path, stem: str) -> None:
    """git ls-tree without -z quotes a name holding a non-ASCII character, a quote, a backslash or a control character
    ("experiments/caf\\303\\251.yaml"), so such a spec would be skipped and its root left unrefused; the guard lists the
    specs NUL-separated (-z)."""
    repo = spec_repo(tmp_path, {"cal": SET_A_SPEC, stem: {"id": "E0b", "seed": 777, "confirmatory": True}})
    listed = git(repo, "ls-tree", "--name-only", "HEAD", "experiments/").splitlines()
    assert f"experiments/{stem}.yaml" not in listed  # git quotes it
    assert 777 in e4.confirmatory_roots(repo)


def test_the_dev_root_guard_reads_the_committed_specs_not_the_working_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exploratory runs may start on a dirty tree, so the roots are read from HEAD: a committed confirmatory root stays
    refused when its working copy is edited, and an uncommitted spec adds none."""
    repo = spec_repo(tmp_path, {"cal": SET_A_SPEC, "v3": {"id": "E2", "seed": 20261024, "confirmatory": True}})
    (repo / "experiments" / "v3.yaml").write_text(yaml.safe_dump({"id": "E2", "seed": 999, "confirmatory": True}))
    (repo / "experiments" / "new.yaml").write_text(yaml.safe_dump({"id": "E0b", "seed": 555, "confirmatory": True}))
    roots = e4.confirmatory_roots(repo)
    assert 20261024 in roots and not {999, 555} & roots
    monkeypatch.setattr(e4, "REPO", repo)
    with pytest.raises(ValueError, match="root"):
        e4.check_spec({**DEV, "seed": 20261024})
    e4.check_spec({**DEV, "seed": 999})  # its working copy is not what the run is guarded by


@pytest.mark.parametrize(("config_set", "seed", "exp_id", "ok"), [("dev", 20261106, "E4-dev", True),
                                                                   ("dev", 20261106, "E4", False),
                                                                   ("A", 20261029, "E4-dev", False),
                                                                   ("B", 20261104, "E4-dev", False),
                                                                   ("A", 20261029, "E4", True)])  # fmt: skip
def test_the_dev_set_runs_as_its_own_experiment(config_set: str, seed: int, exp_id: str, ok: bool) -> None:
    """A dev run is experiment E4-dev (registered to E4's runner), so its output is results/E4-dev/<run id>."""
    spec = {**SPEC, "config_set": config_set, "seed": seed, "id": exp_id}
    if ok:
        e4.check_spec(spec)
    else:
        with pytest.raises(ValueError, match="experiment"):
            e4.check_spec(spec)
    assert REGISTRY["E4-dev"] is REGISTRY["E4"] is e4.run_e4


def test_the_dev_set_is_never_confirmatory_by_its_spec_key() -> None:
    e4.check_spec(DEV)
    with pytest.raises(ValueError, match="never confirmatory"):
        e4.check_spec({**DEV, "confirmatory": True})


def reach_survey(mp: pytest.MonkeyPatch, tmp: Path) -> None:
    mp.setenv("GNSSAUDIT_RESULTS", str(tmp / "results"))

    def survey(ctx: Any, key: str) -> Any:
        raise Reached(key)

    mp.setattr(e2, "_segment_survey", survey)


def test_an_exploratory_dev_run_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """It reaches the survey with no pre-registration recorded; its work directory is E4-dev's own."""
    reach_survey(monkeypatch, tmp_path)
    run_dir = tmp_path / "results" / "E4-dev" / "x"
    started(run_dir, RULES_AT)
    with pytest.raises(Reached):
        e4.run_e4(dict(DEV), run_dir)
    assert "preregistered" not in json.loads((run_dir / "started.json").read_text())
    assert (tmp_path / "results" / "E4-dev-work" / "x").is_dir() and not (tmp_path / "results" / "E4-work").exists()


@pytest.mark.parametrize("path", ["spec key", "started.json"])
def test_a_dev_run_is_refused_as_confirmatory_before_anything_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """By the spec's key, or by started.json's flag (`gnssaudit run --confirmatory`, or a resume of such a run)."""
    reach_survey(monkeypatch, tmp_path)
    monkeypatch.setattr(e4, "record_preregistration", lambda *a, **k: pytest.fail("R-P3-5's check was reached"))
    run_dir = tmp_path / "results" / "E4-dev" / "x"
    started(run_dir, RULES_AT, confirmatory=path == "started.json")
    with pytest.raises(ValueError, match="never confirmatory"):
        e4.run_e4({**DEV, "confirmatory": path == "spec key"}, run_dir)


def test_the_cli_refuses_a_confirmatory_dev_run_and_its_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`gnssaudit run --confirmatory` on a dev spec is refused before the pre-registration check (both files are
    committed, so a refusal from that check would name a pin, not the set); `--resume` without the flag reads
    started.json's true and is refused again. The run's directory is under E4-dev, never under E4. The repository
    commits set A's spec, as every checkout does, so the dev root guard (read at HEAD) passes."""
    repo, _ = prereg_repo(tmp_path)
    commit(repo, "experiments/cal.yaml", yaml.safe_dump(SET_A_SPEC), "2026-11-06T12:00:00+00:00")
    monkeypatch.setattr(e4, "REPO", repo)
    reach_survey(monkeypatch, tmp_path)
    path = tmp_path / "e4.yaml"
    path.write_text(yaml.safe_dump(DEV))
    with pytest.raises(ValueError, match="never confirmatory"):
        main(["run", "--confirmatory", str(path)], repo=repo)
    (run_dir,) = (tmp_path / "results" / "E4-dev").iterdir()
    assert not (tmp_path / "results" / "E4").exists()
    rec = json.loads((run_dir / "started.json").read_text())
    assert rec["confirmatory"] is True and "preregistered" not in rec
    with pytest.raises(ValueError, match="never confirmatory"):
        main(["run", "--resume", str(path)], repo=repo)


@pytest.mark.parametrize("kind", ["segment B", "B recording", "pulsed"])
def test_the_dev_set_is_held_out_like_set_a(tmp_path: Path, b_interval: None, kind: str) -> None:
    """Segment B (any interval of its recording) and pulsed families: refused before the freeze, allowed after it."""
    repo = new_repo(tmp_path)
    spec = {**b_spec(kind), "id": "E4-dev", "config_set": "dev", "seed": 20261106}
    e4.refuse_heldout(DEV, repo=repo)
    with pytest.raises(e4.HeldOut):
        e4.refuse_heldout(spec, repo=repo)
    enter_d20(repo, "2026-11-20T10:00:00+00:00")
    e4.refuse_heldout(spec, repo=repo)


def test_a_missing_lock_record_is_an_error_not_a_pass(tmp_path: Path) -> None:
    """G-warmup-lock reads every unit's lock_ok; a record without one stops the aggregation."""
    seg = segment(tmp_path)
    units = {u.name: u for u in e4.plan_e4(SPEC, seg)}
    ctx = e4.Context(SPEC, tmp_path, tmp_path / "w", "x", None, {"A": seg}, {}, {}, {}, plan=units)
    with pytest.raises(KeyError, match="lock_ok"):
        e4._gates(ctx, {"A-main-noise-60-A-r1": {"unlocked": [], "identity": {}}})


# ------------------------------------------------------------ scored ghosts and the clean twins a cell rests on
def test_a_slow_cell_is_judged_on_its_scored_ghost_only(fake_run: tuple[Path, FakeRx, dict[str, Any]]) -> None:
    """The slow class scores ghost 0 only. The mixed unit's ghost 1 (with data) resets at 18 s and loses about 7 s of
    truth, which is reported; the cell keeps its truth."""
    _, _, s = fake_run
    u = s["units"]["A-mixed-envelope-60-A-r1"]
    assert u["lost_ghost_s"]["3"] == pytest.approx(7.0, abs=0.01) and u["lost_ghost_s"]["2"] < 0.01
    cell = s["cells"]["A-mixed-envelope-60-A"]
    assert cell["scored_ghost_ch"] == [2] and cell["truth_kept"] is True
    assert cell["clean_twins"] == ["A-clean-slow-r1"]


def write_records(ctx: e4.Context, recs: dict[str, dict[str, Any]]) -> None:
    for name, r in recs.items():
        udir = ctx.unit_dir(name)
        udir.mkdir(parents=True, exist_ok=True)
        (udir / "unit.json").write_text(json.dumps(r))


def unit_json_rec(*, lost: float = 0.1, c1: bool = True) -> dict[str, Any]:
    """A unit.json as run_clean / run_jammed write it, with the fields aggregate reads."""
    truth = {ch: {"computed": True, "own_is_plain": True} for ch in ("2", "3")}
    ghost_check = {ch: {"rms_cyc": 1e-4, "n": 9500, "n_min": 9000} for ch in ("2", "3")} if c1 else None
    return {"lost_ghost_s": {"2": lost, "3": 0.1}, "truth": truth, "ghost_check": ghost_check, "identity": {},
            "identity_rule": "full", "fit_set": {"short": []}, "lock_ok": True, "unlocked": [], "attempts": 1,
            "clip_count": 0, "wall_s": 1.0, "rx_wall_s": 0.5, "inject_s": 0.5, "bytes": 10}  # fmt: skip


def test_aggregate_fails_the_cells_a_clean_twin_that_lost_truth_serves(tmp_path: Path) -> None:
    """aggregate hands each cell the records of the clean twins its units pair with: a clean twin of realization 1 that
    lost 1.5 s fails the cells with a unit on realization 1, and no other."""
    seg = segment(tmp_path)
    units = e4.plan_e4(SPEC, seg)
    ctx = e4.Context(SPEC, tmp_path / "run", tmp_path / "w", "x", None, {"A": seg}, {}, {}, {},
                     plan={u.name: u for u in units})  # fmt: skip
    recs = {u.name: unit_json_rec(c1=u.clean is not None) for u in units}
    recs["A-clean-data-r1"] = unit_json_rec(lost=1.5, c1=False)
    write_records(ctx, recs)
    cells = e4.aggregate(ctx, units)[0]["cells"]
    served = {c for c, v in cells.items() if "A-clean-data-r1" in v["clean_twins"]}
    assert served and served == {c for c, v in cells.items() if not v["truth_kept"]}
    assert "A-main-noise-60-A" in served and "A-oracle-noise-70-A" not in served


def test_a_screen_or_after_phase_that_ghost_specs_loses_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """own_is_plain is decided from the GhostSpec being checked, so a ghost_specs that dropped the screen or the
    after-phase would read plain and pass: the unit's disturbance list decides what the ghost must carry."""
    seg = segment(tmp_path)
    units = {u.name: u for u in e4.plan_e4(SPEC, seg)}
    ctx = e4.Context(SPEC, tmp_path / "run", tmp_path / "w", "x", None, {"A": seg}, {}, {}, {}, plan=units)
    real = e4.ghost_specs
    monkeypatch.setattr(e4, "ghost_specs", lambda ds: [e4.plain(g) for g in real(ds)])
    for name in ("A-e5-clock-A-r3", "A-e5-scint-A-r3"):  # no clean twin: the check does not rest on one
        u = units[name]
        ds = e4.disturbances(SPEC, seg, u)
        tracks = fake_tracks(seg, u, ds)
        ctx.unit_dir(name).mkdir(parents=True)
        with pytest.raises(RuntimeError, match="screen or a phase after the ghosts"):
            e4.reduce_e4_unit(ctx, u, Twin(name, None, None, tracks, None), ds)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------- G-identity on screened units
P1 = {"kind": "screen", "screen_sigma_rad": 0.6, "screen_fc_hz": 1.0, "screen_p": 2.5}  # E4-cal's P1
SCOPE = {**SPEC, "code_offsets": {"k": 1, "min_sep_chips": 2.0}, "clean": {"data": 1},
         "families": {**SPEC["families"], "p1": P1},
         "blocks": {"main": {"seed_block": 10, "K": 1, "cells": {"noise": [70.0]}},
                    "e5": {"seed_block": 12, "K": 1, "cells": {"p1": None, "clock": None}}}}  # fmt: skip
SD = sigma_disc_cyc(45.0, t_s=1e-3)  # one thermal SD of the fake's discriminators (C/N0 45 dB-Hz)
SCREENED = "A-e5-p1-A-r1"


def scope_run(tmp: Path, mp: pytest.MonkeyPatch, **special: dict[str, Any]) -> dict[str, Any]:
    rx = FakeRx(segment(tmp, SCOPE), **special)
    run_dir = tmp / "results" / "E4" / "scope"
    started(run_dir, "2026-11-07T08:00:00+00:00")
    fake_world(mp, tmp, rx)
    return e4.run_e4(dict(SCOPE), run_dir).summary


def test_the_leakage_model_by_monte_carlo() -> None:
    """The bound's model: a real channel's prompt holds A + n + eta, eta a ghost's cross-correlation term of power c
    times the thermal power E|n|^2; a screen multiplies eta by e^{j phi}. The atan discriminators of the two twins then
    differ by a variance c * F(sigma) times the thermal discriminator variance,
    F(sigma) = E|e^{j phi} - 1|^2 = 2 (1 - e^{-sigma^2 / 2}) for Gaussian phi. The quadrature halves both the thermal
    and the leaked power, so no factor 1/2 remains."""
    rng = np.random.default_rng(20261106)
    n_rec, s, c, sigma = 400_000, 0.1, 0.3, 0.6
    noise = s / np.sqrt(2) * (rng.standard_normal(n_rec) + 1j * rng.standard_normal(n_rec))
    eta = np.sqrt(c) * s * np.exp(2j * np.pi * rng.random(n_rec))
    phi = sigma * rng.standard_normal(n_rec)
    assert np.mean(np.abs(np.exp(1j * phi) - 1) ** 2) == pytest.approx(e4.screen_factor(sigma), rel=0.01)
    d_clean, d_jam, d_th = np.angle(1 + noise + eta), np.angle(1 + noise + eta * np.exp(1j * phi)), np.angle(1 + noise)
    assert np.var(d_jam - d_clean) / np.var(d_th) == pytest.approx(c * e4.screen_factor(sigma), rel=0.03)


# An independent C/A generator (IS-GPS-200, G1 = 1 + x^3 + x^10, G2 = 1 + x^2 + x^3 + x^6 + x^8 + x^9 + x^10, G2's
# phase-selector taps per PRN), for checks that must not lean on sim.despread's own codes.
ICD_TAPS = {1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 6: (2, 10), 7: (1, 8), 9: (3, 10), 11: (3, 4), 16: (9, 10),
            26: (6, 8), 31: (3, 8), 32: (4, 9)}  # fmt: skip
SURVEY_SATS_A = {4: -2002.482177734375, 6: -2779.141357421875, 7: 3458.1865234375, 9: -112.07771301269531,
                 11: -176.279541015625, 16: 2406.192626953125, 26: -117.80834197998047}  # run 3's survey A  # fmt: skip
SURVEY_CN0_A = {4: 44.496, 6: 40.880, 7: 40.645, 9: 46.304, 11: 43.794, 16: 41.515, 26: 42.423}  # its "cn0", dB-Hz


def icd_ca(prn: int) -> np.ndarray:
    """1023 chips as +-1 (logical 0 -> +1)."""
    g1, g2, (a, b), out = [1] * 10, [1] * 10, ICD_TAPS[prn], []
    for _ in range(1023):
        out.append(g1[9] ^ g2[a - 1] ^ g2[b - 1])
        g1 = [g1[2] ^ g1[9], *g1[:9]]
        g2 = [g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9], *g2[:9]]
    return 1.0 - 2.0 * np.array(out, dtype=np.float64)


def test_the_independent_c_a_generator_is_the_icds() -> None:
    """IS-GPS-200's first 10 chips (octal) of PRN 1-4, and agreement with sim.despread on every PRN used here."""
    for prn, octal in ((1, "1440"), (2, "1620"), (3, "1710"), (4, "1744")):
        bits = "".join("1" if c < 0 else "0" for c in icd_ca(prn)[:10])
        assert f"{int(bits, 2):o}" == octal, prn
    for prn in (4, 6, 7, 9, 11, 16, 26, 31, 32):
        np.testing.assert_array_equal(icd_ca(prn), despread.ca_code(prn))


def physical_worst(ghost_prn: int, real_prn: int, df_hz: float, blocks: int = 2) -> tuple[float, np.ndarray]:
    """From scratch, as a receiver integrates: the ghost continuous in time, c_g((n - tau) mod N) e^{j 2 pi df n / fs},
    summed against the real channel's code over the real code's own periods [jN, (j + 1) N), for every lag tau at 4
    samples per chip (ICD codes). The worst |prompt / N|^2 over tau, and every block's value at that tau."""
    fs = e4.SURVEY_LINE_FS_HZ
    n_blk = round(fs * 1e-3)
    n = np.arange(blocks * n_blk)
    gc, rc = icd_ca(ghost_prn), icd_ca(real_prn)
    r = rc[(n % n_blk) // 4]
    carrier = np.exp(2j * np.pi * df_hz * n / fs)
    best, per_block = 0.0, np.zeros(blocks)
    for t0 in range(0, n_blk, 512):
        taus = np.arange(t0, min(n_blk, t0 + 512))
        ghost = gc[((n[None, :] - taus[:, None]) % n_blk) // 4] * carrier[None, :]
        p = np.abs((ghost * r[None, :]).reshape(taus.size, blocks, n_blk).sum(axis=2) / n_blk) ** 2
        i = int(np.argmax(p[:, 0]))
        if p[i, 0] > best:
            best, per_block = float(p[i, 0]), p[i]
    return best, per_block


PROMPT_CASES = [(32, 11, 1510.0 + 176.279541015625), (31, 26, -2440.0 + 117.80834197998047),
                (32, 7, 1510.0 - 3458.1865234375), (32, 7, 0.0), (32, 7, 2000.0)]  # fmt: skip


@pytest.mark.parametrize(("ghost", "real", "df"), PROMPT_CASES)
def test_max_cross2_is_the_receivers_prompt(ghost: int, real: int, df: float) -> None:
    """The worst cross-correlation is the receiver's, its 1 ms prompt over the real code's period with the ghost's
    carrier continuous, the same in every block. PRN 32 into PRN 11 at the survey's 1686.28 Hz is 0.00764 (1.89 x the
    Gold value), where integrating over the ghost's code period gives 0.01056; the two agree only where df x 1 ms is a
    whole number (0 and 2000 Hz here)."""
    worst, per_block = physical_worst(ghost, real, df)
    assert np.ptp(per_block) <= 1e-9 * worst
    assert e4.max_cross2(ghost, real, df) == pytest.approx(worst, rel=1e-9)
    if (ghost, real) == (32, 11):
        assert worst == pytest.approx(0.00764, abs=5e-6)


def test_the_gold_bound_holds_only_at_zero_frequency_offset() -> None:
    """Why the bound is computed, not taken as (65/1023)^2 C/N0 T: 65/1023 is the C/A family's zero-offset periodic
    cross-correlation bound. At a ghost's offset from a real channel (kilohertz plus a beat) the worst code lag goes
    above it: PRN 32 into PRN 11 at the survey's offset is 1.89 times it, and over that offset +-100 Hz -20.95 dB,
    1.99 times it."""
    gold = (65 / 1023) ** 2
    assert e4.max_cross2(32, 7, 0.0) == pytest.approx(gold, rel=1e-9)
    assert e4.max_cross2(32, 11, 1510.0 + 176.279541015625) / gold == pytest.approx(1.893, abs=0.002)
    offsets = 1510.0 + 176.279541015625 + np.arange(-100.0, 100.1, 5.0)
    window = max(e4.max_cross2(32, 11, float(f)) for f in offsets)
    assert 10 * np.log10(window) == pytest.approx(-20.95, abs=0.01)


def test_the_leakage_folds_the_loops_error_transfer_at_each_aliased_offset() -> None:
    """The discriminator sees the leaked term through the loop's error transfer 1 / (1 + g) at its beat, folded onto the
    1 kHz block rate; |1 / (1 + g)|^2 of the 35 Hz loop reaches 1.256 at 500 Hz. c_g takes, over the survey's offset
    +-100 Hz, the worst product of the code's |rho|^2 and that gain."""
    loop = CarrierLoop.gnsssdr(35.0, 1e-3)
    f = np.linspace(-500.0, 500.0, 100001)
    assert np.max(np.abs(loop.freq_response(2 * np.pi * f * 1e-3, "disc")) ** 2) == pytest.approx(1.2558, abs=1e-3)
    for ghost, f_g in ((32, 1510.0), (31, -2440.0)):
        for real in (4, 11):
            offsets = f_g - SURVEY_SATS_A[real] + np.arange(-100.0, 100.1, 5.0)
            folded = (offsets + 500.0) % 1000.0 - 500.0  # onto the 1 kHz block rate
            gain = np.abs(loop.freq_response(2 * np.pi * folded * 1e-3, "disc")) ** 2
            expect = 10**4.5 * 1e-3 * max(e4.max_cross2(ghost, real, float(o)) * float(g)
                                          for o, g in zip(offsets, gain, strict=True))  # fmt: skip
            assert e4.leakage(ghost, f_g, real, SURVEY_SATS_A[real], 45.0) == pytest.approx(expect, rel=1e-9)


def survey_a_segment(tmp: Path) -> e2.Segment:
    """The fake segment with segment A's surveyed channels: the seven real satellites and the two ghosts."""
    chans = {i: ("G", "1C", p) for i, p in enumerate((*SURVEY_SATS_A, 32, 31))}
    return dataclasses.replace(segment(tmp), channels=chans, ghost_ch=[7, 8],
                               expected_doppler_hz={**SURVEY_SATS_A, 32: 1510.0, 31: -2440.0})  # fmt: skip


def screened_ghosts(sigma: float) -> list[GhostSpec]:
    from gnssaudit.inject.families import SCREEN_STREAM, PowerLaw

    return [GhostSpec(prn, f, 0.0, 45.0, 0.0, i, screen=PowerLaw(sigma, 1.0, 2.5, i, SCREEN_STREAM))
            for i, (prn, f) in enumerate(((32, 1510.0), (31, -2440.0)))]  # fmt: skip


def test_the_screened_bound_is_sqrt_of_tol_squared_plus_the_leaked_variance(monkeypatch: pytest.MonkeyPatch,
                                                                            tmp_path: Path) -> None:  # fmt: skip
    """The bound's arithmetic, exactly: with every ghost's c fixed at 0.3, two ghosts at sigma 0.6 give
    sqrt(0.1^2 + 2 x 0.3 x F(0.6))."""
    monkeypatch.setattr(e4, "leakage", lambda *a: 0.3)
    seg = survey_a_segment(tmp_path)
    expect = float(np.sqrt(0.1**2 + 2 * 0.3 * 2 * (1 - np.exp(-(0.6**2) / 2))))
    assert e4.screened_tol(seg, screened_ghosts(0.6), 0) == pytest.approx(expect, rel=1e-12)
    assert e4.screened_tol(seg, screened_ghosts(0.0), 0) == pytest.approx(0.1, rel=1e-12)  # no screen: the full gate


# The bounds on segment A's real channels (run 3's survey), PRN: (P1 at 0.6 rad, P2 at 0.1 rad)
SEGMENT_A_BOUNDS = {4: (0.469, 0.128), 6: (0.445, 0.125), 7: (0.430, 0.124), 9: (0.440, 0.125), 11: (0.449, 0.126),
                    16: (0.413, 0.122), 26: (0.418, 0.122)}  # fmt: skip


def test_the_screened_bounds_on_segment_a(tmp_path: Path) -> None:
    """The bounds pinned: 0.413-0.469 thermal SDs at P1 and 0.122-0.128 at P2."""
    seg = survey_a_segment(tmp_path)
    for ch, (_, _, prn) in seg.channels.items():
        if ch in seg.ghost_ch:
            continue
        got = tuple(round(e4.screened_tol(seg, screened_ghosts(s), ch), 3) for s in (0.6, 0.1))
        assert got == SEGMENT_A_BOUNDS[prn], prn


def test_a_whole_stream_screen_is_caught_at_p1_and_not_reliably_at_p2(tmp_path: Path) -> None:
    """A screen applied to the whole stream, signal and noise together, reaches each real channel's discriminator only
    through the loop: d differs by the error transfer of phi, Var = integral S_phi |1 / (1 + g)|^2 df (the noise,
    rotated by what the loop tracks, cancels to first order). By the 35 Hz loop model, at P1 that is 0.099 rad RMS,
    0.48-0.92 thermal SDs on segment A's real channels (C/N0 40.6-46.3 dB-Hz), 1.10-2.08 times their bounds: caught. At
    P2 it is 0.08-0.15, 0.64-1.22 times theirs: not reliably caught."""
    loop = CarrierLoop.gnsssdr(35.0, 1e-3)
    f = np.linspace(-500.0, 500.0, 200001)
    e2_gain = np.abs(loop.freq_response(2 * np.pi * f * 1e-3, "disc")) ** 2
    seg = survey_a_segment(tmp_path)
    ratios = {}
    for sigma in (0.6, 0.1):
        psd = (1.0 + f**2) ** (-2.5 / 2)
        psd *= sigma**2 / np.trapezoid(psd, f)
        rms = float(np.sqrt(np.trapezoid(psd * e2_gain, f)))
        for ch, (_, _, prn) in seg.channels.items():
            if ch not in seg.ghost_ch:
                sds = rms * np.sqrt(2 * 10 ** (SURVEY_CN0_A[prn] / 10) * 1e-3)
                ratios[sigma, prn] = sds / e4.screened_tol(seg, screened_ghosts(sigma), ch)
    p1, p2 = [ratios[k] for k in ratios if k[0] == 0.6], [ratios[k] for k in ratios if k[0] == 0.1]
    assert min(p1) == pytest.approx(1.10, abs=0.01) and max(p1) == pytest.approx(2.08, abs=0.01) and min(p1) > 1
    assert min(p2) == pytest.approx(0.64, abs=0.01) and max(p2) == pytest.approx(1.22, abs=0.01)
    # at P2 only the strongest real channel, PRN 9 (46.3 dB-Hz), is above its bound
    assert [prn for (sig, prn), r in ratios.items() if sig == 0.1 and r > 1] == [9]


def test_a_screened_units_real_channels_meet_a_screen_scaled_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a screened unit's real channels G-identity checks the RMS against tol = sqrt(IDENTITY_TOL^2 + sum over ghosts
    of c * F(sigma)), c each ghost's worst leakage into that channel at the survey's Dopplers; the screened ghost
    channels stay sync-only. The smoke's measured 0.111 thermal SDs pass; the gate states the rule and each bound."""
    s = scope_run(tmp_path, monkeypatch, **{SCREENED: {"real_jitter_cyc": 0.111 * SD}})
    gate = s["gates"]["G-identity[A]"]
    assert gate["passed"] is True and set(gate["screened_units"]) == {SCREENED}
    assert "phase screen" in gate["screened_rule"] and "cross-correlation" in gate["screened_rule"]
    seg = segment(tmp_path, SCOPE)
    ghosts = ghost_specs(e4.disturbances(SCOPE, seg, {u.name: u for u in e4.plan_e4(SCOPE, seg)}[SCREENED]))
    for ch, tol in gate["screened_units"][SCREENED]["real_tol"].items():
        assert tol == pytest.approx(e4.screened_tol(seg, ghosts, int(ch)), rel=1e-12)
        assert 0.3 < tol < 0.6  # PRN 4 and 9 against PRN 32 and 31, at 0.6 rad
    ident = json.loads((tmp_path / "results" / "E4" / "scope" / "units" / SCREENED / "unit.json").read_text())
    assert ident["identity_rule"] == "screen_bound"
    assert {ch: v["rule"] for ch, v in ident["identity"].items()} == {"0": "screen_bound", "1": "screen_bound",
                                                                      "2": "sync_only", "3": "sync_only"}  # fmt: skip


@pytest.mark.parametrize(("who", "special"), [(SCREENED, {"real_jitter_cyc": 1.0 * SD}),
                                              (SCREENED, {"real_jitter_cyc": 2.5 * SD}),
                                              (SCREENED, {"start_at": 8.0}),
                                              ("A-main-noise-70-A-r1", {"real_jitter_cyc": 0.111 * SD}),
                                              ("A-e5-clock-A-r1", {"real_jitter_cyc": 0.111 * SD})],
                         ids=["screened-1-sd", "screened-2.5-sd", "screened-sync-lost", "main-0.111-sd",
                              "after-phase-0.111-sd"])  # fmt: skip
def test_g_identity_fails_a_screened_unit_beyond_its_bound_or_its_sync_and_an_unscreened_unit_beyond_the_full_tol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, who: str, special: dict[str, float]
) -> None:
    """A screen-specific fault the sync check alone would pass: a screened unit's real channels 1 or 2.5 thermal SDs
    apart fail the screen-scaled bound (a screen on the whole stream gives P1's real channels 0.48-0.92: the test
    above). So does one whose first real channel starts 6 s into the 11 s pre-onset span (under 90 % of records at
    common stamps). A main unit, or an after-phase unit (its phase starts at the onset), at the smoke's 0.111 thermal
    SDs still fails the full IDENTITY_TOL (0.1)."""
    gate = scope_run(tmp_path, monkeypatch, **{who: special})["gates"]["G-identity[A]"]
    assert gate["passed"] is False and set(gate["screened_units"]) == {SCREENED}


# ------------------------------------------------------------------------------------------ per-attempt warm-up
WARMUP = [{0: {"prn": 4, "records": 5000, "lock_median": 0.05, "lock_mean": 0.06, "doppler_median_hz": -1500.0,
               "doppler_expected_hz": -2002.5, "doppler_offset_hz": 502.5, "failed": "lock"}},
          {0: {"prn": 4, "records": 5000, "lock_median": 0.9, "lock_mean": 0.9, "doppler_median_hz": -1502.4,
               "doppler_expected_hz": -2002.5, "doppler_offset_hz": 500.1, "failed": "doppler"}}]  # fmt: skip


def test_e2s_injection_keeps_an_excluded_channels_track_aside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A channel still unlocked after the last attempt leaves the twin's tracks (no pair uses it) and is kept aside in
    `excluded`, so its columns can be written."""
    seg = segment(tmp_path)
    ctx = e4.Context(SPEC, tmp_path, tmp_path / "work", "x", None, {"A": seg}, {}, {}, {})
    u = plan(tmp_path)["A-main-noise-60-A-r1"]
    ds = e4.disturbances(SPEC, seg, u)
    tracks = fake_tracks(seg, u, ds)
    twin_bin = tmp_path / "twin.bin"
    twin_bin.write_bytes(b"\0" * 16)
    report = InjectionReport(1.0, {}, 0, "s", "", N_REC * 10, (), {"total": 0.25})
    art = RunArtifacts(ctx.work / u.name, "cfg", ctx.work / "log", 0, {}, None, 0.5)
    monkeypatch.setattr(e2, "inject_twin", lambda *a, **k: (SourceSpec(path=twin_bin, item_type="ishort", fs_hz=FS),
                                                             report))  # fmt: skip
    monkeypatch.setattr(e2, "receive", lambda *a, **k: Twin(u.name, None, art, dict(tracks), None, attempts=2,
                                                             unlocked=[0], warmup=WARMUP))  # fmt: skip
    tw, src = e2._inject_receive(ctx, u, ds=ds)
    assert 0 not in tw.tracks and sorted(tw.tracks) == [1, 2, 3]
    assert sorted(tw.excluded) == [0] and tw.excluded[0] is tracks[0]
    assert src is not None and src.path == twin_bin


class ExcludingRx(FakeRx):
    """FakeRx whose twins exclude real channel 0 after two attempts, as e2._inject_receive leaves them."""

    def __call__(self, ctx: e2.Context, u: Any, *, keep: Path | None = None, ds: Any = None, max_attempts: int = 0,
                 free_failed_dumps: bool = False) -> tuple[Twin, None]:  # fmt: skip
        tw, _ = super().__call__(ctx, u, keep=keep, ds=ds, max_attempts=max_attempts,
                                 free_failed_dumps=free_failed_dumps)  # fmt: skip
        tw.excluded, tw.unlocked, tw.attempts, tw.warmup = {0: tw.tracks.pop(0)}, [0], 2, WARMUP
        return tw, None


@pytest.mark.parametrize(("name", "kept"), [("A-main-noise-60-A-r3", "iw_ch"), ("A-clean-data-r1", "track_ch")])
def test_an_excluded_channels_columns_and_every_attempts_warm_up_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, kept: str
) -> None:
    """A jammed unit (main r3, no clean twin: the pairing needs none) and a clean twin each write an excluded channel's
    reduced columns and its Doppler (excluded_ch<ch>.parquet, listed in done.json; no iw or track file, so nothing
    scores or pairs it), and unit.json records every attempt's per-channel warm-up statistics."""
    seg = segment(tmp_path)
    units = plan(tmp_path)
    u = units[name]
    run_dir = tmp_path / "results" / "E4" / "x"
    ctx = e4.Context(SPEC, run_dir, tmp_path / "work", "x", None, {"A": seg}, {}, {}, {}, plan=units)
    fake_world(monkeypatch, tmp_path, ExcludingRx(seg))
    (e4.run_clean if u.block == "clean" else e4.run_jammed)(ctx, u)
    udir = ctx.unit_dir(u.name)
    files = set(json.loads((udir / "done.json").read_text())["files"])
    assert "excluded_ch0.parquet" in files and f"{kept}0.parquet" not in files and f"{kept}1.parquet" in files
    excluded = pq.read_table(udir / "excluded_ch0.parquet")
    assert tuple(excluded.column_names) == (*e4.IW_REAL_COLUMNS, "dop_hz") and excluded.num_rows == N_REC
    rec = json.loads((udir / "unit.json").read_text())
    assert rec["attempts"] == 2 and rec["unlocked"] == [0] and rec["warmup"] == jsonable(WARMUP)


class OffStampExcludingRx(ExcludingRx):
    """ExcludingRx whose excluded channel's t_rx_s is one ulp off its clock's at one record."""

    def __call__(self, ctx: e2.Context, u: Any, *, keep: Path | None = None, ds: Any = None, max_attempts: int = 0,
                 free_failed_dumps: bool = False) -> tuple[Twin, None]:  # fmt: skip
        tw, _ = super().__call__(ctx, u, keep=keep, ds=ds, max_attempts=max_attempts,
                                 free_failed_dumps=free_failed_dumps)  # fmt: skip
        tw.excluded[0] = one_ulp_off(tw.excluded[0])
        return tw, None


@pytest.mark.parametrize("name", ["A-main-noise-60-A-r3", "A-clean-data-r1"])
def test_an_excluded_channel_whose_dump_stamps_are_not_its_clocks_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """An excluded channel's file keeps sample_count, not t_rx_s, as an iw file does: one ulp off is refused before any
    parquet file is written, on a jammed unit and on a clean twin (whose own tracks keep t_rx_s)."""
    seg = segment(tmp_path)
    units = plan(tmp_path)
    u = units[name]
    ctx = e4.Context(SPEC, tmp_path / "results" / "E4" / "x", tmp_path / "work", "x", None, {"A": seg}, {}, {}, {},
                     plan=units)  # fmt: skip
    fake_world(monkeypatch, tmp_path, OffStampExcludingRx(seg))
    with pytest.raises(RuntimeError, match="channel 0: .*t_rx_s"):
        (e4.run_clean if u.block == "clean" else e4.run_jammed)(ctx, u)
    assert not list(ctx.unit_dir(u.name).glob("*.parquet"))


# -------------------------------------------------------------------------------------- the receiver's attempts
def alias_start(tracks: dict[int, pa.Table], ch: int) -> dict[int, pa.Table]:
    """The tracks with channel ch's Doppler 500 Hz off: an alias start, which the warm-up's Doppler test catches."""
    t = tracks[ch]
    i = t.schema.get_field_index("dop_hz")
    return {**tracks, ch: t.set_column(i, "dop_hz", pa.array(t.column("dop_hz").to_numpy() + 500.0))}


@pytest.mark.parametrize(("cap", "fails"), [(6, 4), (6, 9)])
def test_e4_receives_a_twin_up_to_its_specs_rx_attempts_and_frees_each_failed_attempts_dumps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: int, fails: int
) -> None:
    """Up to the spec's rx_attempts runs, beyond E2's 3, stopping at the first that meets the lock policy. A failed
    attempt's dumps are freed once its warm-up statistics are taken, so one run's dumps at most are on disk, within
    unit_bytes' bound; unit.json holds every attempt's statistics and the unit keeps every attempt's log. Attempt
    directories a crash left behind are cleared first (the fake receiver refuses a directory that is not empty). Ghost
    0 starts on the 500 Hz alias in the first `fails` runs."""
    spec = {**SPEC, "rx_attempts": cap}
    seg = segment(tmp_path, spec)
    units = plan(tmp_path, spec)
    u = units["A-main-noise-60-A-r3"]  # no clean twin: the unit needs no other
    good = fake_tracks(seg, u, e4.disturbances(spec, seg, u))
    g0 = seg.ghost_ch[0]
    ctx = e4.Context(spec, tmp_path / "run", tmp_path / "work", "x", None, {"A": seg}, {}, {}, {}, plan=units)
    ctx.run_dir.mkdir()
    disk_free(monkeypatch, 10**15)
    monkeypatch.setattr(e2, "SHM_ROOT", tmp_path / "shm")
    report = InjectionReport(1.0, {}, 0, "sha", "", N_REC * 10, (), {"total": 0.25})

    def inject_twin(name: str, *args: Any, **kwargs: Any) -> tuple[SourceSpec, InjectionReport]:
        path = e2.shm_path(ctx, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(16))
        return SourceSpec(path=path, item_type="ishort", fs_hz=FS / DECIM), report

    monkeypatch.setattr(e2, "inject_twin", inject_twin)
    for k in (1, 4, 5, 40):  # a crashed run's attempts, E2's range and beyond the cap
        stale = ctx.work / f"{u.name}~{k}"
        stale.mkdir(parents=True)
        (stale / "gnss-sdr.log").write_text("a crashed run\n")
    rx = DumpingRx(monkeypatch, seg.channels, lambda k: alias_start(good, g0) if k < fails else dict(good),
                   records=N_REC)  # fmt: skip
    e4.run_jammed(ctx, u)
    n, bad = min(fails + 1, cap), min(fails, cap)
    udir = ctx.unit_dir(u.name)
    rec = json.loads((udir / "unit.json").read_text())
    assert rec["attempts"] == n == len(rx.dirs) and rec["lock_ok"] is (fails < cap)
    assert [a[str(g0)]["failed"] for a in rec["warmup"]] == ["doppler"] * bad + [None] * (n - bad)
    assert sorted(p.name for p in udir.glob("*.gnss-sdr.log")) == sorted(
        [f"{u.name}.gnss-sdr.log", *(f"{u.name}~{k}.gnss-sdr.log" for k in range(1, n))]
    )
    assert all((udir / f"{u.name}~{k}.gnss-sdr.log").read_text() == f"run {k}\n" for k in range(1, n))
    for k, seen in enumerate(rx.seen):
        assert list(seen.values()) == [RUN_KEPT] * k  # each failed attempt lost its dumps only, before the next run
    one_run = N_REC * len(seg.channels) * e4.DUMP_B_PER_RECORD
    assert rx.peak_dump_bytes == one_run <= e4.unit_bytes(seg, u)[1]


def test_a_units_dump_bound_is_one_runs_dumps_plus_one_runs_margin_whatever_its_attempts(tmp_path: Path) -> None:
    """A unit holds one run's dumps at once (measured above); the bound adds one run's margin (DUMP_RUNS_AT_ONCE)."""
    for cap in (1, 30, 50):
        spec = {**SPEC, "rx_attempts": cap}
        seg = segment(tmp_path, spec)
        for u in plan(tmp_path, spec).values():
            assert e4.unit_bytes(seg, u)[1] == 2 * N_REC * len(seg.channels) * (112 + 56)


def test_truth_lost_counts_each_record_at_its_integration_time() -> None:
    """Each kept record counts its configuration's integration time T, E4's default 1 ms: at T = 20 ms, counting each
    record as 1 ms would read a ghost that kept its truth as about 59.85 s lost after onset."""
    t20 = np.arange(0.0, 120.0, 0.02)
    t1 = np.arange(0.0, 120.0, 0.001)

    def truth(t: np.ndarray) -> pa.Table:
        return pa.table({"t_rx_s": t, "valid": np.ones(t.size, bool), "transient": np.zeros(t.size, bool)})

    span = 120.0 - 55.0 - e2.SETTLE_S
    assert e4.lost_truth_s(truth(t20), 55.0, 120.0, t_int_s=0.02) == pytest.approx(0.0, abs=0.021)
    assert e4.lost_truth_s(truth(t20), 55.0, 120.0) == pytest.approx(span * 0.95, abs=0.03)  # counted as 1 ms each
    assert e4.lost_truth_s(truth(t1), 55.0, 120.0) == e4.lost_truth_s(truth(t1), 55.0, 120.0, t_int_s=e4.T_S)
    assert e4.lost_truth_s(truth(t1), 55.0, 120.0) == pytest.approx(0.0, abs=0.0011)
