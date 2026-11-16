"""The held-out manifest, registry/heldout-manifest.yaml: segment B and configuration set B, which mirrors E4-cal's
cells and levels under set B's own root, with the pulsed class added. Checked here:

- its SHA-256 is the one the pre-registration cites, and E4's held-out guard opens set B only at D-20 (the frozen
  pre-registration with registry/d20.yaml committed beside it);
- segment B is named as the registry holds it, and set B mirrors experiments/E4-cal.yaml key for key;
- set B's draws are the manifest's, do not depend on set B's survey, and share no seed with set A or any confirmatory
  root; its intervals use set B's root as their seed;
- the pulsed class: its power per 1 ms integration varies only at 0.1 kHz, and the pulsed CW's despread level depends
  on the start drawn per realization, so it has a reading of its own (e4.pulsed_cw_line_power); pulsed noise needs none;
- set B's run spec is the manifest's with only the rule-derived values filled;
- what the E4 smoke runs shared with E4-cal's draws.

Every test runs under a guard that fails on opening a segment B path. The plans run on stand-in segments: E4's plan
reads a segment's key and its number of ghosts only."""

import builtins
import copy
import hashlib
import io
import json
import os
import re
import subprocess
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from gnssaudit.experiments import e2, e3, e4, e7
from gnssaudit.inject import Disturbance, IQSource, disturbance_seed, ghost_code_chips
from gnssaudit.inject.families import _noise_taps, ghost_specs, unit_waveform
from gnssaudit.provenance import canonical_json, run_id
from gnssaudit.registry import load_intervals
from gnssaudit.signals import carrier_hz
from gnssaudit.sim import despread
from gnssaudit.truth.rxtime import TwinClock
from tests.helpers import HELD_OUT_MARKS, file_sha, git

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "registry" / "heldout-manifest.yaml"
PREREG = REPO / e4.PREREGISTRATION_FILE
CAL_PATH = REPO / "experiments" / "E4-cal.yaml"
# Two stand-in surveys of segment B, for planning only: run 3's survey A values (E4-cal.yaml's survey check) and
# another placement. Set B's real survey is read only after D-20; its draws must not depend on it.
STAND_INS = ([(32, 1510.0), (31, -2440.0)], [(30, 1490.0), (29, -2510.0)])
# A third, off E2's 10 Hz grid on purpose (set B's spec generator only): ghost 0 at +1495.5 Hz, so that f_g0 + beat
# crosses the wrap's edge at +1500 Hz for the 7 Hz beats. It pins the rule wrap(f_g0 + beat) itself, which wrapping
# before adding the beat, or f_g0 rounded to 1 Hz, would break.
WRAP_EDGE = [(27, 1495.5), (26, -2490.0)]


# ------------------------------------------------------------------------------- no segment B path is opened
@pytest.fixture(autouse=True)
def no_segment_b_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test of this module runs with open() refusing a segment B path: none is opened before D-20."""

    def check(file: object) -> None:
        name = os.fsdecode(file) if isinstance(file, (str, bytes, os.PathLike)) else ""
        if any(m in name for m in HELD_OUT_MARKS):
            raise AssertionError(f"a segment B path was opened: {name} (R-P3-9)")

    real_open, real_io_open, real_os_open = builtins.open, io.open, os.open

    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        check(file)
        return real_open(file, *args, **kwargs)

    def guarded_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        check(file)
        return real_io_open(file, *args, **kwargs)

    def guarded_os_open(path: Any, *args: Any, **kwargs: Any) -> int:
        check(path)
        return real_os_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_io_open)
    monkeypatch.setattr(os, "open", guarded_os_open)


def test_the_guard_fails_on_opening_a_segment_b_path(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="segment B path"):
        (tmp_path / "JT23_16.1.1_L1_E1.iq").write_bytes(b"")
    with pytest.raises(AssertionError, match="segment B path"):
        Path("/srv/gnss/results/E2/9650dc00e766/units/survey-B/survey.json").read_text()


# ------------------------------------------------------------------------------------------------ helpers
def load(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def manifest() -> dict[str, Any]:
    return load(MANIFEST)


def cal() -> dict[str, Any]:
    return load(CAL_PATH)


def stand_in(
    tmp: Path, key: str, spec: Mapping[str, Any], survey: list[tuple[int, float]], duration_s: float = 0.025
) -> e2.Segment:
    """A segment as E2's survey returns it, for planning only: one real channel and the survey's two ghosts (E2's
    chip0 rule), on a sparse, never-read file of duration_s (the unit's end in the pulsed CW's reading)."""
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / f"stand-in-{key}.iq"
    n = round(duration_s * 4.0e4)
    with path.open("wb") as fh:
        fh.truncate(2 * n)
    src = IQSource(path=path, item_type="ibyte", fs_hz=4.0e4, sample_start=0, sample_end=n)
    root = int(spec["seed"])
    ghosts = [Disturbance("ghost", {"prn": float(p), "doppler_hz": d, "doppler_rate_hzps": 0.0,
                                    "chip0": 17.3 + 101.0 * i}, 0.0, 0.0, float(spec["ghosts"]["cn0_db_hz"]),
                          disturbance_seed(root, 0, 0, i))
              for i, (p, d) in enumerate(survey)]  # fmt: skip
    channels = {0: ("G", "1C", 4), 1: ("G", "1C", survey[0][0]), 2: ("G", "1C", survey[1][0])}
    clock = TwinClock(fs_native_hz=4.0e4, sample_start=0, decim=4, delay=0.0)
    return e2.Segment(key, src, clock, 1.77e-7, 2.0, 2.0, 1.5, channels, [1, 2], ghosts, 1.0, 0.0,
                      {p: d for p, d in survey})  # fmt: skip


def reference(survey: list[tuple[int, float]], sha: str = "0" * 64) -> dict[str, Any]:
    """A stand-in survey of segment B as set B's spec records it: a SHA-256 and each ghost's [PRN, Doppler (Hz)]."""
    return {"sha256": sha, "ghosts": [[p, d] for p, d in survey]}


def set_b_spec(m: Mapping[str, Any], survey: list[tuple[int, float]]) -> dict[str, Any]:
    """The manifest's spec on a given survey of segment B (e4.set_b_spec): each CW's f_hz is wrap(f_g0 + beat_hz), f_g0
    the survey's ghost 0 Doppler, and the reference ghosts are the survey's, with a stand-in SHA-256."""
    return e4.set_b_spec(m, reference(survey))


def set_a_plan(tmp: Path) -> tuple[dict[str, Any], list[e4.Unit]]:
    c = cal()
    survey = [(int(p), float(d)) for p, d in c["survey_check"]["reference"]["A"]["ghosts"]]  # run 3's survey A
    return c, e4.plan_e4(c, stand_in(tmp, "A", c, survey))


def set_b_plan(tmp: Path, survey: list[tuple[int, float]] = STAND_INS[0]) -> tuple[dict[str, Any], list[e4.Unit]]:
    spec = set_b_spec(manifest(), survey)
    return spec, e4.plan_e4(spec, stand_in(tmp, "B", spec, survey))


def all_seeds(spec: Mapping[str, Any], units: list[e4.Unit]) -> set[int]:
    return set().union(*map(set, e4.planned_seeds(spec, units).values()))


def digest(seeds: list[int]) -> str:
    """The manifest's digest of a seed list: SHA-256 of the sorted seeds, one decimal per line."""
    return hashlib.sha256("\n".join(str(s) for s in sorted(seeds)).encode()).hexdigest()


def commit(repo: Path, rel: str, text: str) -> None:
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(text)
    git(repo, "add", rel)
    git(repo, "commit", "-q", "-m", f"add {rel}")


def d20_stand_in() -> dict[str, Any]:
    """A d20.yaml of D20_KEYS with stand-in values (their values are the set B scorer's to check)."""
    return {"d20_date": "2026-11-20", "freeze_commit": "0" * 40, "note_sha256": "0" * 64,
            "manifest_sha256": file_sha(MANIFEST), "e4_cal_run_id": "E4/632fbcf2cf02",
            "e4_cal_analysis_commit": "0" * 40}  # fmt: skip


def mappings(x: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(x, Mapping):
        yield x
        for v in x.values():
            yield from mappings(v)
    elif isinstance(x, list):
        for v in x:
            yield from mappings(v)


# ------------------------------------------------------------------------------------ the SHA-256 and D-20
def test_the_manifest_is_the_file_the_preregistration_cites() -> None:
    assert load(PREREG)["heldout_manifest"] == {"path": "registry/heldout-manifest.yaml", "sha256": file_sha(MANIFEST)}


def test_the_preregistration_is_frozen_and_opens_set_b_only_with_d20_yaml(tmp_path: Path) -> None:
    """The preregistration has one status key, at the top, and this repository is at D-20. In a scratch repository, a
    draft and the freeze commit alone each leave set B refused; the freeze with d20.yaml opens it, and d20.yaml beside
    a draft closes it again."""
    text = PREREG.read_text()
    doc = yaml.safe_load(text)
    assert doc["status"] == "frozen" and text.count("status: frozen") == 1
    assert [mp for mp in mappings(doc) if "status" in mp] == [doc]
    assert e4.d20_exists(REPO) is True  # this repository: D-20, the commit after the freeze
    draft = text.replace("status: frozen", "status: draft", 1)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    commit(repo, e4.PREREGISTRATION_FILE, draft)
    spec_b = manifest()["spec"]
    assert e4.d20_exists(repo) is False
    with pytest.raises(e4.HeldOut):
        e4.refuse_heldout(spec_b, repo=repo)
    commit(repo, e4.PREREGISTRATION_FILE, text)
    assert e4.d20_exists(repo) is False  # the freeze commit: one commit before D-20
    with pytest.raises(e4.HeldOut):
        e4.refuse_heldout(spec_b, repo=repo)
    commit(repo, e4.D20_FILE, yaml.safe_dump(d20_stand_in()))
    assert e4.d20_exists(repo) is True
    e4.refuse_heldout(spec_b, repo=repo)
    commit(repo, e4.PREREGISTRATION_FILE, draft)  # d20.yaml beside a draft: closed again
    assert e4.d20_exists(repo) is False


# --------------------------------------------------------------------------- segment B and set B's design
def test_segment_b_is_named_as_the_registry_holds_it() -> None:
    rec = manifest()["recording"]
    iv = load_intervals()[rec["interval_id"]]
    for key in ("dataset_id", "file", "sample_start", "sample_end", "state"):
        assert rec[key] == iv[key], key
    assert (rec["dataset_id"], rec["file"]) in e4.HELD_OUT_RECORDINGS
    (ds,) = [d for d in load(REPO / "registry" / "datasets.yaml")["datasets"] if d["id"] == rec["dataset_id"]]
    (f,) = [f for f in ds["files"] if f["name"] == rec["file"]]
    assert rec["published_checksum"] == f["published_checksum"] and rec["prefix_sha256"] == f["sha256"]
    assert rec["local_path"] == f["local_path"]
    assert rec["doi"] == ds["doi_or_url"]
    assert rec["duration_s"] == pytest.approx((rec["sample_end"] - rec["sample_start"]) / rec["fs_hz"], abs=1e-9)
    assert manifest()["spec"]["segments"]["B"]["interval"] == rec["interval_id"]
    named = manifest()["held_out_paths"]
    assert rec["local_path"] in named and any("survey-B/survey.json" in p for p in named)


def test_set_b_mirrors_e4_cal_under_its_own_root() -> None:
    """Every key of experiments/E4-cal.yaml is set B's, except its set, root, segment and survey reference; each CW
    is set by its beat on ghost 0, the rule that gives E4-cal's f_hz on run 3's survey A; added are the pulsed class
    and the lock reserve rule (e4.RESERVE_KEY), set B's one key E4-cal has not."""
    m, c = manifest(), cal()
    assert m["mirrors"] == {"path": "experiments/E4-cal.yaml", "sha256": file_sha(CAL_PATH)}
    s = m["spec"]
    assert s["config_set"] == m["config_set"] == "B"
    assert s["seed"] == m["root_seed"] == e4.CONFIG_SET_ROOTS["B"] == 20261104
    differs = {"config_set", "seed", "segments", "families", "blocks", "survey_check"}
    assert set(s) == set(c) | {e4.RESERVE_KEY} and e4.RESERVE_KEY not in c
    assert s[e4.RESERVE_KEY] == {"extra_entries": 30}
    assert {k: s[k] for k in set(c) - differs} == {k: c[k] for k in set(c) - differs}
    (seg_a,) = c["segments"].values()
    assert s["segments"] == {"B": {**seg_a, "interval": m["recording"]["interval_id"]}}
    f_g0_a = float(c["survey_check"]["reference"]["A"]["ghosts"][0][1])
    for fam, p in c["families"].items():
        q = dict(s["families"][fam])
        if e4.family_kind(c, fam) in e4.CW_KINDS:
            assert e4.wrap_hz(f_g0_a + float(q.pop("beat_hz"))) == pytest.approx(float(p["f_hz"]), abs=1e-9), fam
            p = {k: v for k, v in p.items() if k != "f_hz"}
        assert q == p, fam
    added = set(s["families"]) - set(c["families"])
    assert added == set(m["pulsed"]["families"]) and {e4.family_kind(s, f) for f in added} == set(e4.PULSED)
    assert {k: v for k, v in s["blocks"].items() if k in c["blocks"]} == c["blocks"]
    assert set(s["blocks"]) - set(c["blocks"]) == {m["pulsed"]["block"]}
    sc, ca = s["survey_check"], c["survey_check"]
    assert {k: v for k, v in sc.items() if k != "reference"} == {k: v for k, v in ca.items() if k != "reference"}
    assert list(sc["reference"]) == ["B"] and sc["reference"]["B"]["path"].endswith("units/survey-B/survey.json")


def test_set_b_intervals_take_set_b_root_as_their_seed() -> None:
    """The crossed bootstrap, B = 2 000, is seeded with the set's own root: 20261029 for set A, 20261104 for set B."""
    m = manifest()
    assert m["analysis"]["bootstrap"] == {"replicates": 2000, "seed": m["root_seed"]}
    assert m["root_seed"] == e4.CONFIG_SET_ROOTS["B"] and cal()["seed"] == e4.CONFIG_SET_ROOTS["A"] == 20261029


def test_the_pulsed_class_differs_from_its_continuous_counterparts_by_the_gate_alone() -> None:
    s = manifest()["spec"]
    fams, main, pul = s["families"], s["blocks"]["main"], s["blocks"][manifest()["pulsed"]["block"]]
    gate = ("kind", "prf_hz", "duty")
    assert {k: v for k, v in fams["pulsed_noise"].items() if k not in gate} == fams["noise"]
    assert {k: v for k, v in fams["pulsed_cw"].items() if k not in gate} == {k: v for k, v in fams["cw"].items()
                                                                               if k != "kind"}  # fmt: skip
    assert fams["pulsed_noise"]["prf_hz"] == fams["pulsed_cw"]["prf_hz"] == 100.0
    assert fams["pulsed_noise"]["duty"] == fams["pulsed_cw"]["duty"] == 0.01  # 100 us bursts at 0.1 kHz
    assert pul["cells"] == {"pulsed_noise": main["cells"]["noise"], "pulsed_cw": main["cells"]["cw"]}
    assert pul["K"] == main["K"] and pul.get("ghosts", "data") == "data" and "scored_ghosts" not in pul
    assert pul["seed_block"] not in {b["seed_block"] for b in cal()["blocks"].values()}


@pytest.mark.parametrize(("prf_hz", "width_s", "varies"), [(100.0, 1e-4, True), (1000.0, 1e-4, False),
                                                           (1000.0, 1e-5, False), (10000.0, 1e-5, False),
                                                           (10000.0, 1e-6, False)])  # fmt: skip
def test_a_pulse_train_varies_its_power_per_integration_only_at_the_0p1_khz_rate(
    prf_hz: float, width_s: float, varies: bool
) -> None:
    """A period of 1 ms or a whole fraction of it (the pulsed grid's 1 and 10 kHz) puts the same on-time in every 1 ms
    integration, so per integration the train carries its continuous counterpart's mean power; only the 0.1 kHz rate
    makes it vary. On the injector's own waveform (inject.families.unit_waveform, a pulsed CW, unit mean power)."""
    d = Disturbance("pulsed_cw", {"f_hz": 7.0, "prf_hz": prf_hz, "duty": width_s * prf_hz}, 0.0, 0.0, 0.0, 20261104)
    x = unit_waveform(d, 0, 50_000, 1.0e6)  # 50 ms at 1 MS/s
    p = (np.abs(x) ** 2).reshape(50, 1000).mean(axis=1)  # power per 1 ms integration
    assert float(np.mean(np.abs(x) ** 2)) == pytest.approx(1.0, rel=0.02)
    spread = float(p.std() / p.mean())
    assert spread > 1.0 if varies else spread < 1e-9


@pytest.mark.parametrize(("prf_hz", "width_s"), [(100.0, 1e-4), (1000.0, 1e-4), (1000.0, 1e-5), (10000.0, 1e-5),
                                               (10000.0, 1e-6)])  # fmt: skip
def test_despread_the_pulsed_cw_pulses_only_at_0p1_khz_and_its_level_follows_the_start(
    prf_hz: float, width_s: float
) -> None:
    """The same energy per integration is not the same correlator response. Despread against a C/A ghost (sim.despread,
    one value per 1 ms code period), at 1 and 10 kHz the gate's harmonics fall on the code's 1 kHz lines: the pulsed
    CW despreads as a steady CW at its beat, its power constant from one integration to the next. At 0.1 kHz the power
    changes: the pulsing reaches the loop. At every rate the level depends on where the bursts fall in the code period,
    which in this 20 ms snapshot on a code without Doppler the start drawn per realization sets. On set A's ghost 0 and
    E4-cal's CW (PRN 32 at +1510 Hz, f_J -483 Hz, a 7 Hz beat), 20 starts, the injector's own waveform."""
    c = cal()
    prn, f_d = c["survey_check"]["reference"]["A"]["ghosts"][0]
    f_j, fs = float(c["families"]["cw"]["f_hz"]), e4.SURVEY_LINE_FS_HZ
    d = despread.Despreader(prn=int(prn), fs_hz=fs, doppler_hz=float(f_d))
    n = d.ns * 20  # 20 integrations: two periods at 0.1 kHz

    def eta(dist: Disturbance) -> np.ndarray:
        return d.despread(unit_waveform(dist, 0, n, fs))

    steady = float(np.mean(np.abs(eta(Disturbance("cw", {"f_hz": f_j}, 0.0, 0.0, 0.0, 1))) ** 2))
    levels = []
    for seed in range(20261104, 20261124):
        e = eta(
            Disturbance("pulsed_cw", {"f_hz": f_j, "prf_hz": prf_hz, "duty": width_s * prf_hz}, 0.0, 0.0, 0.0, seed)
        )
        p = np.abs(e) ** 2
        spread = float(p.std() / p.mean())
        if prf_hz == 100.0:
            assert spread > 1.0
        else:
            assert spread < 1e-9
            beat = np.angle(e[1:] * np.conj(e[:-1])) / (2.0 * np.pi * d.t_s)
            assert np.allclose(beat, e4.beat_hz(f_j, float(f_d)), atol=1e-6)
        levels.append(float(p.mean()) / steady)
    assert max(levels) / min(levels) > 10.0


def test_over_a_unit_the_code_doppler_slides_the_bursts_and_the_mean_line_power_still_spans_10x() -> None:
    """In a unit the ghost's code clock follows its Doppler, d(chips)/dt = 1.023 MHz (1 + f_D / f_L1)
    (inject.families.ghost_code_chips), while the gate is periodic in receiver time and a pulse period is ten code
    periods: each burst falls 1.023 MHz f_D / f_L1 chips/s later in the code, 0.98 chips/s on set A's ghost 0, about
    62 chips over the scored span against a burst of 102. So the pulsed CW's line power drifts within a unit; averaged
    over the scored span (onset + 2 s to the segment's end), for the manifest's train and 20 drawn starts, it still
    spans more than a factor of 10 across realizations. A burst's power at each sample of the code period comes from
    one cumulative sum, checked against the injector's waveform despread by sim.despread."""
    c, fam = cal(), manifest()["spec"]["families"]["pulsed_cw"]
    prn, f_d = c["survey_check"]["reference"]["A"]["ghosts"][0]
    f_j, fs = float(c["families"]["cw"]["f_hz"]), e4.SURVEY_LINE_FS_HZ
    prf, duty = float(fam["prf_hz"]), float(fam["duty"])
    d = despread.Despreader(prn=int(prn), fs_hz=fs, doppler_hz=float(f_d))
    ns, per = d.ns, round(fs / prf)  # samples per code period and per pulse period
    assert per == 10 * ns

    def pulsed(extra: dict[str, float], seed: int) -> np.ndarray:
        params = {"f_hz": f_j, "prf_hz": prf, "duty": duty, **extra}
        return unit_waveform(Disturbance("pulsed_cw", params, 0.0, 0.0, 0.0, seed), 0, per, fs)

    def line(x: np.ndarray) -> float:
        return float(np.mean(np.abs(d.despread(x)) ** 2))

    cw = unit_waveform(Disturbance("cw", {"f_hz": f_j}, 0.0, 0.0, 0.0, 1), 0, per, fs)
    steady = line(cw)
    # a burst from sample a of a code period: its parts in the one or two code periods it falls in, over a pulse period
    cs = np.concatenate([[0.0], np.cumsum(cw[: 2 * ns] * np.conj(d.replica(2)))])
    a = np.arange(ns)
    b = a + int(np.ceil(duty * fs / prf))  # the gate's on-samples from a sample-aligned start
    mid = np.minimum(b, ns)
    power = (np.abs(cs[mid] - cs[a]) ** 2 + np.abs(cs[b] - cs[mid]) ** 2) / duty / ns**2 / (per // ns) / steady
    for a0 in (0, 17, 1000, ns - 100, ns - 1):  # inside one code period, and across its end
        assert line(pulsed({"offset_s": a0 / fs}, 5)) / steady == pytest.approx(power[a0], rel=1e-9)
    rate = 1.023e6 * float(f_d) / carrier_hz("G", "1C")  # chips/s
    seg = c["segments"]["A"]
    iv = load_intervals()[seg["interval"]]
    t = np.linspace(float(c["onset_s"]) + e2.SETTLE_S, (iv["sample_end"] - iv["sample_start"]) / seg["fs_hz"], 631)
    assert rate == pytest.approx(0.98, abs=0.005) and rate * (t[-1] - t[0]) == pytest.approx(62.0, abs=0.5)
    assert duty / prf * 1.023e6 == pytest.approx(102.3)
    means = []
    for seed in range(20261104, 20261124):
        on = np.abs(pulsed({}, seed)) > 0
        rise = np.flatnonzero(on[1:] & ~on[:-1]) + 1
        start = int(rise[0]) % ns if rise.size else 0
        means.append(float(power[np.rint(start + rate * t * fs / 1.023e6).astype(int) % ns].mean()))
    assert max(means) / min(means) > 10.0


# ------------------------------------------------------------------------------------- the pulsed CW's reading
# Table 1 of the pulsed-CW freeze memo, an independent computation on set B's draws with set A's ghosts standing in
# for set B's survey: per level and ghost, the span-mean line power rho's min, median and max and their max/min, then
# the Betz loss's min, median and max and the steady CW's loss (dB). Two entries are the memo's own data rounded where
# its table misprints them: 50 dB-Hz ghost 0's max 2.2049 (printed 2.21) and 55 dB-Hz ghost 1's min 0.3247 (printed
# 0.33).
MEMO_TABLE_1 = {
    50.0: {0: (0.07, 0.34, 2.20, 32, 0.04, 0.19, 1.11, 0.54), 1: (0.24, 1.02, 4.32, 18, 0.06, 0.27, 1.05, 0.27)},
    55.0: {0: (0.06, 0.51, 1.52, 25, 0.11, 0.83, 2.14, 1.52), 1: (0.32, 1.25, 4.40, 14, 0.27, 0.97, 2.75, 0.79)},
    60.0: {0: (0.13, 0.50, 1.25, 9.3, 0.71, 2.19, 4.23, 3.66), 1: (0.28, 0.98, 4.11, 15, 0.70, 2.11, 5.57, 2.13)},
}
# The reading's own max/min of rho over a level's 21 realizations, per ghost
SPREAD = {50.0: (32.49, 18.37), 55.0: (24.67, 13.53), 60.0: (9.24, 14.86)}
# E4-cal before the reading was added (experiments/E4-cal.yaml, the manifest's `mirrors`): its run id and the SHA-256
# of its plan's unit records (e4.unit_json, canonical JSON) on set A's stand-in
E4_CAL_RUN_ID = "632fbcf2cf02"
E4_CAL_PLAN_SHA256 = "a750bea2eb7248cd738403f0448a45055f206a3ee6cae76f772e1f52eff96c87"


def pulsed_cw_units(tmp: Path) -> tuple[dict[str, Any], e2.Segment, list[e4.Unit]]:
    """Set B's pulsed CW units on the stand-in survey (set A's ghosts), on a segment of segment B's duration."""
    survey = STAND_INS[0]
    spec = set_b_spec(manifest(), survey)
    seg = stand_in(tmp, "B", spec, survey, float(manifest()["recording"]["duration_s"]))
    return spec, seg, [u for u in e4.plan_e4(spec, seg) if u.family == "pulsed_cw"]


def test_the_manifest_names_the_pulsed_cw_reading_and_p5_records_it() -> None:
    m = manifest()
    assert "experiments.e4.pulsed_cw_line_power" in m["survey_dependent"]["pulsed_cw_line_power"]
    assert "survey_dependent.pulsed_cw_line_power" in m["pulsed"]["reading"]
    assert "pulsed_cw_line_power" in m["p5_handoff"]["pulsed_cw_reading"]
    assert "before any unit" in m["p5_handoff"]["pulsed_cw_reading"]


def test_the_pulsed_cw_reading_is_the_injectors_waveform_despread(tmp_path: Path) -> None:
    """e4.pulsed_cw_line_power against the injector, on set B's draws with set A's ghosts standing in for its survey.
    For three units (three levels, realizations 1, 11 and 21) on both ghosts, and the first unit and ghost with a
    burst that runs over the code period's end: the first, middle and last burst of the scored span and the one
    furthest into the code period.
    - Each burst starts where the unit's own pulsed CW (its disturbance list, e4.disturbances) switches on.
    - Its place in the ghost's code is chip0 (E2's rule, 17.3 + 101 i) + the realization's code offset + 1.023 MHz x
      the start drawn from the unit's seed (stream 7) + the code Doppler slide 1.023 MHz x f_D t / f_L1, mod 1023,
      and the injector's own ghost code phase (inject.families.ghost_code_chips) at its first on-sample.
    - Its power is that of the injector's pulsed CW with a burst at that place in a code period, despread through
      sim.despread at e4.SURVEY_LINE_FS_HZ, over two pulse periods, relative to the injector's steady CW."""
    spec, seg, units = pulsed_cw_units(tmp_path)
    fam, fs, f_l1 = spec["families"]["pulsed_cw"], e4.SURVEY_LINE_FS_HZ, carrier_hz("G", "1C")
    f_j, prf, duty = float(fam["f_hz"]), float(fam["prf_hz"]), float(fam["duty"])
    burst_chips = duty / prf * 1.023e6
    chosen = {(50.0, 1), (55.0, 11), (60.0, 21)}
    picks = [(u, gi) for u in units if (u.level, u.realization) in chosen for gi in (0, 1)]
    assert len(picks) == 6

    def straddles(u: e4.Unit, gi: int) -> bool:  # a burst of the span runs over the code period's end
        return bool(e4.pulsed_cw_line_power(spec, seg, u, gi).burst_chip.max() > 1023.0 - burst_chips)

    picks.append(next((u, gi) for u in units for gi in (0, 1) if straddles(u, gi)))
    for u, gi in picks:
        ds = e4.disturbances(spec, seg, u)
        (jam,) = [d for d in ds if d.kind == "pulsed_cw"]
        start = float(np.random.Generator(np.random.PCG64(np.random.SeedSequence([u.seed, 7]))).uniform(0, 1 / prf))
        r = e4.pulsed_cw_line_power(spec, seg, u, gi)
        g = ghost_specs(ds)[gi]
        d = despread.Despreader(prn=g.prn, fs_hz=fs, doppler_hz=g.doppler_hz)
        steady = float(np.mean(np.abs(d.despread(unit_waveform(Disturbance("cw", {"f_hz": f_j}, 0.0, 0.0, 0.0, 1), 0,
                                                               20 * d.ns, fs))) ** 2))  # fmt: skip
        assert r.line == pytest.approx(steady, rel=1e-12) and r.start_s == start
        for i in sorted({0, r.rho.size // 2, r.rho.size - 1, int(np.argmax(r.burst_chip))}):
            t = float(r.burst_t_s[i])
            n = int(np.ceil(t * fs))
            x = unit_waveform(jam, n - 8, 16, fs)
            assert not x[:8].any() and np.all(np.abs(x[8:]) > 0)
            chip = (17.3 + 101.0 * gi + u.code_offsets_chips[gi] + 1.023e6 * start
                    + 1.023e6 * g.doppler_hz * t / f_l1) % 1023.0  # fmt: skip
            assert r.burst_chip[i] == pytest.approx(chip, abs=1e-6)
            ahead = (float(ghost_code_chips(g, np.array([n]), fs)[0]) - r.burst_chip[i] + 511.5) % 1023.0 - 511.5
            assert 0.0 <= ahead < 1.023e6 / fs + 1e-6  # the first on-sample is under a sample after the start
            params = {"f_hz": f_j, "prf_hz": prf, "duty": duty, "offset_s": float(r.burst_chip[i]) / 1.023e6}
            y = unit_waveform(Disturbance("pulsed_cw", params, 0.0, 0.0, 0.0, u.seed), 0, 20 * d.ns, fs)
            assert float(np.mean(np.abs(d.despread(y)) ** 2)) / steady == pytest.approx(r.rho[i], rel=1e-9)


def test_the_pulsed_cw_reading_reproduces_the_memos_spread_on_set_b_draws(tmp_path: Path) -> None:
    """The memo's Table 1 from e4.pulsed_cw_line_power on set B's 63 pulsed CW draws (set A's ghosts standing in),
    within the table's rounding plus 1 %: on ghost 0 the span-mean line power spans 9.2x at 60 dB-Hz and 32x at 50. The
    1 % is the burst's length: the memo's burst held 410 samples at e4.SURVEY_LINE_FS_HZ from a rounded start, the
    injector's gate 409 or 410 from the drawn start (409.2 on average), so its span means are lower by 0.2 % at the
    median and 0.9 % at most. Each reading holds one burst per pulse period over the scored span (onset + 2 s to the
    unit's end, 62 s of segment B) and its IW windows (e4.iw_targets) at W = 1, 2 and 5 s, each the mean of its bursts;
    (C/N0)_eff is the ghost's 45 dB-Hz less the Betz loss."""
    spec, seg, units = pulsed_cw_units(tmp_path)
    assert len(units) == 63
    onset, end, _ = e4._times(seg, spec)
    readings = {(u.level, u.realization, gi): e4.pulsed_cw_line_power(spec, seg, u, gi) for u in units for gi in (0, 1)}
    for r in readings.values():
        assert r.rho.size == round((end - onset - e2.SETTLE_S) * 100.0) == 6200
        assert r.span == pytest.approx(float(np.mean(r.rho)), rel=1e-12)
        for w in e4.PULSED_WINDOWS_S:
            starts = e4.iw_targets(onset, end, w)
            assert r.windows[w].size == starts.size
            first = r.rho[(r.burst_t_s >= starts[0]) & (r.burst_t_s < starts[0] + w)]
            assert first.size == round(100 * w) and r.windows[w][0] == pytest.approx(float(first.mean()), rel=1e-12)
        rec = r.record()
        assert rec["span"]["cn0_eff_db_hz"] == pytest.approx(45.0 - rec["span"]["loss_db"], abs=1e-12)
        assert len(rec["windows"]["2"]["cn0_eff_db_hz"]) == r.windows[2.0].size == 31

    def near(x: float, printed: float, half_unit: float) -> bool:  # the table's rounding plus 1 %
        return abs(x - printed) <= half_unit + 0.01 * abs(printed)

    for lv, by_ghost in MEMO_TABLE_1.items():
        for gi, (lo, med, hi, ratio, l_lo, l_med, l_hi, l_cw) in by_ghost.items():
            rs = [readings[(lv, k, gi)] for k in range(1, 22)]
            rho = np.array([r.span for r in rs])
            loss = np.array([r.loss_db(r.span) for r in rs])
            got = [rho.min(), np.median(rho), rho.max(), loss.min(), np.median(loss), loss.max(), rs[0].loss_db(1.0)]
            assert all(near(float(x), p, 0.005) for x, p in zip(got, (lo, med, hi, l_lo, l_med, l_hi, l_cw),
                                                                strict=True)), (lv, gi, got)  # fmt: skip
            assert near(float(rho.max() / rho.min()), ratio, 0.05 if ratio < 10 else 0.5), (lv, gi)
            assert rho.max() / rho.min() == pytest.approx(SPREAD[lv][gi], abs=0.005), (lv, gi)
            assert rs[0].loss_db(1.0) == pytest.approx(l_cw, abs=0.005)  # the steady CW's: no burst in it


def noise_power(y: np.ndarray, rr: np.ndarray, lo: np.ndarray, hi: np.ndarray, maxlag: int) -> np.ndarray:
    """E|sum_{lo <= n < hi} x_n y_n|^2 per (lo, hi) for noise x of autocorrelation rr (R(l) at index l + len // 2):
    sum_l R(l) sum_{n, n - l in [lo, hi)} y_n conj(y_{n - l}), each lag's inner sum from one cumulative sum."""
    out, mid, n = np.zeros(lo.size), rr.size // 2, y.size
    for lag in range(-maxlag, maxlag + 1):
        z = np.zeros(n, dtype=np.complex128)
        if lag >= 0:
            z[lag:] = y[lag:] * np.conj(y[: n - lag])
        else:
            z[:lag] = y[:lag] * np.conj(y[-lag:])
        cs = np.concatenate([[0.0], np.cumsum(z)])
        s0, s1 = np.maximum(lo, lo + lag), np.minimum(hi, hi + lag)
        ok = s1 > s0
        out += np.where(ok, (rr[mid + lag] * (cs[np.where(ok, s1, 0)] - cs[np.where(ok, s0, 0)])).real, 0.0)
    return out


def test_despread_pulsed_noise_does_not_depend_on_its_start_within_2p5_percent() -> None:
    """Why only the pulsed CW gets a reading of its own. Pulsed noise's expected despread power, at every place of its
    100 us burst in the code period (409 or 410 on-samples at e4.SURVEY_LINE_FS_HZ, 409.2 on average), against its
    continuous counterpart's, from the autocorrelation of the injector's own 2 MHz filter (inject.families
    _noise_taps): E|sum_S x_n y_n|^2 = sum_l R(l) sum_{n, n - l in S} y_n conj(y_{n - l}), y the despreader's
    template. Over every start it stays within -2.2 % and +1.7 % on set A's ghost 0, -1.7 % and +1.3 % on ghost 1."""
    fam, fs = manifest()["spec"]["families"]["pulsed_noise"], e4.SURVEY_LINE_FS_HZ
    prf, duty = float(fam["prf_hz"]), float(fam["duty"])
    h = _noise_taps(float(fam["bw_hz"]), 0.0, fs)
    rr, nt = np.correlate(h, h, mode="full"), h.size  # R(l) at index l + nt - 1; unit power, R(0) = 1
    assert rr[nt - 1] == pytest.approx(1.0, rel=1e-12)
    extremes = {}
    for prn, f_d in STAND_INS[0]:
        d = despread.Despreader(prn=prn, fs_hz=fs, doppler_hz=f_d)
        ns, per_int = d.ns, round(1 / (prf * d.t_s))
        y = np.conj(d.replica(2))
        ungated = float(noise_power(y, rr, np.array([0]), np.array([ns]), nt - 1)[0])
        a = np.arange(ns)
        ratios = []
        for nw in (409, 410):
            b = a + nw
            e = noise_power(y, rr, a, np.minimum(b, ns), nw - 1) + noise_power(y, rr, np.full(ns, ns),
                                                                               np.maximum(b, ns), nw - 1)  # fmt: skip
            ratios.append(e / duty / per_int / ungated)
        ratio = np.concatenate(ratios)
        assert np.all(np.abs(ratio - 1.0) < 0.025)
        extremes[prn] = (float(ratio.min()), float(ratio.max()))
    assert extremes[32] == pytest.approx((0.9784, 1.0172), abs=5e-4)
    assert extremes[31] == pytest.approx((0.9833, 1.0125), abs=5e-4)


def test_the_pulsed_cw_reading_leaves_e4_cal_unchanged(tmp_path: Path) -> None:
    """E4-cal has no pulsed cell, so no E4-cal path reaches e4.pulsed_cw_line_power, which refuses any unit but a
    pulsed CW's: E4-cal's run id and its plan are those from before the reading was added."""
    c = cal()
    survey = [(int(p), float(d)) for p, d in c["survey_check"]["reference"]["A"]["ghosts"]]
    seg = stand_in(tmp_path, "A", c, survey)
    units = e4.plan_e4(c, seg)
    assert run_id(c) == E4_CAL_RUN_ID
    assert hashlib.sha256(canonical_json([e4.unit_json(u) for u in units]).encode()).hexdigest() == E4_CAL_PLAN_SHA256
    assert not {e4.family_kind(c, u.family) for u in units if u.family is not None} & set(e4.PULSED)
    cw = next(u for u in units if u.family == "cw")
    with pytest.raises(ValueError, match="not a pulsed CW unit"):
        e4.pulsed_cw_line_power(c, seg, cw, 0)


# ------------------------------------------------------------------------------------------ set B's draws
def test_set_b_draws_do_not_depend_on_its_survey(tmp_path: Path) -> None:
    """The jammer seeds key on the root, the block, the family's place among the sorted names, the level and the
    realization (e2._cell); the ghosts', code offsets' and dither's on the root alone: so a survey changes none."""
    (spec1, units1), (spec2, units2) = (set_b_plan(tmp_path / str(i), s) for i, s in enumerate(STAND_INS))
    assert e4.planned_seeds(spec1, units1) == e4.planned_seeds(spec2, units2)
    assert np.array_equal(e4.code_offsets(spec1), e4.code_offsets(spec2))
    assert [u.name.split("-", 1)[1] for u in units1] == [u.name.split("-", 1)[1] for u in units2]


def test_set_b_draws_are_the_manifests(tmp_path: Path) -> None:
    spec, units = set_b_plan(tmp_path)
    draws, seeds = manifest()["draws"], e4.planned_seeds(spec, units)
    assert draws["ghost_seeds"] == seeds["ghost"] == [disturbance_seed(20261104, 0, 0, i) for i in range(2)]
    assert draws["code_offset_seeds"] == seeds["code_offsets"]
    assert draws["dither_seeds"] == seeds["dither"]
    assert draws["jammer_seeds"] == {"count": len(seeds["jammer"]), "sha256": digest(seeds["jammer"])}
    offs = e4.code_offsets(spec)
    assert offs.shape == (2, 51)
    assert [draws["code_offsets_chips"][f"ghost_{i}"] for i in range(2)] == offs.tolist()
    # the lock reserve's entries 52-81: their own seeds and draw, the 51 offsets kept as drawn
    assert draws["code_reserve_seeds"] == seeds["code_reserves"]
    assert seeds["code_reserves"] == [disturbance_seed(20261104, e4.RESERVE_CONFIG, 0, i) for i in range(2)]
    res = e4.code_reserves(spec)
    assert res.shape == (2, 30) and spec[e4.RESERVE_KEY] == {"extra_entries": 30}
    assert [draws["code_reserves_chips"][f"ghost_{i}"] for i in range(2)] == res.tolist()
    assert e4.code_entries(spec).tolist() == np.concatenate([offs, res], axis=1).tolist()
    assert draws["units"] == len(units)
    per_block = {tag: sum(u.block == tag for u in units) for tag in {u.block for u in units}}
    assert draws["units_per_block"] == per_block


def test_the_calibration_and_held_out_seeds_are_disjoint_over_the_full_plans(tmp_path: Path) -> None:
    """Every seed e4.planned_seeds lists (jammers, ghosts, code offsets, dither), and the code phases themselves."""
    (ca, ua), (cb, ub) = set_a_plan(tmp_path / "a"), set_b_plan(tmp_path / "b")
    sa, sb = e4.planned_seeds(ca, ua), e4.planned_seeds(cb, ub)
    assert all(sa[k] and sb[k] for k in sa)
    assert not all_seeds(ca, ua) & all_seeds(cb, ub)
    assert sb["code_reserves"] and "code_reserves" not in sa  # set B's reserve seeds; E4-cal has none
    assert not np.isin(e4.code_entries(cb), e4.code_offsets(ca)).any()


SEGMENT_A_IDS = ("E3", "E7")  # confirmatory specs that e3.plan_e3 plans on segment A (E7's runner plans with it)


def segment_a_draws(tmp: Path) -> dict[int, set[int]]:
    """Per root, every seed a committed confirmatory spec of SEGMENT_A_IDS draws: its plan (`e3.plan_e3`) on a stand-in
    segment A whose ghosts are its survey check's reference."""
    out: dict[int, set[int]] = {}
    for path in sorted((REPO / "experiments").glob("*.yaml")):
        spec = load(path)
        if spec.get("confirmatory") is True and spec.get("id") in SEGMENT_A_IDS:
            survey = [(int(p), float(d)) for p, d in spec["survey_check"]["reference"]["A"]["ghosts"]]
            seg = stand_in(tmp / path.stem, "A", spec, survey)
            out.setdefault(int(spec["seed"]), set()).update(all_seeds(spec, e3.plan_e3(spec, seg)))
    return out


def confirmatory_draws() -> dict[int, set[int]]:
    """Per root, every seed a committed confirmatory spec other than set B's own draws from it: E2's grids, tau side
    cells and every K-study and thermal block at every ceiling its plan allows, the floors, dither and ghosts (E2-A,
    E2-v2 and E2-v3, as tests/unit/test_e4.py's run3_seeds); E0b's ghost, noise and tone draws (configurations 0 to 2,
    every level). E2K and E2post draw from their source runs' specs (E2-v2's and E2-A's root); E4-cal's plan and the
    plans on segment A (E3's and E7's, each on its own root: `segment_a_draws`) are the caller's to add. Set B's own
    spec (experiments/E4-heldout.yaml) is left out: the caller compares its draws with these, and it is the one file
    allowed on set B's root."""
    out: dict[int, set[int]] = {}
    for path in sorted((REPO / "experiments").glob("*.yaml")):
        spec = load(path)
        if spec.get("confirmatory") is not True or "seed" not in spec:
            continue
        if path == SETB_SPEC:
            assert int(spec["seed"]) == e4.CONFIG_SET_ROOTS["B"] and e4.is_set_b(spec)
            continue
        root, seeds = int(spec["seed"]), out.setdefault(int(spec["seed"]), set())
        if spec["id"] == "E2":
            for key in spec["segments"]:
                seeds |= {u.seed for u in e2.plan_grid(spec, key) if u.family is not None}
                for lv in [*spec["levels_db_hz"], None]:
                    plan = e2.plan_oracle(spec, key, dict.fromkeys(spec["families"], lv))
                    seeds |= {u.seed for u in plan if u.family is not None}
            seeds |= {disturbance_seed(root, 900, r, 2) for r in range(int(spec["thermal"]["K"]))}
            seeds |= {disturbance_seed(root, 800, 0, 0)} | {disturbance_seed(root, 0, 0, i) for i in range(2)}
        elif spec["id"] == "E0b":
            n = len(spec["noise"]["levels_db_hz"])
            seeds |= {disturbance_seed(root, c, k, i) for c in range(3) for k in range(n + 1) for i in range(3)}
        elif spec["id"] == "E4" or spec["id"] in SEGMENT_A_IDS:
            pass  # planned by the caller, on a stand-in segment (E4's plan needs one; segment_a_draws)
        else:
            raise AssertionError(f"{path.name}: a confirmatory spec this test does not know how to plan")
    return out


def test_set_b_draws_none_of_any_confirmatory_roots_draws(tmp_path: Path) -> None:
    roots = confirmatory_draws()
    assert {11, 13, 23, 20261024, 20261029} <= set(roots)  # E0b FGI-A and L5, E2 runs 1 and 2, run 3, E4-cal
    assert {20261114, e7.ROOT_E7} <= set(roots)  # E3 and E7
    assert e4.CONFIG_SET_ROOTS["B"] not in roots  # no committed confirmatory spec but set B's own is on its root
    ca, ua = set_a_plan(tmp_path / "a")
    roots[int(ca["seed"])] |= all_seeds(ca, ua)
    for root, seeds in segment_a_draws(tmp_path / "segment-a").items():
        roots[root] |= seeds
    cb, ub = set_b_plan(tmp_path / "b")
    mine = all_seeds(cb, ub)
    for root, seeds in roots.items():
        assert seeds, root
        assert not mine & seeds, root


def test_the_seed_guard_plans_e7s_spec_as_its_runner_does(tmp_path: Path) -> None:
    """E7's confirmatory spec (experiments/E7.yaml, its own root) is among the specs set B's draws are compared with,
    planned as its runner plans it (`e3.plan_e3` on `e7.planning_segment`): every jammer, ghost and code-offset seed
    of its 165 units, 160 of them jammed."""
    spec = load(REPO / "experiments" / "E7.yaml")
    runner = all_seeds(spec, e3.plan_e3(spec, e7.planning_segment(spec, "A")))
    assert segment_a_draws(tmp_path)[e7.ROOT_E7] == runner and len(runner) == 160 + 2 + 2


# ------------------------------------------------------------------------------------------- set B's run spec
# The hand-off's checks (the manifest's `p5_handoff`), from a spec alone: on stand-in surveys, and on the committed
# experiments/E4-heldout.yaml, which e4.write_set_b_spec wrote after the freeze
# (test_the_p5_run_spec_is_the_manifests_spec_with_only_the_rule_derived_values_filled).
SETB_SPEC = REPO / e4.SETB_SPEC
CW_FAMILIES = ("cw", "slow_cw_0p1", "slow_cw_2", "pulsed_cw")  # each takes its f_hz by rule
REF_B = ("survey_check", "reference", "B")
BOUNDS = ("survey_check", "bounds")
AMENDMENT_1 = {"sat_clear_hz": 45.0, "line_tol_db": 4.0}  # the pre-registration's one amendment: survey-check bounds
JAMMER_SEEDS_SHA256 = "ff8a4168387b23462f49eac02a2b1636bbdbead565275b2bcddf635992cfc76f"  # the manifest's draws


def leaves(x: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    """A spec's values by key path: a scalar, a list or an empty mapping is a leaf."""
    if isinstance(x, Mapping) and x:
        return {k: v for key, sub in x.items() for k, v in leaves(sub, (*path, str(key))).items()}
    return {path: x}


# run 3's survey of segment B, the file the spec pins: its SHA-256 and its seven real satellites' Dopplers (Hz). The
# hand-off test below makes the runner's survey check on this survey.
SURVEY_B_SHA256 = "85ebfe1c93ef4e161e1299a13c06d1e58223edd2b4a98eaa141457b86a0fa7e6"
SURVEY_B_SATS = {1: -3053.8994140625, 2: -3120.1865234375, 3: 927.0399169921875, 17: -1257.2662353515625,
                 19: 482.710205078125, 28: 1617.554931640625, 32: -2829.1845703125}  # fmt: skip


def assert_only_the_rule_derived_values_filled(spec: Mapping[str, Any]) -> None:
    """The run spec equals the manifest's `spec` key for key except the rule-derived values, read from the spec alone
    (no survey file): each CW family's f_hz = e4.wrap_hz(f_g0 + beat_hz) in place of its beat_hz, f_g0 ghost 0's
    Doppler in the spec's own reference for segment B, and that reference's sha256 (64 hex digits) and ghosts (one
    [PRN, Doppler] per ghost, PRNs distinct). E4's runner accepts the spec (e4.check_spec)."""
    m = manifest()["spec"]
    want, got = leaves(m), leaves(spec)
    assert tuple(f for f in m["families"] if e4.family_kind(m, f) in e4.CW_KINDS) == CW_FAMILIES
    assert set(want) - set(got) == {("families", f, "beat_hz") for f in CW_FAMILIES}
    amended = {k: got[k] for k in got if k[:2] == BOUNDS}  # an amendment's bounds, when the spec carries one
    assert amended in ({}, {(*BOUNDS, k): v for k, v in AMENDMENT_1.items()})
    assert set(got) - set(want) - set(amended) == {("families", f, "f_hz") for f in CW_FAMILIES}
    assert {k for k in set(want) & set(got) if got[k] != want[k]} == {(*REF_B, "sha256"), (*REF_B, "ghosts")}
    sha, ghosts = got[(*REF_B, "sha256")], got[(*REF_B, "ghosts")]
    assert isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)
    assert isinstance(ghosts, list) and len(ghosts) == len(m["ghosts"]["doppler_hz"])
    assert all(isinstance(g, list) and len(g) == 2 and type(g[0]) is int and type(g[1]) is float for g in ghosts)
    assert len({p for p, _ in ghosts}) == len(ghosts)
    for f in CW_FAMILIES:
        beat = float(want[("families", f, "beat_hz")])
        assert got[("families", f, "f_hz")] == pytest.approx(e4.wrap_hz(ghosts[0][1] + beat), abs=1e-9), f
    e4.check_spec(spec)


def assert_plans_the_manifests_draws(spec: Mapping[str, Any], tmp: Path) -> None:
    """The spec plans the manifest's 504 units and draws, on a stand-in of segment B at its own reference ghosts."""
    survey = [(int(p), float(d)) for p, d in spec["survey_check"]["reference"]["B"]["ghosts"]]
    units = e4.plan_e4(spec, stand_in(tmp, "B", spec, survey))
    draws, seeds = manifest()["draws"], e4.planned_seeds(spec, units)
    assert len(units) == draws["units"] == 504
    assert {tag: sum(u.block == tag for u in units) for tag in {u.block for u in units}} == draws["units_per_block"]
    assert seeds["ghost"] == draws["ghost_seeds"] and seeds["code_offsets"] == draws["code_offset_seeds"]
    assert seeds["dither"] == draws["dither_seeds"]
    assert {"count": len(seeds["jammer"]), "sha256": digest(seeds["jammer"])} == draws["jammer_seeds"]
    assert (len(seeds["jammer"]), digest(seeds["jammer"])) == (479, JAMMER_SEEDS_SHA256)
    assert e4.code_offsets(spec).tolist() == [draws["code_offsets_chips"][f"ghost_{i}"] for i in range(2)]
    assert seeds["code_reserves"] == draws["code_reserve_seeds"] and spec[e4.RESERVE_KEY] == {"extra_entries": 30}
    assert e4.code_reserves(spec).tolist() == [draws["code_reserves_chips"][f"ghost_{i}"] for i in range(2)]


@pytest.mark.parametrize(("survey", "f_hz"), [
    (STAND_INS[0], {"cw": -483.0, "slow_cw_0p1": -489.9, "slow_cw_2": -488.0, "pulsed_cw": -483.0}),
    (STAND_INS[1], {"cw": 497.0, "slow_cw_0p1": 490.1, "slow_cw_2": 492.0, "pulsed_cw": 497.0}),
    (WRAP_EDGE, {"cw": -497.5, "slow_cw_0p1": 495.6, "slow_cw_2": 497.5, "pulsed_cw": -497.5}),
])  # fmt: skip
def test_set_b_spec_fills_only_the_rule_derived_values(survey: list[tuple[int, float]], f_hz: dict[str, float]) -> None:
    """e4.set_b_spec on the stand-in surveys: key for key the manifest's spec otherwise. On run 3's survey A (ghost 0
    at +1510 Hz) the rule gives E4-cal's f_hz (-483.0, -489.9 and -488.0 Hz, experiments/E4-cal.yaml); on the other
    stand-in (+1490 Hz) wrap(1497) = 497, wrap(1490.1) = 490.1 and wrap(1492) = 492 Hz. At the wrap's edge (+1495.5
    Hz) the 7 Hz beats cross it, wrap(1502.5) = -497.5, where wrapping first would give 502.5, and wrap(1495.6) =
    495.6 and wrap(1497.5) = 497.5; f_g0 rounded to 1 Hz would move each by 0.5 Hz. The manifest is not edited."""
    m = manifest()
    before = copy.deepcopy(m)
    spec = e4.set_b_spec(m, reference(survey, "ab" * 32))
    assert m == before
    assert_only_the_rule_derived_values_filled(spec)
    assert {f: spec["families"][f]["f_hz"] for f in CW_FAMILIES} == pytest.approx(f_hz, abs=1e-9)
    if survey == STAND_INS[0]:
        assert {f: p["f_hz"] for f, p in cal()["families"].items() if "f_hz" in p} == pytest.approx(
            {f: f_hz[f] for f in ("cw", "slow_cw_0p1", "slow_cw_2")}, abs=1e-9)  # fmt: skip
    assert spec["survey_check"]["reference"]["B"] == {**m["spec"]["survey_check"]["reference"]["B"],
                                                      **reference(survey, "ab" * 32)}  # fmt: skip
    assert list(spec["families"]["pulsed_cw"]) == ["kind", "f_hz", "prf_hz", "duty"]  # f_hz at its beat's place


def test_set_b_spec_carries_an_amendments_bounds_and_nothing_else_changes() -> None:
    """set_b_spec with survey_bounds puts them at survey_check.bounds, as floats; every other value is the spec's
    without them, so only the run id moves. Bounds the runner would refuse (check_spec) are refused, and the manifest
    is not edited."""
    m = manifest()
    before = copy.deepcopy(m)
    plain = e4.set_b_spec(m, reference(STAND_INS[0], "ab" * 32))
    spec = e4.set_b_spec(m, reference(STAND_INS[0], "ab" * 32), survey_bounds={"sat_clear_hz": 45, "line_tol_db": 4.0})
    assert m == before and "bounds" not in plain["survey_check"]
    assert spec["survey_check"]["bounds"] == AMENDMENT_1
    assert all(type(v) is float for v in spec["survey_check"]["bounds"].values())
    assert {**spec, "survey_check": {k: v for k, v in spec["survey_check"].items() if k != "bounds"}} == plain
    assert run_id(spec) != run_id(plain)
    assert_only_the_rule_derived_values_filled(spec)
    for bad in ({}, {"nyquist_hz": 300.0}, {"sat_clear_hz": 0.0}):
        with pytest.raises(ValueError, match="survey_check: bounds"):
            e4.set_b_spec(m, reference(STAND_INS[0], "ab" * 32), survey_bounds=bad)


def test_write_set_b_spec_writes_an_amendments_bounds_and_names_them_in_the_header(tmp_path: Path) -> None:
    """With survey_bounds the written file reads back as set_b_spec's amended spec and its header names the bounds as
    an amendment; without them the file says nothing of bounds."""
    done = survey_unit(tmp_path, STAND_INS[1])
    sha = json.loads(done.read_text())["files"]["survey.json"]
    out, plain = tmp_path / "amended.yaml", tmp_path / "plain.yaml"
    spec = e4.write_set_b_spec(MANIFEST, done, out, repo=d20_repo(tmp_path), survey_elsewhere=True,
                               survey_bounds=AMENDMENT_1)  # fmt: skip
    assert load(out) == spec == e4.set_b_spec(manifest(), reference(STAND_INS[1], sha), survey_bounds=AMENDMENT_1)
    head = "".join(ln for ln in out.read_text().splitlines(keepends=True) if ln.startswith("#"))
    assert "survey_check.bounds" in head and "amendment" in head and "docs/15 section 7.4" in head
    assert "sat_clear_hz: 45.0" in head and "line_tol_db: 4.0" in head
    e4.write_set_b_spec(MANIFEST, done, plain, repo=d20_repo(tmp_path / "plain"), survey_elsewhere=True)
    assert "bounds" not in plain.read_text()


def test_set_b_spec_plans_504_units_with_the_manifests_draws(tmp_path: Path) -> None:
    """On both stand-ins, which differ only in the CWs' f_hz and the reference: those alone change the run id."""
    specs = [e4.set_b_spec(manifest(), reference(s)) for s in STAND_INS]
    for i, spec in enumerate(specs):
        assert_plans_the_manifests_draws(spec, tmp_path / str(i))
    assert run_id(specs[0]) != run_id(specs[1])


def stand_in_spec(**edits: Any) -> dict[str, Any]:
    """The manifest with its spec edited at key paths ("a.b.c": value), for the refusals below."""
    m = copy.deepcopy(manifest())
    for path, value in edits.items():
        *head, last = path.split(".")
        node = m["spec"]
        for k in head:
            node = node[k]
        node[last] = value
    return m


@pytest.mark.parametrize(("m", "survey", "why"), [
    (stand_in_spec(config_set="A"), reference(STAND_INS[0]), "set B"),
    (stand_in_spec(**{"families.cw": {"kind": "cw", "f_hz": -483.0}}), reference(STAND_INS[0]), "beat"),
    (stand_in_spec(**{"families.noise": {"bw_hz": 2.0e6, "beat_hz": 7.0}}), reference(STAND_INS[0]), "beat"),
    (stand_in_spec(**{"survey_check.reference.B.sha256": "1" * 64}), reference(STAND_INS[0]), "already"),
    (manifest(), reference(STAND_INS[0][:1]), "ghost"),
    (manifest(), reference([(32, 1510.0), (32, -2440.0)]), "ghost"),
    (manifest(), reference([(32, 1510.0), (31, float("nan"))]), "ghost"),
    (manifest(), reference([(32, 1510.0), (True, -2440.0)]), "ghost"),
    (manifest(), reference(STAND_INS[0], "0" * 63), "SHA-256"),
    (manifest(), reference(STAND_INS[0], "A" * 64), "SHA-256"),
    (manifest(), {**reference(STAND_INS[0]), "path": "elsewhere"}, "sha256 and ghosts"),
])  # fmt: skip
def test_set_b_spec_refuses_what_the_rule_cannot_fill(m: dict[str, Any], survey: dict[str, Any], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        e4.set_b_spec(m, survey)


def d20_repo(tmp: Path) -> Path:
    """A repository at D-20: the preregistration committed frozen, d20.yaml beside it."""
    repo = tmp / "repo"
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    commit(repo, e4.PREREGISTRATION_FILE, PREREG.read_text())  # frozen
    commit(repo, e4.D20_FILE, yaml.safe_dump(d20_stand_in()))
    assert e4.d20_exists(repo)
    return repo


def survey_unit(tmp: Path, survey: list[tuple[int, float]]) -> Path:
    """A stand-in of run 3's survey unit of segment B in E2's form (e2._segment_survey): survey.json, its ghosts among
    fields the spec does not read, then e2.mark_done's done.json, which records its SHA-256. Returns done.json."""
    udir = tmp / "survey-stand-in"
    udir.mkdir(parents=True)
    s = {"agc_rms": 1.0, "ghosts": [{"doppler_hz": d, "prn": p} for p, d in survey], "in_view": {"4": 900.0},
         "n0": 1.0e-20, "sats": [4], "scale": 100.0}  # fmt: skip
    (udir / "survey.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    e2.mark_done(udir, "stand-in", ["survey.json"])
    return udir / "done.json"


def test_write_set_b_spec_writes_the_spec_from_survey_bs_done_json_after_the_freeze(tmp_path: Path) -> None:
    """After D-20: survey.json's SHA-256 as its done.json records it, its ghosts, the CWs' f_hz from ghost 0, written
    once to a file that reads back as set_b_spec's spec (the same run id) and passes the hand-off's checks."""
    done, out = survey_unit(tmp_path, STAND_INS[1]), tmp_path / "E4-heldout.yaml"
    sha = json.loads(done.read_text())["files"]["survey.json"]
    assert sha == file_sha(done.parent / "survey.json")
    spec = e4.write_set_b_spec(MANIFEST, done, out, repo=d20_repo(tmp_path), survey_elsewhere=True)
    written = load(out)
    assert written == spec == e4.set_b_spec(manifest(), reference(STAND_INS[1], sha))
    assert run_id(written) == run_id(spec)
    assert_only_the_rule_derived_values_filled(written)
    assert_plans_the_manifests_draws(written, tmp_path / "plan")
    assert e4.MANIFEST_SHA256 in out.read_text() and out.read_text().startswith("# ")
    text = out.read_text()
    with pytest.raises(FileExistsError):
        e4.write_set_b_spec(MANIFEST, done, out, repo=d20_repo(tmp_path / "again"), survey_elsewhere=True)
    assert out.read_text() == text


def test_write_set_b_spec_refuses_before_the_freeze_and_opens_no_survey(tmp_path: Path) -> None:
    """A draft and the freeze commit alone both refuse (e4.HeldOut) before the survey is read: the done.json named
    here does not exist, so reading it would raise FileNotFoundError instead."""
    out = tmp_path / "E4-heldout.yaml"
    missing = tmp_path / "survey-stand-in" / "done.json"
    for status in ("draft", "frozen"):
        repo = tmp_path / status
        repo.mkdir()
        git(repo, "init", "-q")
        commit(repo, e4.PREREGISTRATION_FILE, PREREG.read_text().replace("status: frozen", f"status: {status}", 1))
        with pytest.raises(e4.HeldOut):
            e4.write_set_b_spec(MANIFEST, missing, out, repo=repo, survey_elsewhere=True)
    assert not out.exists()


def test_write_set_b_spec_refuses_a_manifest_other_than_the_pinned_one(tmp_path: Path) -> None:
    edited = tmp_path / "heldout-manifest.yaml"
    edited.write_text(MANIFEST.read_text() + "# one line more\n")
    out, done = tmp_path / "E4-heldout.yaml", tmp_path / "survey-stand-in" / "done.json"
    with pytest.raises(ValueError, match="MANIFEST_SHA256"):
        e4.write_set_b_spec(edited, done, out, repo=d20_repo(tmp_path), survey_elsewhere=True)
    assert not out.exists()


def test_write_set_b_spec_refuses_a_survey_that_is_not_the_file_its_done_json_records(tmp_path: Path) -> None:
    done, out = survey_unit(tmp_path, STAND_INS[0]), tmp_path / "E4-heldout.yaml"
    repo = d20_repo(tmp_path)
    survey = done.parent / "survey.json"
    survey.write_text(survey.read_text().replace("1510.0", "1520.0"))
    with pytest.raises(ValueError, match="done.json"):
        e4.write_set_b_spec(MANIFEST, done, out, repo=repo, survey_elsewhere=True)
    done.write_text(json.dumps({"describe": "stand-in", "files": {}}))
    with pytest.raises(ValueError, match="done.json"):
        e4.write_set_b_spec(MANIFEST, done, out, repo=repo, survey_elsewhere=True)
    assert not out.exists()


def test_write_set_b_spec_refuses_a_survey_other_than_the_manifests_own(tmp_path: Path) -> None:
    """The survey read is the manifest's own unit, the done.json beside survey_check.reference.B.path; any other
    location is refused, naming that unit, before anything of it is opened (the done.json that does not exist would
    otherwise raise FileNotFoundError). survey_elsewhere=True lets a stand-in through. The locations are compared as
    strings, so the manifest's unit is not opened here."""
    home = str(Path(manifest()["spec"]["survey_check"]["reference"]["B"]["path"]).parent / "done.json")
    assert home == "/srv/gnss/results/E2/9650dc00e766/units/survey-B/done.json"
    done, out, repo = survey_unit(tmp_path, STAND_INS[1]), tmp_path / "E4-heldout.yaml", d20_repo(tmp_path)
    for where in (done, tmp_path / "elsewhere" / "done.json"):
        with pytest.raises(ValueError, match=re.escape(home)):
            e4.write_set_b_spec(MANIFEST, where, out, repo=repo)
    assert not out.exists()
    e4.write_set_b_spec(MANIFEST, done, out, repo=repo, survey_elsewhere=True)
    assert out.exists()


def test_write_set_b_spec_leaves_no_file_when_the_spec_cannot_be_serialised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file's text is built before the file is created, so a serialisation error leaves no empty file to block a
    retry. A spec set_b_spec accepts holds plain types only, so yaml.safe_dump is made to raise here."""
    done, out, repo = survey_unit(tmp_path, STAND_INS[1]), tmp_path / "E4-heldout.yaml", d20_repo(tmp_path)

    def refuse(*args: Any, **kwargs: Any) -> str:
        raise yaml.representer.RepresenterError("a stand-in serialisation error")

    monkeypatch.setattr(e4.yaml, "safe_dump", refuse)
    with pytest.raises(yaml.representer.RepresenterError, match="stand-in"):
        e4.write_set_b_spec(MANIFEST, done, out, repo=repo, survey_elsewhere=True)
    assert not out.exists()


def test_the_p5_run_spec_is_the_manifests_spec_with_only_the_rule_derived_values_filled(tmp_path: Path) -> None:
    """The hand-off's checks on the committed file, which is the one committed at HEAD that set B's loader reads
    (review/_setb_run.py)."""
    spec = load(SETB_SPEC)
    assert_only_the_rule_derived_values_filled(spec)
    assert spec["survey_check"]["bounds"] == AMENDMENT_1  # the committed spec carries exactly the amendment's bounds
    ref = spec["survey_check"]["reference"]["B"]
    f_j = spec["families"][spec["survey_check"]["cw_family"]]["f_hz"]
    ghosts = [(int(p), float(d)) for p, d in ref["ghosts"]]
    assert ref["sha256"] == SURVEY_B_SHA256 and (ghosts, f_j) == ([(30, 1430.0), (29, -2620.0)], 437.0)
    assert e4.survey_refusals(ghosts, ghosts, SURVEY_B_SATS, f_j, 1.0, **AMENDMENT_1) == []  # the start's own check
    assert_plans_the_manifests_draws(spec, tmp_path)
    committed = subprocess.run(["git", "show", f"HEAD:{e4.SETB_SPEC}"], cwd=REPO, capture_output=True,
                               check=True).stdout  # fmt: skip
    assert SETB_SPEC.read_bytes() == committed, f"{e4.SETB_SPEC} differs from its committed version"
    assert e4.is_set_b(spec) and spec["seed"] == e4.CONFIG_SET_ROOTS["B"] and spec["confirmatory"] is True


def test_set_b_spec_file_exists_only_after_the_freeze() -> None:
    """No committed spec is on set B but experiments/E4-heldout.yaml, and it exists only where D-20 does."""
    on_b = sorted(p.name for p in (REPO / "experiments").glob("*.yaml") if load(p).get("config_set") == "B")
    assert on_b == ([SETB_SPEC.name] if SETB_SPEC.exists() else [])
    assert not SETB_SPEC.exists() or e4.d20_exists(REPO)


# ------------------------------------------------------------------------- the E4 smoke runs' shared draws
SMOKE_BLOCKS = {  # tests/integration/test_e4_smoke.py's SPEC blocks
    "main": {"seed_block": 10, "K": 1, "cells": {"noise": [70.0], "cw": [60.0]}},
    "e5": {"seed_block": 13, "K": 1, "cells": {"p3_clock": None, "p1_screen": None}},
    "slow": {"seed_block": 12, "K": 1, "ghosts": "slow", "scored_ghosts": [0], "cells": {"slow_envelope": [60.0]}},
}


def test_the_e4_smokes_shared_realization_1s_draws_and_no_code_phase(tmp_path: Path) -> None:
    """The E4 smoke runs' spec (E4-cal's families, set A's root, these blocks, one code offset per ghost) drew
    E4-cal's realization-1 jammer seeds for main noise-70 and CW-60, E5's P3 and P1 and the slow envelope (the mode B
    arm runs on main's draws, so its realization-1 noise-70 and CW-60 share them too), and the ghosts' seeds; its
    ghosts sat at other code phases, so no unit is byte-identical."""
    ca, ua = set_a_plan(tmp_path / "a")
    smoke = {**{k: v for k, v in ca.items() if k not in ("blocks", "clean", "confirmatory")},
             "code_offsets": {"k": 1, "min_sep_chips": 2.0}, "blocks": SMOKE_BLOCKS,
             "clean": {"data": 1, "slow": 1}, "confirmatory": False}  # fmt: skip
    survey = [(int(p), float(d)) for p, d in ca["survey_check"]["reference"]["A"]["ghosts"]]
    us = e4.plan_e4(smoke, stand_in(tmp_path / "s", "A", smoke, survey))
    ss, sa = e4.planned_seeds(smoke, us), e4.planned_seeds(ca, ua)
    shared = {u.name for u in ua if u.family is not None and u.seed in set(ss["jammer"])}
    assert shared == {"A-main-noise-70-A-r1", "A-main-cw-60-A-r1", "A-e5-p3_clock-A-r1", "A-e5-p1_screen-A-r1",
                      "A-slow-slow_envelope-60-A-r1", "A-mode_b-noise-70-B10-r1", "A-mode_b-cw-60-B10-r1"}  # fmt: skip
    assert ss["ghost"] == sa["ghost"] and not ss["dither"]
    assert not np.isin(e4.code_offsets(smoke)[:, 0], e4.code_offsets(ca)).any()
