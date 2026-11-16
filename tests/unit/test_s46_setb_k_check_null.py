"""s46, s39's null at segment B's layout: the layout, read from the registry and the held-out manifest, and the null,
which at s39's layout reproduces s39's committed first replicates. No set B data is opened."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from gnssaudit.experiments import e2, e4
from gnssaudit.registry import load_intervals
from review import s39_e4_k_check_null as s39
from review import s46_setb_k_check_null as s46

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "registry" / "heldout-manifest.yaml"
S39 = json.loads((REPO / e4.S39_RESULT).read_text())
WINDOWS = {1.0: (62, 50, 48), 2.0: (31, 100, 98), 5.0: (13, 250, 98)}  # per ghost: windows, full size, last size


# ------------------------------------------------------------------------------------------------ the layout
def test_the_layout_is_segment_bs_from_the_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Segment B's interval is registry/intervals.yaml's entry named by the manifest's recording.interval_id (0 to
    3 652 110 000 samples at the spec's 30.69 MS/s: 0 to 119 s); onset 55 s and warm-up 30 s are the manifest's spec's;
    scoring starts at onset + 2 s, 57 s. The last grid point is the last 20 ms grid time within half a record of the
    receiver's last record, which sits the receiver's tail before the interval's end: run 3's segment A ghosts end
    51-52 ms before segment A's 120 s (s39's JSON), so 119.94 s there (s39's own) and 118.94 s on segment B. Hence
    3 098 grid points per ghost (57.00 to 118.94 s), 50 fewer than s39's 3 148, in windows aligned to 57 s."""
    man = yaml.safe_load(MANIFEST.read_text())
    iid = man["recording"]["interval_id"]
    iv = load_intervals()[iid]
    fs = float(man["spec"]["segments"]["B"]["fs_hz"])
    lay = s46.LAYOUT_B
    assert lay.segment == "B" and lay.interval_id == iid == "fgi-jt2023-JT23_16.1.1_L1_E1-clean"
    assert man["spec"]["segments"]["B"]["interval"] == iid and lay.fs_hz == fs == 30.69e6
    assert (lay.start_s, lay.end_s) == (int(iv["sample_start"]) / fs, int(iv["sample_end"]) / fs) == (0.0, 119.0)
    assert (
        (lay.onset_s, lay.warmup_s) == (float(man["spec"]["onset_s"]), float(man["spec"]["warmup_s"])) == (55.0, 30.0)
    )
    assert lay.score_from_s == lay.onset_s + e2.SETTLE_S == s39.SCORE_FROM_S == 57.0
    # the receiver's tail, from run 3's last records on segment A (s39's JSON)
    ghosts = S39["run3_noise70"]["ghosts"]
    tails = sorted(S39["inputs"]["e2_v3"]["segment_a_end_s"] - g["last_record_s"] for g in ghosts.values())
    assert sorted(lay.tail_s) == pytest.approx(tails, abs=1e-12) and 0.051 < tails[0] < tails[-1] < 0.052
    assert lay.last_grid_s == pytest.approx(118.94, abs=1e-12)
    # the docstring's margin: any tail in (40.5, 60.5] ms gives the same last grid point at 119 s
    assert [s46.last_grid_index(119.0, t) for t in (0.0404, 0.0406, 0.0604, 0.0606)] == [5948, 5947, 5947, 5946]
    assert s46.N_EPOCHS_B == lay.n_epochs == round((118.94 - 57.0) / 0.02) + 1 == 3098 == s39.N_EPOCHS - 50
    t = s39.scored_grid_times(lay.score_from_s, lay.last_grid_s)
    assert t.size == 3098 and t[0] == pytest.approx(57.0) and t[-1] == pytest.approx(118.94)
    for w, (n, full, last) in WINDOWS.items():
        sizes = np.bincount(s39.window_labels(s46.N_EPOCHS_B, w))
        assert sizes.size == n and np.all(sizes[:-1] == full) and sizes[-1] == last, w
    # the same rule at segment A's interval gives s39's layout
    a_iv = load_intervals()[S39["inputs"]["e2_v3"]["segment_a_interval"]]
    a = s46.layout_of("A", S39["inputs"]["e2_v3"]["segment_a_interval"], a_iv, fs, 55.0, 30.0, lay.tail_s)
    assert a.last_grid_s == pytest.approx(s39.LAST_GRID_S, abs=1e-12) and a.n_epochs == s39.N_EPOCHS
    # read from the registry: an interval ending at 100 s moves the last grid point to 99.94 s
    monkeypatch.setattr(e2, "Segment", None)  # never built: it names the recording
    moved = {**load_intervals(), iid: {**iv, "sample_end": round(100.0 * fs)}}
    b100 = s46.segment_b_layout(intervals=moved)
    assert b100.end_s == 100.0 and b100.last_grid_s == pytest.approx(99.94) and b100.n_epochs == 2148
    assert s46.segment_b_layout() == lay


# ------------------------------------------------------------------------------------------------ the null
def test_at_s39s_layout_it_reproduces_s39s_statistic() -> None:
    """Every design of s39's JSON, built from the run 3 inputs in that JSON (no run file), gives at s39's layout
    (3 148 epochs) s39's committed first replicates of the per-row statistic and of T_W at every W, exactly, on the same
    seed (3 replications). At segment B's 3 098 epochs, replication i is s39's statistics on the first 3 098 epochs of
    s39's own draw i: the circulant embedding is the same size (8 192) at both layouts, so the draws share their random
    numbers."""
    inputs = s46.measured_inputs(S39)
    at_a = s46.designs_at(s39.N_EPOCHS, inputs)
    assert [d.name for d, _ in at_a] == list(S39["nulls"])
    for d, _ in at_a:
        assert d.n_epochs == s39.N_EPOCHS
        now = s46.null_values(d, reps=3, seed=s39.SEED, workers=1)
        held = S39["nulls"][d.name]
        assert now[:, 0].tolist() == held["per_row"]["first_replicates"][:3], d.name
        for j, w in enumerate(s39.WINDOWS_S, start=1):
            assert now[:, j].tolist() == held["T_W"][f"{w:g}"]["first_replicates"][:3], (d.name, w)
    at_b = s46.designs_at(s46.N_EPOCHS_B, inputs)
    assert [(d.name, n) for d, n in at_b] == [(d.name, n) for d, n in at_a]
    assert all(d.n_epochs == s46.N_EPOCHS_B for d, _ in at_b)
    assert s39.embed_size(s46.N_EPOCHS_B) == s39.embed_size(s39.N_EPOCHS) == 8192
    labels = [s39.window_labels(s46.N_EPOCHS_B, w) for w in s39.WINDOWS_S]
    for (da, _), (db, _) in zip(at_a, at_b, strict=True):
        if da.name not in ("correlated", "acf_run3", "kurtosis_run3", "scale_sd_10pct"):
            continue
        now = s46.null_values(db, reps=2, seed=s39.SEED, workers=1)
        for i in range(2):
            x = s39.draw(da, s39.replicate_rng(s39.SEED, i))[..., : s46.N_EPOCHS_B]
            assert now[i].tolist() == s39.statistics_of(x, labels).tolist(), (da.name, i)
        assert now[0, 2] != S39["nulls"][da.name]["T_W"]["2"]["first_replicates"][0]
