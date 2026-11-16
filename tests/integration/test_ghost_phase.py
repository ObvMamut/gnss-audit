"""Ghosts with a phase screen phi_g, through the patched GNSS-SDR.

Two ghosts at 45 dB-Hz on synthetic Gaussian noise, each with a scintillation-like screen (p = 2.5, sigma_phi = 0.3
rad, corner 0.1 Hz): one with 50 bit/s data, one dataless. Each must be acquired and tracked, its reported C/N0 within
0.5 dB of the set level, and its truth must include phi_g with the right sign.

What the loop leaves of phi_g is not small. The default loop (35 Hz, T = 1 ms, kappa = 1/2; `uq.loop`) reports
H phibar_g at the block start, where truth reads phi_g, and the f^-2.5 screen keeps much of its power where |1 - H| is
not small: H phibar_g - phi_g is about 8.5 % of the thermal variance at this screen (an error SD about 1.04 times B3),
and about 10 times it at sigma_phi = 0.6 rad with a 1 Hz corner (tests/unit/test_inject_newer_families.py). That is
tracking error the ghost really has, not a fault of truth: the test predicts it from the loop model and the ghost's
own phi_g.

With GNSSAUDIT_GHOST_PHASE_RECORD naming a JSON path, the run's figures are written there: each receiver attempt's
median Doppler per ghost after the warm-up, C/N0, and the truth figures the tests read.
"""

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from gnssaudit.experiments.twin import ghost_sanity, parse_run, receiver_spec, run_twin, sigma_reported_cyc
from gnssaudit.inject import Disturbance, FrontEndSpec, GhostSpec, IQSource, estimate_n0, int16_scale
from gnssaudit.inject.families import PowerLaw
from gnssaudit.io.gnsssdr import Channel
from gnssaudit.sim.recording import write_ca_recording
from gnssaudit.truth.ghost import ghost_truth
from gnssaudit.truth.rxtime import TwinClock
from gnssaudit.uq.loop import CarrierLoop

pytestmark = pytest.mark.container
FS = 4.0e6
SECONDS = 60.0
WARM_S = 30.0
CONVERGE_S = 15.0  # half the warm-up, as E0 and E2
CN0 = 45.0
SCREEN = {"screen_sigma_rad": 0.3, "screen_fc_hz": 0.1}
GHOSTS = {  # channel: (PRN, Doppler, dataless)
    0: (3, 1000.0, False),
    1: (7, -1500.0, True),
}
# the twins' lock deviation: the lock rule never drops a channel, and the FLL pulls in
OVERRIDES = {"Tracking_1C.max_carrier_lock_fail": "1000000", "Tracking_1C.enable_fll_pull_in": "true"}
LOOP = CarrierLoop.gnsssdr(35.0, 1e-3)  # the default loop, kappa = 1/2 as identified on the binary
RECORD_ENV = "GNSSAUDIT_GHOST_PHASE_RECORD"
FIGURES: dict[str, Any] = {"channels": {str(ch): {"prn": p, "dataless": dl} for ch, (p, _, dl) in GHOSTS.items()}}


def _ghost(prn: int, doppler: float, dataless: bool, seed: int) -> Disturbance:
    params = {"prn": float(prn), "doppler_hz": doppler, "doppler_rate_hzps": 0.0, "chip0": 17.3, **SCREEN}
    if dataless:
        params["dataless"] = 1.0
    return Disturbance("ghost", params, 0.0, 0.0, CN0, seed)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[dict[int, pa.Table], dict[int, Disturbance], str]]:
    base = tmp_path_factory.mktemp("in") / "noise.bin"
    write_ca_recording(base, prn=1, doppler_hz=0.0, cn0_dbhz=-np.inf, seconds=SECONDS, fs_hz=FS, seed=5)
    source = IQSource(path=base, item_type="ibyte", fs_hz=FS, sample_start=0, sample_end=int(SECONDS * FS))
    n0 = estimate_n0(source, frontend_bw_hz=0.8 * FS).n0_per_hz
    ghosts = {ch: _ghost(p, d, dl, 100 + ch) for ch, (p, d, dl) in GHOSTS.items()}
    channels: dict[int, Channel] = {ch: ("G", "1C", p) for ch, (p, _, _) in GHOSTS.items()}
    fe = FrontEndSpec(decim=1, fir_taps=1, scale=int16_scale(n0, FS, 60.0))
    work = tmp_path_factory.mktemp("work")
    rx = receiver_spec({"receiver_overrides": OVERRIDES})
    tw = run_twin("ghost-phase", source, list(ghosts.values()), fe, channels, work, n0, 1800.0, rx,
                  clock=TwinClock.identity(FS), warmup_s=WARM_S,
                  expected_doppler_hz={p: d for p, d, _ in GHOSTS.values()})  # fmt: skip
    attempts = []
    for k, art in enumerate([*tw.failed, tw.art]):  # earlier attempts too: a start-up false lock shows here
        tracks = parse_run(f"a{k}", art, channels, TwinClock.identity(FS), "ghost-phase", t_int_s=1e-3).tracks
        dop = {}
        for ch, tr in tracks.items():
            late = tr.column("t_rx_s").to_numpy() >= WARM_S
            dop[str(ch)] = float(np.median(tr.column("dop_hz").to_numpy(zero_copy_only=False)[late]))
        attempts.append({"median_doppler_after_warmup_hz": dop})
    FIGURES.update(attempts=attempts, lock_ok=tw.lock_ok, unlocked=tw.unlocked)
    assert tw.lock_ok, tw.unlocked
    yield tw.tracks, ghosts, tw.art.log_path.read_text()
    if path := os.environ.get(RECORD_ENV):
        repo = Path(__file__).resolve().parents[2]
        git = {
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout,
            "status": subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True).stdout,
        }
        FIGURES.update(commit=git["commit"].strip(), dirty_tree=bool(git["status"].strip()))
        Path(path).write_text(json.dumps(FIGURES, indent=1, sort_keys=True) + "\n")


def _truth(track: pa.Table, g: GhostSpec) -> tuple[np.ndarray, np.ndarray]:
    """Per track record: valid, and the error in cycles."""
    truth = ghost_truth(track, g, clock=TwinClock.identity(FS), converge_s=CONVERGE_S, truth_id="g")
    return truth.column("valid").to_numpy(zero_copy_only=False), truth.column("e_cyc").to_numpy()


def _loop_leaves(track: pa.Table, screen: PowerLaw) -> np.ndarray:
    """Per track record, in cycles: the default loop's reported phase H phibar of the screen (its average over each
    integration, 16 points) less the screen at the record's stamp, where truth reads it (`uq.loop`)."""
    stamps = track.column("sample_count").to_numpy().astype(np.int64)
    t = stamps / FS
    step = np.diff(stamps, append=2 * stamps[-1] - stamps[-2]) / FS
    sub = (np.arange(16) + 0.5) / 16
    phibar = screen.at((t[:, None] + step[:, None] * sub[None, :]).ravel()).reshape(t.size, 16).mean(axis=1)
    return (LOOP.filter(phibar / (2 * np.pi), "phase") - screen.at(t) / (2 * np.pi)).astype(np.float64)


@pytest.mark.parametrize("ch", sorted(GHOSTS))
def test_the_screened_ghost_is_tracked_at_its_cn0(run: tuple[dict[int, pa.Table], dict[int, Disturbance], str],
                                                  ch: int) -> None:  # fmt: skip
    """One record per ms from acquisition to the end of the stream, C/N0 within 0.5 dB."""
    tracks, _, _ = run
    t = tracks[ch].column("t_rx_s").to_numpy()
    assert t[0] < 2.0 and t[-1] > SECONDS - 0.1
    assert np.max(np.diff(t)) < 1.5e-3  # no re-acquisition
    late = t > CONVERGE_S
    cn0 = float(np.median(tracks[ch].column("cn0_dbhz").to_numpy()[late]))
    FIGURES["channels"][str(ch)].update(cn0_median_dbhz=cn0, first_s=float(t[0]), last_s=float(t[-1]))
    assert abs(cn0 - CN0) <= 0.5, cn0


@pytest.mark.parametrize("ch", sorted(GHOSTS))
def test_the_ghosts_truth_includes_its_screen_with_the_right_sign(
    run: tuple[dict[int, pa.Table], dict[int, Disturbance], str], ch: int
) -> None:
    """Against GhostSpec.of(d), whose phase holds phi_g, the error is thermal once what the loop leaves of phi_g is
    taken out (the ghost sanity check), and it follows that part (correlation about 0.28 for its 8.5 % share). Against
    the plain ghost the error is phi_g, at slope 1 (a wrong sign would leave 2 phi_g, slope 2)."""
    tracks, ghosts, _ = run
    d = ghosts[ch]
    screened = GhostSpec.of(d)
    plain = GhostSpec.of(Disturbance(d.kind, {k: v for k, v in d.params.items() if not k.startswith("screen_")},
                                     d.onset_s, d.ramp_s, d.level_db_hz, d.seed))  # fmt: skip
    assert screened.screen is not None and plain.screen is None
    ok, e_all = _truth(tracks[ch], screened)
    ok0, e0_all = _truth(tracks[ch], plain)
    assert np.array_equal(ok, ok0) and ok.sum() > 30_000  # one arc: at least 30 s of valid truth at 1 ms
    e, e0 = e_all[ok] - e_all[ok].mean(), e0_all[ok] - e0_all[ok].mean()
    left = _loop_leaves(tracks[ch], screened.screen)[ok]
    left -= left.mean()
    sigma = sigma_reported_cyc(CN0, bn_eff_hz=LOOP.bn_eff_hz(), t_s=1e-3)
    sanity = ghost_sanity(e - left, sigma_cyc=sigma, dt_s=1e-3)
    raw = ghost_sanity(e, sigma_cyc=sigma, dt_s=1e-3)
    corr = float(np.corrcoef(e, left)[0, 1])
    phi = screened.screen.at(tracks[ch].column("sample_count").to_numpy().astype(np.int64)[ok] / FS) / (2 * np.pi)
    slope = float(np.polyfit(phi - phi.mean(), e0, 1)[0])
    FIGURES["channels"][str(ch)].update(
        valid_records=int(ok.sum()), sd_over_b3=raw["sd_over_b3"], sd_over_b3_se=raw["se"],
        predicted_sd_over_b3=float(np.sqrt(1 + np.var(left) / sigma**2)), residual_sd_over_b3=sanity["sd_over_b3"],
        residual_sd_over_b3_se=sanity["se"], corr_error_vs_loop_part=corr, slope_vs_plain_ghost=slope,
        plain_sd_over_b3=float(np.std(e0) / sigma),
    )  # fmt: skip
    assert sanity["pass"], sanity
    assert corr > 0.15
    assert np.std(e0) > 5 * sigma and slope == pytest.approx(1.0, abs=0.05), (np.std(e0), slope)


def test_only_the_data_ghost_reaches_bit_sync(run: tuple[dict[int, pa.Table], dict[int, Disturbance], str]) -> None:
    """GNSS-SDR's histogram bit synchronisation needs bit transitions, so the dataless ghost never locks it."""
    _, _, log = run
    synced = [line for line in log.splitlines() if "bit synchronization locked" in line]
    FIGURES["bit_sync_lines"] = synced
    assert any("PRN 03" in line for line in synced), synced
    assert not any("PRN 07" in line for line in synced), synced
