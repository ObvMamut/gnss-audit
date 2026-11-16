"""uq.prompts: block_series puts every per-block dump field on its own block, and wipe_bits wipes C/A data with 20 ms
integrated decisions whose edges come from the prompt signs."""

import numpy as np
import pyarrow as pa
import pytest

from gnssaudit.experiments import e2post
from gnssaudit.sim.correlator import TrackingConfig, TrackingOutput, thermal_noise, track
from gnssaudit.uq import iw, prompts
from gnssaudit.uq.loop import CarrierLoop
from tests.unit.iw_synth import FS_HZ, SPB, T, dump_from_track, random_bits, thermal

LOOP = CarrierLoop.gnsssdr(35.0, T)
K = 4000


def tone(f_hz: float, amp: float, k: int = K) -> np.ndarray:
    return amp * np.sin(2 * np.pi * f_hz * T * np.arange(k + 1))


def tracked(
    seed: int, *, cn0_dbhz: float = 45.0, k: int = K, bits: bool = True, f_hz: float = 3.0
) -> tuple[TrackingOutput, np.ndarray]:
    """One Costas channel at the default loop with a 0.02 cycle phase tone and data bits, and a code error per block."""
    rng = np.random.default_rng(seed)
    theta = tone(f_hz, 0.02, k)
    b = random_bits(rng, k, edge=7)[None, :] if bits else None
    eta = thermal_noise(rng, (1, k), 10 ** (cn0_dbhz / 10), T)
    out = track(TrackingConfig(bn_hz=35.0, t_s=T, pilot=False), 0.5 * (theta[None, :-1] + theta[None, 1:]), eta, bits=b)
    return out, rng.normal(0.0, 0.05, k)


def test_every_per_block_field_comes_from_the_next_dump_row() -> None:
    """The dump's row j holds block j-1's prompt, discriminator and code error, stamped at block j's start: block k of
    the series carries track()'s own values of block k at stamp k, and 2 pi carr_err is atan(Q/I) of its prompt."""
    out, ce = tracked(1)
    bs = prompts.block_series(dump_from_track(out, 0, code_err=ce))
    assert bs.prompt.size == K and bs.rec.tolist() == list(range(K))
    assert np.array_equal(bs.sample_count, 123_456 + SPB * np.arange(K, dtype=np.uint64))
    assert bs.t == pytest.approx(bs.sample_count / FS_HZ, abs=1e-12)
    assert np.abs(bs.prompt / 4.0e4 - out.prompt[0]).max() < 1e-6  # float32 dump
    carr = bs.field("carr_err")
    assert carr is not None and np.abs(carr - out.d[0]).max() < 1e-7
    assert np.abs(2 * np.pi * carr - np.arctan(bs.prompt.imag / bs.prompt.real)).max() < 1e-6
    code = bs.field("code_err_chips")
    assert code is not None and np.abs(code - ce).max() < 1e-7
    # every per-block field moved together: the lock statistic and C/N0 are block k's too
    lock = bs.field("lock_test")
    assert lock is not None and np.abs(lock - out.lock[0]).max() < 1e-6
    # the dump rows themselves (no shift) pair a stamp with the previous block: their d is not block k's
    raw = dump_from_track(out, 0, code_err=ce).column("carr_err").to_numpy()[:K]
    assert np.abs(raw - out.d[0]).max() > 100 * np.abs(carr - out.d[0]).max()


def test_block_d_is_the_loop_response_to_the_same_blocks_input() -> None:
    """In the loop's linear regime the series' discriminator is H_d applied to the same block's equivalent input (an
    80 Hz phase tone, where H_d is about 1); off by one record, it is not."""
    out, _ = tracked(2, cn0_dbhz=90.0, bits=False, f_hz=80.0)
    bs = prompts.block_series(dump_from_track(out, 0))
    d = bs.field("carr_err")
    assert d is not None
    theta = tone(80.0, 0.02)
    u = 0.5 * (theta[:-1] + theta[1:])  # the thermal part is negligible at 90 dB-Hz
    model = LOOP.filter(u, "disc")
    sl = slice(500, None)
    assert np.std(d[sl] - model[sl]) < 0.05 * np.std(model[sl])
    assert np.std(np.roll(d, 1)[sl] - model[sl]) > 0.3 * np.std(model[sl])


def test_a_lost_dump_row_drops_the_blocks_it_would_pair_wrongly() -> None:
    out, ce = tracked(3)
    full = prompts.block_series(dump_from_track(out, 0, code_err=ce))
    gap = prompts.block_series(dump_from_track(out, 0, code_err=ce, drop=(100, 101, 102)))
    # block 99 would read row 103 (four records later), blocks 100-102 have no stamp: all dropped; rec keeps counting
    expect = np.r_[np.arange(99), np.arange(103, K)]
    assert gap.rec.tolist() == expect.tolist()
    assert np.array_equal(gap.prompt, full.prompt[expect])
    assert np.array_equal(gap.sample_count, full.sample_count[expect])


def test_reduced_columns_give_the_same_block_series() -> None:
    """E4's reduced dumps keep only some columns (prompt I/Q, abs_e/l/p, code_err, cn0, lock, sample_count): the series
    built from them, with the sample rate and the channel's identity given, is the same."""
    out, ce = tracked(4)
    table = dump_from_track(out, 0, code_err=ce)
    keep = ["sample_count", "prompt_i", "prompt_q", "abs_e", "abs_l", "abs_p", "code_err_chips", "cn0_dbhz",
            "lock_test"]  # fmt: skip
    full = prompts.block_series(table)
    red = prompts.block_series(table.select(keep), fs_hz=FS_HZ, channel=3, sys="G", prn=31, signal="1C")
    assert (red.channel, red.sys, red.prn, red.signal) == (full.channel, full.sys, full.prn, full.signal)
    assert np.array_equal(red.prompt, full.prompt) and np.array_equal(red.t, full.t)
    for name in keep[3:]:
        got, want = red.field(name), full.field(name)
        assert got is not None and want is not None and np.array_equal(got, want), name
    with pytest.raises(ValueError, match="fs_hz"):
        prompts.block_series(table.select(keep))


def test_the_prompt_helpers_moved_to_uq() -> None:
    assert e2post.record_prompts is prompts.record_prompts
    assert e2post.normalised_prompts is prompts.normalised_prompts


# ------------------------------------------------------------------------------------------------ wipe_bits
def prompts_with_bits(rng: np.random.Generator, k: int, cn0_dbhz: float, edge: int) -> tuple[np.ndarray, np.ndarray]:
    mi, mq = thermal(rng, k, cn0_dbhz)
    b = random_bits(rng, k, edge)
    return b * (1.0 + mi) + 1j * mq, b


def test_the_edge_comes_from_the_prompt_signs_and_every_decision_is_right() -> None:
    rng = np.random.default_rng(10)
    p, b = prompts_with_bits(rng, 60_000, 40.0, edge=7)
    w = prompts.wipe_bits(p, np.arange(p.size))
    assert w.edge == 7 and not w.ambiguous
    assert np.all(w.sign * b == w.sign[0] * b[0])  # every decision right, up to the Costas half-cycle ambiguity
    assert np.max(w.p_error) < 1e-12


def test_a_dataless_signal_needs_no_edge_and_is_not_flagged() -> None:
    rng = np.random.default_rng(11)
    mi, mq = thermal(rng, 60_000, 45.0)
    w = prompts.wipe_bits(-(1.0 + mi) + 1j * mq, np.arange(60_000))  # a half-cycle Costas lock: I < 0 throughout
    assert w.edge is None and not w.ambiguous and w.established  # data would have shown: z far above 2 z_edge
    assert np.all(w.sign == -1.0) and np.max(w.p_error) < 1e-12


def test_an_edge_needs_enough_records_to_be_established() -> None:
    """No fit records (a causal channel whose records start at its first target), or too few at the measured SNR for
    data to show, leaves the edge not established, never silently dataless. 0.5 s at 45 dB-Hz is enough (data would
    give z = 12.5 > 2 z_edge)."""
    rng = np.random.default_rng(15)
    p, b = prompts_with_bits(rng, 4000, 45.0, edge=2)
    rec = np.arange(p.size)
    none = prompts.wipe_bits(p, rec, fit=np.zeros(p.size, dtype=bool))
    assert none.edge is None and not none.established
    short = prompts.wipe_bits(p, rec, fit=rec < 500)
    assert short.edge == 2 and short.established
    assert np.all(short.sign * b == short.sign[0] * b[0])
    assert prompts.data_edge_z(np.real(p[:500]), 499) == pytest.approx(499 / 20 / 2, rel=1e-3)  # q ~ 0 at 45 dB-Hz


def test_at_low_snr_an_edge_is_found_or_flagged() -> None:
    """26.5 dB-Hz with a 2 s fit set: data would reach z of about 4, below 2 z_edge. Each of 20 channels either finds
    its true edge or is not established; none is taken for dataless or wiped on a wrong phase without a flag."""
    rng = np.random.default_rng(16)
    for _ in range(20):
        edge = int(rng.integers(20))
        p, _ = prompts_with_bits(rng, 2000, 26.5, edge=edge)
        w = prompts.wipe_bits(p, np.arange(2000))
        assert (w.edge == edge and w.established) or not w.established
        assert prompts.data_edge_z(np.real(p), 1999) < 2 * prompts.Z_EDGE


def test_the_edge_z_of_data_matches_its_formula() -> None:
    """data_edge_z, nb (1/2 - q) / sqrt(nb q + 1) from the M2M4 SNR, against the z observed at the true edge phase of
    300 data channels at 26.5 dB-Hz over 2 s (q = 0.28): the mean within 2.5 SE, up to the first-order expansion."""
    rng = np.random.default_rng(17)
    obs, pred = [], []
    for _ in range(300):
        edge = int(rng.integers(20))
        p, _ = prompts_with_bits(rng, 2000, 26.5, edge=edge)
        s = np.where(np.real(p) < 0, -1.0, 1.0)
        flips = np.r_[False, s[1:] != s[:-1]]
        counts = np.bincount(np.arange(2000)[flips] % 20, minlength=20)
        mu = np.mean(np.delete(counts, edge))
        obs.append((counts[edge] - mu) / np.sqrt(mu + 1))
        pred.append(prompts.data_edge_z(np.real(p), 1999))
    o = np.array(obs)
    assert abs(o.mean() - np.mean(pred)) <= 2.5 * o.std(ddof=1) / np.sqrt(o.size)


def test_two_edge_phases_are_ambiguous() -> None:
    rng = np.random.default_rng(12)
    p1, _ = prompts_with_bits(rng, 30_000, 40.0, edge=3)
    p2, _ = prompts_with_bits(rng, 30_000, 40.0, edge=13)
    w = prompts.wipe_bits(np.r_[p1, p2], np.arange(60_000))
    assert w.ambiguous


def test_cuts_split_the_decision_groups() -> None:
    """The causal estimator cuts a bit at a window boundary so that no decision uses a record after it."""
    rng = np.random.default_rng(13)
    p, _ = prompts_with_bits(rng, 2000, 40.0, edge=5)
    cuts = np.zeros(2000, dtype=bool)
    cuts[[1000, 1517]] = True
    w = prompts.wipe_bits(p, np.arange(2000), cuts=cuts)
    for c in (1000, 1517):
        assert w.group[c] != w.group[c - 1]
    assert np.all(np.diff(w.group) >= 0) and np.max(np.bincount(w.group)) == 20


def test_twenty_ms_decisions_against_per_record_wipe_at_low_snr() -> None:
    """At 30 dB-Hz (per-record SNR 2) a per-record sign wipe folds the noise: |I| is not I. The 20 ms decisions are
    right (SNR 40 per bit), so the witness noise term equals the one wiped with the true bits, record for record, while
    the per-record wipe's is far off. At 22 dB-Hz the decisions fail and the health metric says so."""
    rng = np.random.default_rng(14)
    k, n = 200_000, 2000
    p, b = prompts_with_bits(rng, k, 30.0, edge=11)
    w = prompts.wipe_bits(p, np.arange(k))
    assert w.edge == 11
    cfg = iw.IWConfig(window=n, gated=False)

    def noise(i_wiped: np.ndarray) -> np.ndarray:
        return iw.iw_windows(i_wiped, np.zeros(k), LOOP, cfg).noise[2:]

    true_bits = noise(np.real(p * b))
    assert np.array_equal(noise(w.prompt.real), true_bits)
    per_record = noise(np.abs(np.real(p)))
    diff = per_record / true_bits - 1
    assert abs(diff.mean()) > 10 * diff.std(ddof=1) / np.sqrt(diff.size)
    expected_wrong = np.sum(w.p_error) / 20
    assert expected_wrong < 1e-6
    p_low, _ = prompts_with_bits(rng, k, 22.0, edge=11)
    low = prompts.wipe_bits(p_low, np.arange(k))
    assert np.sum(low.p_error) / 20 / (k / n) > 0.01  # expected wrong bits per 2 s window


def test_wipe_bits_refuses_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        prompts.wipe_bits(np.ones(10, dtype=complex), np.arange(9))


def test_block_series_needs_the_prompt() -> None:
    with pytest.raises(ValueError, match="prompt_i"):
        prompts.block_series(pa.table({"sample_count": pa.array([0, 1], pa.uint64())}), fs_hz=1.0)
