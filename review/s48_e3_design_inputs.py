"""S48: E3's design inputs without data: where the two grids sit, K, and what K can decide.

Exploratory: it decides nothing about H2. It takes no run and no study's output as input: the waveforms are generated
here, the ghosts are the calibration run's (PRN 32 at 1510 Hz, PRN 31 at -2440 Hz, both with 50 bit/s data at
45 dB-Hz), and the loops are the source-timing models of E3's loop cells (`e0b.loop_cell`).
The prediction is P6', a first-order law, checked numerically (`two_filter`). The jammer is despread against the
ghost's code at its Doppler, one prompt per code period at the recording's rate: eta, relative to a unit carrier. At
T = 1 ms the per-quadrature spectrum S_q = [S_eta(f) + S_eta(-f)] / 4 is convolved with the data bits' spectrum, and
sigma_i^2 = mean |H_phi|^2 S_q, N_i = mean (1 - |B_N|^2) (1 + |H_d|^2) S_q, B_N the C/N0 buffer's 20-prompt boxcar;
r = (sigma_clean^2 + sigma_i^2) / sigma_th^2(reported), the reported C/N0 being b / (T (N_w + N_i)), b the M2M4
estimator's clean bias. At T = 20 ms each prompt carries its own data bit, so the interference is white at the loop's
rate and the same integrals hold with the loop's T, H and B_N (*judgment*: not compared with GNSS-SDR at 20 ms). The
C/N0 smoother's alpha leaves the reported mean, so P6' predicts M1-alpha's ratio as 1 for a stationary jammer.
`place_grid` places each family's grid, `choose_k` picks K, `power` gives the probability of each of H2's outcomes,
and `closed_loop_check` (argument `check`; its own result file) compares the law with the closed-loop simulator.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import Any

import numpy as np
from scipy import signal

from gnssaudit.experiments.e0b import loop_cell
from gnssaudit.sim import despread as ds
from gnssaudit.sim.correlator import TrackingConfig, thermal_noise, track
from gnssaudit.uq.baselines import M2M4_BIAS_DB, M2M4_TRUE_DBHZ
from gnssaudit.uq.loop import CarrierLoop
from review._common import save
from review._setb_stats import interval

T_CODE = 1e-3
N_BUF = 20  # GNSS-SDR's cn0_samples: prompts in the C/N0 buffer
N_BIT = 20  # code periods per data bit
FS_HZ = 30.69e6  # segment A's rate; the receiver neither filters nor resamples (configs/gnss-sdr/1C.conf)
SECONDS = 4.0
DRAWS = 2  # random timings per cell for the candidate tables
SPREAD_DRAWS = 12  # for the chosen cells: the timings a unit averages over
SEED = 48
GHOSTS = ((32, 1510.0), (31, -2440.0))  # PRN, Doppler (Hz): the calibration run's specification, segment A
GHOST_CN0_DBHZ = 45.0
LEVELS = (60.0, 65.0, 70.0)  # the pilot's lock record chooses among them
PLACE_LEVEL = 70.0
BASELINE = "bn15-t1"  # the configuration that reads the ridge's existence
CONFIGS = ("bn15-t1", "bn15-t20", "bn5-t20")
# Periods on a 1-2-5 grid: its line spacings 1 / T_sw are whole fractions or multiples of 1 kHz, so each period folds
# its lines onto a few beats (s14).
CANDIDATES: dict[str, dict[str, tuple[float, ...]]] = {
    "swept_cw": {"span_hz": (1e5, 1e6, 1e7),
                 "period_s": (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2)},
    "chirp": {"span_hz": (1e7, 2e7), "period_s": (8e-6, 1e-5, 2e-5, 5e-5)},
}  # fmt: skip
E4_CAL_POINT = {"swept_cw": {"span_hz": 1e6, "period_s": 1e-2}, "chirp": {"span_hz": 1e7, "period_s": 1e-5}}
NOISE_BW_HZ = (2e6, 1e7)
MIN_PER_UNIT = 2.74  # minutes: about 23 h for 504 units (Judgment as a rate for E3)
K_M3 = 5
STATED_SD = (0.05, 0.1, 0.2)  # log10 r between realizations of a structured cell (Judgment: no measured value)
NOISE_SD = 0.02  # the same for a noise cell (Judgment: a 60 s variance at 15 Hz has about 3 %; draws: 0.01 to 0.02)
N_INTERVENTIONS = 5  # M1-alpha, M1-T, two M2 estimators, M3


def _boxcar2(w: np.ndarray, n: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(w == 0, 1.0, np.sin(n * w / 2) / (n * np.sin(w / 2)))
    return b**2


def _terms(eta: np.ndarray, loop: CarrierLoop, *, data: bool) -> tuple[float, float]:
    """(sigma_i^2, N_i): the despread series eta through the loop's phase response, and what of it the C/N0
    estimate counts, at the loop's own integration time."""
    t = loop.t_s
    m = round(t / T_CODE)
    y = np.asarray(eta) if m == 1 else np.asarray(eta)[: eta.size // m * m].reshape(-1, m).mean(axis=1)
    if data and m > 1:
        if m % N_BIT:
            raise ValueError(f"T = {t} s is not a whole number of data bits")
        grid = 4096
        s_q = np.full(grid, float(np.mean(np.abs(y) ** 2)) / 2)  # each prompt has its own bit: white
    else:
        grid = min(4096, y.size)
        # mean of s = E|y|^2; no detrending: a line at zero beat is interference too
        _, s = signal.welch(y, fs=1.0, nperseg=grid, return_onesided=False, detrend=False)  # pyright: ignore[reportArgumentType]
        s_q = (s + np.roll(s[::-1], 1)) / 4
        if data:
            s_d = N_BIT * _boxcar2(2 * np.pi * np.fft.fftfreq(grid), N_BIT)
            s_q = np.real(np.fft.ifft(np.fft.fft(s_q) * np.fft.fft(s_d))) / grid
    w = 2 * np.pi * np.fft.fftfreq(grid)
    hp2 = np.abs(loop.freq_response(np.abs(w))) ** 2
    hd2 = np.abs(loop.freq_response(np.abs(w), "disc")) ** 2
    return float(np.mean(hp2 * s_q)), float(np.mean((1 - _boxcar2(w, N_BUF)) * (s_q + hd2 * s_q)))


def _ratio(sig_i: float, n_i: float, loop: CarrierLoop, cn0: float, *, data: bool,
           bias_db: float | None = None) -> dict[str, float]:  # fmt: skip
    t = loop.t_s
    cn0_eff = 1 / (t * (1 / (cn0 * t) + n_i))
    if bias_db is None:
        bias_db = float(np.interp(10 * np.log10(cn0_eff), M2M4_TRUE_DBHZ, M2M4_BIAS_DB))
    cn0_rep = 10 ** (bias_db / 10) * cn0_eff
    bn = loop.bn_eff_hz()
    sig_th = bn / cn0_rep * (1 + 1 / (2 * t * cn0_rep))
    sig_clean = bn / cn0 * (1 + 1 / (2 * t * cn0)) if data else bn / cn0
    return {"sigma_i2": sig_i, "n_i": n_i, "cn0_rep_dbhz": float(10 * np.log10(cn0_rep)),
            "r": (sig_clean + sig_i) / sig_th}  # fmt: skip


def two_filter(eta: np.ndarray, loop: CarrierLoop, cn0: float, *, data: bool,
               bias_db: float | None = None) -> dict[str, float]:  # fmt: skip
    """P6 (data False) or P6' (data True) for the despread series eta, one value per code period and relative to a
    carrier of amplitude 1, at the loop's own integration time. bias_db None takes the M2M4 clean bias at the
    effective C/N0 from the s11 table."""
    return _ratio(*_terms(eta, loop, data=data), loop, cn0, data=data, bias_db=bias_db)


@cache
def _despread(span_hz: float, period_s: float, ghosts: tuple[tuple[int, float], ...], seed: int, seconds: float,
              fs_hz: float) -> tuple[np.ndarray, ...]:  # fmt: skip
    """One sawtooth sweep of unit power centred on the carrier, despread for each ghost. The seed draws the sweep's
    phase and start offset and each ghost's code phase (whole chips), as a realization does."""
    rng = np.random.default_rng([SEED, seed])
    psi, offset = rng.uniform(0, 2 * np.pi), rng.uniform(0, period_s)
    dsps = [ds.Despreader(prn=p, fs_hz=fs_hz, doppler_hz=f, code=np.roll(ds.ca_code(p), int(rng.integers(0, 1023))))
            for p, f in ghosts]  # fmt: skip
    ns = dsps[0].ns
    n_blocks, per = round(seconds / T_CODE), max(1, int(4e6 // ns))
    out: list[list[np.ndarray]] = [[] for _ in ghosts]
    for c in range(0, n_blocks, per):
        nb = min(per, n_blocks - c)
        x = ds.swept_cw(nb * ns, fs_hz, -span_hz / 2, span_hz, period_s, 1.0, psi, offset, c * ns)
        for o, d in zip(out, dsps, strict=True):
            o.append(d.despread(x, c))
    return tuple(np.concatenate(o) for o in out)


def despread_unit(span_hz: float, period_s: float, prn: int, doppler_hz: float, *, seed: int,
                  seconds: float = SECONDS, fs_hz: float = FS_HZ) -> np.ndarray:  # fmt: skip
    """The despread series of a unit-power sweep for one ghost: multiply by sqrt(J/C) for a level."""
    return _despread(float(span_hz), float(period_s), ((int(prn), float(doppler_hz)),), int(seed), float(seconds),
                     float(fs_hz))[0]  # fmt: skip


def noise_fraction(bw_hz: float, chip_rate_hz: float = 1.023e6) -> float:
    """The despread power of band-limited noise of unit power and width bw, per code period and times bw T: the
    share of the code's sinc^2 spectrum inside the band."""
    f = np.linspace(-bw_hz / 2, bw_hz / 2, 200_001)
    return float(np.mean(np.sinc(f / chip_rate_hz) ** 2) * bw_hz / chip_rate_hz)


def _cell_terms(family: str, params: Mapping[str, float], loop: CarrierLoop, jn0_dbhz: float, *,
                ghosts: Sequence[tuple[int, float]] = GHOSTS, draws: int = DRAWS, seconds: float = SECONDS,
                fs_hz: float = FS_HZ) -> np.ndarray:  # fmt: skip
    """(sigma_i^2, N_i) per (draw, ghost) for one cell at one loop and level."""
    jc = 10 ** ((jn0_dbhz - GHOST_CN0_DBHZ) / 10)
    key = tuple((int(p), float(f)) for p, f in ghosts)
    out = np.empty((draws, len(key), 2))
    for d in range(draws):
        if family == "noise":
            rng = np.random.default_rng([SEED, 1, d])
            var = jc * noise_fraction(float(params["bw_hz"])) / (float(params["bw_hz"]) * T_CODE)
            n = round(seconds / T_CODE)
            etas: Sequence[np.ndarray] = [np.sqrt(var / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
                                          for _ in key]  # fmt: skip
        else:
            unit = _despread(float(params["span_hz"]), float(params["period_s"]), key, d, float(seconds), float(fs_hz))
            etas = [np.sqrt(jc) * u for u in unit]
        out[d] = [_terms(e, loop, data=True) for e in etas]
    return out


def predicted_r(family: str, params: Mapping[str, float], loop: CarrierLoop, jn0_dbhz: float,
                **kw: Any) -> np.ndarray:  # fmt: skip
    """The predicted r per (draw, ghost), each draw's timing frozen for the whole series."""
    cn0 = 10 ** (GHOST_CN0_DBHZ / 10)
    terms = _cell_terms(family, params, loop, jn0_dbhz, **kw)
    return np.array([[_ratio(a, b, loop, cn0, data=True)["r"] for a, b in row] for row in terms])


def unit_r(family: str, params: Mapping[str, float], loop: CarrierLoop, jn0_dbhz: float, **kw: Any) -> np.ndarray:
    """The predicted r of a unit per ghost: the two integrals averaged over the draws, then the ratio.

    Lines that fold onto one beat add coherently, so a draw with its timing frozen can differ from the next by a
    factor of 3 in r (s14). A unit does not freeze it: the ghost's code slides about a chip a second against a sweep
    kept on the sample clock (1510 Hz of Doppler is 0.98 chip/s), so a unit's 60 s hold many timings and its variances
    are the averages over them. *Judgment:* the slide is argued, not simulated; the frozen draws' spread is reported
    beside as a bound."""
    cn0 = 10 ** (GHOST_CN0_DBHZ / 10)
    terms = _cell_terms(family, params, loop, jn0_dbhz, **kw).mean(axis=0)
    return np.array([_ratio(a, b, loop, cn0, data=True)["r"] for a, b in terms])


def p6_log10_r(family: str, params: Mapping[str, float], loop: CarrierLoop, jn0_dbhz: float, **kw: Any) -> float:
    """log10 of the predicted r of a unit, the ghosts pooled (the mean of r)."""
    return float(np.log10(np.mean(unit_r(family, params, loop, jn0_dbhz, **kw))))


def place_grid(family: str, candidates: Mapping[str, Sequence[float]],
               predict: Callable[[Mapping[str, float]], float] | None = None) -> dict[str, Any]:  # fmt: skip
    """The family's 3 x 2 grid from predict (by default P6' at the baseline loop and the top level, the two ghosts and
    DRAWS timings pooled) on every candidate cell.

    The moving parameter is the one whose main effect has the larger range of predicted log10 r, among parameters
    with at least three values (`forced` when only one has three). The other parameter's two levels: the calibration
    run's value and the remaining value with the largest predicted maximum. The moving parameter's three levels: the
    calibration run's value; of the rest, the predicted peak; of the rest, the predicted trough (of the larger of the
    two slices)."""
    if predict is None:
        loop = loop_cell(BASELINE, "1C").loop
        predict = lambda p: p6_log10_r(family, p, loop, PLACE_LEVEL)  # noqa: E731
    spans, periods = tuple(candidates["span_hz"]), tuple(candidates["period_s"])
    table = np.array([[float(predict({"span_hz": s, "period_s": t})) for t in periods] for s in spans])
    values = {"span_hz": spans, "period_s": periods}
    spread = {"span_hz": float(np.ptp(table.mean(axis=1))), "period_s": float(np.ptp(table.mean(axis=0)))}
    eligible = [p for p in values if len(values[p]) >= 3]
    moving = max(eligible, key=lambda p: spread[p])
    other = "period_s" if moving == "span_hz" else "span_hz"
    by = table if moving == "period_s" else table.T  # rows: the other parameter; columns: the moving one
    point = E4_CAL_POINT[family]
    o0 = values[other].index(point[other])
    o1 = max((i for i in range(len(values[other])) if i != o0), key=lambda i: float(by[i].max()))
    profile = by[[o0, o1]].max(axis=0)
    m0 = values[moving].index(point[moving])
    rest = [i for i in range(len(values[moving])) if i != m0]
    peak = max(rest, key=lambda i: float(profile[i]))
    trough = min((i for i in rest if i != peak), key=lambda i: float(profile[i]))
    levels = {moving: sorted(values[moving][i] for i in (m0, peak, trough)),
              other: sorted(values[other][i] for i in (o0, o1))}  # fmt: skip
    cells = [{"span_hz": s, "period_s": t, "log10_r": float(table[spans.index(s), periods.index(t)])}
             for s in levels["span_hz"] for t in levels["period_s"]]  # fmt: skip
    return {"family": family, "moving": moving, "other": other, "forced": len(eligible) == 1, "spread": spread,
            "levels": levels, "cells": cells, "candidates": {k: list(v) for k, v in values.items()},
            "table_log10_r": table.tolist()}  # fmt: skip


def machine_time(k: int, k_m3: int) -> dict[str, Any]:
    """Units, receives and hours (lower, upper) of E3's main run and of M3 (Judgment: MIN_PER_UNIT per unit; the
    upper end allows half as much again for the six further receives of a twin, a quarter for M3)."""
    units, m3 = 14 * k + 5, 3 * 7 * k_m3
    base, m3_base = units * MIN_PER_UNIT / 60, m3 * MIN_PER_UNIT / 60
    return {"k": k, "k_m3": k_m3, "units": units, "receives": 7 * units, "hours": [base, 1.5 * base],
            "m3_units": m3, "m3_hours": [m3_base, 1.25 * m3_base]}  # fmt: skip


def choose_k() -> int:
    """K = 10 if the main run's upper estimate fits 12 h, else 5."""
    return 10 if machine_time(10, K_M3)["hours"][1] <= 12.0 else 5


def _lo_hi(theta: float, reps: np.ndarray, k: int, level: float) -> tuple[float, float]:
    iv = interval(theta, reps, k, level)
    return iv.lo, iv.hi


def _per_draw(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[None, :] if a.ndim == 1 else a


def power(k: int, n_sim: int, seed: int, *, cells: Mapping[str, np.ndarray], sd: float, n_boot: int = 400,
          rho: float = 0.5, ridge_level: float = 0.95, sd_noise: float | None = None) -> dict[str, Any]:  # fmt: skip
    """The probability of each H2 outcome for K realizations, with one intervention, M1-T (15 Hz at 20 ms against 1 ms).

    cells: "structured" (the 12 cells' log10 r at the baseline), "after" (the same cells after the intervention) and
    "noise" (the 2 noise cells), each one vector or one row per predicted draw. A realization takes one row, the same
    before and after, plus a normal term of SD sd (sd_noise in the noise cells; sd when None), a share rho of whose
    variance is common to the two configurations. A cell's estimate is log10 of the mean r over realizations, with
    intervals on realizations resampled jointly. Supported: the maximum's lower end at ridge_level (0.95; 0.975 reads
    one of two ghosts at Bonferroni x 2) is at least 0.5,
    both noise cells lie inside +-0.15 by their 90 % intervals, the ratio of ridge heights (95th percentile over the 12
    cells, after over before) excludes 1 at level 1 - 0.05 / 5 (Bonferroni x 5), and not falsified. Falsified: (a)
    every structured cell inside +-0.15 by its 90 % interval, or (b) a ridge whose ratio's 90 % interval lies inside
    [0.8, 1.25]; with one intervention modelled, (b) is an upper bound."""
    rng = np.random.default_rng([SEED, 2, seed])
    mu_b, mu_a, mu_n = (_per_draw(cells[c]) for c in ("structured", "after", "noise"))
    if mu_a.shape != mu_b.shape:
        raise ValueError(f"before and after must hold the same draws and cells, got {mu_b.shape} and {mu_a.shape}")
    count = {"supported": 0, "falsified": 0, "inconclusive": 0}
    parts = {"ridge": 0, "noise_flat": 0, "intervention": 0}
    for _ in range(n_sim):
        j, jn = rng.integers(0, mu_b.shape[0], size=k), rng.integers(0, mu_n.shape[0], size=k)
        common = rng.normal(size=(k, mu_b.shape[1]))
        x_b = 10 ** (mu_b[j] + sd * (math.sqrt(rho) * common + math.sqrt(1 - rho) * rng.normal(size=common.shape)))
        x_a = 10 ** (mu_a[j] + sd * (math.sqrt(rho) * common + math.sqrt(1 - rho) * rng.normal(size=common.shape)))
        x_n = 10 ** (mu_n[jn] + (sd if sd_noise is None else sd_noise) * rng.normal(size=(k, mu_n.shape[1])))
        idx = rng.integers(0, k, size=(n_boot, k))
        th_b, th_a, th_n = (np.log10(x.mean(axis=0)) for x in (x_b, x_a, x_n))
        rp_b, rp_a, rp_n = (np.log10(x[idx].mean(axis=1)) for x in (x_b, x_a, x_n))
        ridge = _lo_hi(float(th_b.max()), rp_b.max(axis=1), k, ridge_level)[0] >= 0.5
        flat = [(lo >= -0.15 and hi <= 0.15) for lo, hi in
                (_lo_hi(float(th_n[c]), rp_n[:, c], k, 0.90) for c in range(th_n.size))]  # fmt: skip
        ratio = float(np.percentile(th_a, 95) / np.percentile(th_b, 95))
        rp_ratio = np.percentile(rp_a, 95, axis=1) / np.percentile(rp_b, 95, axis=1)
        lo, hi = _lo_hi(ratio, rp_ratio, k, 1 - 0.05 / N_INTERVENTIONS)
        changes = bool(lo > 1.0 or hi < 1.0)
        lo90, hi90 = _lo_hi(ratio, rp_ratio, k, 0.90)
        every_flat = all((a >= -0.15 and b <= 0.15) for a, b in
                         (_lo_hi(float(th_b[c]), rp_b[:, c], k, 0.90) for c in range(th_b.size)))  # fmt: skip
        falsified = every_flat or (ridge and lo90 >= 0.8 and hi90 <= 1.25)
        supported = ridge and all(flat) and changes and not falsified
        count["falsified" if falsified else "supported" if supported else "inconclusive"] += 1
        for name, hit in (("ridge", ridge), ("noise_flat", all(flat)), ("intervention", changes)):
            parts[name] += int(hit)
    return {"k": k, "sd": sd, "sd_noise": sd if sd_noise is None else sd_noise, "rho": rho,
            "ridge_level": ridge_level, "n_sim": n_sim, "n_boot": n_boot,
            **{o: c / n_sim for o, c in count.items()}, "parts": {o: c / n_sim for o, c in parts.items()}}  # fmt: skip


def main() -> None:
    loops = {c: loop_cell(c, "1C").loop for c in CONFIGS}
    grids = {family: place_grid(family, CANDIDATES[family]) for family in CANDIDATES}
    chosen = [(family, {"span_hz": c["span_hz"], "period_s": c["period_s"]}) for family, g in grids.items()
              for c in g["cells"]]  # fmt: skip
    noise = [("noise", {"bw_hz": b}) for b in NOISE_BW_HZ]
    rows, unit, frozen = [], {}, {}
    for n, (family, params) in enumerate(chosen + noise):
        row: dict[str, Any] = {"family": family, **params, "log10_r": {}, "per_ghost_log10_r": {},
                               "frozen_draw_sd_log10_r": {}}  # fmt: skip
        for cfg, loop in loops.items():
            for level in LEVELS:
                unit[n, cfg, level] = u = unit_r(family, params, loop, level, draws=SPREAD_DRAWS)  # per ghost
                frozen[n, cfg, level] = f = predicted_r(family, params, loop, level, draws=SPREAD_DRAWS)
                key = f"{cfg}@{level:g}"
                row["log10_r"][key] = float(np.log10(u.mean()))
                row["per_ghost_log10_r"][key] = np.log10(u).tolist()
                row["frozen_draw_sd_log10_r"][key] = float(np.std(np.log10(f.mean(axis=1)), ddof=1))
        rows.append(row)
    n_s = len(chosen)

    def stack(src: Mapping[Any, np.ndarray], cfg: str, level: float, which: Sequence[int],
              ghost: int | None) -> np.ndarray:  # fmt: skip
        """log10 r per cell (a unit) or per (draw, cell) (frozen timing): the ghosts pooled, or one ghost."""
        return np.stack([np.log10(src[n, cfg, level].mean(axis=-1) if ghost is None else src[n, cfg, level][..., ghost])
                         for n in which], axis=-1)  # fmt: skip

    studies = []
    readings: tuple[tuple[str, int | None, float], ...] = (("pooled", None, 0.95), ("ghost 0, one of two", 0, 0.975))
    for reading, ghost, ridge_level in readings:
        for level in LEVELS:
            for model, src, sds in (("unit", unit, STATED_SD), ("frozen timing", frozen, (0.05,))):
                cells = {"structured": stack(src, BASELINE, level, range(n_s), ghost),
                         "after": stack(src, "bn15-t20", level, range(n_s), ghost),
                         "noise": stack(src, BASELINE, level, range(n_s, len(rows)), ghost)}  # fmt: skip
                for k in (5, 10):
                    for sd in sds:
                        studies.append({"reading": reading, "model": model, "level_db_hz": level,
                                        **power(k, 300, 0, cells=cells, sd=sd, ridge_level=ridge_level,
                                                sd_noise=NOISE_SD)})  # fmt: skip
    k = choose_k()
    payload = {
        "label": "conditional, exploratory; front-end premise unresolved",
        "method": {"law": "P6' (docs/14 section 6.1), first order; unchecked on the binary at T = 20 ms",
                   "fs_hz": FS_HZ, "seconds": SECONDS, "draws": DRAWS, "spread_draws": SPREAD_DRAWS, "ghosts": GHOSTS,
                   "ghost_cn0_db_hz": GHOST_CN0_DBHZ, "baseline": BASELINE, "place_level_db_hz": PLACE_LEVEL,
                   "stated_sd": STATED_SD, "noise_sd": NOISE_SD,
                   "configs": {c: {"bn_eff_hz": lp.bn_eff_hz(), "t_s": lp.t_s} for c, lp in loops.items()}},
        "grid": grids,
        "noise_cells": [{"bw_hz": b} for b in NOISE_BW_HZ],
        "cells": rows,
        "k": k,
        "k_m3": K_M3,
        "power": studies,
        "hours": {str(kk): machine_time(kk, K_M3) for kk in (5, 10)},
    }  # fmt: skip
    save("s48_e3_design_inputs", payload)
    for family, g in grids.items():
        print(family, "moving", g["moving"], "forced" if g["forced"] else "", g["spread"], g["levels"])
    print("K", k)


CHECK_CELLS = (
    (1e6, 2e-3),
    (1e6, 5e-5),
    (1e6, 1e-2),
    (1e7, 2e-3),
)  # the peak, the trough, the calibration run's, 10 MHz


def closed_loop_check(seconds: float = 24.0, channels: int = 6, draws: int = 2) -> list[dict[str, Any]]:
    """The law against the nonlinear closed-loop simulator (Costas discriminator, random 50 bit/s data, M2M4 and
    its smoother, `sim.correlator.track`) at 70 dB-Hz on CHECK_CELLS, each draw's timing frozen: `channels` thermal
    draws share one despread series, and r is the jammed phase variance over the thermal model at the mean reported
    C/N0, as s19 reads it."""
    cell = loop_cell(BASELINE, "1C")
    cfg = TrackingConfig(bn_hz=float(cell.overrides["Tracking_1C.pll_bw_hz"]), t_s=T_CODE, pilot=False)
    cn0, burn, rows = 10 ** (GHOST_CN0_DBHZ / 10), 4000, []
    for span, period in CHECK_CELLS:
        for d in range(draws):
            for g, unit in enumerate(_despread(span, period, GHOSTS, d, seconds, FS_HZ)):
                eta = np.sqrt(10 ** ((PLACE_LEVEL - GHOST_CN0_DBHZ) / 10)) * unit
                rng = np.random.default_rng([SEED, 3, d, g])
                bits = np.repeat(np.where(rng.random((channels, eta.size // N_BIT)) < 0.5, -1.0, 1.0), N_BIT, axis=1)
                th = thermal_noise(rng, (channels, eta.size), cn0, T_CODE)
                jam = track(cfg, np.zeros((channels, eta.size)), th + eta[None, :], bits=bits)
                cn0_rep = 10 ** (float(np.mean(jam.cn0_dbhz[:, burn:])) / 10)
                bn = cell.loop.bn_eff_hz()
                sim = float(np.var(2 * np.pi * jam.phi[:, burn:])) / (bn / cn0_rep * (1 + 1 / (2 * T_CODE * cn0_rep)))
                law = two_filter(eta, cell.loop, cn0, data=True)
                rows.append({"span_hz": span, "period_s": period, "draw": d, "ghost": g,
                             "sim_log10_r": float(np.log10(sim)), "law_log10_r": float(np.log10(law["r"])),
                             "sim_cn0_dbhz": float(10 * np.log10(cn0_rep)), "law_cn0_dbhz": law["cn0_rep_dbhz"]})  # fmt: skip
                print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        checked = closed_loop_check()
        gap = np.array([c["sim_log10_r"] - c["law_log10_r"] for c in checked])
        save("s48_e3_closed_loop_check", {
            "label": "conditional, exploratory; front-end premise unresolved",
            "what": "P6' against the nonlinear closed-loop simulator at 70 dB-Hz, 15 Hz and 1 ms; frozen timing",
            "rows": checked,
            "sim_minus_law_log10_r": {"median": float(np.median(gap)), "max_abs": float(np.max(np.abs(gap))),
                                      "within_0p2": int(np.sum(np.abs(gap) <= 0.2)), "n": int(gap.size)},
        })  # fmt: skip
    else:
        main()
