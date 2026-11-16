"""s51, M3's design without data, written before any E3 unit exists. Exploratory: it decides nothing about H2.

M3 (code-line resonance): ridge positions track the PRN's line amplitudes on C/A. E3 reads it as the height (the 95th
percentile of log10 r) over the Doppler steps of a CW on a code line of ghost 0, over the height of the same steps
off-line, at the baseline configuration, with K_M3 = 5. A real code's spectrum has no gap between its lines at 1 kHz,
so "off-line" is the line with almost no power. The rule was written before the predictions were computed (the line
powers are the code's, not any run's): the lines (`line_ranks`); the CW at f_D + 1000 k + b for b in BEATS, seven
Doppler steps over +-20 Hz, denser inside the baseline loop's 15 Hz; the level (`choose_level`). Lock is then checked
on development data before E3's design commit (s52): an E3-dev run of the chosen cells that reads lock and truth only.

The model. A CW despread against the ghost is one tone per code period at the beat, of power `e4.line_power` times
J/C (sim.despread: the code repeats each period, so the despread CW turns by the beat from one period to the next),
so eta is built from that power, a beat and a random phase, and read through s48's two-filter law P6'. P6' is within
0.2 in log10 r of the closed-loop simulator on 14 of 16 swept-CW cases at 70 dB-Hz, never compared with a CW on one
line. *Cost if wrong:* a level too low gives an off-line height near 0 and an unstable ratio; a level too high loses
lock on the strong line, and the lock check catches it before any E3 unit.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gnssaudit.experiments import e3, e4
from gnssaudit.experiments.e0b import loop_cell
from review._common import save
from review.s48_e3_design_inputs import BASELINE, GHOST_CN0_DBHZ, GHOSTS, T_CODE, _ratio, _terms

STUDY = "s51_m3_design"
PRN, F_D = GHOSTS[0]  # ghost 0: M3 is placed and read there
LINES = tuple(k for k in range(-20, 21) if k)
BEATS = (-20.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0)
LEVELS = (50.0, 55.0, 60.0, 65.0, 70.0)
OFF_MIN = 0.15  # the edge of H2's flat band
LOCK_DEG = 15.0
SECONDS = 8.0
SEED = 51


def line_ranks() -> dict[str, Any]:
    """Each line's power at zero beat (times 1023: 1 is the average line) and the three chosen lines.

    Ghost 0's code lines k = +-1 to +-20 (PRN 32; a CW at f_D + k kHz, f_D = 1510 Hz, the survey's reference), ranked
    by `e4.line_power` at zero beat. On-line: the strongest; off-line: the weakest; the lower median line beside,
    deciding nothing. A tie (a real code's lines come in +- pairs) goes to the smaller |k|, then to k > 0. Within
    +-20 kHz the code's envelope sinc^2(f / 1.023 MHz) is flat to 0.13 %, so the lines differ by the code's structure
    alone, which is what M3 names."""
    p = {k: e4.line_power(PRN, F_D, F_D + 1000.0 * k) for k in LINES}
    order = sorted(LINES, key=lambda k: (p[k], abs(k), -k))  # weakest first; ties to the smaller |k|, then k > 0
    strongest = max(LINES, key=lambda k: (p[k], -abs(k), k))
    chosen = {"on": strongest, "off": order[0], "median": order[(len(order) - 1) // 2]}
    return {"power_x1023": {str(k): p[k] * 1023 for k in LINES}, "lines": chosen}


def eta(k: int, beat_hz: float, jn0_dbhz: float, rng: np.random.Generator) -> np.ndarray:
    """The despread CW on line k at the beat, one value per code period, relative to a carrier of amplitude 1."""
    f_j = F_D + 1000.0 * k + beat_hz
    power = e4.line_power(PRN, F_D, f_j) * 10 ** ((jn0_dbhz - GHOST_CN0_DBHZ) / 10)
    n = np.arange(round(SECONDS / T_CODE))
    return np.sqrt(power) * np.exp(1j * (2 * np.pi * e4.beat_hz(f_j, F_D) * n * T_CODE + rng.uniform(0, 2 * np.pi)))


def predict(k: int, beat_hz: float, jn0_dbhz: float) -> dict[str, float]:
    loop = loop_cell(BASELINE, "1C").loop
    cn0 = 10 ** (GHOST_CN0_DBHZ / 10)
    sig_i, n_i = _terms(
        eta(k, beat_hz, jn0_dbhz, np.random.default_rng([SEED, k + 100, round(beat_hz) + 100])), loop, data=True
    )
    out = _ratio(sig_i, n_i, loop, cn0, data=True)
    t, bn = loop.t_s, loop.bn_eff_hz()
    clean = bn / cn0 * (1 + 1 / (2 * t * cn0))
    return {"log10_r": float(np.log10(out["r"])), "jitter_deg": float(np.degrees(np.sqrt(clean + sig_i))),
            "cn0_rep_dbhz": out["cn0_rep_dbhz"]}  # fmt: skip


def height(values: list[float]) -> float:
    return float(np.percentile(values, 95, method="linear"))


def choose_level(table: dict[float, dict[str, list[dict[str, float]]]]) -> dict[str, Any]:
    """The level from the predictions per level and side ("on", "off").

    Of LEVELS, the lowest at which P6' (data bits on, ghost at 45 dB-Hz, the baseline loop) predicts an off-line
    height of at least OFF_MIN, so that M3's ratio has a denominator that is not 0; among the levels at which the
    on-line line's predicted phase jitter stays within LOCK_DEG at every beat (1 sigma: the rule of thumb
    3 sigma <= 45 deg for a Costas loop's pull-in range). If no level meets both, the highest level within the jitter
    bound; if none is within it, M3 is not run, and its reading is "not assessed"."""
    within = [lv for lv in LEVELS if all(c["jitter_deg"] <= LOCK_DEG for c in table[lv]["on"])]
    meets = [lv for lv in within if height([c["log10_r"] for c in table[lv]["off"]]) >= OFF_MIN]
    if meets:
        return {"level_db_hz": min(meets), "by": "the lowest level with an off-line height of at least OFF_MIN"}
    if within:
        return {
            "level_db_hz": max(within),
            "by": "no level meets OFF_MIN within the jitter bound: the highest within it",
        }
    return {"level_db_hz": None, "by": "no level keeps the on-line jitter within the bound: M3 is not run"}


def families(lines: dict[str, int]) -> dict[str, dict[str, Any]]:
    """The spec's CW families: m3-<side>-b<beat>, f_hz = f_D + 1000 k + b (E4's form for a CW, `cw`'s f_hz)."""
    out = {}
    for side in ("on", "off"):
        for b in BEATS:
            tag = f"{'m' if b < 0 else 'p'}{abs(b):g}" if b else "0"
            out[f"m3-{side}-b{tag}"] = {"kind": "cw", "f_hz": F_D + 1000.0 * lines[side] + b}
    return out


def main() -> None:
    ranks = line_ranks()
    lines = ranks["lines"]
    table = {lv: {side: [predict(lines[side], b, lv) for b in BEATS] for side in ("on", "median", "off")}
             for lv in LEVELS}  # fmt: skip
    pick = choose_level(table)
    payload = {"rule": {"lines": list(LINES), "beats_hz": list(BEATS), "levels_db_hz": list(LEVELS),
                        "off_min": OFF_MIN, "lock_deg": LOCK_DEG, "baseline": BASELINE, "prn": PRN, "doppler_hz": F_D,
                        "k_m3": 5, "config": e3.config_name(BASELINE, 0.002)},
               **ranks, "predictions": {f"{lv:g}": {side: [{"beat_hz": b, **c} for b, c in zip(BEATS, rows, strict=True)]
                                                    for side, rows in t.items()} for lv, t in table.items()},
               "heights": {f"{lv:g}": {side: height([c["log10_r"] for c in rows]) for side, rows in t.items()}
                           for lv, t in table.items()},
               "choice": pick, "families": families(lines)}  # fmt: skip
    save(STUDY, payload)


if __name__ == "__main__":
    main()
