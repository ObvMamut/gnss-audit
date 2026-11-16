"""H4 on set B's e5 block, with each pair's AUC and the reading against E5-cal (`reading_vs_e5_cal`) beside.

**The endpoint** is s41's statistic on E5-cal: the window AUC of Lambda (Mann-Whitney, ties one half) for each of the
four pairs P1-N60, P3-N60, P2-N50 and P4-N50, and their mean, at unit weights. Cells, ghosts, windows and block length
are s41's (N60: main noise-60 and the slow envelope at 60, ghost 0). A cell whose truth was not kept leaves its side; a
side left with part of its cells is scored on them, and the reason says so.

**The draw** is not s41's per-cell one: realizations 1-10 are drawn once for every cell that holds them, and N60's 11-21
as their own stratum, crossed with window blocks (`h4_design`). A row's weight is c_r m_j, so every cell at the same r,
both members of every pair and both ghosts of a unit share it. This follows the realization-level dependence between
cells: the interval is wider than s41's where an effect on the positives is shared, narrower where one shared by every
cell cancels in each pair. B = 2 000, seed 20261104.

**The outcome** (`decide`): the rule holds when the 95 % lower end is at least 0.9; falsified when the point is below
0.75, whatever the replicates; otherwise inconclusive, at p = 1 below K = 2 or with a pair missing a side.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from gnssaudit.eval.bootstrap import Crossed, IntArray, crossed_replicates
from gnssaudit.experiments import e4
from review import s41_e5_cal as s41
from review._e4_run import E4Run
from review._setb_decide import Component, every_needed
from review._setb_frozen import Frozen, h4_vs_e5_cal
from review._setb_stats import (
    BOUND_LEVEL,
    N_BOOT,
    SEED,
    Interval,
    crossed_factors,
    empty_of_factors,
    interval,
    k_with_data,
    p_above,
)

LABEL = e4.LABEL  # on every block
SUPPORT_LOWER = 0.9  # supported if the 95 % lower end is at least 0.9
FALSIFY_BELOW = 0.75  # falsified if the point AUC is below 0.75
SHARED = tuple(range(1, 11))  # realizations 1-10, drawn once for every cell holding them
N60 = "N60"  # the side whose realizations beyond 1-10 are their own stratum
OUTCOMES = ("supported", "falsified", "inconclusive")  # H4's outcomes on set B: it is always tested
DOCS15 = ("docs/15 section 2.6 (H4; its resampling on set B, bffd871) and its row of section 2.9; section 4.4; "
          "section 7.1; section 4.5 items 5, 8, 23, 35, 45 and 46")  # fmt: skip
DECIDES = "H4 (docs/15 section 2.6, its row of section 2.9): the mean window AUC of the four pairs"
COMPONENT = "H4: the mean window AUC's 95 % lower end against 0.9"  # H4's one component, needed whatever happens


def h4_design(rows: s41.Rows, block: int) -> Crossed:
    """Set B's draw (module docstring): realization r shared by every cell, realizations 1-10 one stratum and the rest
    (N60's 11-21) another, windows in moving blocks of `block`.

    Precondition: a realization beyond 1-10 lies in N60's cells only. The rows carry no side, so this function cannot
    check it and puts any such row in the second stratum; `h4_endpoint` refuses rows that break it, and any other caller
    must check it before calling."""
    r = np.asarray(rows.realization, dtype=np.int64)
    return Crossed(realization=r, window=np.asarray(rows.window, dtype=np.int64), block_windows=block,
                   stratum=(~np.isin(r, SHARED)).astype(np.int64))  # fmt: skip


def draw_factors(design: Crossed, n_boot: int, seed: int) -> tuple[IntArray, IntArray]:
    """crossed_replicates's n_boot draws at `seed` as their factors: review._setb_stats.crossed_factors repeats
    eval.bootstrap.crossed_weights's draws from the same stream, unflagged, so counts[b][r_idx] * mult[b][window -
    min(window)] are replicate b's weights. The empty replicates are read from them."""
    rng = np.random.default_rng(seed)
    out = [crossed_factors(design, rng)[:2] for _ in range(n_boot)]
    return np.stack([o[0] for o in out]).astype(np.int64), np.stack([o[1] for o in out]).astype(np.int64)


def decide(iv: Interval) -> tuple[bool, bool, float]:
    """(rule_holds, falsified, p) on the mean AUC's 95 % interval: the rule holds if the lower end is at least 0.9
    (never with a non-finite replicate), falsified if the point is below 0.75, p = 1 - F_{K-1}(g(u)) at c = 0.9.
    Below K = 2 no interval is formed and neither is read: (False, False, 1)."""
    p = p_above(iv, SUPPORT_LOWER)
    holds = iv.nonfinite == 0 and math.isfinite(iv.lo) and iv.lo >= SUPPORT_LOWER
    falsified = iv.k >= 2 and math.isfinite(iv.theta) and iv.theta < FALSIFY_BELOW
    return bool(holds), bool(falsified), float(p)


def _triple(c: Component) -> dict[str, Any]:
    """H4's one component, needed whatever happens, read by review._setb_decide.every_needed into the triple
    decide_family takes (a component not tested enters as holds False at p = 1)."""
    rule_holds, falsified, p = every_needed([c], "any")
    return {"rule_holds": rule_holds, "falsified": falsified, "p": p,
            "component": {"name": c.name, "p": c.p, "holds": c.holds, "falsifies": c.falsifies}}  # fmt: skip


def _record(iv: Interval, without: int) -> dict[str, Any]:
    """The interval with its K (iv.k) and, beside it, the design's realizations holding none of its statistic's
    rows."""
    return {"label": LABEL, **asdict(iv), "realizations_without_data": without,
            "method": "t-calibrated with Hall's correction (docs/15 section 4.4)"}  # fmt: skip


def _reason(theta: float | None, iv: Interval | None, missing: Sequence[str], sides: Mapping[str, Sequence[str]],
            partial: Mapping[str, Sequence[str]], without: int = 0) -> str:  # fmt: skip
    if theta is None or iv is None:
        reason = (f"inconclusive at p = 1: no scored window on a side of {', '.join(missing)}, so the mean is not "
                  f"computed (s41's READINGS['missing_pair'])")  # fmt: skip
    elif iv.k < 2:
        reason = (f"inconclusive at p = 1: K = {iv.k}, the smallest stratum's count of realizations carrying data "
                  f"({without} without data), so no interval is formed and the point {theta:.4f} is not read "
                  f"(docs/15 section 4.5 item 46)")  # fmt: skip
    else:
        lo = "non-finite" if not math.isfinite(iv.lo) else f"{iv.lo:.4f}"
        reason = (f"the 95 % lower end {lo} is {'at least' if decide(iv)[0] else 'not at least'} {SUPPORT_LOWER}; "
                  f"the point {theta:.4f} is {'below' if theta < FALSIFY_BELOW else 'at or above'} {FALSIFY_BELOW}")  # fmt: skip
    for side, gone in sorted(partial.items()):  # a side read on part of its cells
        reason += (f"; {side} is {' and '.join(sides[side])} alone, without {', '.join(gone)} "
                   f"(docs/15 section 4.5 item 35)")  # fmt: skip
    return reason


def h4_endpoint(
    rows: s41.Rows, sides: Mapping[str, Sequence[str]], *, partial: Mapping[str, Sequence[str]] | None = None,
    n_boot: int = N_BOOT, seed: int = SEED, block: int | None = None,
) -> dict[str, Any]:  # fmt: skip
    """H4 on the rows of the sides' cells (finite Lambda only; module docstring): the mean AUC, its interval from set
    B's draw (`h4_design`, windows in blocks of `block`, by default `s41.block_length`'s), p, the rule and the
    falsification, each pair beside. A pair with an empty side gives the mean not shown, inconclusive at p = 1; the
    live pairs are still drawn and reported beside, as s41 reports them, and with none live nothing is drawn."""
    cells = sorted({c for cs in sides.values() for c in cs})
    rows = rows.take(np.isin(rows.cell, cells) & np.isfinite(rows.lam))
    off = ~np.isin(rows.realization, SHARED) & ~np.isin(rows.cell, list(sides[N60]))
    if off.any():
        bad = sorted({f"{c} r{r}" for c, r in zip(rows.cell[off], rows.realization[off], strict=True)})
        raise ValueError(f"rows {bad} lie beyond realizations 1-10 outside N60: set B's draw takes 1-10 for every "
                         f"cell and only N60's 11-21 as their own stratum")  # fmt: skip
    idx = s41._sides(rows, sides)
    names = [f"{p}-{n}" for p, n in s41.PAIRS]
    live = [i for i, (p, n) in enumerate(s41.PAIRS) if idx[p].size and idx[n].size]
    missing = [name for i, name in enumerate(names) if i not in live]
    pairs = {name: {"label": LABEL, "decides": "nothing", "docs15": "docs/15 section 2.6 (R-P3-7's pairs)",
                    "auc": None, "ci95": None, "n_positive": int(idx[p].size), "n_negative": int(idx[n].size),
                    "positive_cells": list(sides[p]), "negative_cells": list(sides[n])}
             for (p, n), name in zip(s41.PAIRS, names, strict=True)}  # fmt: skip
    partial = dict(partial or {})
    out: dict[str, Any] = {"label": LABEL, "decides": DECIDES, "docs15": DOCS15, "missing": missing,
                           "partial": partial, "beside": {"label": LABEL, "decides": "nothing", "pairs": pairs}}  # fmt: skip
    not_shown = {"auc": None, "interval": None, "reason": _reason(None, None, missing, sides, partial)}
    if not live:
        return out | _triple(Component(COMPONENT, 1.0, False, False)) | not_shown | {"design": None}
    tau, length = s41.block_length(rows) if block is None else (None, block)
    lam = rows.lam
    aucs = [(s41._PairAUC(lam[idx[s41.PAIRS[i][0]]], lam[idx[s41.PAIRS[i][1]]]), idx[s41.PAIRS[i][0]],
             idx[s41.PAIRS[i][1]]) for i in live]  # fmt: skip
    whole = not missing

    def stat(w: IntArray) -> np.ndarray:
        wf = w.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):  # a side drawn at weight 0: NaN, so p = 1
            a = [f(wf[ip], wf[i_n]) for f, ip, i_n in aucs]
        return np.array([*a, float(np.mean(a))] if whole else a)

    design = h4_design(rows, length)
    est = stat(np.ones(lam.size, dtype=np.int64))
    reps = crossed_replicates(stat, design, n_boot, seed)
    reads = []  # each statistic's rows: a pair's two sides; the mean, every row
    for _, ip, i_n in aucs:
        reads.append(np.zeros(lam.size, dtype=bool))
        reads[-1][np.concatenate([ip, i_n])] = True
    if whole:
        reads.append(np.ones(lam.size, dtype=bool))
    k, without = k_with_data(design, np.ones(lam.size, dtype=bool))  # every row carries data: the design's, the mean's
    counts = [k_with_data(design, r) for r in reads]
    f_counts, f_mult = draw_factors(design, n_boot, seed)  # crossed_replicates's draws, as factors
    empties = [empty_of_factors(design, r, f_counts, f_mult) for r in reads]
    ivs = [interval(float(est[j]), reps[:, j], counts[j][0], BOUND_LEVEL, empties[j]) for j in range(est.size)]
    for j, i in enumerate(live):
        pairs[names[i]] |= {"auc": float(est[j]), "ci95": [ivs[j].lo, ivs[j].hi],
                            "interval": _record(ivs[j], counts[j][1])}  # fmt: skip
    labels = np.unique(rows.realization)
    record = {
        "label": LABEL,
        "rule": "docs/15 section 2.6 (bffd871) and section 4.5 item 8: realizations 1-10 drawn once for every cell "
        "holding them, N60's 11-21 as their own stratum, crossed with the window blocks as s41 crosses them",
        "realization": "r, the index every cell shares (each unit's ghosts keep its weight)",
        "strata": {
            "shared": [int(r) for r in labels if r in SHARED],
            "n60_only": [int(r) for r in labels if r not in SHARED],
        },
        "k": k,
        "block_windows": length,
        "tau_int_s": tau,
        "block_length_note": s41.BLOCK_NOTE,
        "n_boot": n_boot,
        "seed": seed,
        "rows": int(lam.size),
        "windows": int(np.unique(rows.window).size),
    }
    if not whole:  # the live pairs beside, drawn as the mean would be; H4 itself not shown
        return out | _triple(Component(COMPONENT, 1.0, False, False)) | not_shown | {"design": record}
    holds, falsified, p = decide(ivs[-1])
    theta = float(est[-1])
    return out | _triple(Component(COMPONENT, p, holds, falsified)) | {
        "auc": theta, "interval": _record(ivs[-1], without), "design": record,
        "reason": _reason(theta, ivs[-1], missing, sides, partial, without)}  # fmt: skip


def reading_vs_e5_cal(frozen: Frozen) -> dict[str, Any]:
    """Beside and deciding nothing: set B's H4 read against E5-cal's drop rule, for each outcome H4 can take
    (`_setb_frozen.h4_vs_e5_cal`); the scorer quotes the one at H4's outcome after Holm."""
    return {"label": LABEL, "decides": "nothing",
            "docs15": "docs/15 section 2.6 (H4 is tested on set B whatever E5-cal gives); the plan's D17",
            "lambda_dropped": frozen.lambda_dropped, "lambda_reason": frozen.lambda_reason, "e5_mean": frozen.e5_mean,
            "by_outcome": {o: h4_vs_e5_cal(frozen.lambda_dropped, o) for o in OUTCOMES}}  # fmt: skip


def h4(run: E4Run, frozen: Frozen, *, n_boot: int = N_BOOT) -> dict[str, Any]:
    """H4 on a loaded set B run (`review._setb_run.load_setb_run`; module docstring): s41's cells and windows, set B's
    draw, the outcome's three parts for review._setb_decide, and the reading against E5-cal beside."""
    scored, absent, unscored = s41.scored_cells(run)
    read = s41.UnitReader(run)
    parts = []
    for side, cells in scored.items():
        for c in cells:
            chans = s41._ghosts(run, c, s41._ref(side, c))
            for name in c.units:
                u = run.units[name]
                parts.append(read(u, False).rows(c.key, u.name, u.realization, chans))
    sides = {side: [c.key for c in cells] for side, cells in scored.items()}
    partial: dict[str, list[str]] = {}  # a side read on part of its cells
    for side, refs in s41.GROUPS.items():
        gone = [f"{r.block} {r.name}" for r in refs if not any(c.block == r.block and c.cell == r.name
                                                               for c in scored[side])]  # fmt: skip
        if scored[side] and gone:
            partial[side] = gone
    out = h4_endpoint(s41.Rows.concat(parts), sides, partial=partial, n_boot=n_boot, seed=SEED)
    return out | {"cells": sides, "cells_missing": absent, "not_scored": unscored,
                  "reading_vs_e5_cal": reading_vs_e5_cal(frozen)}  # fmt: skip
