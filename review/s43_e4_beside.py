"""s43, the outputs reported beside G4: pre-registered analysis code, committed before E4-cal's run.

`main()` reads E4-cal's run (review/_e4_run.py) and the configuration s40 chose for it (review/results/s40_e4_cal.json,
`selection.chosen`), and writes review/results/s43_e4_beside.json; the study is not in review/run_all.py. s43 decides
nothing and selects nothing: G4 is s40's. A run with a failed gate is written "not scored: <gates>".

- The K check (`k_check`) on noise-70 at the chosen W: T_W (51 vs the first 21 realizations) against s39's bar and F_W
  against s39's ACF tolerance; its reading labels the oracle outputs (K_LABELS).
- The oracle outputs (`oracle_outputs`) per class and cell, on G4's scope and the two controls: phi, phi / phi_pred,
  EIV slope, Jensen-corrected bias; the K = 11 outputs beside, and the 0.1 Hz coverage beside P5's forecast.
- TOST of c(0.95) - 0.95 at +-0.02, paired CRPS against each baseline, non-inferiority in noise against B6.
- Beside, deciding nothing: clean sharpness (H3.4), the causal variant, the mode B arm, H1b's baseline arm,
  KNOWN_BIASES.

Every interval is the crossed bootstrap (B = 2 000, seed 20261029), L = block_windows(tau, W). READINGS records the
reading taken where the rules leave a choice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gnssaudit.eval import oracle_cal, scores
from gnssaudit.eval.bootstrap import block_windows
from gnssaudit.eval.dependence import tau_int_s
from gnssaudit.eval.ghost_scoring import COVERAGE_LEVELS, GRID_S, WindowStats, grid_records, score_windows, window_of
from gnssaudit.eval.tost import tost_coverage
from gnssaudit.experiments import e4
from gnssaudit.io.schemas import EVENTS, build
from gnssaudit.paths import results_root
from gnssaudit.truth.oracle import k_convergence
from gnssaudit.uq.iw import IWConfig
from review import _common
from review import _e4_models as em
from review import _e4_run as er
from review import s37_iw_default_loop as s37
from review import s39_e4_k_check_null as s39
from review import s40_e4_cal as s40
from review._e4_models import _floats

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

STUDY = "s43_e4_beside"
REPO = Path(__file__).resolve().parents[1]
CODE_PATHS = ("review/_common.py", "review/_e4_models.py", "review/_e4_run.py", "review/s37_iw_default_loop.py",
              "review/s39_e4_k_check_null.py", "review/s40_e4_cal.py", "review/s43_e4_beside.py",
              "src/gnssaudit")  # fmt: skip
S40_JSON = "s40_e4_cal.json"  # in review/results: s40's output, of which s43 reads selection.chosen
LABEL = e4.LABEL  # on every result
DECIDES = "nothing: reported beside G4 (R-P3-4, R-P3-5); G4's verdict is s40's"
G4_REALIZATIONS = s40.G4_REALIZATIONS  # IW's sigma-hat and every model's scores
ORACLE_REALIZATIONS = range(1, 22)  # the oracle over all 21 realizations of each K = 21 cell
K11_REALIZATIONS = range(11, 22)  # beside: the oracle of G4's realizations 11-21 alone
CLEAN_REALIZATIONS = range(1, 6)  # phi's clean reference and clean sharpness: the clean twins of 1-5
MODE_B_REALIZATIONS = range(1, 6)  # the mode B arm, K = 5
K_SMALL, K_LARGE = s39.K_SMALL, s39.K_LARGE  # the K check: 21 nested in 51
BOOT_N, SEED = s40.BOOT_N, s40.SEED
NOMINAL = 0.95
I95 = COVERAGE_LEVELS.index(NOMINAL)
TOST_DELTA, TOST_LEVEL = 0.02, 0.90  # the 90 % crossed interval of c(0.95) - 0.95 inside +-0.02
H1B_BASELINES = ("B1", "B2", "B3", "B3c")  # H1b's C/N0-based models
H1B_DELTA, H1B_OVERCONFIDENT = 0.03, 0.90  # H1b: noise TOST at +-0.03; structured c(0.95) < 0.90
SHARPNESS_MAX = 1.5  # H3.4: mean sigma-hat_IW over mean sigma_B3 on the clean twins, against 1.5
P5_COVERAGE_0P1 = 0.836  # P5's forecast of IW's c(0.95) on the 0.1 Hz cell
P5_FORECAST_WINDOW_S = 2.0  # the W that forecast is made at
FORM = "conditional"  # oracle_moments' tag: the cell's jammer design fixed, its draws per realization

# the K check's labels, the exact strings (tests/unit/test_p3_rules.py K_LABELS)
K_LABELS = {
    "fail": "K unverified: T_W above its bar",
    "acf": "K unverified: not interpretable as a test (ACF outside s39's validated range)",
    "slow": "K unverified: not covered by the K check (the slow class lies outside s39's validated ACF range)",
}
K11_LABEL = "K = 11, not covered by the K check"
NOT_COMPUTED = "K check not computed"
MODE_B_LABEL = "exploratory: the mode B arm is reported beside the main result and decides nothing (R-P3-1)"
SLOW_FAMILIES = ("slow_cw_0p1", "slow_cw_2", "slow_envelope")  # the slow class's cells, the 0.1 Hz control among them
WHITE_KINDS = ("noise", "swept_cw", "chirp", "slow_noise")  # phi_pred white (the envelope is slow_noise)
MODE_B_FAMILIES = ("noise", "cw", "swept_cw")
ORACLE_BLOCK = "oracle"  # the K = 51 subset: block oracle's noise-70 cell holds realizations 22-51
NOISE70_SELECTOR = {"family": "noise", "level": 70.0, "mode": "A", "layout": "data"}  # the K check's cell, both blocks

KNOWN_BIASES = {
    "label": LABEL,
    "source": "docs/12 section 1.3, R-P3-4: 'Two known biases of IW, stated and not corrected before the data', and "
              "fix round 2's 'beta at E5's corner'",
    "costas_second_order": {
        "corrected": False,
        "statement": "The Costas discriminator's second-order term (task 3): the noise term reads Var(e) / (1 + "
                     "sigma^2), about 1.6 % low at 45 dB-Hz and predicted about 10 % low at noise-70 (white Gaussian "
                     "noise, to second order; probably optimistic by a couple of points). It is anti-conservative. The "
                     "(1 + Var_W(m~)) correction stays Proposed: it is not verified for coloured or periodic "
                     "interference.",
    },
    "beta_p2_prime": {
        "corrected": False,
        "statement": "The block-average term beta of P2', which the production witness cannot remove (docs/14 section "
                     "5.1). For the phase processes E4 and E5 inject, drawn on a 1 kHz grid and interpolated, "
                     "beta / Var(e_dyn) depends on the code-epoch offset tau: -2.75 to +0.93 % for p = 2 and -0.61 to "
                     "+0.28 % for p = 2.5, with no fixed sign, at f_c = 0.01 Hz; for p = 3 (E5's oscillator) it spans "
                     "-0.07 to +0.13 % (task 2, tests/property/test_proofs_p3.py::"
                     "test_block_average_term_on_grid_processes_depends_on_tau; docs/14 section 5.1). At f_c = 1 Hz "
                     "(E5's corner) task 2's test computes p = 2 only, at two code-epoch offsets: -2.85 % at tau = 0 "
                     "and +0.95 % at tau = 0.5. The 1 Hz values for p = 2.5 (E5's screens) and p = 3 (its oscillator) "
                     "are not computed.",
    },
}  # fmt: skip

READINGS = {
    "k_units": "The 51 are block main's noise-70 cell (mode A, data layout), realizations 1-21, and block oracle's, "
               "22-51, their scored ghosts' own-track truth at the 20 ms grid records from onset + 2 s, in "
               "realization order; the first 21 are main's.",
    "k_not_computed": "A K check that cannot be computed (no oracle block, a realization missing, a cell's truth lost "
                      "under R-P3-2, no complete grid point) reads 'not computed', with its reason, and every cell's "
                      "oracle outputs, noise-70's included, carry 'K unverified: K check not computed (<reason>)' "
                      "(k_not_computed_label, in K_LABELS' form; no K_LABELS string describes it; fix round 1). "
                      "Alternative: read it as a fail, K_LABELS['fail'] on every cell but noise-70.",
    "k_time_base": "s39's e4_error_matrix fixes its grid at E2-v3's 57 s (onset + 2 s); s43 hands it the truth with "
                   "t_rx_s moved by 57 s - t0, a whole number of grid steps, and n_epochs from t0 to the last grid "
                   "point. On E4-cal t0 is 57 s, nothing is moved, and n_epochs is 3148 (s39's assumption 2).",
    "slow_labels": "On a fail the slow class's cells carry their fixed label and, after it, the fail's (they are "
                   "among 'every other cell'). Alternative: the fixed label alone.",
    "noise70_on_a_fail": "On a fail, noise-70's oracle is ghost_oracle of the 51 (every valid grid point from onset + "
                         "2 s), with IW's sigma-hat still on 11-21 and the clean reference unchanged; its K = 11 "
                         "outputs beside are unchanged.",
    "scope": "The oracle outputs, TOST and CRPS are computed on G4's assessed classes at the chosen configuration on "
             "11-21, each on its passing cells (s40.assess), and on the two controls on their truth-kept cells, as "
             "s40 scores them. Alternative: every truth-kept cell. H1b is not: its arm is on every truth-kept cell "
             "(READINGS['h1b']).",
    "epochs": "Every model's scores, and IW's sigma-hat^2 and nu per window, on G4's epochs (s40.class_score: the "
              "records common to the models present); the scoring windows are IW's (W wide), so a row's scale2 is "
              "its window's sigma-hat^2 and a window with no common epoch drops out. Alternative: IW's own valid "
              "epochs (they differ only in such windows).",
    "clean_reference": "sigma-hat^2_clean of a row is the mean of IW's finite sigma-hat^2 at the same ghost and "
                       "window index over the layout's clean twins 1-5 (window-matched, IW at the chosen "
                       "configuration); sigma^2_oracle,clean is their own ghost_oracle (K = 5) on the same windows.",
    "phi_pooled": "phi / phi_pred per class (and cell) = sum(sigma-hat^2 - sigma-hat^2_clean) / sum(phi_pred x "
                  "(sigma^2_oracle - sigma^2_oracle,clean)), phi_pred per (cell, ghost); the per (cell, ghost) "
                  "values (eval.oracle_cal.phi_ratio) are beside. Alternative: the mean of the per-ghost ratios.",
    "phi_interval": "phi / phi_pred's crossed interval resamples IW's rows with the oracle and the clean reference "
                    "held fixed: their own sampling error is not propagated (a stated limitation, on the record). L "
                    "from the per-epoch numerator, sigma-hat^2 - sigma-hat^2_clean broadcast to the window's G4 "
                    "epochs: the broadcast is constant over each window, so its tau_int is about W (W exactly for "
                    "independent window values) and L = block_windows(tau, W) about 3 by construction, a property of "
                    "the broadcast rather than a measured dependence (below 3 only if neighbouring windows' values are "
                    "anti-correlated); L = 1 beside (the statistic is per window).",
    "eiv_and_bias": "The EIV slope and the Jensen-corrected bias are point values (the rules give them no interval); "
                    "a slope whose regressor variance does not exceed its known noise is not finite (None).",
    "tost": "c(0.95) - 0.95's 90 % crossed percentile interval (5th and 95th percentiles of the replicates of the "
            "ratio of sums) strictly inside (-0.02, 0.02); eval.tost.tost_coverage with the replicates' SD beside.",
    "intervals_own_l": "Each interval takes L from its own statistic's per-epoch series (R-P3-6 and the coordinator's "
                       "note): the 0.95 covered indicator for c(0.95), the CRPS or log-score difference for a paired "
                       "comparison, the numerator of phi; seed 20261029; one replicate matrix per (rows, L).",
    "causal": "The causal variant is assessed again at its own configuration (s40.assess on 11-21) and scored on its "
              "passing cells; beside it (on_g4_cells), the same configuration scored on G4's passing cells (the "
              "non-causal assessment), like-for-like with G4's comparisons, with both verdicts. In both, B5 reads the "
              "causal witness's windows, as B5 is 'on IW's own windows'. Neither decides anything.",
    "mode_b": "The mode B arm is every mode B cell of noise, CW and swept CW in the run (R-P3-1: noise and swept CW at "
              "70 dB-Hz, the CW at 60 after D-51), realizations 1-5, scored where its truth is kept; the 5 % "
              "assumption share is reported, not applied (the arm decides nothing). The mode A counterpart is block "
              "main's cell of the same family, level and layout on the same realizations (the same jammer draws). "
              "Alternative: apply the 5 % rule.",
    "h1b": "H1b's arm (fix round 1, the controller's ruling of 9 Nov 2026 under D-52): B1, B2, B3 (docs/2 section "
           "5.2's C/N0-based models) and B3c (its review note's noise-arm proposal); B5 reads the discriminator, not "
           "C/N0. H1b is defined per class with no condition on IW, so the arm scores every truth-kept mode A cell "
           "of each class and of both controls (s40.class_cells; the chirp included) on 11-21 with those baselines "
           "alone, on the epochs common to the ones with a valid prediction (s40.class_score), whole windows of the "
           "chosen W from onset + 2 s (W sets the rows the bootstrap resamples, and the span: a partial last window's "
           "epochs are left out). Noise: calibrated "
           "when c(0.95)'s 90 % crossed interval lies strictly inside 0.95 +- 0.03. Structured classes and "
           "controls: overconfident when c(0.95) < 0.90 (the point, as docs/2 writes it), the upper end of the 95 % "
           "interval below 0.90 beside. Beside (g4_scope, labelled): the same baselines on G4's scope, the passing "
           "cells of G4's assessed classes on the epochs common to every model. H1b is decided on the held-out "
           "split (docs/10 section 2.5, Success), not here.",
    "clean_sharpness": "IW and B3 scored together on the clean twins of realizations 1-5 of both layouts, both "
                       "ghosts, whole windows from onset + 2 s; the ratio of their mean scales on the common epochs, "
                       "per layout beside; a point value.",
}  # fmt: skip

RULES = {
    "source": "docs/12 section 1.3: R-P3-4 ('Reported beside, made exact', fix rounds 2 and 4), R-P3-5 (reframed, "
              "the ACF tolerance, the ruling of 6 Nov 2026, fix round 4's labels), R-P3-6; docs/10 section 2.5 and "
              "docs/2 section 5.2 for H1b; reference forms tests/unit/test_p3_rules.py",
    "g4_realizations": list(G4_REALIZATIONS), "oracle_realizations": list(ORACLE_REALIZATIONS),
    "k11_realizations": list(K11_REALIZATIONS), "clean_realizations": list(CLEAN_REALIZATIONS),
    "mode_b_realizations": list(MODE_B_REALIZATIONS), "k_small": K_SMALL, "k_large": K_LARGE, "n_boot": BOOT_N,
    "seed": SEED, "tost_delta": TOST_DELTA, "tost_level": TOST_LEVEL, "ni_margin_nats": s40.NI_MARGIN,
    "h1b_baselines": list(H1B_BASELINES), "h1b_delta": H1B_DELTA, "h1b_overconfident_below": H1B_OVERCONFIDENT,
    "sharpness_max": SHARPNESS_MAX, "p5_coverage_0p1": P5_COVERAGE_0P1, "k_labels": K_LABELS, "k11_label": K11_LABEL,
    "slow_families": list(SLOW_FAMILIES), "white_kinds": list(WHITE_KINDS), "readings": READINGS,
}  # fmt: skip


def _f(x: Any) -> float | None:
    """A number for the record: None where it is missing or not finite."""
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _labelled(model: str, rec: dict[str, Any]) -> dict[str, Any]:
    """A comparison record against a model, with its label in s40's form (s40.compare: B6's "idealised")."""
    return {**rec, "label": s40.MODEL_LABELS[model]} if model in s40.MODEL_LABELS else rec


# ------------------------------------------------------------------------------------------------ the selectors
def is_noise70(u: er.E4Unit | e4.Unit) -> bool:
    """A unit of the K check's noise-70 cell, in either block (READINGS["k_units"]); a run's unit or a planned one."""
    return all(getattr(u, k) == v for k, v in NOISE70_SELECTOR.items())


def is_mode_b(u: er.E4Unit | e4.Unit) -> bool:
    """A unit of the mode B arm (READINGS["mode_b"])."""
    return u.mode == "B" and u.family in MODE_B_FAMILIES


def is_mode_a_counterpart(u: er.E4Unit | e4.Unit, b: er.E4Unit | e4.Unit) -> bool:
    """u is of the mode A counterpart of mode B unit b's cell: block main's cell of the same family, level and layout."""
    return u.mode == "A" and u.block == "main" and (u.family, u.level, u.layout) == (b.family, b.level, b.layout)


# ------------------------------------------------------------------------------------------------ truth and oracles
@cache
def _no_slips() -> pa.Table:
    return build(EVENTS, {c: [] for c in EVENTS.names}, 0)


def oracle_of(truths: Sequence[pa.Table]) -> pa.Table:
    """eval.oracle_cal.ghost_oracle of the realizations' ghost truth (no slip events: no model has a slip
    probability)."""
    return oracle_cal.ghost_oracle(truths, [_no_slips()] * len(truths), config_id=STUDY, form=FORM)


def unit_truths(
    run: er.E4Run, units: Sequence[er.E4Unit], ghosts: Sequence[int]
) -> tuple[list[pa.Table], list[int]]:  # fmt: skip
    """Per unit (in order) the ghosts' own-track truth at their 20 ms grid records from onset + 2 s (grid time; the
    records ghost_oracle keeps), joined; a unit with no truth on any of the ghosts is left out. With the realizations
    kept."""
    out, used = [], []
    for u in units:
        parts = []
        for g in ghosts:
            if f"ghost_truth_ch{g}.parquet" not in u.files:
                continue
            tr = run.truth(u, g)
            t = _floats(tr, "t_rx_s")
            keep = grid_records(t) & (window_of(np.rint(t / GRID_S) * GRID_S, u.first_target_s, 1.0) >= 0)
            parts.append(tr.filter(pa.array(keep)))
        if parts:
            out.append(pa.concat_tables(parts))
            used.append(u.realization)
    return out, used


def _keys(table: pa.Table) -> list[tuple[str, int, str, float]]:
    return list(zip(*(table.column(c).to_pylist() for c in ("sys", "prn", "signal", "t_rx_s")), strict=True))


# ------------------------------------------------------------------------------------------------ the K check
def k_check_reading(t_w: float, bar: float, f_w: float, f_max: float) -> tuple[str, str]:
    """The K check's reading at the chosen W (reference form in tests/unit/test_p3_rules.py): T_W at or below the bar
    passes, whatever F_W; above it the check fails, labelled K_LABELS["acf"] when F_W is above s39's tolerance and
    K_LABELS["fail"] otherwise."""
    if not all(math.isfinite(x) for x in (t_w, bar, f_w, f_max)):
        raise ValueError("T_W, its bar, F_W and the tolerance must be finite")
    if t_w <= bar:
        return "pass", ""
    return "fail", K_LABELS["acf" if f_w > f_max else "fail"]


def s39_bars(s39_result: Mapping[str, Any], window_s: float) -> dict[str, float]:
    """s39's JSON values at W: bars.T_W["<W>"].value (and its bootstrap SE), acf_tolerance.f_max["<W>"] and the
    per-row diagnostic's bars.per_row.value. KeyError for a W s39 has no bar for."""
    key = f"{window_s:g}"
    bar = s39_result["bars"]["T_W"][key]
    return {"bar": float(bar["value"]), "bar_se": float(bar["bootstrap_se"]),
            "f_max": float(s39_result["acf_tolerance"]["f_max"][key]),
            "per_row_bar": float(s39_result["bars"]["per_row"]["value"])}  # fmt: skip


def _moved(table: pa.Table, shift_s: float) -> pa.Table:
    i = table.schema.get_field_index("t_rx_s")
    return table.set_column(i, "t_rx_s", pa.array(_floats(table, "t_rx_s") + shift_s, pa.float64()))


def k_statistics(
    truths: Sequence[pa.Table],
    ghost_prns: Sequence[int],
    *,
    t0_s: float,
    onset_s: float,
    window_s: float,
    k_small: int,
) -> tuple[dict[str, Any], pa.Table]:
    """The K check's measurement on the K realizations' ghost truth (realization order, the first k_small nested).

    T_W is the median over the distinct (ghost, window) keys of |sigma-bar^2_K / sigma-bar^2_k_small - 1|: ghost_oracle
    of all K and of the first k_small on the grid points from t0 where all K hold valid truth, window_oracle on every
    score_windows row. Beside it: the per-row statistic (k_convergence), F_W, its jackknife SE and lags 1-5 from s39's
    error matrix, kappa-hat and the counts. Also returns the K realizations' oracle over every valid grid point from t0
    (noise-70's on a fail)."""
    k = len(truths)
    if not 3 < k_small < k:
        raise ValueError(f"nested {k_small} in {k} realizations: need 3 < k_small < K")
    large = oracle_of(truths)
    small = oracle_of(truths[:k_small])
    complete = (large.column("n_valid").to_numpy() == k) & (window_of(_floats(large, "t_rx_s"), t0_s, window_s) >= 0)
    keys = {key for key, c in zip(_keys(large), complete.tolist(), strict=True) if c}
    large_c = large.filter(pa.array(complete))
    small_c = small.filter(pa.array([key in keys for key in _keys(small)]))
    out: dict[str, Any] = {"realizations": k, "k_small": k_small, "window_s": window_s,
                           "complete_grid_points": int(large_c.num_rows)}  # fmt: skip
    # T_W: window_oracle of both on score_windows' rows (every row; one value per distinct key)
    ws = WindowStats.concat([score_windows(s39.prediction_table(tr), tr, onset_s=onset_s, settle_s=t0_s - onset_s,
                                           window_s=window_s, realization=r) for r, tr in enumerate(truths)])  # fmt: skip
    a, b = oracle_cal.window_oracle(large_c, ws), oracle_cal.window_oracle(small_c, ws)
    key_of = list(zip(ws.sys.tolist(), ws.prn.tolist(), ws.signal.tolist(), ws.window.tolist(), strict=True))
    first: dict[tuple[Any, ...], int] = {}
    for i, key in enumerate(key_of):
        first.setdefault(key, i)
    idx = np.array([first[key] for key in key_of])
    if not (np.array_equal(a, a[idx], equal_nan=True) and np.array_equal(b, b[idx], equal_nan=True)):
        raise RuntimeError("window_oracle gave one (ghost, window) key two values")
    sel = np.array(sorted(first.values()))
    va, vb = a[sel], b[sel]
    with np.errstate(invalid="ignore"):
        fin = np.isfinite(va) & np.isfinite(vb) & (vb > 0)
    out["t_w"] = float(np.median(np.abs(va[fin] / vb[fin] - 1.0))) if fin.any() else float("nan")
    out["keys"] = int(fin.sum())
    out["keys_without_complete_point"] = int((~fin).sum())
    out["per_row"] = dict(k_convergence(small_c, large_c)) if large_c.num_rows else None
    # F_W: s39's measurement on its error matrix, the truth moved onto s39's time base
    shift = s39.SCORE_FROM_S - t0_s
    if abs(shift / GRID_S - round(shift / GRID_S)) > 1e-6:
        raise ValueError(f"t0 {t0_s} s is not on the 20 ms grid")
    moved = list(truths) if shift == 0 else [_moved(t, shift) for t in truths]
    n_epochs = int(np.rint(_floats(large, "t_rx_s").max() / GRID_S)) - round(t0_s / GRID_S) + 1
    x, prns = s39.e4_error_matrix(moved, ghost_prns, n_epochs=n_epochs)
    full = np.all(np.isfinite(x), axis=0)
    out.update(n_epochs=n_epochs, ghost_prns=prns)
    if int(full.sum()) != large_c.num_rows:
        raise RuntimeError(f"the error matrix has {int(full.sum())} complete grid points, the oracle "
                           f"{large_c.num_rows}")  # fmt: skip
    if full.any():
        acf = s39.e4_acf(x)
        if acf["complete_points"] != large_c.num_rows:
            raise RuntimeError("e4_acf's complete points are not the oracle's")
        wk = f"{window_s:g}"
        out.update(f_w=acf["f_w"][wk], f_w_se=acf["f_w_se"][wk], f_w_raw=acf["f_w_raw"][wk],
                   noise_floor=acf["noise_floor"][wk], f_w_by_w=acf["f_w"], f_w_se_by_w=acf["f_w_se"],
                   acf_lags_1_5=acf["acf"][:5], acf_se_1_5=acf["acf_se"][:5],
                   kappa_hat=s39.kurtosis_hat(x[:, full]))  # fmt: skip
    else:
        out.update(f_w=float("nan"), f_w_se=None, acf_lags_1_5=None, acf_se_1_5=None, kappa_hat=None)
    return out, large


@dataclass(frozen=True, eq=False)
class KCheck:
    """The K check's record, the main noise-70 cell's key (None without one) and, when computed, the 51's oracle
    (every valid grid point from onset + 2 s) with its realizations: noise-70's oracle on a fail."""

    record: Mapping[str, Any]
    noise70: str | None
    large: pa.Table | None
    large_realizations: tuple[int, ...] = ()


def _noise70(run: er.E4Run, block: str = "main") -> list[er.E4Unit]:
    return [u for u in run.select(block=block) if is_noise70(u)]


def k_units(run: er.E4Run, *, k_small: int = K_SMALL, k_large: int = K_LARGE) -> list[er.E4Unit] | str:
    """The K = 51 subset in realization order (READINGS["k_units"]), or why it cannot be formed."""
    main = _noise70(run)
    extra = _noise70(run, ORACLE_BLOCK)
    if not main:
        return "no noise-70 cell in block main"
    lost = sorted({u.cell_key for u in main + extra if u.cell_key and not run.cells[u.cell_key].truth_kept})
    if lost:
        return f"truth lost (R-P3-2) in {lost}"
    by_r: dict[int, er.E4Unit] = {}
    for u in main + extra:
        if u.realization in by_r:
            raise er.RunRefused(f"realization {u.realization} of noise-70 twice ({by_r[u.realization].name}, {u.name})")
        by_r[u.realization] = u
    if sorted(by_r) != list(range(1, k_large + 1)):
        return (f"the K = {k_large} subset needs realizations 1-{k_large} of noise-70; the run has "
                f"{sorted(by_r)} (main {sorted(u.realization for u in main)}, oracle "
                f"{sorted(u.realization for u in extra)})")  # fmt: skip
    if any(by_r[r].block != "main" for r in range(1, k_small + 1)):
        return f"realizations 1-{k_small} must be the main cell's own"
    return [by_r[r] for r in range(1, k_large + 1)]


def k_check(
    run: er.E4Run, window_s: float, s39_result: Mapping[str, Any], *, k_small: int = K_SMALL, k_large: int = K_LARGE
) -> KCheck:
    """The K check on the run at the chosen W: the 51 (`k_units`), their statistics (`k_statistics`) against s39's
    bars, and the reading."""
    bars = s39_bars(s39_result, window_s)
    main = _noise70(run)
    key = main[0].cell_key if main else None
    rec: dict[str, Any] = {"label": LABEL, "decides": "the labels of the oracle outputs only; G4's verdict does not "
                                                      "read the oracle (R-P3-5)",
                           "window_s": window_s, "bar_key": f'bars.T_W["{window_s:g}"].value', "bar": bars["bar"],
                           "bar_se": bars["bar_se"], "f_max_key": f'acf_tolerance.f_max["{window_s:g}"]',
                           "f_max": bars["f_max"], "k_small": k_small, "k_large": k_large}  # fmt: skip

    def not_computed(reason: str) -> KCheck:
        return KCheck({**rec, "computed": False, "reading": "not computed", "k_label": k_not_computed_label(reason),
                       "reason": reason}, key, None)  # fmt: skip

    units = k_units(run, k_small=k_small, k_large=k_large)
    if isinstance(units, str):
        return not_computed(units)
    u0 = units[0]
    if any((u.first_target_s, u.onset_s) != (u0.first_target_s, u0.onset_s) for u in units):
        raise er.RunRefused("the K = 51 subset's units do not share onset and onset + 2 s")
    ghosts = run.cells[str(u0.cell_key)].scored_ghost_ch
    prns = [u0.channels[g].prn for g in ghosts]
    truths, used = unit_truths(run, units, ghosts)
    if used != list(range(1, k_large + 1)):
        return not_computed(f"realizations {sorted(set(range(1, k_large + 1)) - set(used))} hold no ghost truth")
    held = sorted({int(p) for t in truths for p in t.column("prn").to_pylist()})
    if held != sorted(prns):
        return not_computed(f"the truth holds ghosts {held}, not the scored {sorted(prns)}")
    stats, large = k_statistics(truths, prns, t0_s=u0.first_target_s, onset_s=u0.onset_s, window_s=window_s,
                                k_small=k_small)  # fmt: skip
    rec.update({k: v for k, v in stats.items() if k != "per_row"}, units=[u.name for u in units],
               per_row={**(stats["per_row"] or {}), "bar": bars["per_row_bar"]})  # fmt: skip
    if not (math.isfinite(stats["t_w"]) and math.isfinite(stats["f_w"])):
        return not_computed("no complete grid point or (ghost, window) key")
    reading, label = k_check_reading(stats["t_w"], bars["bar"], stats["f_w"], bars["f_max"])
    rec.update(computed=True, reading=reading, k_label=label)
    return KCheck(rec, key, large, tuple(used))


def k_not_computed_label(reason: str) -> str:
    """The label of a K check that could not be computed (READINGS["k_not_computed"]), in K_LABELS' form."""
    return f"K unverified: {NOT_COMPUTED} ({reason})"


def oracle_labels(family: str | None, *, noise70: bool, k_record: Mapping[str, Any]) -> list[str]:
    """A cell's labels on its oracle outputs (READINGS["slow_labels"], ["k_not_computed"]): on a fail every cell's but
    noise-70's, on a check not computed every cell's, after the slow class's fixed label."""
    out = [K_LABELS["slow"]] if family in SLOW_FAMILIES else []
    reading = k_record.get("reading")
    if (reading == "fail" and not noise70) or reading == "not computed":
        out.append(str(k_record["k_label"]))
    return out


# ------------------------------------------------------------------------------------------------ G4's scores
@dataclass(frozen=True, eq=False)
class Arm:
    """A class, control or arm scored as G4 scores IW (s40.class_score), with what s43 reads beside it: each row's cell,
    and per present model the per-epoch log score, CRPS and 0.95 covered indicator on the common epochs, each epoch's
    (unit, ghost) channel (ClassScore.channel) and its row in the stats."""

    name: str
    cfg: IWConfig
    cs: s40.ClassScore
    cell_of_row: NDArray[np.str_]
    epochs: Mapping[str, Mapping[str, FloatArray]]
    channel: IntArray
    row: IntArray

    @property
    def stats(self) -> WindowStats | None:
        return self.cs.stats

    def series(self, model: str, quantity: str) -> FloatArray:
        return self.epochs[model][quantity]


def score_arm(
    run: er.E4Run,
    name: str,
    cfg: IWConfig,
    cells: Sequence[str],
    *,
    realizations: Collection[int],
    c_i: float,
    windows: Mapping[str, s40.UnitWindows] | None = None,
    models: Sequence[str] = em.MODELS,
    progress: Callable[[str], None] | None = None,
) -> Arm:
    """The cells' units on the realizations scored as s40.score_class scores them (each unit's whole windows of the
    configuration's W from onset + 2 s; every model, or `models` alone, IW's windows computed only for IW or B5), with
    the per-epoch series s43's intervals read."""
    items: list[tuple[em.UnitInputs, Mapping[str, pa.Table]]] = []
    item_cells: list[str] = []
    for key in cells:
        for u in s40._units(run, run.cells[key], realizations):
            t = time.perf_counter()
            inputs = em.unit_inputs(run, u, span=(cfg.window_s, len(em.targets(u, cfg.window_s))))
            if not inputs.ghosts:
                continue  # no scored ghost kept: counted as flagged by the assessment
            w = None
            if {"IW", "B5"} & set(models):
                w = windows[u.name].windows if windows is not None and u.name in windows else em.iw_windows(inputs, cfg)
            preds = em.predict(inputs, windows=w, c_i=c_i, models=models)
            items.append((replace(inputs, tables={}, series={}, full_truth={}), preds))
            item_cells.append(key)
            if progress:
                progress(f"s43 {name} {em.config_key(cfg)} {u.name}: {time.perf_counter() - t:.1f} s")
    cs = s40.class_score(name, cfg, list(cells), items)
    present = cs.stats.models if cs.stats is not None else ()
    ep: dict[str, dict[str, list[FloatArray]]] = {m: {"ls": [], "crps": [], "cov": []} for m in present}
    cell_rows: list[NDArray[np.str_]] = []
    parts: list[WindowStats] = []
    chan: list[IntArray] = []
    rows: list[IntArray] = []
    offset = 0
    for (inp, p), key in zip(items if present else [], item_cells, strict=False):
        sc = em.score(inp, {m: p[m] for m in present}, window_s=cfg.window_s)
        st = sc.stats
        parts.append(st)
        cell_rows.append(np.full(st.rows, key))
        local = {(int(pr), int(j)): i for i, (pr, j) in enumerate(zip(st.prn.tolist(), st.window.tolist(),
                                                                      strict=True))}  # fmt: skip
        for g in inp.ghosts:
            sel = sc.ok & (inp.channel == g)
            if not sel.any():
                continue
            prn = inp.prn_of[g]
            rows.append(offset + np.array([local[(prn, int(j))] for j in window_of(inp.t[sel], inp.t0_s,
                                                                                    cfg.window_s)]))  # fmt: skip
            e = inp.e_cyc[sel]
            sn = {m: (_floats(p[m], "scale_cyc")[sel], _floats(p[m], "nu")[sel]) for m in present}
            dc = np.logical_and.reduce([scores.crps_defined(nu) for _, nu in sn.values()])  # em.CRPS_RULE
            for m in present:
                s, nu = sn[m]
                ep[m]["ls"].append(sc.ls[m][sel])
                x = np.full(e.size, np.nan)
                x[dc] = scores.crps(e[dc], s[dc], nu[dc])
                ep[m]["crps"].append(x)
                ep[m]["cov"].append((np.abs(e) <= scores.two_sided_quantile(NOMINAL, nu) * s).astype(np.float64))
            chan.append(np.full(int(sel.sum()), len(chan), dtype=np.int64))
        offset += st.rows
    channel = np.concatenate(chan) if chan else np.zeros(0, dtype=np.int64)
    epochs = {m: {q: np.concatenate(v) if v else np.zeros(0) for q, v in d.items()} for m, d in ep.items()}
    if cs.stats is not None:  # the decomposition is s40's scoring, row for row and epoch for epoch
        joined = em.stack(parts)
        same = np.array_equal(joined.n, cs.stats.n) and np.array_equal(joined.sum_log_score, cs.stats.sum_log_score)
        same &= np.array_equal(channel, cs.channel) and all(np.array_equal(epochs[m]["ls"], cs.ls[m]) for m in present)
        n_crps = int(cs.stats.n_crps.sum())
        same &= np.array_equal(joined.n_crps, cs.stats.n_crps)
        same &= all(int(np.isfinite(epochs[m]["crps"]).sum()) == n_crps for m in present)
        if not same:
            raise RuntimeError(f"{name}: s43's per-unit scoring is not s40.class_score's")
    return Arm(name=name, cfg=cfg, cs=cs, cell_of_row=np.concatenate(cell_rows) if cell_rows else np.zeros(0, str),
               epochs=epochs, channel=channel, row=np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64))  # fmt: skip


@dataclass(frozen=True, eq=False)
class G4Arms:
    """G4's assessment at a configuration on its realizations, the assessed classes scored on their passing cells and
    the controls on their truth-kept cells (s40.g4's scope), the controls the run lacks, and IW's windows per unit."""

    assessment: Mapping[str, Mapping[str, Any]]
    classes: Mapping[str, Arm]
    controls: Mapping[str, Arm]
    absent: Mapping[str, str] = field(default_factory=dict)
    windows: Mapping[str, s40.UnitWindows] = field(default_factory=dict)


def g4_arms(
    run: er.E4Run,
    cfg: IWConfig,
    *,
    realizations: Collection[int],
    c_i: float,
    controls: bool = True,
    progress: Callable[[str], None] | None = None,
) -> G4Arms:
    cache: dict[str, s40.UnitWindows] = {}

    def windows_of(u: er.E4Unit) -> s40.UnitWindows:
        if u.name not in cache:
            cache[u.name] = s40.unit_windows_at(run, u, cfg)
        return cache[u.name]

    assessment = {n: s40.assess(run, n, cfg, realizations, windows_of) for n in s40.CLASSES}
    classes = {n: score_arm(run, n, cfg, assessment[n]["passing"], realizations=realizations, c_i=c_i, windows=cache,
                            progress=progress) for n in s40.CLASSES if assessment[n]["assessed"]}  # fmt: skip
    ctrl: dict[str, Arm] = {}
    absent: dict[str, str] = {}
    for n in s40.CONTROL_FAMILIES if controls else ():
        cells = s40.class_cells(run, n)
        kept = [c.key for c in cells if c.truth_kept]
        if not cells:
            absent[n] = "no cell in the run"
        elif not kept:
            absent[n] = "truth lost in every cell (R-P3-2)"
        else:
            ctrl[n] = score_arm(run, n, cfg, kept, realizations=realizations, c_i=c_i, windows=cache,
                                progress=progress)  # fmt: skip
    return G4Arms(assessment, classes, ctrl, absent, cache)


# ------------------------------------------------------------------------------------------------ intervals
class Boot:
    """The crossed bootstrap of one set of rows: one replicate weight matrix per block length, seed 20261029, so every
    statistic on the same rows and L is paired."""

    def __init__(self, stats: WindowStats, n_boot: int = BOOT_N, seed: int = SEED) -> None:
        self.stats, self.n_boot, self.seed = stats, n_boot, seed
        self._w: dict[int, FloatArray] = {}

    def weights(self, length: int) -> FloatArray:
        if length not in self._w:
            self._w[length] = em.replicate_weights(self.stats.design(length), self.n_boot, self.seed).astype(np.float64)
        return self._w[length]


def median_tau(series: FloatArray, channel: IntArray) -> float:
    """The median over the channels of tau_int_s (20 ms grid) of a per-epoch series, each channel in time order."""
    return float(np.median([tau_int_s(series[channel == k], GRID_S) for k in np.unique(channel)]))


def interval(
    boot: Boot,
    num: FloatArray,
    den: FloatArray,
    series: FloatArray,
    channel: IntArray,
    probs: tuple[float, float],
    *,
    block: int | None = None,
) -> dict[str, Any]:
    """The crossed percentile interval of sum(num) / sum(den) over the rows (READINGS["intervals_own_l"]): L from the
    statistic's own per-epoch series, or `block` when given."""
    meta = {"n_boot": boot.n_boot, "seed": boot.seed}
    if block is None and not channel.size:
        return {"tau_int_s": None, "block_windows": None, "q": [None, None], "se": None, **meta}
    tau = median_tau(series, channel) if block is None else None
    length = block_windows(tau, boot.stats.window_s) if tau is not None else int(block or 1)
    w = boot.weights(length)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (w @ num) / (w @ den)
    fin = np.isfinite(reps)
    q = [float(v) for v in np.quantile(reps[fin], probs)] if fin.any() else [None, None]
    se = float(reps[fin].std(ddof=1)) if fin.sum() > 1 else None
    return {"tau_int_s": tau, "block_windows": length, "q": q, "se": se,
            "replicates_nonfinite": int((~fin).sum()), **meta}  # fmt: skip


def _iv(iv: Mapping[str, Any]) -> dict[str, Any]:
    return {k: iv[k] for k in ("tau_int_s", "block_windows", "se", "replicates_nonfinite", "n_boot", "seed") if k in iv}


def comparisons(arm: Arm, boot: Boot | None, quantity: str) -> dict[str, dict[str, Any]]:
    """Per baseline, the pooled mean of quantity(IW) - quantity(Bk) on G4's epochs ("log_score" or "crps") and its 95 %
    crossed interval, L from the per-epoch difference; a missing model fails the comparison. The CRPS's are the epochs
    where every model's CRPS is defined, with the count left out (em.CRPS_RULE)."""
    st, cs = arm.stats, arm.cs
    key = {"log_score": "ls", "crps": "crps"}[quantity]
    out: dict[str, dict[str, Any]] = {}
    for b in s40.BASELINES:
        gone = [m for m in ("IW", b) if m in cs.missing]
        if gone or st is None or boot is None:
            rec: dict[str, Any] = {"upper": None, "reason": f"{' and '.join(gone) or 'every model'}: no valid "
                                                            f"prediction on the class's scored epochs"}  # fmt: skip
        elif not arm.channel.size:
            rec = {"upper": None, "reason": "no epoch common to the models present"}
        else:
            sums, den = (st.sum_log_score, st.n) if quantity == "log_score" else (st.sum_crps, st.n_crps)
            num = sums[st.models.index("IW")] - sums[st.models.index(b)]
            d = arm.series("IW", key) - arm.series(b, key)
            keep = np.isfinite(d) if quantity == "crps" else np.ones(d.size, dtype=bool)
            iv = interval(boot, num, den.astype(np.float64), d[keep], arm.channel[keep], (0.025, 0.975))
            rec = {"mean": _f(st.paired(quantity, "IW", b)), "lo": iv["q"][0], "upper": iv["q"][1], **_iv(iv)}
            if quantity == "crps":
                rec.update(epochs=int(st.n_crps.sum()), epochs_crps_undefined=int((st.n - st.n_crps).sum()))
        out[b] = _labelled(b, rec)
    return out


def inside(lo: float | None, hi: float | None, centre: float, delta: float) -> bool:
    """An interval strictly inside centre +- delta (TOST's equivalence, H1b's calibration); False with an end missing."""
    return lo is not None and hi is not None and centre - delta < lo and hi < centre + delta


def _boot(arm: Arm, n_boot: int, seed: int) -> Boot | None:
    return Boot(arm.stats, n_boot, seed) if arm.stats is not None else None


def tost_record(arm: Arm, boot: Boot | None) -> dict[str, Any]:
    """TOST: c(0.95) of IW on G4's epochs and the 90 % crossed interval of c(0.95) - 0.95, equivalent when it lies
    strictly inside +-0.02 (READINGS["tost"])."""
    st = arm.stats
    base = {"label": LABEL, "delta": TOST_DELTA, "level": TOST_LEVEL}
    if st is None or boot is None or "IW" not in st.models or not arm.channel.size:
        return {**base, "computed": False, "reason": "IW has no scored epoch in the class"}
    iw = st.models.index("IW")
    c = float(st.coverage("IW")[I95])
    iv = interval(boot, st.covered[iw, :, I95].astype(np.float64), st.n.astype(np.float64), arm.series("IW", "cov"),
                  arm.channel, (0.05, 0.95))  # fmt: skip
    lo, hi = (None if q is None else q - NOMINAL for q in iv["q"])
    se = iv["se"]
    return {**base, "computed": True, "c95": c, "c95_minus_nominal": c - NOMINAL, "interval_90": [lo, hi],
            "equivalent": inside(lo, hi, 0.0, TOST_DELTA),
            "tost_normal_approximation": tost_coverage(c, se, NOMINAL, TOST_DELTA, 0.05) if se else None,
            "epochs": int(st.n.sum()), **_iv(iv)}  # fmt: skip


def h1b_record(arm: Arm, boot: Boot | None, name: str) -> dict[str, Any]:
    """H1b's reading of one scored class or control (READINGS["h1b"]): each C/N0-based baseline's c(0.95) on the arm's
    epochs, its 90 % and 95 % crossed intervals, L from its covered indicator; noise against TOST at +-0.03, the others
    against 0.90."""
    st = arm.stats
    out: dict[str, Any] = {}
    for b in H1B_BASELINES:
        if st is None or boot is None or b not in st.models or not arm.channel.size:
            out[b] = {"computed": False, "reason": f"{b} has no valid prediction on the class's scored epochs"}
            continue
        bi = st.models.index(b)
        num, den = st.covered[bi, :, I95].astype(np.float64), st.n.astype(np.float64)
        c = float(st.coverage(b)[I95])
        iv90 = interval(boot, num, den, arm.series(b, "cov"), arm.channel, (0.05, 0.95))
        iv95 = interval(boot, num, den, arm.series(b, "cov"), arm.channel, (0.025, 0.975))
        rec: dict[str, Any] = {"computed": True, "c95": c, "interval_90": iv90["q"], "interval_95": iv95["q"],
                               **_iv(iv90)}  # fmt: skip
        lo, hi = iv90["q"]
        if name == "noise":
            rec.update(calibrated=inside(lo, hi, NOMINAL, H1B_DELTA), tost_delta=H1B_DELTA)
        else:
            up = iv95["q"][1]
            rec.update(overconfident_point=c < H1B_OVERCONFIDENT,
                       overconfident_interval=up is not None and up < H1B_OVERCONFIDENT,
                       threshold=H1B_OVERCONFIDENT)  # fmt: skip
        out[b] = rec
    return {"label": LABEL, "baselines": out}


H1B_G4_SCOPE = ("G4's scope, beside: the passing cells of G4's assessed classes (IW's 5 % rule applied) and the "
                "controls' truth-kept cells, on the epochs common to every model")  # fmt: skip


def h1b_arm(
    run: er.E4Run,
    cfg: IWConfig,
    arms: G4Arms,
    *,
    realizations: Collection[int],
    c_i: float,
    n_boot: int = BOOT_N,
    seed: int = SEED,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """H1b's baseline arm (READINGS["h1b"]): per class and control, every truth-kept mode A cell scored with B1-B3c
    alone on the realizations, whatever IW reads; beside, the same baselines on G4's scope (`arms`), labelled."""

    def g4_scope(name: str) -> dict[str, Any]:
        base = {"label": LABEL, "scope": H1B_G4_SCOPE}
        arm = arms.classes.get(name) or arms.controls.get(name)
        if arm is None:
            a = arms.assessment.get(name)
            reason = f"not assessed in G4: {a['reason']}" if a is not None else arms.absent.get(name, "not in G4")
            return {**base, "computed": False, "reason": reason}
        st = arm.stats
        return {**base, "computed": True, "cells": list(arm.cs.cells), "units": list(arm.cs.units),
                "epochs": int(st.n.sum()) if st is not None else 0,
                **h1b_record(arm, _boot(arm, n_boot, seed), name)}  # fmt: skip

    def one(name: str) -> dict[str, Any]:
        cells = s40.class_cells(run, name)
        rec: dict[str, Any] = {"label": LABEL, "cells": [c.key for c in cells if c.truth_kept],
                               "cells_truth_lost": [c.key for c in cells if not c.truth_kept]}  # fmt: skip
        if not rec["cells"]:
            reason = "truth lost in every cell (R-P3-2)" if cells else "no cell in the run"
            return {**rec, "computed": False, "reason": reason, "g4_scope": g4_scope(name)}
        arm = score_arm(run, name, cfg, rec["cells"], realizations=realizations, c_i=c_i, models=H1B_BASELINES,
                        progress=progress)  # fmt: skip
        st = arm.stats
        return {**rec, "computed": True, "units": list(arm.cs.units), "epochs": int(st.n.sum()) if st is not None else 0,
                "models_present": list(st.models) if st is not None else [],
                "models_missing": {m: r for m, r in arm.cs.missing.items() if m in H1B_BASELINES},
                **h1b_record(arm, _boot(arm, n_boot, seed), name), "g4_scope": g4_scope(name)}  # fmt: skip

    return {"label": LABEL, "rule": READINGS["h1b"], "models": list(H1B_BASELINES),
            "realizations": sorted(realizations), "configuration": em.config_key(cfg),
            "classes": {n: one(n) for n in s40.CLASSES}, "controls": {n: one(n) for n in s40.CONTROL_FAMILIES}}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the oracle outputs
@cache
def _phi_pred(psd: str, beat_hz: float, window_s: float, bits: bool) -> float:
    if psd == "white":
        return s37.phi_pred(em.LOOP, lambda f: np.ones(f.shape), window_s, bits=bits)
    return s37.phi_pred(em.LOOP, s37.tone_psd(beat_hz), window_s, bits=bits)


def phi_pred_rule(run: er.E4Run, cell: er.Cell, ghost_ch: int, window_s: float) -> dict[str, Any]:
    """phi_pred for one ghost of a cell: white for noise, swept CW, the chirp and the envelope, a tone at the ghost's
    beat for a CW cell (e4.beat_hz of the family's f_J and the ghost's Doppler in the spec's survey reference), with
    the data bits unless the layout makes the ghost dataless (every ghost on `dataless`, ghost 0 on `slow`)."""
    u = run.units[cell.units[0]]
    if u.family is None:
        raise ValueError(f"{cell.key}: a clean twin has no phi_pred")
    kind = e4.family_kind(run.spec, u.family)
    index = u.ghost_ch.index(ghost_ch)
    bits = not (u.layout == "dataless" or (u.layout == "slow" and index == 0))
    prn = int(u.channels[ghost_ch].prn)
    if kind in WHITE_KINDS:
        return {"kind": kind, "psd": "white", "beat_hz": None, "bits": bits, "prn": prn,
                "phi_pred": _phi_pred("white", 0.0, window_s, bits)}  # fmt: skip
    if kind == "cw":
        doppler = {int(p): float(d) for p, d in run.spec["survey_check"]["reference"][u.segment]["ghosts"]}[prn]
        beat = e4.beat_hz(float(run.spec["families"][u.family]["f_hz"]), doppler)
        return {"kind": kind, "psd": "tone", "beat_hz": beat, "bits": bits, "prn": prn, "doppler_hz": doppler,
                "phi_pred": _phi_pred("tone", beat, window_s, bits)}  # fmt: skip
    raise ValueError(f"{cell.key}: the rules name no phi_pred spectrum for kind {kind!r}")


@dataclass(frozen=True, eq=False)
class CleanRef:
    """phi's clean reference for one layout (READINGS["clean_reference"])."""

    units: tuple[str, ...]
    realizations: tuple[int, ...]
    t0_s: float | None
    s2: Mapping[tuple[str, int, str, int], float]
    oracle: pa.Table | None


def clean_reference(run: er.E4Run, layout: str, cfg: IWConfig, realizations: Collection[int]) -> CleanRef:
    twins = run.select(block="clean", layout=layout, realizations=realizations)
    acc: dict[tuple[str, int, str, int], list[float]] = {}
    used, t0 = [], None
    for u in twins:
        if t0 is not None and u.first_target_s != t0:
            raise er.RunRefused(f"clean twins of layout {layout} with different onset + 2 s")
        t0 = u.first_target_s
        inputs = em.unit_inputs(run, u)
        if not inputs.ghosts:
            continue
        tab = em.iw_windows(inputs, cfg)
        j = window_of(_floats(tab, "t_start_s"), u.first_target_s, cfg.window_s)
        keys = zip(tab.column("sys").to_pylist(), tab.column("prn").to_pylist(), tab.column("signal").to_pylist(),
                   j.tolist(), _floats(tab, "scale_cyc"), strict=True)  # fmt: skip
        for sy, prn, sg, k, s in keys:
            if np.isfinite(s):
                acc.setdefault((str(sy), int(prn), str(sg), int(k)), []).append(float(s) ** 2)
        used.append(u.name)
    ghosts = sorted({g for u in twins for g in u.scored_ghost_ch})
    truths, reals = unit_truths(run, twins, ghosts)
    return CleanRef(units=tuple(used), realizations=tuple(reals), t0_s=t0,
                    s2={k: float(np.mean(v)) for k, v in acc.items()},
                    oracle=oracle_of(truths) if truths else None)  # fmt: skip


def _window_oracle(m: pa.Table | None, st: WindowStats) -> FloatArray:
    return oracle_cal.window_oracle(m, st) if m is not None and m.num_rows else np.full(st.rows, np.nan)


def _phi_block(s2: FloatArray, s2c: FloatArray, orc: FloatArray, orcc: FloatArray, nu: FloatArray, pred: FloatArray,
               sel: NDArray[np.bool_]) -> dict[str, Any]:  # fmt: skip
    """phi, phi / phi_pred (READINGS["phi_pooled"]), the EIV slope and the bias on the rows `sel`, with their sums."""
    n = int(sel.sum())
    if n == 0:
        return {"rows": 0, "phi": None, "phi_pred": None, "phi_over_phi_pred": None, "eiv_slope": None, "bias": None}
    den = orc[sel] - orcc[sel]
    sums = {"sum_num": float(np.sum(s2[sel] - s2c[sel])), "sum_den": float(np.sum(den)),
            "sum_den_pred": float(np.sum(pred[sel] * den)), "sum_oracle": float(np.sum(orc[sel])),
            "sum_oracle_clean": float(np.sum(orcc[sel]))}  # fmt: skip
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = oracle_cal.identifiable_fraction(s2[sel], s2c[sel], orc[sel], orcc[sel])
        eiv = oracle_cal.eiv_slope(s2[sel], orc[sel], nu[sel]) if n > 2 else float("nan")
        bias = oracle_cal.oracle_bias(s2[sel], orc[sel], nu[sel])
        ratio = sums["sum_num"] / sums["sum_den_pred"]
    return {"rows": n, **sums, "phi": _f(phi), "phi_pred": _f(sums["sum_den_pred"] / sums["sum_den"]),
            "phi_over_phi_pred": _f(ratio), "eiv_slope": _f(eiv), "bias": _f(bias)}  # fmt: skip


def _union(lists: Sequence[Sequence[str]]) -> list[str]:
    out: list[str] = []
    for labels in lists:
        out += [x for x in labels if x not in out]
    return out


PHI_LIMITATION = ("the oracle and the clean reference are held fixed: only IW's rows are resampled, and their own "
                  "sampling error is not propagated (READINGS['phi_interval'])")  # fmt: skip
PHI_L_READING = ("L from the per-epoch numerator, each window's sigma-hat^2 - sigma-hat^2_clean broadcast to its epochs: "
                 "constant over a window, so tau_int is about W and L about 3 by construction, a property of the "
                 "broadcast, not a measured dependence (READINGS['phi_interval'])")  # fmt: skip


def _oracle_arm(
    run: er.E4Run,
    arm: Arm,
    cfg: IWConfig,
    k: KCheck,
    clean: Callable[[str], CleanRef],
    *,
    oracle_realizations: Collection[int],
    k11_realizations: Collection[int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    st = arm.stats
    if st is None or "IW" not in st.models:
        return {"label": LABEL, "computed": False, "reason": "IW has no scored epoch in the class", "cells": {},
                "k_labels": [], "k11": {"label": K11_LABEL}}  # fmt: skip
    s2, nu = st.per_row("scale2", "IW"), st.per_row("nu", "IW")
    orc, orcc, orc11, s2c, pred = (np.full(st.rows, np.nan) for _ in range(5))
    cells: dict[str, dict[str, Any]] = {}
    for key in arm.cs.cells:
        mask = arm.cell_of_row == key
        cell = run.cells[key]
        units = sorted((run.units[n] for n in cell.units), key=lambda u: u.realization)
        family = units[0].family
        labels = oracle_labels(family, noise70=key == k.noise70, k_record=k.record)
        if not mask.any():
            cells[key] = {"label": LABEL, "k_labels": labels, "rows": 0, "reason": "no scored row",
                          "k11": {"label": K11_LABEL}}  # fmt: skip
            continue
        sub = st.take(mask)
        ghosts = cell.scored_ghost_ch
        if key == k.noise70 and k.record.get("reading") == "fail" and k.large is not None:
            m, reals = k.large, list(k.large_realizations)
            source = f"the K = {len(reals)} subset (R-P3-5's fail consequence: noise-70's oracle from the 51)"
        else:
            truths, reals = unit_truths(run, [u for u in units if u.realization in oracle_realizations], ghosts)
            m = oracle_of(truths) if truths else None
            source = "the cell's own realizations (R-P3-4, fix round 2: all 21 of each K = 21 cell)"
        t11, r11 = unit_truths(run, [u for u in units if u.realization in k11_realizations], ghosts)
        ref = clean(cell.layout)
        if ref.t0_s is not None and ref.t0_s != units[0].first_target_s:
            raise er.RunRefused(f"{key}: its clean twins' onset + 2 s is not its own")
        orc[mask] = _window_oracle(m, sub)
        orc11[mask] = _window_oracle(oracle_of(t11) if t11 else None, sub)
        orcc[mask] = _window_oracle(ref.oracle, sub)
        s2c[mask] = [ref.s2.get((str(a), int(b), str(c), int(d)), np.nan) for a, b, c, d in
                     zip(sub.sys.tolist(), sub.prn.tolist(), sub.signal.tolist(), sub.window.tolist(), strict=True)]  # fmt: skip
        rules = {str(r["prn"]): r for r in (phi_pred_rule(run, cell, g, cfg.window_s) for g in ghosts)}
        pred[mask] = [rules[str(int(p))]["phi_pred"] for p in sub.prn]
        cells[key] = {"label": LABEL, "family": family, "k_labels": labels,
                      "oracle": {"realizations": [int(r) for r in reals], "K": len(reals), "source": source},
                      "clean": {"twins": list(ref.units), "oracle_realizations": list(ref.realizations)},
                      "phi_pred_rules": rules, "k11_realizations": [int(r) for r in r11]}  # fmt: skip
    with np.errstate(invalid="ignore"):
        base = (st.n > 0) & np.isfinite(s2) & np.isfinite(nu) & np.isfinite(s2c) & np.isfinite(orcc) & np.isfinite(pred)
    valid, valid11 = base & np.isfinite(orc), base & np.isfinite(orc11)
    for key, rec in cells.items():
        if rec.get("rows") == 0:
            continue
        mask = arm.cell_of_row == key
        rec.update(_phi_block(s2, s2c, orc, orcc, nu, pred, valid & mask), rows_dropped=int((mask & ~valid).sum()))
        rec["per_ghost"] = {}
        for p, rule in rec.pop("phi_pred_rules").items():
            g = valid & mask & (st.prn == int(p))
            blk = _phi_block(s2, s2c, orc, orcc, nu, pred, g)
            rec["per_ghost"][p] = {**rule, "rows": blk["rows"], "phi": blk["phi"],
                                   "phi_over_phi_pred": blk["phi_over_phi_pred"]}  # fmt: skip
        rec["k11"] = {"label": K11_LABEL, "oracle_realizations": rec.pop("k11_realizations"),
                      **_phi_block(s2, s2c, orc11, orcc, nu, pred, valid11 & mask)}  # fmt: skip
        rec["iw_realizations"] = sorted({int(r) for r in st.realization[mask]})
    out: dict[str, Any] = {"label": LABEL, "computed": True, "cells": cells,
                           "k_labels": _union([r["k_labels"] for r in cells.values()]),
                           **_phi_block(s2, s2c, orc, orcc, nu, pred, valid),
                           "rows_dropped": int((~valid).sum()),
                           "k11": {"label": K11_LABEL, **_phi_block(s2, s2c, orc11, orcc, nu, pred, valid11)}}  # fmt: skip
    if valid.any():
        num_row = np.where(valid, s2 - s2c, np.nan)
        eps = valid[arm.row]
        boot = Boot(st.take(valid), n_boot, seed)
        args = (boot, (s2 - s2c)[valid], (pred * (orc - orcc))[valid], num_row[arm.row][eps], arm.channel[eps],
                (0.025, 0.975))  # fmt: skip
        own, one = interval(*args), interval(*args, block=1)
        out["interval_95"] = {"q": own["q"], **_iv(own), "limitation": PHI_LIMITATION, "l_reading": PHI_L_READING}
        out["interval_95_l1"] = {"q": one["q"], **_iv(one), "limitation": PHI_LIMITATION,
                                 "l_reading": "L = 1 beside: the statistic is per window"}  # fmt: skip
    return out


def p5_forecast(window_s: float) -> dict[str, Any]:
    """P5's forecast for the 0.1 Hz cell, cited, with the W it is made at and whether the chosen W is that W."""
    return {"value": P5_COVERAGE_0P1, "source": "docs/12 section 1.3, R-P3-1 (the slow class) and R-P3-4: P5's "
            "forecast of IW's t interval on the dataless ghost at W = 2 s, nu = 190.6, share 1.29 (cited, not "
            "recomputed)", "forecast_window_s": P5_FORECAST_WINDOW_S, "chosen_window_s": window_s,
            "forecast_w_matches": window_s == P5_FORECAST_WINDOW_S}  # fmt: skip


def oracle_outputs(
    run: er.E4Run,
    arms: G4Arms,
    cfg: IWConfig,
    k: KCheck,
    *,
    oracle_realizations: Collection[int] = ORACLE_REALIZATIONS,
    k11_realizations: Collection[int] = K11_REALIZATIONS,
    clean_realizations: Collection[int] = CLEAN_REALIZATIONS,
    n_boot: int = BOOT_N,
    seed: int = SEED,
) -> dict[str, Any]:
    """phi / phi_pred, the EIV slope and the bias per class and control, with their K labels (module docstring)."""
    refs: dict[str, CleanRef] = {}

    def clean(layout: str) -> CleanRef:
        if layout not in refs:
            refs[layout] = clean_reference(run, layout, cfg, clean_realizations)
        return refs[layout]

    kw = {"oracle_realizations": oracle_realizations, "k11_realizations": k11_realizations, "n_boot": n_boot,
          "seed": seed}  # fmt: skip
    out: dict[str, Any] = {"label": LABEL, "decides": DECIDES, "k_check_reading": k.record.get("reading"),
                           "configuration": em.config_key(cfg),
                           "classes": {n: _oracle_arm(run, a, cfg, k, clean, **kw) for n, a in arms.classes.items()},
                           "controls": {}}  # fmt: skip
    for n, a in arms.controls.items():
        rec = {**_oracle_arm(run, a, cfg, k, clean, **kw), "decides": False, "reason": s40.CONTROL_REASONS[n]}
        if n == "slow_cw_0p1":
            st = a.stats
            rec["p5_coverage_forecast"] = p5_forecast(cfg.window_s)
            if st is not None and "IW" in st.models and a.channel.size:
                iw = st.models.index("IW")
                iv = interval(Boot(st, n_boot, seed), st.covered[iw, :, I95].astype(np.float64),
                              st.n.astype(np.float64), a.series("IW", "cov"), a.channel, (0.025, 0.975))  # fmt: skip
                c = float(st.coverage("IW")[I95])
                rec["iw_coverage_95"] = {"c95": c, "minus_p5": c - P5_COVERAGE_0P1, "interval_95": iv["q"], **_iv(iv)}
        out["controls"][n] = rec
    out["controls_absent"] = dict(arms.absent)
    return out


# ------------------------------------------------------------------------------------------------ the arms beside
def clean_sharpness(run: er.E4Run, cfg: IWConfig, *, realizations: Collection[int]) -> dict[str, Any]:
    """Clean sharpness, H3.4: mean sigma-hat_IW over mean sigma_B3 on the clean twins (READINGS["clean_sharpness"])."""
    parts: dict[str, list[WindowStats]] = {}
    units = []
    for u in run.select(block="clean", realizations=realizations):
        inputs = em.unit_inputs(run, u, span=(cfg.window_s, len(em.targets(u, cfg.window_s))))
        if not inputs.ghosts:
            continue
        preds = em.predict(inputs, windows=em.iw_windows(inputs, cfg), models=("IW", "B3"))
        parts.setdefault(u.layout, []).append(em.score(inputs, preds, window_s=cfg.window_s).stats)
        units.append(u.name)

    def ratio(ps: Sequence[WindowStats]) -> dict[str, Any]:
        st = em.stack(ps)
        a, b = st.mean("scale", "IW"), st.mean("scale", "B3")
        return {"ratio": _f(a / b), "mean_scale_iw_cyc": _f(a), "mean_scale_b3_cyc": _f(b), "epochs": int(st.n.sum())}

    base = {"label": LABEL, "rule": "H3.4: mean sigma-hat_IW over mean sigma_B3 on the clean twins, against 1.5",
            "max_ratio": SHARPNESS_MAX, "realizations": sorted(realizations), "configuration": em.config_key(cfg)}  # fmt: skip
    if not units:
        return {**base, "computed": False, "reason": "no clean twin with a scored ghost"}
    every = ratio([p for v in parts.values() for p in v])
    return {**base, "computed": True, "units": sorted(units), **every,
            "passes": every["ratio"] is not None and every["ratio"] <= SHARPNESS_MAX,
            "by_layout": {k: ratio(v) for k, v in sorted(parts.items())}}  # fmt: skip


def _means(arm: Arm) -> dict[str, Any]:
    st = arm.stats
    return {m: {q: _f(st.mean(q, m)) for q in ("log_score", "scale", "scale2")} for m in st.models} \
        if st is not None else {}  # fmt: skip


def _arm_summary(arm: Arm) -> dict[str, Any]:
    """An arm's record in s40's form (s40.class_record): its models labelled by model_labels."""
    st = arm.stats
    return {"label": LABEL, "cells": list(arm.cs.cells), "units": list(arm.cs.units),
            "models_present": list(st.models) if st is not None else [], "models_missing": dict(arm.cs.missing),
            "scored_epochs": int(st.n.sum()) if st is not None else 0, "means": _means(arm),
            "model_labels": dict(s40.MODEL_LABELS)}  # fmt: skip


def causal_variant(
    run: er.E4Run,
    cfg: IWConfig,
    g4: G4Arms,
    *,
    realizations: Collection[int],
    c_i: float,
    n_boot: int = BOOT_N,
    seed: int = SEED,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """The causal variant (READINGS["causal"]): the chosen configuration with causal=True, assessed and scored as G4
    scores IW, every comparison with its own L, both verdicts from the U table, deciding nothing; beside, the same
    configuration on G4's passing cells (`g4`, the chosen configuration's assessment), like-for-like with G4."""
    causal = replace(cfg, causal=True)
    arms = g4_arms(run, causal, realizations=realizations, c_i=c_i, controls=False, progress=progress)

    def scored(scored_arms: Mapping[str, Arm]) -> tuple[dict[str, Any], dict[str, Any]]:
        rows = {n: {**_arm_summary(a), "comparisons": comparisons(a, _boot(a, n_boot, seed), "log_score")}
                for n, a in scored_arms.items()}  # fmt: skip
        upper = {n: {b: row["comparisons"][b]["upper"] for b in s40.BASELINES} for n, row in rows.items()}
        original, amended = s40.g4_verdicts(upper)
        return rows, {"decides": False, "original": original, "amended": amended, "rule_label": s40.RULE_LABEL,
                      "label": LABEL}  # fmt: skip

    classes, verdicts = scored(arms.classes)
    like, like_verdicts = scored({n: score_arm(run, n, causal, g4.assessment[n]["passing"], realizations=realizations,
                                               c_i=c_i, windows=arms.windows, progress=progress)
                                  for n in g4.classes})  # fmt: skip
    return {"label": LABEL, "decides": False, "reason": "R-P3-4: the causal IW variant, reported beside",
            "configuration": em.config_json(causal), "realizations": sorted(realizations),
            "assessment": dict(arms.assessment), "classes": classes, "verdicts_beside": verdicts,
            "on_g4_cells": {"label": LABEL, "decides": False,
                            "reading": "beside (the controller's reading, 9 Nov 2026): the causal configuration "
                                       "scored on G4's passing cells, the chosen configuration's assessment, "
                                       "like-for-like with G4's comparisons; B5 on the causal witness's windows",
                            "classes": like, "verdicts_beside": like_verdicts}}  # fmt: skip


def _family(run: er.E4Run, cell: er.Cell) -> str | None:
    fams = {run.units[n].family for n in cell.units}
    if len(fams) != 1:
        raise ValueError(f"cell {cell.key}: units of families {sorted(map(str, fams))}")
    return next(iter(fams))


def _scored_cell(run: er.E4Run, name: str, cfg: IWConfig, cell: er.Cell, *, realizations: Collection[int],
                 c_i: float, n_boot: int, seed: int) -> dict[str, Any]:  # fmt: skip
    """One cell's units scored as G4 scores IW, its assumption share beside, and the paired log-score differences."""
    cache: dict[str, s40.UnitWindows] = {}
    total = flagged = 0
    units = s40._units(run, cell, realizations)
    for u in units:
        cache[u.name] = uw = s40.unit_windows_at(run, u, cfg)
        t, f, _ = s40.count_windows(uw.windows, ghosts=uw.ghosts, missing=uw.missing,
                                    n_targets=len(em.targets(u, cfg.window_s)))  # fmt: skip
        total, flagged = total + t, flagged + f
    arm = score_arm(run, name, cfg, [cell.key], realizations=realizations, c_i=c_i, windows=cache)
    return {"cell": cell.key, "units": [u.name for u in units], "realizations": [u.realization for u in units],
            "assumption_share": _f(flagged / total) if total else None, "windows": total, "flagged": flagged,
            **{k: v for k, v in _arm_summary(arm).items() if k not in ("label", "cells", "units")},
            "comparisons": comparisons(arm, _boot(arm, n_boot, seed), "log_score")}  # fmt: skip


def mode_b_arm(
    run: er.E4Run,
    cfg: IWConfig,
    *,
    realizations: Collection[int],
    c_i: float,
    n_boot: int = BOOT_N,
    seed: int = SEED,
) -> dict[str, Any]:
    """The mode B arm (READINGS["mode_b"]), exploratory: noise, CW and swept CW in mode B, beside mode A."""
    cells: dict[str, Any] = {}
    kw = {"realizations": realizations, "c_i": c_i, "n_boot": n_boot, "seed": seed}
    for key, cell in sorted(run.cells.items()):
        fam = _family(run, cell)
        u0 = run.units[cell.units[0]]
        if not is_mode_b(u0):
            continue
        rec: dict[str, Any] = {"label": LABEL, "exploratory": MODE_B_LABEL, "family": fam, "level": u0.level,
                               "mode": cell.mode, "tau_s": u0.tau_s, "truth_kept": cell.truth_kept}  # fmt: skip
        if not cell.truth_kept:
            units = s40._units(run, cell, realizations)
            cells[key] = {**rec, "cell": key, "units": [u.name for u in units], "reason": "truth lost (R-P3-2)"}
            continue
        rec.update(_scored_cell(run, str(fam), cfg, cell, **kw))
        twins = [c for c in run.cells.values() if _family(run, c) is not None
                 and is_mode_a_counterpart(run.units[c.units[0]], u0)]  # fmt: skip
        if len(twins) > 1:
            raise er.RunRefused(f"{key}: mode A counterparts {[c.key for c in twins]}")
        rec["mode_a"] = _scored_cell(run, str(fam), cfg, twins[0], **kw) if twins else {
            "reason": "no mode A cell of the same family, level and layout in block main"}  # fmt: skip
        cells[key] = rec
    return {"label": LABEL, "exploratory": MODE_B_LABEL, "decides": False, "realizations": sorted(realizations),
            "families": list(MODE_B_FAMILIES), "configuration": em.config_key(cfg), "cells": cells}  # fmt: skip


# ------------------------------------------------------------------------------------------------ the study
def provenance(out: er.E4Run | er.FailedGates) -> dict[str, Any]:
    """s40's provenance of the run, with s43's own code's commit."""
    return {**s40.provenance(out), "code": s40.git_state(CODE_PATHS), "s40_checked": False}


def chosen_from_s40(out: er.E4Run, s40_result: Mapping[str, Any]) -> IWConfig:
    """The configuration s40 selected on this run: its JSON's selection.chosen (em.config_from_json), refused unless
    the JSON scored this run (its run id and summary SHA-256)."""
    if s40_result.get("verdict") != "scored":
        raise er.RunRefused(f"s40's JSON scored nothing ({s40_result.get('verdict')!r}): there is no configuration")
    p = s40_result.get("provenance") or {}
    if (p.get("run_id"), p.get("summary_json_sha256")) != (out.run_id, out.summary_sha256):
        raise er.RunRefused(f"s40's JSON is not this run's: it scored run {p.get('run_id')} (summary "
                            f"{p.get('summary_json_sha256')}), this is {out.run_id} ({out.summary_sha256})")  # fmt: skip
    if not er._same(s40_result.get("deviation"), er.deviation_record(out).get("deviation")):
        raise er.RunRefused("s40's JSON was not written under this run's exclusion (its deviation record)")
    return em.config_from_json(s40_result["selection"]["chosen"])


def read_s39(out: er.E4Run, s39_result: Mapping[str, Any] | None = None) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """s39's JSON values and where they came from. On a confirmatory run, the file the run pre-registered, checked by
    E4Run.check_pinned and by the hash of the bytes parsed, so the bytes parsed are the bytes checked (as main reads
    s40's JSON); none may be handed in. An unconfirmatory run records none: the committed file, unchecked, or
    `s39_result`, handed in."""
    if s39_result is not None:
        if out.started["confirmatory"]:
            raise ValueError("a confirmatory run reads the s39 it pre-registered, not one handed in")
        return s39_result, {"path": None, "sha256": None, "handed_in": True}
    path = REPO / e4.S39_RESULT
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if out.started["confirmatory"]:
        out.check_pinned("s39", path)
        want = out.preregistered["s39"]["sha256"]
        if sha != want:
            raise er.RunRefused(f"{path}: the bytes read hash to {sha}, not the s39 the run's started.json records "
                                f"({want})")  # fmt: skip
    return json.loads(raw), {"path": str(e4.S39_RESULT), "sha256": sha, "handed_in": False}


def analyse_run(
    out: er.E4Run | er.FailedGates,
    *,
    chosen: IWConfig | None = None,
    s40_result: Mapping[str, Any] | None = None,
    s39_result: Mapping[str, Any] | None = None,
    g4_realizations: Collection[int] = G4_REALIZATIONS,
    oracle_realizations: Collection[int] = ORACLE_REALIZATIONS,
    k11_realizations: Collection[int] = K11_REALIZATIONS,
    clean_realizations: Collection[int] = CLEAN_REALIZATIONS,
    mode_b_realizations: Collection[int] = MODE_B_REALIZATIONS,
    k_small: int = K_SMALL,
    k_large: int = K_LARGE,
    n_boot: int = BOOT_N,
    seed: int = SEED,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """s43's payload for a loaded run (module docstring). The configuration is s40's selection.chosen for this run
    (`s40_result`), or `chosen` in tests: exactly one. s39's JSON is the file the run pre-registered on a confirmatory
    run (checked; none may be handed in), the committed one (or `s39_result`) otherwise; the bytes parsed are the bytes
    hashed."""
    prov = provenance(out)
    if isinstance(out, er.FailedGates):
        return {"label": LABEL, "verdict": "not scored: " + ", ".join(out.failed), "gates": dict(out.gates),
                "provenance": prov}  # fmt: skip
    if (chosen is None) == (s40_result is None):
        raise ValueError("the configuration comes from s40's JSON or, in tests, as a parameter: exactly one")
    if s40_result is not None:
        cfg = chosen_from_s40(out, s40_result)
        prov["s40_checked"] = True
    else:
        assert chosen is not None
        cfg = chosen
    s40.config_simplicity(cfg)  # a configuration of the design study's grid (non-causal), or ValueError
    s39_values, prov["s39_json"] = read_s39(out, s39_result)  # checked before anything is scored
    prov["s39_checked"] = bool(out.started["confirmatory"])
    c_i, b1 = em.fit_b1_constant(out)
    k = k_check(out, cfg.window_s, s39_values, k_small=k_small, k_large=k_large)
    arms = g4_arms(out, cfg, realizations=g4_realizations, c_i=c_i, progress=progress)
    every = {**arms.classes, **arms.controls}
    boots = {n: _boot(a, n_boot, seed) for n, a in every.items()}
    oracle = oracle_outputs(out, arms, cfg, k, oracle_realizations=oracle_realizations,
                            k11_realizations=k11_realizations, clean_realizations=clean_realizations, n_boot=n_boot,
                            seed=seed)  # fmt: skip

    def per(fn: Callable[[str, Arm], dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {"classes": {n: fn(n, a) for n, a in arms.classes.items()},
                "controls": {n: fn(n, a) for n, a in arms.controls.items()}}  # fmt: skip

    tost = {"label": LABEL, "rule": "R-P3-4: the 90 % crossed interval of c(0.95) - 0.95 inside +-0.02",
            **per(lambda n, a: tost_record(a, boots[n]))}  # fmt: skip
    crps = {"label": LABEL, "rule": "R-P3-4: CRPS, paired, as the log score", "undefined_rule": em.CRPS_RULE,
            **per(lambda n, a: {"label": LABEL, "comparisons": comparisons(a, boots[n], "crps"),
                                "crps_undefined": em.crps_undefined(a.stats, cell=a.cell_of_row.tolist())
                                if a.stats is not None else []})}  # fmt: skip
    ni: dict[str, Any] = {"label": LABEL, "against": "B6", "model_labels": dict(s40.MODEL_LABELS),
                          "margin_nats": s40.NI_MARGIN,
                          "rule": "R-P3-4 as amended: non-inferiority in noise against B6, reported beside (U_B6 < "
                                  "0.02 nats)"}  # fmt: skip
    if "noise" in arms.classes:
        b6 = comparisons(arms.classes["noise"], boots["noise"], "log_score")["B6"]
        ni.update(computed=True, **{k_: v for k_, v in b6.items() if k_ != "label"},
                  noninferior=s40.noninferior({"B6": b6["upper"]}, ("B6",)))  # fmt: skip
    else:
        ni.update(computed=False, reason=f"noise not assessed: {arms.assessment['noise']['reason']}")
    return {
        "label": out.label, "verdict": "scored", **er.deviation_record(out), "decides": DECIDES, "provenance": prov,
        "rules": RULES,
        "configuration": em.config_json(cfg), "b1": b1, "k_check": dict(k.record),
        "assessment": dict(arms.assessment), "oracle": oracle, "tost": tost, "crps": crps, "noninferiority_b6": ni,
        "clean_sharpness": clean_sharpness(out, cfg, realizations=clean_realizations),
        "causal": causal_variant(out, cfg, arms, realizations=g4_realizations, c_i=c_i, n_boot=n_boot, seed=seed,
                                 progress=progress),
        "mode_b": mode_b_arm(out, cfg, realizations=mode_b_realizations, c_i=c_i, n_boot=n_boot, seed=seed),
        "h1b": h1b_arm(out, cfg, arms, realizations=g4_realizations, c_i=c_i, n_boot=n_boot, seed=seed,
                       progress=progress),
        "known_biases": KNOWN_BIASES,
    }  # fmt: skip


def analyse(run_dir: Path, *, allow_dev: bool = False, **kw: Any) -> dict[str, Any]:
    """s43 on the run at run_dir (a development run only with allow_dev, which only tests pass)."""
    return analyse_run(er.load_run(Path(run_dir), allow_dev=allow_dev), **kw)


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m review.s43_e4_beside",
                                 description="s43, the outputs reported beside G4")  # fmt: skip
    ap.add_argument("--run-dir", type=Path, default=None, help="E4-cal's run (default: results/E4/<its run id>)")
    ap.add_argument("--s40", type=Path, default=None, help="s40's JSON (default: review/results/s40_e4_cal.json)")
    args = ap.parse_args(None if argv is None else list(argv))
    run_dir = args.run_dir or results_root() / er.CAL_EXPERIMENT / er.e4_cal_run_id()
    out = er.load_run(run_dir)
    if isinstance(out, er.FailedGates):
        return _common.save(STUDY, analyse_run(out))
    dirty = s40.git_state(CODE_PATHS)["dirty"]
    if dirty:
        raise RuntimeError(f"s43 scores E4-cal only from a commit: uncommitted changes to {dirty}")
    path = args.s40 or _common.RESULTS / S40_JSON
    raw = path.read_bytes()
    payload = analyse_run(out, s40_result=json.loads(raw), progress=lambda s: print(s, flush=True))
    payload["provenance"]["s40_json"] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    return _common.save(STUDY, payload)


if __name__ == "__main__":
    main()
