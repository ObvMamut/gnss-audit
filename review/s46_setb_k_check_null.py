"""s46: s39's null at segment B's layout, and set B's K check. Output: review/results/s46_setb_k_check_null.json.

The K check is repeated on set B's oracle block, with s39's null re-run at segment B's 119 s layout and pinned before
set B's first unit (`e4.PINNED_B`'s `s46` entry). Unless set B's K check passes, H3's oracle endpoints on set B (H3.1's
variance arm and H3.3) are exploratory: H3.3 is not tested and H3 cannot be supported.
- **Segment B's layout** (`segment_b_layout`), from the repository, never from data: the held-out recording's interval
  in registry/intervals.yaml (0 to 119 s at 30.69 MS/s), onset 55 s, warm-up 30 s, scoring from onset + 2 s (57 s, as
  s39), and the last 20 ms grid time one receiver tail before the interval's end: 3 098 grid points per ghost. The tail
  is run 3's on segment A (51.1 and 51.9 ms, s39's JSON), which gives s39's 119.94 s at 120 s. *Judgment:* set B runs
  the same receiver chain, so its tail is taken as the same; any tail from 40.5 to 60.5 ms gives the same grid point.
- **The null** (`study`, `main`): s39's study by s39's functions at this layout, at s39's replication counts and seed
  (20261104), 3 098 epochs in place of 3 148; the circulant embedding is 8 192 at both, so draw i is s39's draw i on its
  first 3 098 epochs. Run 3's measured inputs come from s39's pinned JSON (the acf_run3 row is segment A's, *Judgment*).
- **Set B's K check** (`setb_k_check`): `s43.k_check`, unchanged, with these bars (the 51 are main's noise-70 cell,
  realizations 1-21, and the oracle block's, 22-51), its consequence on set B, and the data's layout beside.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import yaml
from numpy.typing import NDArray
from scipy import stats

from gnssaudit.eval.ghost_scoring import GRID_S, RECORD_S, window_of
from gnssaudit.experiments import e4
from gnssaudit.experiments.e2 import SETTLE_S
from gnssaudit.registry import load_intervals
from review import _common
from review import _e4_run as er
from review import s39_e4_k_check_null as s39
from review import s43_e4_beside as s43
from review._common import RESULTS
from review.s32_g3_rerun_forecast import pinned_json

FloatArray = NDArray[np.float64]

STUDY = "s46_setb_k_check_null"
REPO = Path(__file__).resolve().parent.parent
MANIFEST_REL = "registry/heldout-manifest.yaml"
INTERVALS_REL = "registry/intervals.yaml"
RESULT_JSON = RESULTS / f"{STUDY}.json"
SEGMENT = "B"
LABEL = e4.LABEL  # on every result
DECIDES = ("whether H3's oracle endpoints on set B are confirmatory: only a pass keeps them so. A fail (docs/15 "
           "section 4.5, item 17) or a check not computed (item 24, read as item 17 reads a failure) makes H3.1's "
           "variance arm and H3.3 exploratory, leaving the decision as not assessed: H3.3 is then not tested, so H3 "
           "cannot be supported. No other endpoint reads it")  # fmt: skip
CONSEQUENCE = {
    "pass": "a pass: H3's oracle endpoints on set B are confirmatory (R-P3-5's pass; docs/15 section 4.5, item 17 "
            "does not apply)",
    "fail": "not passing (docs/15 section 4.5, item 17): H3's oracle endpoints on set B (H3.1's variance arm, H3.3) "
            "are exploratory and leave the decision as not assessed; H3.3 is not tested, so H3 cannot be supported",
    "not computed": "not passing (docs/15 section 4.5, item 24, read as item 17 reads a failure): H3's oracle "
                    "endpoints on set B are exploratory, H3.3 is not tested and H3 cannot be supported; the reason is "
                    "reported",
}  # fmt: skip
NULLS = ("iid", "correlated")  # s39's two nulls at s39.REPS replications; every other row at s39.SENS_REPS
S39_ACF_STATEMENTS = ("why_f_w", "families", "coverage")  # s39's acf_tolerance strings that do not depend on the layout
BELOW_1PCT = "rows_above_the_default_loops_f_w_with_size_below_1pct"


# ------------------------------------------------------------------------------------------------ the layout
@dataclass(frozen=True)
class Layout:
    """A segment's scored layout (module docstring): its interval in seconds, onset, warm-up, the first scored grid
    time, the receiver's tails, the last grid point and the grid points per ghost."""

    segment: str
    interval_id: str
    fs_hz: float
    start_s: float
    end_s: float
    onset_s: float
    warmup_s: float
    score_from_s: float
    tail_s: tuple[float, ...]
    last_grid_s: float
    n_epochs: int

    def describe(self) -> dict[str, Any]:
        sizes = {f"{w:g}": np.bincount(s39.window_labels(self.n_epochs, w)) for w in s39.WINDOWS_S}
        return {"segment": self.segment, "interval_id": self.interval_id, "fs_hz": self.fs_hz,
                "start_s": self.start_s, "end_s": self.end_s, "onset_s": self.onset_s, "warmup_s": self.warmup_s,
                "score_from_s": self.score_from_s, "receiver_tail_s": list(self.tail_s),
                "last_grid_s": self.last_grid_s, "n_epochs": self.n_epochs, "t_int_s": s39.T_S,
                "windows": {w: {"windows_per_ghost": int(s.size), "points_per_window": int(s[0]),
                                "last_window_points": int(s[-1])} for w, s in sizes.items()}}  # fmt: skip


def receiver_tail(s39_result: Mapping[str, Any]) -> tuple[float, ...]:
    """Run 3's receiver tail on segment A, per ghost: segment A's end less the ghost's last record (s39's JSON:
    inputs.e2_v3.segment_a_end_s, run3_noise70.ghosts.*.last_record_s)."""
    end = float(s39_result["inputs"]["e2_v3"]["segment_a_end_s"])
    return tuple(sorted(end - float(g["last_record_s"]) for g in s39_result["run3_noise70"]["ghosts"].values()))


def last_grid_index(end_s: float, tail_s: float) -> int:
    """The index of the last 20 ms grid time within half a record of a last record at end_s - tail_s (grid_records'
    rule, records every 1 ms up to it)."""
    return math.floor((end_s - tail_s + RECORD_S / 2) / GRID_S + 1e-9)


def layout_of(
    segment: str, interval_id: str, interval: Mapping[str, Any], fs_hz: float, onset_s: float, warmup_s: float,
    tails: Sequence[float],
) -> Layout:  # fmt: skip
    """A segment's layout from its registry interval, the spec's sampling rate, onset and warm-up, and the receiver's
    tails (one per ghost): the scored grid points from onset + 2 s to the last grid point every tail gives."""
    start, end = int(interval["sample_start"]) / fs_hz, int(interval["sample_end"]) / fs_hz
    last = {last_grid_index(end, t) for t in tails}
    if len(last) != 1:
        raise ValueError(f"segment {segment}: the receiver's tails {tails} put the last grid point at {sorted(last)}")
    j1 = last.pop()
    score_from = onset_s + SETTLE_S
    j0 = math.ceil(score_from / GRID_S - 1e-9)
    if not start <= warmup_s < onset_s < score_from < j1 * GRID_S <= end:
        raise ValueError(f"segment {segment}: warm-up {warmup_s}, onset {onset_s} and the last grid point "
                         f"{j1 * GRID_S} do not fit the interval {start} to {end} s")  # fmt: skip
    return Layout(segment, interval_id, fs_hz, start, end, onset_s, warmup_s, score_from, tuple(tails),
                  round(j1 * GRID_S, 6), j1 - j0 + 1)  # fmt: skip


def segment_b_layout(
    *,
    intervals: Mapping[str, Mapping[str, Any]] | None = None,
    manifest: Mapping[str, Any] | None = None,
    s39_result: Mapping[str, Any] | None = None,
) -> Layout:
    """Segment B's layout (module docstring), from the registry's intervals, the held-out manifest and s39's JSON
    (each read from the repository unless given). Refused unless the manifest's recording and its spec name the same
    interval, the layout's scoring starts at s39's 57 s, and the tail gives s39's own last grid point on segment A."""
    intervals = load_intervals() if intervals is None else intervals
    man = yaml.safe_load((REPO / MANIFEST_REL).read_text()) if manifest is None else manifest
    s39r = s39_json() if s39_result is None else s39_result
    rec, spec = man["recording"], man["spec"]
    iid = str(rec["interval_id"])
    seg = spec["segments"][SEGMENT]
    if str(seg["interval"]) != iid or str(rec["segment"]) != SEGMENT:
        raise ValueError(f"the manifest's recording (segment {rec['segment']}, interval {iid}) and its spec's segment "
                         f"{SEGMENT} (interval {seg['interval']}) disagree")  # fmt: skip
    tails = receiver_tail(s39r)
    a = s39r["inputs"]["e2_v3"]
    if any(last_grid_index(float(a["segment_a_end_s"]), t) != round(s39.LAST_GRID_S / GRID_S) for t in tails):
        raise ValueError(f"the receiver's tails {tails} do not give s39's last grid point {s39.LAST_GRID_S} s at "
                         f"segment A's end {a['segment_a_end_s']} s")  # fmt: skip
    lay = layout_of(SEGMENT, iid, intervals[iid], float(seg["fs_hz"]), float(spec["onset_s"]), float(spec["warmup_s"]),
                    tails)  # fmt: skip
    if lay.score_from_s != s39.SCORE_FROM_S:
        raise ValueError(f"segment B scores from {lay.score_from_s} s; s39's window labels are aligned at "
                         f"{s39.SCORE_FROM_S} s")  # fmt: skip
    return lay


def s39_json() -> dict[str, Any]:
    """s39's committed JSON, refused unless it is the one the rules pin (e4.S39_SHA256)."""
    return pinned_json(REPO / e4.S39_RESULT, e4.S39_SHA256, "s39 result")


LAYOUT_B = segment_b_layout()
N_EPOCHS_B = LAYOUT_B.n_epochs  # 3 098 grid points per ghost, 57.00 to 118.94 s


# ------------------------------------------------------------------------------------------------ the null
def measured_inputs(s39_result: Mapping[str, Any]) -> dict[str, Any]:
    """Run 3's segment A measurements and s30's debiased kurtosis, as s39's JSON records them (module docstring): the
    inputs of s39's acf_run3, kurtosis_run3 and kurtosis_s30_debiased rows."""
    m = s39_result["run3_noise70"]
    return {"acf_grid_pooled": [float(v) for v in m["acf_grid_pooled"]],
            "excess_kurtosis_pooled": float(m["excess_kurtosis_pooled"]),
            "s30_debiased_kurtosis": float(s39_result["inputs"]["s30"]["kurtosis"]["value"]),
            "source": "s39's JSON: run3_noise70.acf_grid_pooled, run3_noise70.excess_kurtosis_pooled (run 3, segment "
                      "A's noise-70 unit), inputs.s30.kurtosis.value"}  # fmt: skip


def designs_at(n_epochs: int, inputs: Mapping[str, Any]) -> list[tuple[s39.Design, int]]:
    """s39's designs, in its order and with its replication counts, at n_epochs grid points per ghost. Refused unless
    the circulant embedding keeps s39's size, so that the designs' ACFs (sized for s39's layout) cover it."""
    if s39.embed_size(n_epochs) != s39.embed_size(s39.N_EPOCHS):
        raise ValueError(f"{n_epochs} epochs embed in {s39.embed_size(n_epochs)}, not s39's "
                         f"{s39.embed_size(s39.N_EPOCHS)}")  # fmt: skip
    rows = s39.designs(np.asarray(inputs["acf_grid_pooled"]), float(inputs["excess_kurtosis_pooled"]),
                       float(inputs["s30_debiased_kurtosis"]))  # fmt: skip
    return [(replace(d, n_epochs=n_epochs), reps) for d, reps in rows]


def null_values(
    design: s39.Design, *, reps: int, seed: int = s39.SEED, workers: int | None = s39.WORKERS
) -> FloatArray:
    """s39.stat_names' values over replications 0..reps-1 of a design at its layout (s39.simulate)."""
    return s39.simulate(design, reps=reps, seed=seed, workers=workers)


def _p99(v: FloatArray) -> float:
    return float(np.percentile(v, s39.BAR_PERCENTILE))


def study(
    layout: Layout,
    s39_result: Mapping[str, Any],
    *,
    reps: int = s39.REPS,
    sens_reps: int = s39.SENS_REPS,
    workers: int | None = s39.WORKERS,
) -> dict[str, Any]:
    """s39's null at a layout (module docstring): every design, the stop rules, the bars, the nulls' summaries, the
    power and sensitivity rows and the ACF tolerance, in s39's JSON keys. `reps` replications of the two nulls and
    `sens_reps` of every other row (s39's counts by default)."""
    t0 = time.time()
    if layout.score_from_s != s39.SCORE_FROM_S:
        raise ValueError(f"a layout scored from {layout.score_from_s} s: s39's window labels start at "
                         f"{s39.SCORE_FROM_S} s")  # fmt: skip
    n_ep, ghosts, windows = layout.n_epochs, s39.N_GHOSTS, s39.WINDOWS_S
    check = s39.check_against_project(np.random.default_rng(s39.SEED).standard_normal((s39.K_LARGE, ghosts, 300)))
    inputs = measured_inputs(s39_result)
    runs = [(d, reps if d.name in NULLS else sens_reps) for d, _ in designs_at(n_ep, inputs)]
    names = s39.stat_names(windows)
    col = {name: j for j, name in enumerate(names)}
    tw = {f"{w:g}": col[f"T_{w:g}"] for w in windows}
    values: dict[str, FloatArray] = {}
    for d, n in runs:
        values[d.name] = null_values(d, reps=n, seed=s39.SEED, workers=workers)
        v = values[d.name]
        print(f"{d.name:22s} {n:6d} reps: " + "; ".join(f"T_{w} p99 {_p99(v[:, j]):.5f}" for w, j in tw.items())
              + f" ({time.time() - t0:.0f} s)")  # fmt: skip
    iid, cor = values["iid"], values["correlated"]

    # s39's stop rules: the iid nulls against their exact laws, at this layout's rows and windows
    n_rows = ghosts * n_ep
    law = s39.asymptotic_iid_law(n_rows)
    iid_row = iid[:, 0]
    z_med = (float(np.median(iid_row)) - law["row_median"]) / (
        np.sqrt(np.pi / 2) * law["median_sd"] / np.sqrt(iid_row.size)
    )
    z_sd = (float(iid_row.std(ddof=1)) / law["median_sd"] - 1.0) * np.sqrt(2.0 * (iid_row.size - 1))
    exact = s39.even_median_law(n_rows)
    ks_exact = float(stats.kstest(iid_row, lambda m: s39.median_cdf_even(m, n_rows)).pvalue)
    if abs(z_med) > 4 or abs(z_sd) > 4 or ks_exact < s39.LAW_P_MIN:
        raise AssertionError(f"the simulated iid null departs from its law: z {z_med:.2f} (median), {z_sd:.2f} (SD); "
                             f"KS p {ks_exact:.2g} against the exact law")  # fmt: skip
    f_law: dict[str, Any] = {}
    for j, w in enumerate(windows):
        sizes = s39.window_sizes(n_ep, w)
        ref = s39.f_law_window_null(sizes.tolist(), ghosts, s39.FLAW_REPS, s39.FLAW_SEED + j)
        sim = iid[:, tw[f"{w:g}"]]
        p = float(cast(Any, stats.ks_2samp(sim, ref)).pvalue)
        if p < s39.LAW_P_MIN:
            raise AssertionError(f"W = {w:g} s: the simulated iid T_W departs from the F-law reference (KS p {p:.2g})")
        f_law[f"{w:g}"] = {"windows_per_ghost": int(sizes.size), "points_per_window": int(sizes[0]),
                           "last_window_points": int(sizes[-1]), "reference_reps": s39.FLAW_REPS,
                           "reference_seed": s39.FLAW_SEED + j, "reference_median": float(np.median(ref)),
                           "reference_p99": _p99(ref), "simulated_median": float(np.median(sim)),
                           "simulated_p99": _p99(sim), "ks_2samp_p": p}  # fmt: skip

    # the bars, their MC SEs, iid against correlated
    iid_vs_cor: dict[str, Any] = {}
    for key, j in (("per_row", 0), *((f"T_{w}", c) for w, c in tw.items())):
        a, b = iid[:, j], cor[:, j]
        d_p99 = s39.bootstrap([a, b], lambda u, v: _p99(v) - _p99(u), s39.BOOT, s39.BOOT_SEED)
        d_sd = s39.bootstrap([a, b], lambda u, v: float(v.std(ddof=1) - u.std(ddof=1)), s39.BOOT, s39.BOOT_SEED)
        iid_vs_cor[key] = {"p99_difference": _p99(b) - _p99(a), "p99_difference_se": float(d_p99.std(ddof=1)),
                           "sd_difference": float(b.std(ddof=1) - a.std(ddof=1)),
                           "sd_difference_se": float(d_sd.std(ddof=1)), "sd_ratio": float(b.std(ddof=1) / a.std(ddof=1))}  # fmt: skip

    def bar_block(j: int) -> dict[str, Any]:
        v = cor[:, j]
        return {"value": _p99(v), "percentile": s39.BAR_PERCENTILE, "null": "correlated (the base null)",
                "percentile_method": "numpy percentile, linear",
                "bootstrap_se": float(s39.bootstrap([v], _p99, s39.BOOT, s39.BOOT_SEED).std(ddof=1)),
                "order_statistic_ci95": s39.order_statistic_ci(v, s39.BAR_PERCENTILE / 100), "iid_p99": _p99(iid[:, j])}  # fmt: skip

    bars_tw = {w: {**bar_block(j), "f_law_iid_p99": f_law[w]["reference_p99"]} for w, j in tw.items()}
    per_row_bar = {**bar_block(0), "iid_p99_asymptotic": law["quantiles"]["99"], "iid_p99_exact": exact["quantiles"]["99"],
                   "decides": "nothing: a diagnostic (ruling of 5 Nov 2026); reported beside T_W"}  # fmt: skip
    bar_values = {w: b["value"] for w, b in bars_tw.items()}

    nulls: dict[str, Any] = {}
    power: dict[str, Any] = {}
    gauss = s39.standardised_gaussian_mean(s39.K_LARGE, 0)
    base_row_sd = float(cor[:, 0].std(ddof=1))
    for d, _ in runs:
        v = values[d.name]
        row = s39.summarise(v[:, 0], per_row_bar["value"])
        row["median_minus_base_in_base_sd"] = float((np.median(v[:, 0]) - np.median(cor[:, 0])) / base_row_sd)
        nulls[d.name] = {"design": d.describe(), "per_row": row,
                         "T_W": {w: s39.summarise(v[:, j], bar_values[w]) for w, j in tw.items()},
                         "kappa_hat": s39.kappa_summary(v[:, col["kappa_hat"]]),
                         "kappa_standardised_debiased": s39.kappa_summary(v[:, col["kappa_standardised"]] - gauss)}  # fmt: skip
        power[d.name] = {"per_row": [row["share_above_bar"], row["share_above_bar_se"]],
                         **{f"T_{w}": [nulls[d.name]["T_W"][w]["share_above_bar"],
                                       nulls[d.name]["T_W"][w]["share_above_bar_se"]] for w in tw}}  # fmt: skip

    # the ACF condition: s39's tolerance per W on F_W, on this layout's sizes, and E4's estimator
    by_name = {d.name: d for d, _ in runs}
    tol_rows, acf_table = [], []
    for name in s39.acf_rows():
        lag1, f_w = s39.design_fw(by_name[name])
        sizes = {w: nulls[name]["T_W"][w]["share_above_bar"] for w in tw}
        tol_rows.append((name, f_w, sizes))
        acf_table.append({"name": name, "family": "slow" if name.startswith("slow_") else "fast", "lag1": lag1,
                          "f_w": f_w, "size": sizes,
                          "size_se": {w: nulls[name]["T_W"][w]["share_above_bar_se"] for w in tw}})  # fmt: skip
    at = s39.acf_tolerance(tol_rows, s39.SIZE_MAX)
    at_fast = s39.acf_tolerance([row for row in tol_rows if not row[0].startswith("slow_")], s39.SIZE_MAX)
    base_f = s39.design_fw(by_name["correlated"])[1]
    below_nominal = [[row["name"], w, row["size"][w], row["size_se"][w]] for row in acf_table for w in tw
                     if row["f_w"][w] > base_f[w] and row["size"][w] < 0.01]  # fmt: skip
    s39_acf = s39_result["acf_tolerance"]
    estimator: dict[str, Any] = {}
    for name in ("correlated", "loop_20hz", f"ar1_{s39.STRONG_ACF_RHO:g}", "slow_0.999_0.04"):
        v = values[name]
        lag1, f_true = s39.design_fw(by_name[name])
        estimator[name] = {"lag1_true": lag1, "acf_1_mean": float(v[:, col["acf_1"]].mean()),
                           "acf_1_sd": float(v[:, col["acf_1"]].std(ddof=1)),
                           "acf_1_se_mean": float(v[:, col["acf_1_se"]].mean()), "f_w_true": f_true,
                           "f_w_mean": {w: float(v[:, col[f"F_{w}"]].mean()) for w in tw},
                           "f_w_sd": {w: float(v[:, col[f"F_{w}"]].std(ddof=1)) for w in tw},
                           "f_w_se_mean": {w: float(v[:, col[f"F_{w}_se"]].mean()) for w in tw},
                           "reps": int(v.shape[0])}  # fmt: skip
    strong = f"scale_sd_10pct_ar1_{s39.STRONG_ACF_RHO:g}"
    power_strong = {w: [power[strong][f"T_{w}"][0], power["scale_sd_10pct"][f"T_{w}"][0]] for w in tw}
    acf_block = {
        "measure": "s39's: F_W = sum_{k=1}^{n_W - 1} (1 - k / n_W) rho_k^2 per W, measured on the K = 51 subset by "
        "s39.e4_acf on s39.e4_error_matrix (s39's acf_tolerance.measure)",
        **{key: s39_acf[key] for key in S39_ACF_STATEMENTS},
        "noise_floor": "as s39's acf_tolerance.noise_floor, with this layout's grid points per ghost (rows.per_ghost) in "
        "place of s39's 3 148: e4_acf subtracts each lag's jackknife variance",
        "statements": f"{', '.join(S39_ACF_STATEMENTS)}: s39's JSON's, verbatim (they do not depend on the layout)",
        "size_max": s39.SIZE_MAX,
        "criterion": "s39's: per W, the largest F_W among the ACF rows (fast and slow) such that every ACF row with F_W "
        "at or below it has a share of null replications above this JSON's bar of that W at or below size_max",
        "f_max": {w: t["f_max"] for w, t in at.items()},
        "at": at,
        "at_fast_families_only": {
            "note": "a diagnostic, deciding nothing: the same criterion without the slow rows",
            **at_fast,
        },  # fmt: skip
        "rows": sorted(acf_table, key=lambda row: row["f_w"]["5"]),
        "reference": {
            "default_loop_lag1": s39.design_fw(by_name["correlated"])[0],
            "default_loop_f_w": base_f,
            "run3_noise70_f_w_lags_1_to_5": s39.design_fw(by_name["acf_run3"])[1],
            "run3_note": "segment A's run 3 noise-70 unit, its lags 1-5 (s39's JSON); segment B's ACF is "
            "not measured before D-20 (R-P3-9)",
        },  # fmt: skip
        BELOW_1PCT: {"note": s39_acf[BELOW_1PCT]["note"], "rows": below_nominal},
        "pass_backed_by_power": all(a >= b for a, b in power_strong.values()),
        "power_at_stronger_acf": {
            "note": f"+-10 % SD realization scale on an AR(1) at {s39.STRONG_ACF_RHO:g} against "
            "the same scale at the default loop: [share above the bar there, here]",
            **power_strong,
        },  # fmt: skip
        "estimator": estimator,
        "reading": "set B computes F_W for its W on its K = 51 subset; at or below f_max[W] its T_W reads against the "
        "bar; above, a T_W above the bar is not interpretable as a test (ACF outside the validated range), and "
        "R-P3-5's fail consequence applies; a T_W at or below the bar passes (the ruling of 6 Nov 2026, as s39's)",
    }
    return {
        "label": "the null of set B's K check (R-P3-5 on set B; docs/15, the K check on set B, answered 9 Nov 2026 "
        f"under D-52), s39's at segment B's layout, computed before any set B data; {LABEL}",
        "decides": "the bars of set B's K check (T_W, one per W) and the ACF tolerance under which they hold (one per "
        "W); the per-row statistic, kappa-hat and the sensitivity and power rows decide nothing",
        "held_out": "no run data: segment B's layout from registry/intervals.yaml and the held-out manifest, run 3's "
        "segment A numbers (the receiver's tail and the acf_run3 and kurtosis rows' inputs) from s39's committed JSON; "
        "no recording, survey or unit is opened (R-P3-9)",
        "statistic": {
            "deciding": "T_W",
            "definition": "s39's (its JSON's statistic block): the median over the "
            "(ghost, window) keys of |sigma-bar^2_51,W / sigma-bar^2_21,W - 1|, windows aligned to onset + 2 "
            "s on the 20 ms grid, the 21 nested in the 51",
            "sources": s39_result["statistic"]["T_W"]["sources"],
            "windows": {
                w: {k: f_law[w][k] for k in ("windows_per_ghost", "points_per_window", "last_window_points")}
                for w in f_law
            },
        },  # fmt: skip
        "rows": {
            "from_s": layout.score_from_s,
            "to_s": layout.last_grid_s,
            "per_ghost": n_ep,
            "ghosts": ghosts,
            "n_rows": n_rows,
            "layout": "layout",
        },  # fmt: skip
        "layout": layout.describe(),
        "inputs": {
            "s39": {"path": e4.S39_RESULT, "sha256": e4.S39_SHA256},
            "measured": inputs,
            "registry": {
                rel: hashlib.sha256((REPO / rel).read_bytes()).hexdigest() for rel in (INTERVALS_REL, MANIFEST_REL)
            },
        },  # fmt: skip
        "design": {
            "k_large": s39.K_LARGE,
            "k_small": s39.K_SMALL,
            "windows_s": list(windows),
            "n_epochs": n_ep,
            "reps": reps,
            "sens_reps": sens_reps,
            "seed": s39.SEED,
            "rng": "replication i: default_rng(SeedSequence(seed, spawn_key=(i,))); Gaussian innovations first",
            "columns": names,
            "designs": "s39.designs, in s39's order, n_epochs replaced",
            "embed_size": s39.embed_size(n_ep),
            "boot": s39.BOOT,
            "boot_seed": s39.BOOT_SEED,
        },  # fmt: skip
        "checks": {
            "project": check,
            "iid_per_row_asymptotic_law": {
                **law,
                "simulated_median": float(np.median(iid_row)),
                "simulated_sd": float(iid_row.std(ddof=1)),
                "z_median": z_med,
                "z_sd": z_sd,
                "stop_if_abs_z_above": 4,
            },  # fmt: skip
            "iid_per_row_exact_law": {
                **exact,
                "simulated_p99": _p99(iid_row),
                "ks_p": ks_exact,
                "stop_if_ks_p_below": s39.LAW_P_MIN,
            },  # fmt: skip
            "iid_T_W_f_law": {**f_law, "stop_if_ks_p_below": s39.LAW_P_MIN},
        },
        "bars": {
            "deciding": "T_W: bars.T_W[W].value for set B's frozen W (R-P3-5 on set B); bars.per_row is a diagnostic",
            "T_W": bars_tw,
            "per_row": per_row_bar,
        },  # fmt: skip
        "nulls": nulls,
        "power": {
            "note": "s39's power rows at this layout: the realization-scale alternatives only",
            "rows": {k: v for k, v in power.items() if k.startswith("scale_")},
        },  # fmt: skip
        "sensitivity": {
            "note": "s39's sensitivity rows at this layout: the size of each bar under the null's "
            "definition when the errors depart from the base in one respect (ACF, tails)",
            "rows": {k: v for k, v in power.items() if not k.startswith("scale_")},
        },  # fmt: skip
        "acf_tolerance": acf_block,
        "iid_vs_correlated": {
            **iid_vs_cor,
            "paired": "common random numbers: the same innovations, filtered or not; "
            "bootstrap SE over replications, paired",
        },  # fmt: skip
        "assumptions": [
            "s39's assumptions_for_task7 1, 3, 4, 6 and 8 hold as written, on set B's run and with this JSON's values "
            "in place of s39's.",
            f"Windows (s39's assumption 2 at segment B's layout): W is the frozen configuration's, and its bar is the "
            f"one used. Segment B's interval {layout.interval_id} runs {layout.start_s:g} to {layout.end_s:g} s; "
            f"warm-up {layout.warmup_s:g} s, onset {layout.onset_s:g} s, T = 1 ms; the scored grid points run from "
            f"{layout.score_from_s:.2f} to {layout.last_grid_s:.2f} s, {n_ep} per ghost, in windows aligned to onset "
            "+ 2 s, every window counted, the last partial one included: per ghost "
            + ", ".join(
                f"{f_law[w]['windows_per_ghost']} at W = {w} s (the last of {f_law[w]['last_window_points']} points)"
                for w in f_law
            )
            + ". The last grid point is the receiver's tail before the interval's end, the tail run 3's on segment A "
            "(module docstring; Judgment).",
            "Serial correlation (s39's assumption 5, a condition): the bars hold if set B's measured F_W, for its W, "
            "is at most this JSON's acf_tolerance.f_max[W] (the JSON value governs: "
            + "; ".join(f"W = {w} s: {t['f_max']}, row {t['row']}" for w, t in at.items())
            + "); beyond it a T_W above the bar is not interpretable as a test and R-P3-5's fail consequence applies.",
            "The bars (s39's assumption 7 at segment B's layout; the JSON values govern): "
            + "; ".join(f"W = {w} s: {v:.5f}" for w, v in bar_values.items())
            + ", each the 99th percentile (numpy, linear) of the base null of T_W at segment B's layout.",
        ],
        "run_time_s": round(time.time() - t0, 1),
    }


def main(*, reps: int = s39.REPS, sens_reps: int = s39.SENS_REPS, workers: int | None = s39.WORKERS) -> Path:
    """The full null at segment B's layout, written to review/results/s46_setb_k_check_null.json through _common.save.
    Smaller counts are for tests only."""
    s39r = s39_json()
    layout = segment_b_layout(s39_result=s39r)
    return _common.save(STUDY, study(layout, s39r, reps=reps, sens_reps=sens_reps, workers=workers))


# ------------------------------------------------------------------------------------------------ set B's K check
def check_bars(bars: Mapping[str, Any]) -> None:
    """Refuse bars that are not at segment B's layout (s46's rows block: from 57 s to 118.94 s, 3 098 per ghost)."""
    rows = bars.get("rows") or {}
    want = (LAYOUT_B.score_from_s, LAYOUT_B.last_grid_s, N_EPOCHS_B)
    got = (rows.get("from_s"), rows.get("to_s"), rows.get("per_ghost"))
    if got != want:
        raise ValueError(f"bars at the layout (from, to, per ghost) {got}, not segment B's {want} (s46's): s39's are "
                         "segment A's")  # fmt: skip


def pinned_bars(run: er.E4Run, path: Path = RESULT_JSON) -> dict[str, Any]:
    """s46's JSON as set B's run pre-registered it (its started.json `s46` record's SHA-256, which
    experiments.e4.PINNED_B pins), refused unless at segment B's layout. Returned with a `pinned` entry: the file and
    the SHA-256 of the bytes read, which setb_k_check records."""
    run.check_pinned("s46", path)
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != run.preregistered["s46"]["sha256"]:
        raise er.RunRefused(f"{path} changed after its SHA-256 was checked")
    out = json.loads(raw)
    check_bars(out)
    p = path.resolve()
    return {**out, "pinned": {"path": str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(path), "sha256": sha}}


def complete_grid(large: pa.Table, *, k_large: int, t0_s: float, window_s: float) -> dict[str, dict[str, Any]]:
    """Per scored ghost ("ghost<prn>"), the K realizations' complete grid points from t0 (n_valid = k_large, the points
    s43's T_W is taken over) and the last of them, from the K check's oracle of the K realizations (KCheck.large)."""
    t = large.column("t_rx_s").to_numpy(zero_copy_only=False).astype(np.float64)
    keep = (large.column("n_valid").to_numpy(zero_copy_only=False) == k_large) & (window_of(t, t0_s, window_s) >= 0)
    ghosts = list(zip(*(large.column(c).to_pylist() for c in ("sys", "prn", "signal")), strict=True))
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(ghosts), key=lambda g: g[1]):
        sel = keep & np.array([g == key for g in ghosts])
        name = f"ghost{key[1]}"
        if name in out:
            raise RuntimeError(f"ghost {key[1]} holds two signals in the K check's oracle")
        out[name] = {"complete_grid_points": int(sel.sum()),
                     "last_complete_grid_s": round(float(t[sel].max()), 6) if sel.any() else None}  # fmt: skip
    return out


def layout_beside(per_ghost: Mapping[str, Mapping[str, Any]] | None, *, span_n_epochs: int | None) -> dict[str, Any]:
    """The data's layout against the null's, reported beside set B's K check and deciding nothing: per scored ghost
    the complete grid points and the last complete grid time (complete_grid), each against N_EPOCHS_B and segment B's
    last grid point; s43's span (n_epochs) beside. None where the check was not computed."""
    j_last = round(LAYOUT_B.last_grid_s / GRID_S)

    def as_null(g: Mapping[str, Any]) -> bool:
        last = g["last_complete_grid_s"]
        return g["complete_grid_points"] == N_EPOCHS_B and last is not None and round(last / GRID_S) == j_last

    rows = None if per_ghost is None else {k: {**g, "as_null": as_null(g)} for k, g in per_ghost.items()}
    return {
        "rule": "docs/15 section 4.5, item 30: s46's bars are read on set B's data whatever its last complete grid "
        "point; T_W is taken over the K = 51 subset's complete grid points from onset + 2 s",
        "null": {"from_s": LAYOUT_B.score_from_s, "last_grid_s": LAYOUT_B.last_grid_s, "per_ghost": N_EPOCHS_B},
        "per_ghost": rows,
        "matches": None if rows is None else all(g["as_null"] for g in rows.values()),
        "span_n_epochs": span_n_epochs,
        "span": "s43's n_epochs: the grid points from onset + 2 s to the last one any realization holds, partial "
        "ones included",
        "decides": "nothing: item 30; the K check is not computed only for item 24's reasons",
    }  # fmt: skip


def setb_k_check(
    run: er.E4Run,
    bars: Mapping[str, Any],
    *,
    window_s: float,
    k_small: int = s39.K_SMALL,
    k_large: int = s39.K_LARGE,
) -> dict[str, Any]:
    """The K check on set B's run (module docstring): s43's K check at the frozen W with s46's bars (`bars`, s46's
    JSON: bars.T_W["<W>"], bars.per_row, acf_tolerance.f_max["<W>"]; from pinned_bars, whose file and SHA-256 the
    record names), with what its reading does on set B and the data's layout beside it. T_W is taken over the K = 51
    subset's complete grid points from onset + 2 s, whatever set B's last one. A W without a bar raises KeyError; bars
    off segment B's layout and a run that is not set B's are refused."""
    if run.spec.get("config_set") != SEGMENT:
        raise er.RunRefused(f"run {run.run_id}: configuration set {run.spec.get('config_set')!r}, not set B's")
    check_bars(bars)
    kc = s43.k_check(run, window_s, bars, k_small=k_small, k_large=k_large)
    rec = dict(kc.record)
    reading = str(rec["reading"])
    passes = reading == "pass" and rec["computed"] is True
    per_ghost = None
    if kc.large is not None:
        t0 = run.units[rec["units"][0]].first_target_s
        per_ghost = complete_grid(kc.large, k_large=k_large, t0_s=t0, window_s=window_s)
        if sum(g["complete_grid_points"] for g in per_ghost.values()) != rec["complete_grid_points"]:
            raise RuntimeError(
                f"the ghosts' complete grid points {per_ghost} are not s43's {rec['complete_grid_points']}"
            )
    pin = bars.get("pinned")
    rec.update(
        decides=DECIDES,
        passes=passes,
        h3_oracle_endpoints="confirmatory" if passes else "exploratory",
        consequence=CONSEQUENCE[reading],
        bars_source={
            "path": pin["path"] if pin else None,
            "sha256": pin["sha256"] if pin else None,
            "pinned": pin is not None,
            "rows": dict(bars["rows"]),
        },
        layout=layout_beside(per_ghost, span_n_epochs=rec.get("n_epochs")),
    )
    return rec


if __name__ == "__main__":
    main()
