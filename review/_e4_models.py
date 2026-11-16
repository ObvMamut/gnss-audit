"""Every model's prediction on one E4 unit, and their paired scoring (shared by s40 and s43).

It reads a unit only through the run loader (`review._e4_run`), so nothing reaches it that the loader has not verified
and nothing of segment B is opened. A unit's rows (`unit_inputs`) are its scored ghosts' 20 ms grid records
(`eval.ghost_scoring.grid_records` on each ghost's own-track truth) from onset + settle, the scorer's t0, over a span
of whole windows. Each row is one record: its own stamp time (truth and dump share t_rx_s bit for bit, so predictions
and truth join exactly, as `score_windows` requires), the record's reported C/N0 from the dump, the nominal elevation
of 90 degrees (B2) and the truth there, valid where it is valid, not transient and finite.

The models (MODELS, from `uq.baselines`): IW, `uq.iw.iw_windows_multi` on every kept channel (the common mode reads
them all), estimated on the scored ghosts at `e4.iw_targets`, at any `uq.iw.IWConfig`, sigma-hat broadcast to its
window's rows; B1, C_i fitted on the clean twins (`fit_b1_constant`); B2, at the nominal elevation of 90 degrees, its
most favourable; B3 and B3c, the reported C/N0, B_n,eff = 30.256 Hz (the default loop's) and T = 1 ms; B5, on IW's
own windows; B6 (idealised), on innovations from ghost truth (`innovations`), which no deployed model can read.
`score` scores them together on one unit's common epochs, `stack` pools cells, `replicate_weights` draws the crossed
bootstrap's weights, and `config_key`, `config_json` and `config_from_json` name and carry IW's configurations.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gnssaudit.eval import scores
from gnssaudit.eval.bootstrap import Crossed, crossed_weights
from gnssaudit.eval.ghost_scoring import (
    _PER_MODEL,
    COVERAGE_LEVELS,
    GRID_S,
    PIT_BINS,
    WindowStats,
    grid_records,
    score_windows,
)
from gnssaudit.eval.ghost_scoring import window_of as _window_of
from gnssaudit.experiments import e4
from gnssaudit.io.schemas import OBS_EPOCH_SAT, TRUTH_EPOCH_SAT, build, validate
from gnssaudit.signals import wavelength_m
from gnssaudit.uq import baselines as bl
from gnssaudit.uq.iw import IWConfig, iw_windows_multi
from gnssaudit.uq.prompts import BlockSeries, block_series
from review import _e4_run as er

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

MODELS = ("IW", "B1", "B2", "B3", "B3c", "B5", "B6")  # IW and E4's six baselines
LOOP = e4.LOOP  # E4-cal's default carrier loop, 35 Hz at T = 1 ms
T_S = e4.T_S
BN_EFF_HZ = LOOP.bn_eff_hz()  # 30.256 Hz, B3's and B3c's
B2_ELEVATION_DEG = 90.0  # B2's nominal elevation, its sharpest form
B1_REALIZATIONS = range(1, 6)  # B1's C_i from the clean twins of realizations 1-5
BAND_KEY = "G1"  # B1's key, "<sys><band>": one C_i for the receiver and band (GPS L1 C/A)
# B6 (idealised): the innovations' step, the window, the lag and the fewest innovations
B6_STEP_S, B6_WINDOW_S, B6_LAG_S, B6_MIN_COUNT = 1.0, 30.0, 1.0, 15
LAMBDA_M = wavelength_m("G", "1C")
_ERR_FIELDS = ("sys", "prn", "signal", "t_rx_s")


# ------------------------------------------------------------------------------------------------- the rows
@dataclass(frozen=True, eq=False)
class UnitInputs:
    """One unit's scored rows (module docstring) and the witness's inputs. Per row: `t` (its stamp time), `channel`
    (the ghost's), `e_cyc` and `truth_ok`; `obs` the rows as obs_epoch_sat (model inputs), `truth` the same rows'
    truth (score_windows' input). `tables` are the kept channels as the witness reads them (`E4Run.iw_series`),
    `series` their block series; `full_truth` each scored ghost's whole own-track truth (B6's innovations). `span` is
    (W, n): the rows are those score_windows puts in windows 0 to n - 1 of W from t0; None for every record from t0.
    `missing` names the scored ghosts not scored here, with the reason."""

    unit: er.E4Unit
    t0_s: float
    span: tuple[float, int] | None
    ghosts: tuple[int, ...]
    missing: Mapping[int, str]
    prn_of: Mapping[int, int]
    tables: Mapping[int, pa.Table]
    series: Mapping[int, BlockSeries]
    full_truth: Mapping[int, pa.Table]
    truth: pa.Table
    obs: pa.Table
    t: FloatArray
    channel: IntArray
    e_cyc: FloatArray
    truth_ok: BoolArray


def _bools(table: pa.Table, name: str) -> BoolArray:
    return np.asarray(table.column(name).to_numpy(zero_copy_only=False), dtype=bool)


def _floats(table: pa.Table, name: str) -> FloatArray:
    return np.asarray(table.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)


def settled(truth: pa.Table) -> BoolArray:
    """Truth that holds: valid, not transient, finite (as score_windows reads it)."""
    return _bools(truth, "valid") & ~_bools(truth, "transient") & np.isfinite(_floats(truth, "e_cyc"))


def in_span(t: FloatArray, t0_s: float, span: tuple[float, int] | None) -> BoolArray:
    """Records score_windows puts in windows 0 .. n - 1 of W from t0 (its own window_of), or at or after t0."""
    if span is None:
        return _window_of(t, t0_s, 1.0) >= 0
    w, n = span
    j = _window_of(t, t0_s, w)
    return (j >= 0) & (j < n)


def _record_values(table: pa.Table, t: FloatArray, name: str) -> FloatArray:
    """A column of the dump at the records stamped t (exact equality: the truth is computed on that dump)."""
    st = _floats(table, "t_rx_s")
    idx = np.clip(np.searchsorted(st, t), 0, max(st.size - 1, 0))
    if st.size == 0 or not np.array_equal(st[idx], t):
        raise ValueError("the truth's records are not the dump's: their stamp times differ")
    return _floats(table, name)[idx]


def unit_inputs(run: er.E4Run, unit: er.E4Unit | str, *, span: tuple[float, int] | None = None) -> UnitInputs:
    """The unit's scored rows over `span` (module docstring), and the witness's inputs."""
    u = run.units[unit] if isinstance(unit, str) else unit
    tables = {ch: run.iw_series(u, ch) for ch, f in sorted(u.channels.items()) if f.present}
    missing: dict[int, str] = {}
    ghosts: list[int] = []
    full: dict[int, pa.Table] = {}
    for g in u.scored_ghost_ch:
        if g not in tables:
            missing[g] = "not kept (unlocked at the warm-up)"
        elif f"ghost_truth_ch{g}.parquet" not in u.files:
            missing[g] = "no ghost truth"
        else:
            ghosts.append(g)
            full[g] = run.truth(u, g)
    t0 = u.first_target_s
    parts, cn0 = [], []
    for g in ghosts:
        tr = full[g]
        t = _floats(tr, "t_rx_s")
        keep = grid_records(t) & in_span(t, t0, span)
        part = tr.filter(pa.array(keep))
        parts.append(part)
        cn0.append(_record_values(tables[g], _floats(part, "t_rx_s"), "cn0_dbhz"))
    truth = pa.concat_tables(parts) if parts else TRUTH_EPOCH_SAT.empty_table()
    truth = validate(truth, TRUTH_EPOCH_SAT)
    n = truth.num_rows
    t_rows = _floats(truth, "t_rx_s")
    obs = build(OBS_EPOCH_SAT, {
        **dict.fromkeys(OBS_EPOCH_SAT.names), "source_id": [u.name] * n, "receiver_id": ["e4"] * n,
        "t_gps_s": t_rows, "sys": truth.column("sys"), "prn": truth.column("prn"), "signal": truth.column("signal"),
        "cn0_dbhz": np.concatenate(cn0) if cn0 else np.zeros(0), "elev_deg": np.full(n, B2_ELEVATION_DEG),
        "valid": np.ones(n, dtype=bool),
    }, n)  # fmt: skip
    channel = np.concatenate([np.full(p.num_rows, g, dtype=np.int64) for g, p in zip(ghosts, parts, strict=True)]) \
        if parts else np.zeros(0, dtype=np.int64)  # fmt: skip
    prn_of = {ch: int(f.prn) for ch, f in u.channels.items()}
    return UnitInputs(unit=u, t0_s=t0, span=span, ghosts=tuple(ghosts), missing=missing, prn_of=prn_of,
                      tables=tables, series={ch: block_series(tab) for ch, tab in tables.items()}, full_truth=full,
                      truth=truth, obs=obs, t=t_rows, channel=channel, e_cyc=_floats(truth, "e_cyc"),
                      truth_ok=settled(truth))  # fmt: skip


def targets(unit: er.E4Unit, window_s: float) -> FloatArray:
    """IW's target windows: e4.iw_targets, onset + settle on record time, every window whole before the unit's end."""
    return e4.iw_targets(unit.onset_s, unit.end_s, window_s)


# ------------------------------------------------------------------------------------------------- the models
def iw_windows(inputs: UnitInputs, cfg: IWConfig) -> pa.Table:
    """The production witness at `cfg` on the unit: every kept channel feeds it, its scored ghosts are estimated."""
    if not inputs.ghosts:
        raise ValueError(f"{inputs.unit.name}: no scored ghost to estimate ({dict(inputs.missing)})")
    return iw_windows_multi(inputs.series, targets(inputs.unit, cfg.window_s), LOOP, cfg, outputs=list(inputs.ghosts))


def fit_b1_constant(run: er.E4Run, *, realizations: Collection[int] = B1_REALIZATIONS) -> tuple[float, dict[str, Any]]:
    """B1's C_i (m^2 Hz): fit_b1 on every clean twin of the realizations, each ghost with truth, at the 20 ms
    grid records from onset + 2 s where the truth holds and the reported C/N0 is finite. NaN with no such record."""
    e_m, cn0, used = [], [], []
    for u in run.select(block="clean", realizations=realizations):
        took = False
        for g in u.ghost_ch:
            if f"ghost_truth_ch{g}.parquet" not in u.files or not u.channels[g].present:
                continue
            tr = run.truth(u, g)
            t = _floats(tr, "t_rx_s")
            keep = grid_records(t) & in_span(t, u.first_target_s, None) & settled(tr)
            c = _record_values(run.iw_series(u, g), t[keep], "cn0_dbhz").astype(np.float32).astype(np.float64)
            fin = np.isfinite(c)
            e_m.append(_floats(tr, "e_cyc")[keep][fin] * LAMBDA_M)
            cn0.append(c[fin])
            took = True
        if took:
            used.append(u.name)
    n = int(sum(x.size for x in e_m))
    c_i = bl.fit_b1(np.concatenate(e_m), np.concatenate(cn0)) if n else float("nan")
    return float(c_i), {"clean_twins": used, "epochs": n, "realizations": sorted(set(realizations)),
                        "c_i_m2hz": c_i, "band": BAND_KEY}  # fmt: skip


def innovations(inputs: UnitInputs) -> pa.Table:
    """B6's innovations: (e(t + 1 s) - e(t)) / sqrt 2 at each scored ghost's grid records, tagged t (the record's own
    time), where the truth holds at both records.

    B6 at t uses the innovations tagged in (t - 31 s, t - 1 s]; the one tagged exactly t - 1 s ends at t itself, and
    whether a record 1 s earlier is within float rounding of that bound decides if it is used: at most one of about
    1 500 innovations, so B6 may see its own epoch in 1/1 500 of its weight. That follows from lag 1 s and increments
    of 1 s, and is stated here, not corrected."""
    step = round(B6_STEP_S / GRID_S)
    cols: dict[str, list[Any]] = {k: [] for k in (*_ERR_FIELDS, "innov_cyc")}
    for g in inputs.ghosts:
        tr = inputs.full_truth[g]
        t, e, ok = _floats(tr, "t_rx_s"), _floats(tr, "e_cyc"), settled(tr)
        gi = np.flatnonzero(grid_records(t))
        k = np.rint(t[gi] / GRID_S).astype(np.int64)
        pos = np.searchsorted(k, k + step)
        has = pos < k.size
        has[has] &= k[pos[has]] == k[has] + step
        a, b = gi[has], gi[pos[has]]
        use = ok[a] & ok[b]
        a, b = a[use], b[use]
        cols["sys"] += tr.column("sys").take(pa.array(a)).to_pylist()
        cols["prn"] += tr.column("prn").take(pa.array(a)).to_pylist()
        cols["signal"] += tr.column("signal").take(pa.array(a)).to_pylist()
        cols["t_rx_s"].append(t[a])
        cols["innov_cyc"].append((e[b] - e[a]) / np.sqrt(2.0))
    return pa.table({"sys": pa.array(cols["sys"], pa.string()), "prn": pa.array(cols["prn"], pa.int16()),
                     "signal": pa.array(cols["signal"], pa.string()),
                     "t_rx_s": pa.array(np.concatenate(cols["t_rx_s"]) if cols["t_rx_s"] else [], pa.float64()),
                     "innov_cyc": pa.array(np.concatenate(cols["innov_cyc"]) if cols["innov_cyc"] else [],
                                           pa.float64())})  # fmt: skip


def predict(
    inputs: UnitInputs,
    *,
    windows: pa.Table | None = None,
    c_i: float = float("nan"),
    models: Sequence[str] = MODELS,
    iw_id: str = "IW",
) -> dict[str, pa.Table]:
    """Each model's prediction table (PREDICTION) at the unit's rows, in row order (module docstring). IW and B5 need
    `windows` (`iw_windows`), B1 its C_i (`fit_b1_constant`; NaN leaves B1 invalid everywhere). IW's model id is
    `iw_id`, so several configurations can be scored together."""
    unknown = sorted(set(models) - set(MODELS))
    if unknown:
        raise ValueError(f"unknown models {unknown}; the models are {MODELS}")
    obs = inputs.obs
    out: dict[str, pa.Table] = {}
    for m in models:
        if m in ("IW", "B5") and windows is None:
            raise ValueError(f"{m} needs IW's windows")
        if m == "IW":
            assert windows is not None
            p = bl.IWModel(windows, model_id=iw_id).predict(obs)
        elif m == "B1":
            p = bl.B1(c_i_m2hz={BAND_KEY: c_i} if np.isfinite(c_i) else {}).predict(obs)
        elif m == "B2":
            p = bl.B2().predict(obs)
        elif m in ("B3", "B3c"):
            p = bl.B3(bn_eff_hz=BN_EFF_HZ, t_s=T_S, bias_corrected=m == "B3c").predict(obs)
        elif m == "B5":
            assert windows is not None
            p = bl.B5(windows, bn_eff_hz=BN_EFF_HZ, t_s=T_S).predict(obs)
        else:
            p = bl.B6(innovations(inputs), window_s=B6_WINDOW_S, lag_s=B6_LAG_S, min_count=B6_MIN_COUNT).predict(obs)
        if not np.array_equal(_floats(p, "t_rx_s"), inputs.t):
            raise RuntimeError(f"{m}'s predictions are not in the rows' order")
        out[iw_id if m == "IW" else m] = p
    return out


def valid(pred: pa.Table) -> BoolArray:
    """Where a prediction counts (score_windows' reading): a valid row with a finite, positive scale."""
    s = _floats(pred, "scale_cyc")
    with np.errstate(invalid="ignore"):
        return _bools(pred, "valid") & np.isfinite(s) & (s > 0)


# ------------------------------------------------------------------------------------------------- scoring
@dataclass(frozen=True, eq=False)
class Scored:
    """One unit's models scored together: `stats` (WindowStats, one score_windows call), `ok` (per row: a common
    epoch, scored for every model) and `ls` (per model and row, its log score -log f on the common epochs, NaN
    elsewhere)."""

    stats: WindowStats
    ok: BoolArray
    ls: Mapping[str, FloatArray]


def _empty(models: tuple[str, ...], t0: float, window_s: float, sys: str, prn: int, signal: str, realization: int,
           t: FloatArray) -> WindowStats:  # fmt: skip
    """A ghost's windows with nothing scored (n = 0), its grid records counted (n_grid)."""
    uw, cnt = np.unique(_window_of(t, t0, window_s), return_counts=True)
    r, m = uw.size, len(models)
    z = np.zeros((m, r))
    return WindowStats(
        models=models, t0_s=t0, window_s=window_s, grid_s=GRID_S, sys=np.full(r, sys), prn=np.full(r, prn,
        dtype=np.int64), signal=np.full(r, signal), realization=np.full(r, realization, dtype=np.int64),
        window=uw.astype(np.int64), n_grid=cnt.astype(np.int64), n=np.zeros(r, dtype=np.int64),
        n_crps=np.zeros(r, dtype=np.int64), sum_e2=np.zeros(r),
        sum_w2=z, sum_log_score=z.copy(), sum_crps=z.copy(), sum_scale=z.copy(), sum_scale2=z.copy(), sum_nu=z.copy(),
        covered=np.zeros((m, r, len(COVERAGE_LEVELS)), dtype=np.int64),
        pit=np.zeros((m, r, PIT_BINS), dtype=np.int64), crps_undefined=np.zeros((m, r), dtype=np.int64),
    )  # fmt: skip


def score(inputs: UnitInputs, preds: Mapping[str, pa.Table], *, window_s: float) -> Scored:
    """The models in `preds` scored together on the unit: one score_windows call, windows of `window_s` from onset +
    settle, on the common epochs (the truth holds and every model has a valid prediction).

    score_windows refuses a model with no valid prediction on a truth channel, since scored with the others it would
    empty that channel for every model; the common epochs there are none, so that ghost's windows are kept with n = 0
    (their grid records counted as excluded) and the others scored. `ls` is each model's per-epoch log score on the
    common epochs, the series a block bootstrap's block length is read on."""
    if not preds:
        raise ValueError("no model to score")
    models = tuple(preds)
    u = inputs.unit
    masks = {m: valid(p) for m, p in preds.items()}
    dead = [g for g in inputs.ghosts if any(not masks[m][inputs.channel == g].any() for m in models)]
    live = ~np.isin(inputs.channel, dead)
    parts: list[WindowStats] = []
    if live.any():
        sel = pa.array(live)
        parts.append(score_windows(pa.concat_tables([preds[m].filter(sel) for m in models]), inputs.truth.filter(sel),
                                   onset_s=u.onset_s, settle_s=inputs.t0_s - u.onset_s, window_s=window_s,
                                   realization=u.realization))  # fmt: skip
    for g in dead:
        rows = inputs.channel == g
        key = inputs.obs.filter(pa.array(rows)).slice(0, 1).to_pylist()[0]
        parts.append(_empty(models, inputs.t0_s, window_s, str(key["sys"]), int(key["prn"]), str(key["signal"]),
                            u.realization, inputs.t[rows]))  # fmt: skip
    if not parts:
        raise ValueError(f"{u.name}: no scored ghost")
    ok = inputs.truth_ok & live & np.logical_and.reduce([masks[m] for m in models])
    ls = {}
    for m in models:
        s, nu = _floats(preds[m], "scale_cyc"), _floats(preds[m], "nu")
        x = np.full(inputs.t.size, np.nan)
        x[ok] = scores.log_score(inputs.e_cyc[ok], s[ok], nu[ok])
        ls[m] = x
    return Scored(stats=stack(parts), ok=ok, ls=ls)


_META = ("models", "t0_s", "window_s", "grid_s")


def stack(parts: Sequence[WindowStats]) -> WindowStats:
    """Rows of several score_windows calls joined, which must share models, t0, W and grid.

    A class pools its cells with the realization label shared by every cell, so a replicate draws realization r
    whole; `WindowStats.concat` refuses such rows (it guards against a realization scored twice), so they are joined
    here without that check."""
    if not parts:
        raise ValueError("nothing to stack")
    head = parts[0]
    for p in parts[1:]:
        if p.models != head.models:
            raise ValueError(f"models differ: {p.models} against {head.models}")
        if (p.t0_s, p.window_s, p.grid_s) != (head.t0_s, head.window_s, head.grid_s):
            raise ValueError("the parts' windows differ (t0, W or grid)")
    joined = {f.name: np.concatenate([getattr(p, f.name) for p in parts], axis=1 if f.name in _PER_MODEL else 0)
              for f in fields(WindowStats) if f.name not in _META}  # fmt: skip
    return replace(head, **joined)


CRPS_RULE = ("the owner's decision of 10 Nov 2026, item 1: a Student-t predictive with nu <= 1 has no CRPS; those "
             "records are left out of every model's CRPS, counted per unit, model and window, and the CRPS is "
             "averaged over the records where it is defined; the log score, the paired epochs and every deciding "
             "quantity are unchanged")  # fmt: skip


def crps_undefined(st: WindowStats, **per_row: Sequence[Any]) -> list[dict[str, Any]]:
    """Per model and row with any, the scored records whose CRPS is undefined (CRPS_RULE), beside the row's scored
    records and those the CRPS is averaged over; each entry carries `per_row`'s value at its row (its cell, say)."""
    return [{**{k: v[r] for k, v in per_row.items()}, "model": st.models[m], "realization": int(st.realization[r]),
             "prn": int(st.prn[r]), "window": int(st.window[r]), "undefined": int(st.crps_undefined[m, r]),
             "scored": int(st.n[r]), "crps_scored": int(st.n_crps[r])}
            for m, r in zip(*np.nonzero(st.crps_undefined), strict=True)]  # fmt: skip


def replicate_weights(design: Crossed, n_boot: int, seed: int) -> IntArray:
    """The crossed bootstrap's weights, one row per replicate, drawn as eval.bootstrap.crossed_replicates draws them."""
    rng = np.random.default_rng(seed)
    n = np.asarray(design.realization).size
    out = np.empty((n_boot, n), dtype=np.int64)
    for b in range(n_boot):
        out[b] = crossed_weights(design, rng)
    return out


# ------------------------------------------------------------------------------------------- configurations
def config_key(cfg: IWConfig) -> str:
    """A configuration's name: W, the dynamics term (gate z, or pospart for P11), f_G / B_n,eff, amp, common mode.
    `W2-gate5-fG4-off-off` is the default."""
    dyn = f"gate{cfg.gate_z:g}" if cfg.dyn == "gate" else cfg.dyn
    return f"W{cfg.window_s:g}-{dyn}-fG{cfg.fg_mult:g}-{cfg.amp}-{cfg.common_mode}" + ("-causal" if cfg.causal else "")


def config_json(cfg: IWConfig) -> dict[str, Any]:
    """The design factors and the causal flag (the fixed settings are IWConfig's defaults)."""
    return {"key": config_key(cfg), "window_s": cfg.window_s, "dyn": cfg.dyn,
            "gate_z": cfg.gate_z if cfg.dyn == "gate" else None, "fg_mult": cfg.fg_mult, "amp": cfg.amp,
            "common_mode": cfg.common_mode, "causal": cfg.causal}  # fmt: skip


def config_from_json(d: Mapping[str, Any]) -> IWConfig:
    """config_json read back; refused if its key is not its fields'."""
    z = d.get("gate_z")
    cfg = IWConfig(window_s=float(d["window_s"]), dyn=d["dyn"], gate_z=5.0 if z is None else float(z),
                   fg_mult=float(d["fg_mult"]), amp=d["amp"], common_mode=d["common_mode"],
                   causal=bool(d.get("causal", False)))  # fmt: skip
    if "key" in d and d["key"] != config_key(cfg):
        raise ValueError(f"configuration key {d['key']!r} is not its fields' ({config_key(cfg)!r})")
    return cfg
