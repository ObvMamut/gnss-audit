"""Scoring predictions against ghost truth, per window.

Ghost truth (truth/ghost.py) and a prediction table from the same tracking dump hold the same records at the same stamp
time t_rx_s, so they are joined by exact equality of (sys, prn, signal, t_rx_s), never by nearest time or interpolation.
Per channel, the record scored at grid point round(t / grid_s) grid_s is the one nearest it within half a record
(`grid_records`), when its truth is valid and not transient and every model has a valid prediction there with a finite
positive scale, so the models of one call are paired. Slips are scored wherever ghost truth survives them, under the
predictive alone (Student-t for nu > 0, Gaussian for nu = 0): no model has a slip probability, so p_slip > 0 is refused.

Window j holds the grid records stamped (t_rx_s, not grid time) in [t0 + j W, t0 + (j + 1) W), t0 = onset + settle, the
span a window-constant sigma-hat is broadcast to; earlier ones are not scored. Window j is the same span in every
realization, the crossed bootstrap's time axis (oracle_cal.window_oracle, keyed by grid time, differs by at most one
grid point per boundary). Every epoch of
a window shares sigma-hat's error, so the bootstrap resamples windows, never epochs, and only per-window sufficient
statistics (`WindowStats`) are kept.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace

import numpy as np
import pyarrow as pa
from numpy.typing import ArrayLike, NDArray

from gnssaudit.eval import scores
from gnssaudit.eval.bootstrap import Crossed, crossed_replicates
from gnssaudit.io.schemas import PREDICTION, TRUTH_EPOCH_SAT, validate

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

GRID_S = 0.02  # the 20 ms grid
RECORD_S = 1e-3  # C/A records at T = 1 ms
COVERAGE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.68, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)  # nominal levels p of c(p)
PIT_BINS = 10
QUANTITIES = ("w2", "log_score", "crps", "scale", "scale2", "nu")
_EPS = 1e-9  # in windows: a time on a window boundary starts the next window


def grid_records(t: ArrayLike, grid_s: float = GRID_S, record_s: float = RECORD_S) -> BoolArray:
    """Per record of one channel: whether it is the record nearest its grid point round(t / grid_s) grid_s, within
    record_s / 2 of it (of two equally near, the first). At most one record per grid point; a grid point may have
    none."""
    t = np.asarray(t, dtype=np.float64)
    grid = np.rint(t / grid_s)
    off = np.abs(t - grid * grid_s)
    idx = np.flatnonzero(off <= record_s / 2)
    idx = idx[np.lexsort((idx, off[idx], grid[idx]))]  # by grid point, then distance, then record order
    first = np.ones(idx.size, dtype=bool)
    first[1:] = grid[idx][1:] != grid[idx][:-1]
    out = np.zeros(t.size, dtype=bool)
    out[idx[first]] = True
    return out


CHANNEL = ("sys", "prn", "signal")


def _encoded(table: pa.Table, column: str) -> tuple[IntArray, list[object]]:
    """A column's dictionary codes per row and its distinct values, in order of first appearance."""
    d = table.column(column).combine_chunks().dictionary_encode()
    if d.indices.null_count:
        raise ValueError(f"column {column} has nulls")
    return d.indices.to_numpy(zero_copy_only=False).astype(np.int64), d.dictionary.to_pylist()


def _groups(table: pa.Table, columns: Sequence[str]) -> dict[tuple[object, ...], IntArray]:
    """Row indices (in table order) per distinct tuple of `columns`, by one encoding pass over the table."""
    code = np.zeros(table.num_rows, dtype=np.int64)
    values = []
    for c in columns:
        idx, vals = _encoded(table, c)
        code = code * max(len(vals), 1) + idx
        values.append(vals)
    order = np.argsort(code, kind="stable")
    uniq, start = np.unique(code[order], return_index=True)
    out: dict[tuple[object, ...], IntArray] = {}
    for u, rows in zip(uniq.tolist(), np.split(order, start[1:]), strict=True):
        key: list[object] = []
        for vals in reversed(values):
            u, i = divmod(u, len(vals))
            key.append(vals[i])
        out[tuple(reversed(key))] = rows
    return out


def snap_to_grid(truth: pa.Table, grid_s: float = GRID_S, record_s: float = RECORD_S) -> pa.Table:
    """Each channel's grid records (grid_records), their time replaced by the grid time round(t / grid_s) grid_s, so
    that realizations whose records differ by fractions of a record share their keys (experiments/e2.py _snapped,
    per channel)."""
    truth = validate(truth, TRUTH_EPOCH_SAT)
    t = truth.column("t_rx_s").to_numpy()
    keep = np.zeros(t.size, dtype=bool)
    for rows in _groups(truth, CHANNEL).values():
        keep[rows[grid_records(t[rows], grid_s, record_s)]] = True
    out = truth.filter(pa.array(keep))
    grid = np.rint(t[keep] / grid_s) * grid_s
    return out.set_column(out.schema.get_field_index("t_rx_s"), "t_rx_s", pa.array(grid, pa.float64()))


def window_of(t: ArrayLike, t0_s: float, window_s: float) -> IntArray:
    """The window index of times (negative before t0): floor((t - t0) / W)."""
    return np.floor((np.asarray(t) - t0_s) / window_s + _EPS).astype(np.int64)


@dataclass(frozen=True)
class WindowStats:
    """Per-window sufficient statistics. A row is one channel's window in one realization; per-model fields have shape
    (models, rows, ...).

    n_grid counts the window's grid records, n those scored (the same for every model). The sums run over the n:
    e^2 (cycles^2), w^2 with w = e / sigma-hat, the log score (nats, scale in cycles), sigma-hat, sigma-hat^2 and nu;
    the CRPS's (cycles) runs over the n_crps where every model's CRPS is defined (a Student-t needs nu > 1), so it stays
    paired. covered counts |e| <= q_p sigma-hat per level p; pit counts the PIT in PIT_BINS equal bins. Pooled values
    are sum w x / sum w n (n_crps for the CRPS), under unit weights or a bootstrap replicate's.
    """

    models: tuple[str, ...]
    t0_s: float
    window_s: float
    grid_s: float
    sys: NDArray[np.str_]
    prn: IntArray
    signal: NDArray[np.str_]
    realization: IntArray
    window: IntArray
    n_grid: IntArray
    n: IntArray
    n_crps: IntArray  # records of n where every model's CRPS is defined
    sum_e2: FloatArray
    sum_w2: FloatArray
    sum_log_score: FloatArray
    sum_crps: FloatArray
    sum_scale: FloatArray  # its pooled mean, mean("scale", model), is the model's sharpness
    sum_scale2: FloatArray
    sum_nu: FloatArray
    covered: IntArray  # (models, rows, len(COVERAGE_LEVELS))
    pit: IntArray  # (models, rows, PIT_BINS)
    crps_undefined: IntArray  # (models, rows): records of n where the model's CRPS is undefined

    @property
    def rows(self) -> int:
        return int(self.n.size)

    def _model(self, model: str) -> int:
        if model not in self.models:
            raise KeyError(f"model {model!r} is not among {self.models}")
        return self.models.index(model)

    def _w(self, weights: NDArray[np.integer] | None) -> FloatArray:
        if weights is None:
            return np.ones(self.rows)
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.rows,):
            raise ValueError(f"{w.size} weights for {self.rows} rows")
        return w

    def _ratio(self, num: FloatArray | float, w: FloatArray, count: IntArray | None = None) -> FloatArray:
        den = float(w @ (self.n if count is None else count))
        return np.asarray(num, dtype=np.float64) / den if den > 0 else np.full(np.shape(num), np.nan)

    def _sums(self, quantity: str) -> FloatArray:
        if quantity not in QUANTITIES:
            raise KeyError(f"quantity {quantity!r} is not one of {QUANTITIES}")
        return getattr(self, f"sum_{quantity}")

    def _count(self, quantity: str) -> IntArray:
        """The records a quantity's sums run over: n, or n_crps for the CRPS."""
        return self.n_crps if quantity == "crps" else self.n

    def mean(self, quantity: str, model: str, weights: NDArray[np.integer] | None = None) -> float:
        """Pooled mean over the scored epochs of a quantity in QUANTITIES."""
        w = self._w(weights)
        return float(self._ratio(w @ self._sums(quantity)[self._model(model)], w, self._count(quantity)))

    def paired(self, quantity: str, a: str, b: str, weights: NDArray[np.integer] | None = None) -> float:
        """Mean over the same epochs of quantity(a) - quantity(b): negative log score or CRPS favours a."""
        w = self._w(weights)
        s = self._sums(quantity)
        return float(self._ratio(w @ (s[self._model(a)] - s[self._model(b)]), w, self._count(quantity)))

    def coverage(self, model: str, weights: NDArray[np.integer] | None = None) -> FloatArray:
        """c(p) at COVERAGE_LEVELS."""
        w = self._w(weights)
        return self._ratio(w @ self.covered[self._model(model)], w)

    def pit_frequency(self, model: str, weights: NDArray[np.integer] | None = None) -> FloatArray:
        w = self._w(weights)
        return self._ratio(w @ self.pit[self._model(model)], w)

    def excluded_fraction(self, weights: NDArray[np.integer] | None = None) -> float:
        """Share of grid records not scored: no valid truth, or a model without a valid prediction."""
        w = self._w(weights)
        grid = float(w @ self.n_grid)
        return float(1.0 - (w @ self.n) / grid) if grid > 0 else float("nan")

    def per_row(self, quantity: str, model: str) -> FloatArray:
        """Each row's mean of a quantity (NaN where nothing is scored); for IW, scale2 is the window's sigma-hat^2."""
        s, n = self._sums(quantity)[self._model(model)], self._count(quantity)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, s / n, np.nan)

    def take(self, mask: BoolArray | IntArray) -> WindowStats:
        """The rows `mask` selects (for example one split's realizations)."""
        sel = np.asarray(mask)
        per_row = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in _META}
        return replace(self, **{k: v[:, sel] if k in _PER_MODEL else v[sel] for k, v in per_row.items()})

    @classmethod
    def concat(cls, parts: Sequence[WindowStats]) -> WindowStats:
        """Rows of several calls (realizations, recordings), which must share models, levels and windows."""
        if not parts:
            raise ValueError("nothing to concatenate")
        head = parts[0]
        for p in parts[1:]:
            if p.models != head.models:
                raise ValueError(f"models differ: {p.models} against {head.models}")
            if (p.t0_s, p.window_s, p.grid_s) != (head.t0_s, head.window_s, head.grid_s):
                raise ValueError("the parts' windows differ (t0, W or grid)")
        joined = {
            f.name: np.concatenate([getattr(p, f.name) for p in parts], axis=1 if f.name in _PER_MODEL else 0)
            for f in fields(cls)
            if f.name not in _META
        }
        keys = list(zip(*(joined[k].tolist() for k in ("realization", "sys", "prn", "signal", "window")), strict=True))
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate (realization, channel, window) rows: a realization scored twice, or two "
                             "realizations under one label")  # fmt: skip
        return replace(head, **joined)

    def design(self, block_windows: int, stratum: IntArray | None = None) -> Crossed:
        """The crossed realization x window-block design of these rows (eval.bootstrap.Crossed)."""
        return Crossed(realization=self.realization, window=self.window, block_windows=block_windows,
                       stratum=stratum)  # fmt: skip


_META = ("models", "t0_s", "window_s", "grid_s")
_PER_MODEL = ("sum_w2", "sum_log_score", "sum_crps", "sum_scale", "sum_scale2", "sum_nu", "covered", "pit",
              "crps_undefined")  # fmt: skip


def _quantiles(nu: FloatArray) -> FloatArray:
    """Two-sided q_p for each level and record, computed once per distinct nu (IW's nu is constant per window)."""
    uniq, inv = np.unique(nu, return_inverse=True)
    return np.stack([scores.two_sided_quantile(p, uniq)[inv] for p in COVERAGE_LEVELS], axis=-1)


def score_windows(
    pred: pa.Table,
    truth: pa.Table,
    *,
    onset_s: float,
    settle_s: float,
    window_s: float,
    realization: int,
    grid_s: float = GRID_S,
    record_s: float = RECORD_S,
) -> WindowStats:
    """Per-window sufficient statistics of every model in `pred` (PREDICTION) against `truth` (TRUTH_EPOCH_SAT; ghost
    truth of one realization, a single truth_id, any number of ghost channels), as the module docstring defines them.
    Rows are the windows of each truth channel holding at least one grid record, labelled `realization` (required:
    the crossed bootstrap draws realizations by this label). A model with no valid prediction at any grid record of a
    truth channel is refused: scored with the others it would empty that channel for every model."""
    pred = validate(pred, PREDICTION)
    truth = validate(truth, TRUTH_EPOCH_SAT)
    truth_ids = _encoded(truth, "truth_id")[1]
    if len(truth_ids) > 1:
        raise ValueError(f"truth of one realization per call, got truth_ids {truth_ids}")
    p_slip = pred.column("p_slip").to_numpy(zero_copy_only=False).astype(np.float64)
    if np.any(np.nan_to_num(p_slip) > 0):
        raise ValueError("predictions with p_slip > 0: the mixture predictive is not scored here")
    models = tuple(str(m) for m in _encoded(pred, "model_id")[1])
    if not models:
        raise ValueError("no predictions")
    t0 = onset_s + settle_s
    tt, te = truth.column("t_rx_s").to_numpy(), truth.column("e_cyc").to_numpy(zero_copy_only=False)
    t_ok = truth.column("valid").to_numpy(zero_copy_only=False) & ~truth.column("transient").to_numpy(
        zero_copy_only=False
    )
    pt, ps = pred.column("t_rx_s").to_numpy(), pred.column("scale_cyc").to_numpy(zero_copy_only=False)
    pnu = pred.column("nu").to_numpy(zero_copy_only=False).astype(np.float64)
    pv = pred.column("valid").to_numpy(zero_copy_only=False)
    n_m, n_lv = len(models), len(COVERAGE_LEVELS)
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("sys", "prn", "signal", "window", "n_grid", "n", "n_crps",
                                                         "sum_e2")}  # fmt: skip
    per_model: dict[str, list[np.ndarray]] = {k: [] for k in _PER_MODEL}
    pred_rows = _groups(pred, (*CHANNEL, "model_id"))
    for ch, rows in _groups(truth, CHANNEL).items():
        t = tt[rows]
        if np.unique(t).size != t.size:
            raise ValueError(f"duplicate truth records in channel {ch}")
        idx = np.flatnonzero(grid_records(t, grid_s, record_s) & (window_of(t, t0, window_s) >= 0))
        if not idx.size:
            continue
        win = window_of(t[idx], t0, window_s)
        tk, e = t[idx], te[rows[idx]]
        ok = t_ok[rows[idx]] & np.isfinite(e)
        scale, nu = np.full((n_m, idx.size), np.nan), np.full((n_m, idx.size), np.nan)
        for mi, model in enumerate(models):
            prow = pred_rows.get((*ch, model), np.zeros(0, dtype=np.int64))
            if not prow.size:
                raise ValueError(f"model {model!r} has no prediction in truth channel {ch}")
            prow = prow[np.argsort(pt[prow], kind="stable")]
            ts = pt[prow]
            if np.any(np.diff(ts) == 0):
                raise ValueError(f"duplicate predictions of model {model!r} in channel {ch}")
            src = prow[np.clip(np.searchsorted(ts, tk), 0, ts.size - 1)]
            hit = pt[src] == tk
            if not hit.any():
                raise ValueError(f"model {model!r}: no prediction in channel {ch} at its grid records' stamp times; "
                                 "truth and predictions must come from one tracking dump")  # fmt: skip
            good = hit & pv[src] & np.isfinite(ps[src]) & (ps[src] > 0)
            if not good.any():
                raise ValueError(f"model {model!r} has no valid prediction at any grid record of channel {ch} "
                                 "from onset + settle: it would empty the channel for every model scored with "
                                 "it")  # fmt: skip
            if np.any(good & ~np.isfinite(pnu[src])):
                raise ValueError(f"model {model!r}: a valid prediction without a finite nu in channel {ch}")
            scale[mi, good], nu[mi, good] = ps[src][good], pnu[src][good]
            ok &= good
        uw, inv = np.unique(win, return_inverse=True)
        nr = uw.size
        out["sys"].append(np.full(nr, ch[0]))
        out["prn"].append(np.full(nr, ch[1], dtype=np.int64))
        out["signal"].append(np.full(nr, ch[2]))
        out["window"].append(uw.astype(np.int64))
        out["n_grid"].append(np.bincount(inv, minlength=nr).astype(np.int64))
        io, eo = inv[ok], e[ok]
        out["n"].append(np.bincount(io, minlength=nr).astype(np.int64))
        defined = np.array([scores.crps_defined(nu[mi, ok]) for mi in range(n_m)])
        dc = defined.all(axis=0)  # the CRPS's records: every model's defined
        out["n_crps"].append(np.bincount(io[dc], minlength=nr).astype(np.int64))
        out["sum_e2"].append(np.bincount(io, weights=eo**2, minlength=nr))
        sums = {k: np.zeros((n_m, nr)) for k in _PER_MODEL[:6]}
        cov = np.zeros((n_m, nr, n_lv), dtype=np.int64)
        pit = np.zeros((n_m, nr, PIT_BINS), dtype=np.int64)
        undefined = np.zeros((n_m, nr), dtype=np.int64)
        for mi in range(n_m):
            s, v = scale[mi, ok], nu[mi, ok]
            for name, x in (("sum_w2", (eo / s) ** 2), ("sum_log_score", scores.log_score(eo, s, v)),
                            ("sum_scale", s), ("sum_scale2", s**2), ("sum_nu", v)):  # fmt: skip
                sums[name][mi] = np.bincount(io, weights=x, minlength=nr)
            sums["sum_crps"][mi] = np.bincount(io[dc], weights=scores.crps(eo[dc], s[dc], v[dc]), minlength=nr)
            undefined[mi] = np.bincount(io[~defined[mi]], minlength=nr)
            inside = np.abs(eo)[:, None] <= _quantiles(v) * s[:, None]
            for li in range(n_lv):
                cov[mi, :, li] = np.bincount(io, weights=inside[:, li], minlength=nr).astype(np.int64)
            b = np.clip(np.floor(scores.pit(eo, s, v) * PIT_BINS), 0, PIT_BINS - 1).astype(np.int64)
            pit[mi] = np.bincount(io * PIT_BINS + b, minlength=nr * PIT_BINS).reshape(nr, PIT_BINS)
        for name in _PER_MODEL[:6]:
            per_model[name].append(sums[name])
        per_model["covered"].append(cov)
        per_model["pit"].append(pit)
        per_model["crps_undefined"].append(undefined)
    if not out["n"]:
        raise ValueError(f"no grid record at or after onset + settle = {t0} s")
    cat = {k: np.concatenate(v) for k, v in out.items()}
    return WindowStats(
        models=models, t0_s=t0, window_s=window_s, grid_s=grid_s, sys=cat["sys"], prn=cat["prn"],
        signal=cat["signal"], realization=np.full(cat["n"].size, realization, dtype=np.int64), window=cat["window"],
        n_grid=cat["n_grid"], n=cat["n"], n_crps=cat["n_crps"], sum_e2=cat["sum_e2"],
        **{k: np.concatenate(v, axis=1) for k, v in per_model.items()},
    )  # fmt: skip


# --------------------------------------------------------------------------------------------- reliability, PIT
@dataclass(frozen=True)
class Band:
    x: FloatArray  # nominal levels (reliability) or left bin edges (PIT)
    estimate: FloatArray
    lo: FloatArray
    hi: FloatArray


def _band(
    stats: WindowStats,
    design: Crossed,
    f: Callable[[IntArray | None], FloatArray],
    x: FloatArray,
    n_boot: int,
    seed: int,
    level: float,
) -> Band:
    if np.asarray(design.realization).size != stats.rows:
        raise ValueError(f"the design has {np.asarray(design.realization).size} rows, the statistics {stats.rows}")
    reps = crossed_replicates(f, design, n_boot, seed)
    a = (1 - level) / 2
    return Band(x, f(None), np.quantile(reps, a, axis=0), np.quantile(reps, 1 - a, axis=0))


def reliability(
    stats: WindowStats, model: str, design: Crossed, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> Band:
    """Reliability-diagram data: observed c(p) against nominal p at COVERAGE_LEVELS, with crossed-bootstrap bands."""
    x = np.asarray(COVERAGE_LEVELS, dtype=np.float64)
    return _band(stats, design, lambda w: stats.coverage(model, w), x, n_boot, seed, level)


def pit_histogram(
    stats: WindowStats, model: str, design: Crossed, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> Band:
    """PIT histogram data: the frequency per bin (left edges in x), with crossed-bootstrap bands. A calibrated
    predictive has 1 / PIT_BINS in every bin; a U shape is overconfidence. Data only."""
    x = np.arange(PIT_BINS, dtype=np.float64) / PIT_BINS
    return _band(stats, design, lambda w: stats.pit_frequency(model, w), x, n_boot, seed, level)
