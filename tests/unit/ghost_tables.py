"""Synthetic ghost-truth and prediction tables for the scoring tests (TRUTH_EPOCH_SAT and PREDICTION rows)."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
from numpy.typing import ArrayLike

from gnssaudit.io.schemas import PREDICTION, TRUTH_EPOCH_SAT, build


def truth_table(
    t: ArrayLike,
    e: ArrayLike,
    *,
    prn: int,
    valid: ArrayLike | None = None,
    transient: ArrayLike | None = None,
    truth_id: str = "r0",
) -> pa.Table:
    t = np.asarray(t, dtype=np.float64)
    n = t.size
    return build(TRUTH_EPOCH_SAT, {
        "truth_id": [truth_id] * n, "kind": ["ghost"] * n, "sys": ["G"] * n, "prn": np.full(n, prn, np.int16),
        "signal": ["1C"] * n, "t_rx_s": t, "e_cyc": np.asarray(e, dtype=np.float64),
        "slip_count": np.zeros(n, np.int16), "arc_id": np.zeros(n, np.int32),
        "transient": np.zeros(n, bool) if transient is None else np.asarray(transient, bool),
        "valid": np.ones(n, bool) if valid is None else np.asarray(valid, bool), "regime": np.zeros(n, np.uint8),
    }, n)  # fmt: skip


def pred_table(
    t: ArrayLike,
    scale: ArrayLike,
    nu: ArrayLike | float,
    *,
    prn: int,
    model: str = "IW",
    valid: ArrayLike | None = None,
    p_slip: ArrayLike | None = None,
    run_id: str = "r0",
) -> pa.Table:
    t = np.asarray(t, dtype=np.float64)
    n = t.size
    s = np.asarray(scale, dtype=np.float64)
    return build(PREDICTION, {
        "model_id": [model] * n, "model_version": ["test"] * n, "run_id": [run_id] * n, "sys": ["G"] * n,
        "prn": np.full(n, prn, np.int16), "signal": ["1C"] * n, "t_rx_s": t, "scale_cyc": s,
        "nu": np.broadcast_to(np.asarray(nu, dtype=np.float64), (n,)).copy(), "p_slip": p_slip,
        "valid": np.isfinite(s) if valid is None else np.asarray(valid, bool), "flags": np.zeros(n, np.uint32),
    }, n)  # fmt: skip
