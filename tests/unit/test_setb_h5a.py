"""H5a on set B (review/_setb_h5a.py): the SPP refuses a tracked satellite without a broadcast record (a synthetic
broadcast orbit and synthetic observables), the ephemerides are the admission spec's, and the module never names a
held-out path. Every test runs under the open-refusal fixture (tests/unit/setb_synth.py); no set B data and no real
ephemeris are read.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from gnssaudit.geometry import WEEK_S, Ephemerides, KeplerEphemeris, geodetic_to_ecef, geometric_range, sat_pos_clock
from gnssaudit.io.rinex import gps_seconds
from gnssaudit.io.schemas import OBS_EPOCH_SAT, build
from gnssaudit.signals import C_M_S, wavelength_m
from review import _setb_h5a as h5
from tests.unit import setb_synth as sb

refuse_outside = sb.refuse_outside  # the fixture, registered in this module by name
pytestmark = pytest.mark.usefixtures("refuse_outside")
LAM = wavelength_m("G", "1C")


# ------------------------------------------------------------------------------- the real satellites' geometry
def kepler(prn: int, omega0: float, m0: float, toe_s: float) -> KeplerEphemeris:
    week, sow = divmod(toe_s, WEEK_S)
    return KeplerEphemeris(sys="G", prn=prn, toc_s=toe_s, af0=1e-5 * prn, af1=1e-12, af2=0.0, crs=10.0,
                           delta_n=4.5e-9, m0=m0, cuc=1e-6, e=0.01, cus=5e-6, sqrt_a=5153.7, toe_sow=sow, cic=1e-8,
                           omega0=omega0, cis=-1e-8, i0=0.96, crc=200.0, omega=0.5, omega_dot=-8e-9, idot=1e-10,
                           week=int(week), health=0)  # fmt: skip


DAY = gps_seconds(2023, 9, 20, 0, 0, 0.0)
T_GPS0 = DAY + 9 * 3600.0
RX = geodetic_to_ecef(np.radians(60.16), np.radians(24.95), 40.0)


def visible_sky() -> Ephemerides:
    """Synthetic broadcast records (none real) of a 24-slot constellation, 6 planes 60 degrees apart with 4 slots each,
    kept where the satellite is above 10 degrees at RX at T_GPS0: 7 satellites, from 11 to 73 degrees."""
    recs = [kepler(1 + 4 * p + s, p * np.pi / 3, s * np.pi / 2 + p * np.pi / 12, T_GPS0 - 600.0)
            for p in range(6) for s in range(4)]  # fmt: skip
    return Ephemerides([r for r in recs if h5.elevation_deg(RX, sat_pos_clock(r, T_GPS0)[0]) > 10.0])


def dump_obs(eph: Ephemerides, n_epochs: int, *, b_s: float, n_ch: int, channels: Mapping[int, int],
             reported: Mapping[int, int] | None = None) -> pa.Table:  # fmt: skip
    """Observables in the dump's form (rows in file order, n_ch per epoch, RX time as t_gps_s): exact pseudoranges and
    carrier phases (lambda Phi = rho + c (b - dt_sat) + N lambda) of a static receiver at RX with clock offset b_s.
    `reported` replaces a channel's PRN column (a receiver reporting another satellite there)."""
    cols: dict[str, list[Any]] = {k: [] for k in ("t", "prn", "pr", "cp", "valid")}
    for i in range(n_epochs):
        t_true = T_GPS0 + 0.02 * i
        for ch in range(n_ch):
            prn = channels.get(ch, 0)
            cols["t"].append(t_true + b_s - DAY + (DAY % WEEK_S))  # TOW of the receiver's time tag
            cols["prn"].append((reported or {}).get(ch, prn))
            if prn == 0:
                cols["pr"].append(np.nan)
                cols["cp"].append(np.nan)
                cols["valid"].append(False)
                continue
            rec = eph.select("G", prn, t_true)
            rho, clk = geometric_range(rec, RX, t_true)
            cols["pr"].append(rho + C_M_S * (b_s - clk))
            cols["cp"].append((rho + C_M_S * (b_s - clk)) / LAM + 1000.0 * prn)
            cols["valid"].append(True)
    n = len(cols["t"])
    return build(OBS_EPOCH_SAT, {**dict.fromkeys(OBS_EPOCH_SAT.names), "source_id": ["s"] * n,
                                 "receiver_id": ["r"] * n, "t_gps_s": np.array(cols["t"]), "sys": ["G"] * n,
                                 "prn": np.array(cols["prn"], dtype=np.int16), "signal": ["1C"] * n,
                                 "pr_m": np.array(cols["pr"]), "cp_cyc": np.array(cols["cp"]),
                                 "valid": np.array(cols["valid"])}, n)  # fmt: skip


def broadcast_unit(tmp_path: Path, obs: pa.Table, n_ch: int, prns: list[int]) -> tuple[Any, Any]:
    """A unit and a run, stand-ins of what Broadcast reads: the unit's obs.parquet in the dump's form, its epochs on the
    twin's sample counter (an identity clock at 1 MS/s, epoch i at (i + 1) x 20 ms)."""
    pq.write_table(obs, tmp_path / "obs.parquet")
    seg = SimpleNamespace(channels={0: ("G", "1C", 32), **{ch + 1: ("G", "1C", p) for ch, p in enumerate(prns)}})
    u = SimpleNamespace(name="B-clean-data-r1", dir=tmp_path, segment="B", files=frozenset({"obs.parquet"}),
                        record={"clock": {"fs_native_hz": 1e6, "sample_start": 0, "decim": 1, "delay": 0.0}},
                        real_ch=tuple(range(1, n_ch)), first_target_s=0.02, end_s=1.5,
                        channels={ch: SimpleNamespace(present=True) for ch in seg.channels})  # fmt: skip
    run = cast(Any, SimpleNamespace(segments={"B": seg}, select=lambda block: [u] if block == "clean" else []))
    return u, run


def drop_record(eph: Ephemerides, prn: int) -> Ephemerides:
    """eph without satellite prn's broadcast records: a tracked satellite with no healthy record at the epoch."""
    return Ephemerides([eph.select(s, p, T_GPS0) for s, p in eph.satellites() if p != prn])


def recordless(tmp_path: Path) -> tuple[h5.Broadcast, Any, Any, int]:
    """Broadcast's own sky on a stand-in clean twin (`broadcast_unit`) that tracks every visible satellite, the
    broadcast records lacking the one on channel 2; with the stand-in's unit and run, and that PRN."""
    eph = visible_sky()
    prns = [p for _, p in eph.satellites()]
    n_ch = len(prns) + 1
    obs = dump_obs(eph, 100, b_s=2.3e-4, n_ch=n_ch, channels={ch + 1: p for ch, p in enumerate(prns)})
    u, run = broadcast_unit(tmp_path, obs, n_ch, prns)
    return h5.Broadcast(drop_record(eph, prns[1]), DAY, {"nav": "synthetic, one record removed"}), u, run, prns[1]


def test_a_tracked_satellite_without_a_broadcast_record_makes_the_spp_refuse(tmp_path: Path):
    """The SPP refuses (GeometryRefused) where the geometry's KeyError would otherwise leave H5a; broadcast_real still
    drops that channel's rows, and keeps the others."""
    sky, u, run, prn = recordless(tmp_path)
    with pytest.raises(h5.GeometryRefused, match=f"no broadcast record: no healthy ephemeris for G{prn:02d}"):
        sky.position(run)
    real = sky.real(run, u, RX, np.array([0.02, 1.02]))
    assert not real[2].valid.any() and all(r.valid.all() for ch, r in real.items() if ch != 2)


def test_the_ephemerides_are_the_admission_specs_and_are_not_opened_here():
    nav, day = h5.segment_b_nav()
    spec = yaml.safe_load((sb.REPO / h5.ADMISSION_SPEC).read_text())
    assert nav == spec["sky"]["nav"] and "2023263" in nav
    assert day == gps_seconds(2023, 9, 20, 0, 0, 0.0)


def test_the_module_never_names_a_held_out_path():
    text = (sb.REPO / "review" / "_setb_h5a.py").read_text()
    assert "/srv/gnss" not in text and "JT23_16.1.1_L1_E1.iq" not in text and "survey-B" not in text
