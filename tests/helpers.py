"""Helpers that several test modules share.

A fixture defined here applies to a test module once the module holds it by name, as in
`only_synthetic_paths = helpers.only_synthetic_paths`: pytest names a fixture after the module attribute that holds it.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from gnssaudit.io.schemas import EVENTS, TRACK_STREAM, build
from gnssaudit.truth.rxtime import TwinClock
from gnssaudit.uq.loop import CarrierLoop
from review import _common

REPO = Path(__file__).resolve().parents[1]
# What a segment B path holds in its name: the recording's file, run 3's survey of segment B, run 3's B units. A
# committed spec that names segment B (experiments/admit-fgi-jt2023-JT23_16.1.1-B.yaml) holds none of its data.
HELD_OUT_MARKS = ("JT23_16.1.1_L1_E1.iq", "survey-B", "/units/B-")
GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}


class Reached(Exception):
    """Raised by a stand-in to show that the code under test got that far."""


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def roundtrip(x: Any) -> Any:
    """x as review._common writes it and json reads it back (non-finite floats become "nan", "inf", "-inf")."""
    return json.loads(json.dumps(_common._jsonable(x)))


def no_slips() -> pa.Table:
    """An EVENTS table with no rows: no cycle slip."""
    return build(EVENTS, {c: [] for c in EVENTS.names}, 0)


def track_table(n: int, **cols: object) -> pa.Table:
    """A TRACK_STREAM table of n records: the columns given, every other column null."""
    return build(TRACK_STREAM, dict.fromkeys(TRACK_STREAM.names) | cols, n)


def e2_track(clock: TwinClock, stamps: np.ndarray, acc_rad: np.ndarray, prn: int) -> pa.Table:
    """A channel of E2's fake twins: GPS L1 C/A PRN prn at the sample counts `stamps` on `clock`, accumulated phase
    acc_rad, C/N0 45 dB-Hz, 1 ms records."""
    n = stamps.size
    return track_table(n, run_id=["r"] * n, channel=np.zeros(n), sys=["G"] * n, prn=np.full(n, prn), signal=["1C"] * n,
                       k=np.arange(n), sample_count=stamps, t_rx_s=clock.file_time(stamps), acc_phase_rad=acc_rad,
                       cn0_dbhz=np.full(n, 45.0), t_int_s=np.full(n, 1e-3))  # fmt: skip


def git(repo: Path, *args: str, date: str | None = None, global_config: bool = True) -> str:
    """`git args` in repo as author and committer t <t@t>, at `date` when given; its stdout, not stripped.
    global_config=False leaves out the user's global git configuration (GIT_CONFIG_GLOBAL=/dev/null)."""
    env = {**os.environ, **GIT_IDENTITY}
    if not global_config:
        env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    if date is not None:
        env |= {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True).stdout


@pytest.fixture(scope="module", autouse=True)
def only_synthetic_paths(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """open() refuses /srv/gnss, a segment B path, and any path outside pytest's temporary folder and the repository,
    for the module's fixtures and tests alike."""
    allowed = (str(tmp_path_factory.getbasetemp().resolve()), str(REPO.resolve()))

    def check(file: object) -> None:
        if not isinstance(file, (str, bytes, os.PathLike)):
            return
        name = os.path.realpath(os.fsdecode(file))
        inside = name == os.devnull or any(name == a or name.startswith(a + os.sep) for a in allowed)
        if name.startswith("/srv/gnss") or any(m in name for m in HELD_OUT_MARKS) or not inside:
            raise AssertionError(f"a path outside the test's folder and the repository was opened: {name}")

    real_open, real_io_open, real_os_open = builtins.open, io.open, os.open

    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        check(file)
        return real_open(file, *args, **kwargs)

    def guarded_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        check(file)
        return real_io_open(file, *args, **kwargs)

    def guarded_os_open(path: Any, *args: Any, **kwargs: Any) -> int:
        check(path)
        return real_os_open(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(builtins, "open", guarded_open)
        mp.setattr(io, "open", guarded_io_open)
        mp.setattr(os, "open", guarded_os_open)
        yield


@pytest.fixture(scope="module")
def loop35() -> CarrierLoop:
    """GNSS-SDR's carrier loop at the default 35 Hz, 1 ms records."""
    return CarrierLoop.gnsssdr(35.0, 1e-3)


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    import matplotlib.pyplot as plt  # imported here: most modules that use these helpers draw no figure

    plt.close("all")
