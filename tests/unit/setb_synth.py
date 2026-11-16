"""Set B's test fixtures: the held-out manifest, and a guard that refuses held-out paths.

- `manifest`: registry/heldout-manifest.yaml, a fresh copy per call;
- `refuse_outside`, a fixture: every open, probe or subprocess that names /srv/gnss or segment B's recording, or a
  path outside the test's folder and the repository, raises OutsideRefused (`_install` lists what is guarded and what
  is not). A test module registers the fixture by binding it, `refuse_outside = setb_synth.refuse_outside`.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import os
import shlex
import subprocess
import threading
from collections.abc import Generator, Iterator, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
MANIFEST_REL = "registry/heldout-manifest.yaml"
MANIFEST_PATH = REPO / MANIFEST_REL
REFUSED_NAMES = ("/srv/gnss", "JT23_16.1.1_L1_E1.iq")  # refused by name: the data root and segment B's recording


@lru_cache(maxsize=1)
def _manifest_text() -> bytes:
    return MANIFEST_PATH.read_bytes()


def manifest() -> dict[str, Any]:
    """registry/heldout-manifest.yaml (a fresh copy)."""
    return yaml.safe_load(_manifest_text())


# ------------------------------------------------------------------------------------------- the fixture
class OutsideRefused(AssertionError):
    """A path outside the allowed folders, or one naming /srv/gnss or segment B's recording, was opened, probed or
    passed to a subprocess."""


NULL_DEVICE = os.path.realpath(os.devnull)  # allowed outside the folders: it carries no data (platform.platform())
_GUARD = threading.local()


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _held(name: str) -> bool:
    return any(m in name for m in REFUSED_NAMES)


def _pathlike(x: object) -> bool:
    return isinstance(x, (str, bytes, os.PathLike))


def _busy() -> bool:
    return bool(getattr(_GUARD, "busy", False))


@contextlib.contextmanager
def _aside() -> Iterator[None]:
    """The guard stands aside: for its own resolution (os.path.realpath lstat's each component through the patched
    os.lstat) and while pytest makes a test's report (`_AsideWhileReporting`)."""
    before = _busy()
    _GUARD.busy = True
    try:
        yield
    finally:
        _GUARD.busy = before


def _resolve(name: str, *, follow: bool = True) -> str:
    """`name` resolved through every symlink (`follow`), or through every one but its last component (lstat's)."""
    with _aside():
        if follow:
            return os.path.realpath(name)
        head, tail = os.path.split(os.path.abspath(name))
        return os.path.join(os.path.realpath(head), tail) if tail else os.path.realpath(head)


def _paths(source: Any) -> list[Any]:
    """The paths in a pyarrow source: a path, or a list of them (anything else, a file or a buffer, holds none)."""
    if _pathlike(source):
        return [source]
    return [x for x in source if _pathlike(x)] if isinstance(source, (list, tuple)) else []


@dataclass
class Refusal:
    """The guard's state: the allowed folders (resolved), the session's temporary folder `allow` may widen into, and
    every path opened (resolved, with whether for reading), probed (resolved, with how) and refused."""

    roots: list[str]
    base: str | None = None
    opened: list[tuple[str, bool]] = field(default_factory=list)
    probed: list[tuple[str, str]] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)

    def refuse(self, what: str) -> OutsideRefused:
        self.refused.append(what)
        return OutsideRefused(f"{what} (R-P3-9; docs/15 section 4.5, item 21)")

    def named(self, file: Any, how: str) -> None:
        """Refuse a path that names /srv/gnss or segment B's recording, as written or normalised (a string test)."""
        if _pathlike(file):
            name = os.fsdecode(os.fspath(file))
            if _held(name) or _held(os.path.normpath(name)):
                raise self.refuse(f"{how} {name}: refused by name")

    def _full(self, file: Any, how: str, dir_fd: int | None, follow: bool) -> str:
        """`file` resolved (relative to dir_fd), refused by name before and after."""
        self.named(file, how)
        name = os.fsdecode(os.fspath(file))
        if dir_fd is not None and not os.path.isabs(name):
            name = os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), name)
        full = _resolve(name, follow=follow)
        if _held(full):
            raise self.refuse(f"{how} {name} (to {full}): refused by name")
        return full

    def _inside(self, full: str) -> bool:
        return full == NULL_DEVICE or any(_under(full, r) for r in self.roots)

    def check(self, file: Any, how: str, reads: bool, dir_fd: int | None = None) -> None:
        """Refuse an open of `file` outside the allowed folders or naming a held-out path; record it otherwise. A
        descriptor or a file object passes (it was opened)."""
        if not _pathlike(file) or _busy():
            return
        full = self._full(file, how, dir_fd, True)
        if not self._inside(full):
            raise self.refuse(f"{how} {full}: outside the test's folder and the repository")
        self.opened.append((full, reads))

    def probe(self, file: Any, how: str, *, dir_fd: int | None = None, follow: bool = True,
              listing: bool = False) -> None:  # fmt: skip
        """Refuse a stat, an access check or a listing of `file` as `check` refuses an open, but let an ancestor of
        an allowed folder or of the null device be stat'ed (not listed); record it otherwise. A descriptor passes."""
        if not _pathlike(file):
            return
        full = self._full(file, how, dir_fd, follow)
        if not (self._inside(full) or (not listing and any(_under(r, full) for r in (*self.roots, NULL_DEVICE)))):
            raise self.refuse(f"{how} {full}: outside the test's folder and the repository")
        self.probed.append((full, how))

    def command(self, args: Any, cwd: Any, executable: Any) -> None:
        """Refuse a subprocess whose arguments (a shell command's words), working folder or executable name a
        held-out path or resolve to one, relative to its working folder."""
        words = shlex.split(os.fsdecode(os.fspath(args))) if _pathlike(args) else [a for a in args if _pathlike(a)]
        here = os.getcwd() if cwd is None else os.fsdecode(os.fspath(cwd))
        for w in [*words, *(x for x in (cwd, executable) if _pathlike(x))]:
            self.named(w, "subprocess")
            full = _resolve(os.path.join(here, os.fsdecode(os.fspath(w))))
            if _held(full):
                raise self.refuse(f"subprocess {os.fsdecode(os.fspath(w))} (to {full}): refused by name")

    def allow(self, path: Path | str) -> None:
        """Allow a folder of this session's temporary folder (a module-scoped run's) besides the test's own."""
        self.named(path, "allow")
        full = _resolve(os.fsdecode(os.fspath(path)))
        self.named(full, "allow")
        if self.base is None or not _under(full, self.base):
            raise ValueError(f"{full}: only a folder of this session's temporary folder ({self.base}) may be allowed")
        self.roots.append(full)

    def take(self) -> list[str]:
        """The refusals so far, cleared (a test that provokes them takes them)."""
        out = list(self.refused)
        self.refused.clear()
        return out


def _reads_mode(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> bool:
    mode = str(args[0] if args else kwargs.get("mode", "r"))
    return "r" in mode or "+" in mode


def _install(mp: pytest.MonkeyPatch, r: Refusal) -> None:
    """The guard's patches, on `mp`. A path is refused when it names /srv/gnss or segment B's recording (as written or
    normalised: /srv//gnss and /srv/./gnss are named) or resolves to one, or when it resolves, through symlinks and
    directory descriptors, outside the allowed folders; the null device alone is allowed outside them. Guarded:
    - opens: builtins.open, io.open, io.FileIO, io.open_code and os.open; pyarrow.parquet's read_table, read_schema,
      read_metadata and write_table and pyarrow's other readers (`_install_pyarrow`), whose C++ bypasses Python's
      open. Each is recorded in `opened`, with whether it reads;
    - probes, held to the same folders and recorded in `probed`: os.stat, os.lstat (the link itself), os.access,
      os.listdir and os.scandir, and so exists-style tests, os.walk, glob and pathlib's stat, iterdir and glob. An
      ancestor of an allowed folder may be stat'ed, as os.path.realpath's walk does, but not listed;
    - subprocesses (subprocess.Popen, so run, call and check_output): an argument, the working folder or the
      executable that names a held-out path or resolves to one; other paths pass (git and the toolchain live outside).
    Not caught: np.loadtxt and np.genfromtxt (numpy's datasource binds open at import), tokenize.open (likewise, and so
    linecache), os.system, os.posix_spawn and os.exec*, a LocalFileSystem that pyarrow's C++ makes itself, hard links,
    and any C-level open. The guard's own os.path.realpath lstat's each component of a path before refusing it: a
    symlink into /srv/gnss is lstat'ed there (metadata only), then refused."""
    real_open, real_io_open, real_os_open, real_open_code = builtins.open, io.open, os.open, io.open_code

    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        r.check(file, "open", _reads_mode(args, kwargs))
        return real_open(file, *args, **kwargs)

    def guarded_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        r.check(file, "io.open", _reads_mode(args, kwargs))
        return real_io_open(file, *args, **kwargs)

    def guarded_os_open(path: Any, flags: int, *args: Any, dir_fd: int | None = None, **kwargs: Any) -> int:
        r.check(path, "os.open", (flags & os.O_ACCMODE) != os.O_WRONLY, dir_fd)
        return real_os_open(path, flags, *args, dir_fd=dir_fd, **kwargs)

    def guarded_open_code(path: Any) -> Any:
        r.check(path, "io.open_code", True)
        return real_open_code(path)

    class GuardedFileIO(io.FileIO):  # io.FileIO opens in __init__
        def __init__(self, file: Any, mode: str = "r", closefd: bool = True, opener: Any = None) -> None:
            r.check(file, "io.FileIO", "r" in mode or "+" in mode)
            super().__init__(file, mode, closefd, opener)

    mp.setattr(builtins, "open", guarded_open)
    mp.setattr(io, "open", guarded_io_open)
    mp.setattr(os, "open", guarded_os_open)
    mp.setattr(io, "open_code", guarded_open_code)
    mp.setattr(io, "FileIO", GuardedFileIO)
    for name, follow, listing in (("stat", True, False), ("lstat", False, False), ("access", True, False),
                                  ("listdir", True, True), ("scandir", True, True)):  # fmt: skip
        real = getattr(os, name)

        def probe(*args: Any, _real: Any = real, _how: str = f"os.{name}", _follow: bool = follow,
                  _listing: bool = listing, **kwargs: Any) -> Any:  # fmt: skip
            if not _busy():
                path = args[0] if args else kwargs.get("path", "." if _listing else None)
                r.probe(path, _how, dir_fd=kwargs.get("dir_fd"), follow=_follow and kwargs.get("follow_symlinks", True),
                        listing=_listing)  # fmt: skip
            return _real(*args, **kwargs)

        mp.setattr(os, name, probe)
    for name, pos, key, reads in (("read_table", 0, "source", True), ("read_schema", 0, "where", True),
                                  ("read_metadata", 0, "where", True), ("write_table", 1, "where", False)):  # fmt: skip
        real = getattr(pq, name)

        def parquet(*args: Any, _real: Any = real, _pos: int = pos, _key: str = key, _reads: bool = reads,
                    _how: str = f"pyarrow.parquet.{name}", **kwargs: Any) -> Any:  # fmt: skip
            r.check(args[_pos] if len(args) > _pos else kwargs.get(_key), _how, _reads)
            return _real(*args, **kwargs)

        mp.setattr(pq, name, parquet)
    _install_pyarrow(mp, r)

    class GuardedPopen(subprocess.Popen):  # run, call and check_output make one
        def __init__(self, args: Any, *a: Any, **kwargs: Any) -> None:
            r.command(args, kwargs.get("cwd"), kwargs.get("executable"))
            super().__init__(args, *a, **kwargs)

    mp.setattr(subprocess, "Popen", GuardedPopen)


def _install_pyarrow(mp: pytest.MonkeyPatch, r: Refusal) -> None:
    """pyarrow's other readers: ParquetFile and ParquetDataset (Python classes: their __init__), pyarrow.dataset's
    dataset, memory_map and input_stream (functions), OSFile (it opens in its C __cinit__, so a subclass checks in
    __new__) and LocalFileSystem's open_input_file and open_input_stream (immutable: a subclass in pyarrow.fs). While
    they are patched, isinstance against OSFile and LocalFileSystem holds for the instances the code makes and not for
    those pyarrow's C++ makes."""
    real_file, real_set = pq.ParquetFile.__init__, pq.ParquetDataset.__init__
    real_dataset, real_map, real_stream = pads.dataset, pa.memory_map, pa.input_stream

    def parquet_file(self: Any, source: Any, *args: Any, **kwargs: Any) -> None:
        r.check(source, "pyarrow.parquet.ParquetFile", True)
        real_file(self, source, *args, **kwargs)

    def parquet_dataset(self: Any, path_or_paths: Any, *args: Any, **kwargs: Any) -> None:
        for x in _paths(path_or_paths):
            r.check(x, "pyarrow.parquet.ParquetDataset", True)
        real_set(self, path_or_paths, *args, **kwargs)

    def dataset(source: Any, *args: Any, **kwargs: Any) -> Any:
        for x in _paths(source):
            r.check(x, "pyarrow.dataset.dataset", True)
        return real_dataset(source, *args, **kwargs)

    def memory_map(path: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        r.check(path, "pyarrow.memory_map", "r" in mode or "+" in mode)
        return real_map(path, mode, *args, **kwargs)

    def input_stream(source: Any, *args: Any, **kwargs: Any) -> Any:
        r.check(source, "pyarrow.input_stream", True)
        return real_stream(source, *args, **kwargs)

    class GuardedOSFile(pa.OSFile):
        def __new__(cls, path: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            r.check(path, "pyarrow.OSFile", "r" in mode)
            return super().__new__(cls, path, mode, *args, **kwargs)

    class GuardedLocalFileSystem(pafs.LocalFileSystem):
        def open_input_file(self, path: Any) -> Any:
            r.check(path, "pyarrow.fs.LocalFileSystem.open_input_file", True)
            return super().open_input_file(path)

        def open_input_stream(self, path: Any, *args: Any, **kwargs: Any) -> Any:
            r.check(path, "pyarrow.fs.LocalFileSystem.open_input_stream", True)
            return super().open_input_stream(path, *args, **kwargs)

    mp.setattr(pq.ParquetFile, "__init__", parquet_file)
    mp.setattr(pq.ParquetDataset, "__init__", parquet_dataset)
    mp.setattr(pads, "dataset", dataset)
    mp.setattr(pa, "memory_map", memory_map)
    mp.setattr(pa, "input_stream", input_stream)
    mp.setattr(pa, "OSFile", GuardedOSFile)
    mp.setattr(pafs, "LocalFileSystem", GuardedLocalFileSystem)


class _AsideWhileReporting:
    """pytest makes a test's report (its traceback: each frame's path and source lines) after the test's call and
    before its fixtures' teardown, so under the fixture's patches. The guard stands aside while it does, so that a
    failure through a frame outside the folders (the standard library's) is reported, not an INTERNALERROR that ends
    the session with the patches on. No code under test runs there."""

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(self) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        with _aside():
            return (yield)


REPORTING = "tests.unit.setb_synth:aside-while-reporting"  # its name among the session's plugins


@pytest.fixture
def refuse_outside(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
    request: pytest.FixtureRequest,
) -> Iterator[Refusal]:
    """The test under the guard (`_install`): tmp_path and the repository allowed, and folders of this session's
    temporary folder once the test allows them (a module-scoped run is read after `refuse_outside.allow(<its
    folder>)`; a folder outside tmp_path that a test needs is made by a fixture the test asks for first). A refusal
    the test does not `take` fails it at teardown."""
    if request.config.pluginmanager.get_plugin(REPORTING) is None:
        request.config.pluginmanager.register(_AsideWhileReporting(), REPORTING)
    r = Refusal([_resolve(os.fspath(tmp_path)), _resolve(os.fspath(REPO))],
                _resolve(os.fspath(tmp_path_factory.getbasetemp())))  # fmt: skip
    _install(monkeypatch, r)
    yield r
    monkeypatch.undo()
    if r.refused:
        raise OutsideRefused(f"refusals the code under test swallowed: {r.refused}")
