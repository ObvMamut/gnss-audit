"""The label-independence rules, checked on the import graph (transitively): code that predicts uncertainty or runs
the receiver never sees the truth. `uq` imports neither `truth` nor `experiments`; `sdr` (receiver running), `inject`
(disturbance synthesis), `screen` (segment admission) and `io.fairdata` (prefix streaming) import neither `truth` nor
`uq`, except that `sdr` imports the loop model in `uq.loop` for the inverse map (which loads the `gnssaudit.uq`
package itself)."""

import subprocess
import sys

import pytest

PROBE = """
import importlib, pkgutil, sys
pkg = importlib.import_module("{package}")
for m in pkgutil.walk_packages(getattr(pkg, "__path__", []), "{package}."):  # a plain module has no __path__
    importlib.import_module(m.name)
forbidden, allowed = {forbidden!r}, {allowed!r}
bad = sorted(n for n in sys.modules if n not in allowed and any(n == f or n.startswith(f + ".") for f in forbidden))
print(",".join(bad))
"""


SDR_MAY_IMPORT = ["gnssaudit.uq", "gnssaudit.uq.loop"]  # the loop model only


@pytest.mark.parametrize(
    ("package", "forbidden", "allowed"),
    [
        ("gnssaudit.uq", ["gnssaudit.truth", "gnssaudit.experiments"], []),
        ("gnssaudit.sdr", ["gnssaudit.truth", "gnssaudit.uq"], SDR_MAY_IMPORT),
        ("gnssaudit.inject", ["gnssaudit.truth", "gnssaudit.uq"], []),
        ("gnssaudit.inject.realif", ["gnssaudit.truth", "gnssaudit.uq"], []),
        ("gnssaudit.screen", ["gnssaudit.truth", "gnssaudit.uq"], []),
        ("gnssaudit.io.fairdata", ["gnssaudit.truth", "gnssaudit.uq"], []),
    ],
)
def test_package_does_not_import_forbidden_packages(package: str, forbidden: list[str], allowed: list[str]) -> None:
    probe = PROBE.format(package=package, forbidden=forbidden, allowed=allowed)
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
