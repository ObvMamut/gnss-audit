"""review/s45_setb_score.py, set B's scorer: the committed analysis record (registry/setb-analysis.yaml) holds what the
scorer reads."""

from __future__ import annotations

import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

from gnssaudit.experiments import e4
from review import s45_setb_score as s45
from tests.unit import setb_synth as sb

RUNNER_PINNED_B = e4.PINNED_B  # the runner's own pins


def test_the_committed_analysis_record_holds_what_the_scorer_reads() -> None:
    """Keys only (scorer's paths, s46's pinned SHA-256, a named review, the scorer files' map): checking the map against
    `scorer_files` at its commit needs the development history."""
    analysis = s45.read_analysis(sb.REPO)
    assert analysis["path"] == e4.SETB_ANALYSIS == s45.SETB_ANALYSIS
    assert sorted(analysis["scorer_paths"]) == sorted(s45.SCORER_PATHS)
    assert analysis["s46_sha256"] == e4.S46_SHA256 == RUNNER_PINNED_B["s46"]
    reviewed = analysis["reviewed"]
    assert isinstance(reviewed, dict) and reviewed["report"].endswith("review-setb.md") and reviewed["date"]
    files: dict[str, str] = analysis["scorer_files"]
    assert "review/s45_setb_score.py" in files and "uv.lock" in files
    assert sum(p.startswith("src/gnssaudit/") for p in files) > 50


def test_the_scorer_paths_hold_every_review_module_the_scorer_imports():
    """Every analysis path the scorer runs is listed, so a change to any refuses."""
    code = (
        "import sys; import review.s45_setb_score; print('\\n'.join(sorted(m.__file__ for n, m in "
        "sys.modules.items() if n.split('.')[0] == 'review' and getattr(m, '__file__', None))))"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(sb.REPO)!r}); {code}"],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )  # the scorer's imports alone
    root = sb.REPO.resolve()
    used = sorted(str(Path(f).resolve().relative_to(root)) for f in done.stdout.split())
    assert "review/s45_setb_score.py" in used
    uncovered = [
        u for u in used if not any(fnmatch(u, p) or u.startswith(p.rstrip("/") + "/") for p in s45.SCORER_PATHS)
    ]
    assert uncovered == []
