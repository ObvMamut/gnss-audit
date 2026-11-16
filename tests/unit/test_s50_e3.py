"""s50 and s58: a scorer's analysis paths cover every review module it imports."""

from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType

import pytest

from review import s50_e3 as s50
from review import s58_e7 as s58


@pytest.mark.parametrize(("scorer", "source"), [(s50, "review/s50_e3.py"), (s58, "review/s58_e7.py")])
def test_the_analysis_paths_cover_every_review_module_the_scorer_imports(scorer: ModuleType, source: str) -> None:
    root = Path(__file__).resolve().parents[2]
    seen: set[str] = set()
    todo = [source]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for node in ast.walk(ast.parse((root / f).read_text())):
            mods = []
            if isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module] + [f"review.{a.name}" for a in node.names if node.module == "review"]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            todo += [
                p for m in mods if m.startswith("review.") and (root / (p := m.replace(".", "/") + ".py")).exists()
            ]
    assert seen <= set(scorer.ANALYSIS_PATHS), sorted(seen - set(scorer.ANALYSIS_PATHS))
    assert set(scorer.CODE_PATHS) <= set(scorer.ANALYSIS_PATHS)
