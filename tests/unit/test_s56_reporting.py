"""s56, the reporting computations: the committed JSON is what the code computes from its pinned, committed inputs, and
the script opens those inputs and nothing else (never set B's run, segment B or any unit).

E1a's copy is private and absent from this tree, so E1a's part is read from the committed JSON only; the rest reads
s45, s48 and s50."""

from __future__ import annotations

import builtins
import io
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from review import _common
from review import s56_reporting as s56

REPO = Path(__file__).resolve().parents[2]
PUBLIC_INPUTS = tuple(rel for rel in s56.INPUTS if rel != s56.E1A_RESULT)


def _doc(rel: str) -> Any:
    data = s56._read(REPO, rel)
    s56.check_pinned(rel, data)
    return json.loads(data)


DOCS: dict[str, Any] = {rel: _doc(rel) for rel in PUBLIC_INPUTS}
COMMITTED: dict[str, Any] = json.loads((REPO / "review" / "results" / f"{s56.STUDY}.json").read_text())


def test_no_spread_has_no_n_eff_or_mde() -> None:
    b2 = s56.h1b(DOCS[s56.S45_JSON])["H1b/structured/swept_cw/B2"]
    assert b2["se_t"] == 0.0 and b2["n_eff"] is None and b2["parts"]["support"]["mde"] is None
    assert "degenerate" in b2


def test_the_script_opens_its_pinned_inputs_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[Path] = []
    real_open = io.open

    def tracking_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(Path(file).resolve())
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", tracking_open)
    monkeypatch.setattr(builtins, "open", tracking_open)
    s56.compute_without_e1a({rel: json.loads(s56._read(REPO, rel)) for rel in PUBLIC_INPUTS})
    assert opened and set(opened) == {(REPO / rel).resolve() for rel in PUBLIC_INPUTS}
    for rel in s56.INPUTS:  # the repository's committed results: review results and the private run copy
        assert rel.startswith(("review/results/", "results-private/")) and not Path(rel).is_absolute()
        assert (REPO / rel).resolve().is_relative_to(REPO)


def test_read_refuses_any_other_path_before_opening_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_open(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"opened {args[0]}")

    monkeypatch.setattr(io, "open", no_open)
    for rel in ("registry/heldout-manifest.yaml", "review/s45_setb_score.py", "../GNSS-setb/registry/x.yaml",
                "/srv/gnss/results/E1a/b7a0a7f6d31a/result.json"):  # fmt: skip
        with pytest.raises(s56.ReadingRefused, match="not one of s56's inputs"):
            s56._read(REPO, rel)


def test_the_source_names_no_set_b_run_or_recording() -> None:
    text = Path(s56.__file__).read_text()
    for name in ("GNSS-setb", "GNSS-results-setb", "JT23_16.1.1", "/srv/", "segment B", "s45_setb_score import"):
        assert name not in text


def test_p6_prime_reproduces_the_papers_maximum_and_reads_zero_beside() -> None:
    p = s56.p6_prime(DOCS[s56.S48_JSON], DOCS[s56.S50_JSON])
    assert (p["ghost_cells"], p["retained"]) == (24, 20)
    assert round(p["p6_prime"]["max_abs_error"], 3) == 0.261
    assert p["p6_prime"]["at"] == {"cell": "swept_cw-10M-0p1ms@70", "ghost": 0}
    assert {r["cell"] for r in p["excluded"]["rows"]} == set(s56.P6_EXCLUDED) and len(p["excluded"]["rows"]) == 4
    assert all(r["cell"] not in s56.P6_EXCLUDED for r in p["rows"])
    assert p["zero_closer"]["count"] == sum(r["abs_error_zero"] < r["abs_error_p6"] for r in p["rows"])
    assert p["zero"]["max_abs_error"] == max(abs(r["read"]) for r in p["rows"])


def test_cell_labels_are_e3s_family_names() -> None:
    families = yaml.safe_load((REPO / "experiments" / "E3.yaml").read_text())["families"]
    for cell in DOCS[s56.S48_JSON]["cells"]:
        if cell["family"] == "noise":
            continue
        name = s56.cell_label(cell).removesuffix("@70")
        spec = families[name]
        assert (spec["kind"], spec["span_hz"], spec["period_s"]) == (cell["family"], cell["span_hz"],
                                                                     cell["period_s"])  # fmt: skip


def test_the_public_json_holds_only_e1as_headline_scalars() -> None:
    e = COMMITTED["e1a"]
    fields = set(s56.E1A_FIELDS)
    assert set(e["headline"]) == fields
    assert set(e["rows"]) == set(s56.E1A_ROWS) and all(set(r) == fields for r in e["rows"].values())
    assert set(e["label_changes"]) == {"count", "total"}
    lists = [v for r in [e["headline"], *e["rows"].values()] for v in r.values() if isinstance(v, list)]
    assert all(len(v) == 2 for v in lists)  # the intervals only; no per-row table
    assert not any(isinstance(v, list | dict) for k, v in e.items() if k not in ("headline", "rows", "label_changes"))


def test_the_committed_json_is_what_the_code_computes() -> None:
    assert COMMITTED["meta"]["provenance"]["inputs"] == s56.PINNED
    want = json.loads(json.dumps(_common._jsonable(s56.compute_without_e1a(DOCS))))
    assert {k: v for k, v in COMMITTED.items() if k not in ("meta", "e1a")} == want
