"""Every figure is saved through review/figures.py's `save`, which reads all the figure's visible text (titles,
suptitles, axis and tick labels, legend texts, annotations, fig.text) and refuses to write a figure that names an
internal id (a run id or commit SHA, a study id, a docs/ path or section sign, a decision or rule id, a file path, a
configuration or pair code, a record key) or a word the paper does not use ("alert limit", "integrity",
"overbounding", "protection level")."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from review import figures
from review.figures import FigureTextRefused


@pytest.fixture(autouse=True)
def _close() -> Iterator[None]:
    yield
    plt.close("all")


def _figure(place: Callable[[Figure, Axes, str], object], text: str) -> Figure:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="a clean series")
    place(fig, ax, text)
    return fig


PLACES: dict[str, Callable[[Figure, Axes, str], object]] = {
    "title": lambda fig, ax, t: ax.set_title(t),
    "suptitle": lambda fig, ax, t: fig.suptitle(t),
    "x label": lambda fig, ax, t: ax.set_xlabel(t),
    "y label": lambda fig, ax, t: ax.set_ylabel(t),
    "tick label": lambda fig, ax, t: ax.set_xticks([0, 1], ["clean", t]),
    "legend entry": lambda fig, ax, t: ax.legend(handles=[*ax.get_lines()], labels=[t]),
    "legend title": lambda fig, ax, t: fig.legend(title=t),
    "annotation": lambda fig, ax, t: ax.annotate(t, (0.5, 0.5)),
    "axes text": lambda fig, ax, t: ax.text(0.2, 0.2, t),
    "fig.text": lambda fig, ax, t: fig.text(0.5, 0.01, t),
}


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize("text", ["what s50 read", "see docs/10 section 2.4"])
def test_a_figure_naming_a_study_or_a_docs_path_anywhere_is_refused(tmp_path: Path, place: str, text: str) -> None:
    path = tmp_path / "refused.png"
    with pytest.raises(FigureTextRefused, match="refused.png"):
        figures.save(_figure(PLACES[place], text), path)
    assert not path.exists()


@pytest.mark.parametrize("text", [
    "E3 (run 8e38fa9eaa18)",
    "s50 at f4f1156",
    "SHA-256 4183fd11…",
    "the baseline (bn15-t1-a0.002)",
    "the anchor default-a0.002",
    "default-o2",
    "configuration W2-gate5-fG4-off-off",
    "review s29 (addendum)",
    "s45_setb_score",
    "outside s39's range",
    "docs/15 section 4.4",
    "§ 2.4",
    "beside (D-64)",
    "R-P4-7's reading",
    "R-2",
    "check C-1",
    "N-6: it stands",
    "review/results/s50_e3.json",
    "from experiments/E3.yaml",
    "run-summaries/E3",
    "registry/e3-analysis.yaml",
    "P1-N60",
    "P3 vs N60",
    "median_rel_change",
    "p1_screen",
    "the 5 cm alert limit",
    "integrity monitoring",
    "Overbounding",
    "protection levels",
])  # fmt: skip
def test_each_kind_of_internal_id_or_word_is_refused(tmp_path: Path, text: str) -> None:
    assert figures.forbidden(text), text
    with pytest.raises(FigureTextRefused):
        figures.save(_figure(PLACES["title"], text), tmp_path / "x.png")


CLEAN = [
    "W = 2 s",
    "from 2 s after onset, 10s of records",
    "the last 10 s; settles in 68 to 103 s",
    "0.1 ms and 10 µs; 1 MHz span",
    "E3, H2: the 15 Hz, 1 ms loop, α = 0.002",
    "the default loop (B_n,eff 30.26 Hz, configured 35 Hz)",
    "E4-cal, E6-cal, set B, H1b, H5a, P6′, M1-α, M2-NWPR, B3c, IW, G-hz, E2 run 3, E2K",
    "σ²_oracle, φ / φ_pred, U_k, J_max_TA, L_B, R_TA, α_FA, Var(e_jammed), Cov(e_c, ΔΦ)",
    "p = 3.37 × 10⁻⁹; seed 20261104; B = 2000; 6294 grid points; PRN 32",
    "ghosts PRNs 31 and 32; sweeps settle; seconds",
    "ghost phase screen, 0.6 rad, against noise at 60 dB-Hz",
    "the 5 cm fault threshold; D2's lower end above 0; with C4 as written",
]


@pytest.mark.parametrize("text", CLEAN)
def test_ordinary_words_units_and_glossary_names_pass(tmp_path: Path, text: str) -> None:
    assert figures.forbidden(text) == [], text
    path = figures.save(_figure(PLACES["title"], text), tmp_path / "clean.png")
    assert path == tmp_path / "clean.png" and path.stat().st_size > 0


def test_a_clean_figure_is_saved_with_text_in_every_place(tmp_path: Path) -> None:
    fig = _figure(PLACES["title"], CLEAN[0])
    for place, text in zip(list(PLACES)[1:], CLEAN[1:], strict=False):
        PLACES[place](fig, fig.axes[0], text)
    texts = " ".join(figures.figure_texts(fig))
    assert all(t in texts for t in CLEAN[1 : len(PLACES)])
    assert figures.save(fig, tmp_path / "clean.png").stat().st_size > 0


def test_tick_labels_that_matplotlib_formats_at_draw_time_are_read(tmp_path: Path) -> None:
    """A tick label is formatted only when the figure is drawn: the guard draws before it reads."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.xaxis.set_major_formatter(lambda x, _pos: "s50" if x > 0.99 else f"{x:g}")
    assert "s50" in figures.figure_texts(fig)
    with pytest.raises(FigureTextRefused, match="a study id"):
        figures.save(fig, tmp_path / "x.png")


LABEL = "conditional, exploratory; front-end premise unresolved"  # a record's label with no id: printed as it is


@pytest.mark.parametrize(("record", "public"), [
    ("conditional, exploratory; front-end premise unresolved; post-data exclusion of one realization (D-57)",
     "conditional, exploratory; front-end premise unresolved; post-data exclusion of one realization"),
    ("amended before data on 4 Nov 2026 (owner, D-51), after a simulated forecast (s37 q7_g4_forecast)",
     "amended before data on 4 Nov 2026, after a simulated forecast"),
    ("nothing: reported beside G4 (R-P3-4, R-P3-5); G4's verdict is s40's", "nothing: reported beside G4"),
    ("R-P3-7: Lambda is dropped from the method claims if the mean is below 0.75",
     "Lambda is dropped from the method claims if the mean is below 0.75"),
    ("t-calibrated with Hall's correction (docs/15 section 4.4)", "t-calibrated with Hall's correction"),
    ("no data: the injector's waveform and the C/A code's lines, from experiments/E3.yaml",
     "no data: the injector's waveform and the C/A code's lines"),
    ("no cell holds: A-main-swept_cw-70-A: truth lost (R-P3-2)", "no cell holds: swept CW at 70 dB-Hz: truth lost"),
    ("exploratory, after scoring; decides nothing (H2's outcome is s50's and s53's record); conditional, exploratory",
     "exploratory, after scoring; decides nothing; conditional, exploratory"),
    (LABEL, LABEL),
])  # fmt: skip
def test_a_records_own_text_is_printed_without_its_internal_ids(record: str, public: str) -> None:
    assert figures.public(record) == public
    assert figures.forbidden(figures.public(record)) == []
