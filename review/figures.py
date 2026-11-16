"""Draw the figures in figures/ from the committed review results (review/results/*.json) and run summaries.

Palette: dataviz reference slots 1-4, validated in light mode. Slots 3-4 fall below 3:1 contrast on the surface, so
every series is also direct-labelled and drawn with its own marker shape.

With no argument, it draws f14-1 to f14-3. Each sub-command (`uv run python -I review/figures.py <sub-command>`) draws
from sources pinned by run id or SHA-256 and refuses any other source:
- `g3`: E2's and G3's figures, f10-1 to f10-5, from E2 run 2, s29, s30, E2K and E0 (G3_*);
- `p2c`: E2 run 3's figures, f10-6 to f10-8, from E2 runs 3 and 2, s33 and s34 (P2C_*);
- `e4cal`: E4-cal's figures, f10-9 to f10-12, from s40 (G4's U_k under both rules), s43 (phi / phi_pred per class and
  the K check) and s41 (E5-cal's window AUCs), all three naming E4-cal's run and one summary.json (E4CAL_*);
- `setb`: set B's figures, f10-13 to f10-16, from s45 and s47 (SETB_*); set B's run is never opened;
- `e3`: E3's figures, f10-17 (F3, the ridge maps) and f10-18 (F4, the interventions), from s50 (E3_*); `e3-t2`
  prints T2 as a Markdown table;
- `e3-capture`: f10-19, the geometry of E3's capture, from s54 (E3_S54_*), which must have read E3's confirmatory run
  and the committed s50. Exploratory, after scoring; it decides nothing;
- `e7`: f10-20, E7's four deciding questions C1 to C4 at the baseline, from s58 (E7_S58_SHA256, E7_RUN), which must
  have scored E7's confirmatory run after checking E7's analysis record.
The pinned run files are also committed in run-summaries/, laid out like the results root, so `make figures` redraws
every figure without the runs.
"""

from __future__ import annotations

import json
import math
import re
import sys
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from gnssaudit.experiments import e4  # noqa: E402
from gnssaudit.experiments.e2_frontend import FrontEndCell, cell_verdict  # noqa: E402
from gnssaudit.paths import results_root  # noqa: E402
from gnssaudit.provenance import sha256_file  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
OUT = Path(__file__).resolve().parents[1] / "figures"
SURFACE = "#fcfcfb"
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3dd"
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def _style(ax: Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _load(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text())


# ------------------------------------------------------------------------------------- the figures' visible text
# A figure names no internal id and follows the paper's wording: `save` refuses a figure whose visible text matches
# any of these; provenance (runs, studies, pins) stays in this file's docstrings and comments.
FORBIDDEN: tuple[tuple[str, re.Pattern[str]], ...] = tuple((what, re.compile(rx)) for what, rx in (
    ("a run id or commit SHA", r"(?<![0-9A-Za-z])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{7,64}(?![0-9A-Za-z])"),
    ("a study id", r"(?<!\w)s\d{2}(?!\d)"),  # s50, s45_setb; not "2 s", "10s" or "sweeps"
    ("a docs/ path or section sign", r"docs/|§"),
    ("a decision id", r"(?<!\w)D-\d+"),
    ("a rule id", r"(?<!\w)(?:R-P\d+-\d+|[RCN]-\d+)"),
    ("a file path", r"(?<![\w-])(?:review|experiments|run-summaries|registry|results|results-private|figures|paper|src|"
                    r"tests)/|\.(?:json|py|yaml|png)\b"),
    ("a configuration code", r"(?<!\w)(?:bn\d+-t\d+|default-(?:o2|a\d)|W\d+-gate)|-a0\.\d"),
    ("a pair code", r"(?<!\w)P\d+(?:-| vs )N\d+"),
    ("a record key", r"(?<!\w)[a-z][a-z0-9]+_[a-z0-9_]*[a-z0-9]"),  # swept_cw, per_row; not e_c or σ²_oracle
    ("a word the paper does not use", r"(?i)alert limit|integrity|overbounding|protection levels?"),
))  # fmt: skip


class FigureTextRefused(ValueError):
    """A figure's visible text names an internal id or a word the paper does not use."""


def forbidden(text: str) -> list[str]:
    """What in `text` a figure may not show, each as '<kind>: <match>'."""
    return [f"{what}: {m.group()!r}" for what, rx in FORBIDDEN for m in rx.finditer(text)]


def figure_texts(fig: Figure) -> list[str]:
    """Every non-empty text of the figure, drawn first so that tick labels formatted at draw time are read: titles,
    suptitles, axis and tick labels, legend texts and titles, annotations, axes and figure texts."""
    fig.draw_without_rendering()
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


def save(fig: Figure, path: Path) -> Path:
    """The figure written to path (PNG, 160 dpi) and closed; refused, and nothing written, if its text names an
    internal id or a word the paper does not use (FORBIDDEN)."""
    found = [hit for text in figure_texts(fig) for hit in forbidden(text)]
    if found:
        plt.close(fig)
        raise FigureTextRefused(f"{path.name}: its text names {'; '.join(dict.fromkeys(found))}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


# A record's own words that the generic scrub in `public` would lose, in the paper's words
PUBLIC_WORDS = (("s39's validated ACF range", "the ACF range that the K check's null simulation validated"),
                ("s39's validated range", "the range that the K check's null simulation validated"),
                ("+-", "±"))  # fmt: skip
# E4's and set B's interference families as the paper names them (Appendix B), for a cell named in a record
FAMILY_WORDS = {"noise": "band-limited noise", "cw": "CW", "swept_cw": "swept CW", "chirp": "chirp",
                "slow_envelope": "noise under a slow envelope", "pulsed_noise": "pulsed noise", "pulsed_cw": "pulsed CW",
                "slow_cw_0p1": "the 0.1 Hz CW", "slow_cw_2": "the 2 Hz CW"}  # fmt: skip
_CELL = re.compile(r"\b[AB]-[a-z0-9]+-([a-z0-9_]+?)(?:-(\d+))?-[AB]\b")  # A-main-swept_cw-70-A, B-e5-p1_screen-A


def _cell_words(m: re.Match[str]) -> str:
    fam, level = m.group(1), m.group(2)
    if fam not in FAMILY_WORDS:
        return m.group()  # left as it is: `save` refuses it
    return FAMILY_WORDS[fam] + (f" at {level} dB-Hz" if level else "")


def public(text: str) -> str:
    """A record's own text (a label, a rule, a reason) as a figure prints it, without the internal ids it names: a
    cell's name in words, then every parenthesis that names an id dropped, a leading 'id: ' dropped, and each '; ' or
    ', ' part that still names one dropped. Whatever is left that names an id, `save` refuses."""
    for old, new in PUBLIC_WORDS:
        text = text.replace(old, new)
    text = _CELL.sub(_cell_words, text)
    while (dropped := re.sub(r"\s*\([^()]*\)", lambda m: "" if forbidden(m.group()) else m.group(), text)) != text:
        text = dropped
    head, sep, rest = text.partition(": ")
    if sep and forbidden(head):
        text = rest
    parts = (", ".join(p for p in seg.split(", ") if not forbidden(p)) for seg in text.split("; "))
    return "; ".join(p for p in parts if p).strip()


def fig_resonance() -> None:
    rows = _load("s14_doppler_resonance")["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE, sharey=True)
    for ax, bn in zip(axes, (5.0, 35.0), strict=True):
        sel = sorted((r for r in rows if r["bn_cfg_hz"] == bn and abs(r["doppler_offset_hz"]) <= 40),
                     key=lambda r: r["doppler_offset_hz"])  # fmt: skip
        x = [r["doppler_offset_hz"] for r in sel]
        ax.plot(x, [r["pred"]["r_corrected"] for r in sel], color=C1, linewidth=2, label="P6 prediction")
        ax.plot(x, [r["sim"]["r_corrected"] for r in sel], linestyle="none", marker="o", markersize=7,
                markerfacecolor=C2, markeredgecolor=SURFACE, markeredgewidth=1.5, label="closed-loop simulation")  # fmt: skip
        ax.set_yscale("log")
        ax.axhline(1.0, color=INK2, linewidth=1, linestyle=":")
        ax.text(39, 1.15, "calibrated (r = 1)", color=INK2, fontsize=8, ha="right")
        ax.set_xlabel("satellite Doppler minus 2 kHz (Hz)")
        ax.set_title(f"loop configured at {bn:g} Hz, T = 1 ms", fontsize=10)
        _style(ax)
    axes[0].set_ylabel("variance mismatch r\n(true / implied by reported C/N₀)")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.suptitle("PPD chirp (20 µs period, J/C = 25 dB): Doppler-resonant phase-error ridge at flat C/N₀",
                 color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout()
    save(fig, OUT / "f14-1_doppler_resonance.png")


def fig_identifiable() -> None:
    s02 = [r for r in _load("s02_window_and_p5")["rows"] if r["loop"] == "gnsssdr5" and r["W_s"] == 2.0]
    s07 = [r for r in _load("s07_pilot_data_witness")["part_b"]
           if r["bn_cfg_hz"] == 5.0 and r["corner_hz"] != "thermal_only"]  # fmt: skip
    s02 = sorted(s02, key=lambda r: r["corner_hz"])
    s07 = sorted(s07, key=lambda r: r["corner_hz"])
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=SURFACE)
    xc = [r["corner_hz"] for r in s02]
    series = [
        (xc, [r["phi_mc"] for r in s02], C1, "o", "IW, Monte Carlo"),
        (xc, [r["pred"]["docs4_P5_centred"] for r in s02], C2, "s", "P5 counting the projection twice"),
        (xc, [r["pred"]["projection_once"] for r in s02], C3, "D", "P5"),
        ([r["corner_hz"] for r in s07], [r["pdw_ratio"] for r in s07], C4, "^", "pilot–data witness P8"),
    ]
    for x, y, c, mk, lab in series:
        ax.plot(x, y, color=c, linewidth=2, marker=mk, markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=lab)  # fmt: skip
    # direct labels placed where the curves separate; IW Monte Carlo and P5 (one projection) coincide
    i03 = xc.index(0.3)
    ax.annotate("IW Monte Carlo ≈ P5", (0.3, series[0][1][i03]), textcoords="offset points",
                xytext=(-12, 14), fontsize=8, color=INK, ha="right")  # fmt: skip
    ax.annotate("P5 counting the projection twice", (0.3, series[1][1][i03]), textcoords="offset points", xytext=(8, -14),
                fontsize=8, color=INK)  # fmt: skip
    ax.annotate("pilot–data witness P8", (0.1, series[3][1][1]), textcoords="offset points", xytext=(0, 12),
                fontsize=8, color=INK, ha="center")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("disturbance corner frequency (Hz)")
    ax.set_ylabel("recovered fraction of Var(e)")
    ax.set_ylim(0, 1.25)
    ax.axhline(1.0, color=INK2, linewidth=1, linestyle=":")
    ax.set_title("Identifiable fraction, GNSS-SDR's recursion configured at 5 Hz, T = 1 ms, W = 2 s (simulation)",
                 fontsize=10)  # fmt: skip
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    _style(ax)
    fig.tight_layout()
    save(fig, OUT / "f14-2_identifiable_fraction.png")


def fig_beat() -> None:
    rows = _load("s06_mismatch_law")["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE, sharey=True)
    for ax, bn in zip(axes, (5.0, 35.0), strict=True):
        for rel, c, mk, lab in ((0.5, C1, "o", "tone variance 0.5 σ²"), (2.0, C2, "s", "tone variance 2 σ²")):
            sel = sorted((r for r in rows if r["sim"]["bn_cfg_hz"] == bn
                          and abs(r["sim"]["power"] / (2 / (2 * 10**4.5 * 1e-3)) - rel) < 1e-6),
                         key=lambda r: r["sim"]["f_b_hz"])  # fmt: skip
            x = [r["sim"]["f_b_hz"] for r in sel]
            ax.plot(x, [r["pred"]["r_corrected"] for r in sel], color=c, linewidth=2)
            ax.plot(x, [r["sim"]["r_corrected"] for r in sel], linestyle="none", marker=mk, markersize=7,
                    markerfacecolor=c, markeredgecolor=SURFACE, markeredgewidth=1.5, label=lab)  # fmt: skip
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1.0, color=INK2, linewidth=1, linestyle=":")
        ax.set_xlabel("despread beat frequency (Hz)")
        ax.set_title(f"loop configured at {bn:g} Hz, T = 1 ms (lines: P6; markers: simulation)", fontsize=10)
        _style(ax)
    axes[0].set_ylabel("variance mismatch r")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    save(fig, OUT / "f14-3_mismatch_vs_beat.png")


# ------------------------------------------------------------------------------------- G3: E2's figures, f10-1 to f10-5
# Sources, pinned. E2 run 2 (confirmatory, commit 7bc707e) and its summary's SHA-256 as s29 recorded it; s29 as
# committed in 4482537; E2K's planning dry run (L_B per segment, recomputed from run 2 and s29 by E2K's code); E0's
# G-hz loop files on FGI segment A (C/A) and SpoofRepo L5.
G3_E2_RUN = "6214cf52489f"
G3_E2_SUMMARY_SHA256 = "4419fd70188279102a2ab862fda3ef17acdbb81018b8793918d165b11e962c99"
G3_S29 = RES / "s29_true_analog_jmax.json"
G3_S29_SHA256 = "efd04c8d0cc39d2d373fb7fae6454793f80c2f8d88648226b99d7562a70e6fc2"
G3_E2K_PLAN = Path("dev") / "e2k-dryrun-task13.json"
G3_E2K_PLAN_SHA256 = "3b8f7611f7f65ba499b973ad8723b9d21f3539cbf3ddf8087facb64bdc8a0af2"
G3_E0_RUNS = (("fee767ba3538", "C/A, FGI segment A"), ("46b76d4b47d9", "L5, SpoofRepo"))
G3_LEVELS = ("50.0", "55.0", "60.0", "65.0", "70.0")
G3_SEGMENTS = ("A", "B")
G3_FAMILIES = {"noise": "band-limited noise", "swept_cw": "swept CW", "chirp": "chirp"}
G3_B1_BAR = 0.05  # r - 1/((C/N0) T), pre-registered
G3_TOL = 0.10  # |R - 1| of a front-end cell, pre-registered
G3_GHZ = (0.3, 5.0)  # G-hz bars, dB and degrees
# one colour per loop cell, in the palette's fixed order (slots 1-6), on both signals
C5, C6 = "#e87ba4", "#008300"
G3_CELLS = {"default": (C1, "o"), "default-o2": (C2, "s"), "bn15-t1": (C3, "D"), "bn5-t20": (C4, "^"),
            "bn15-t20": (C5, "v"), "bn5-t1": (C6, "P")}  # fmt: skip
# The loop cells as the paper names them, by their effective noise bandwidth and T (Appendix B, Table B.3). The default
# loop's B_n,eff of 30.26 Hz is the run files' bn_eff_hz (e.g. run-summaries/E3/8e38fa9eaa18/summary.json, 30.256 Hz).
LOOP_NAMES = {"default": "the default loop (B_n,eff 30.26 Hz, configured 35 Hz)",
              "default-o2": "the default loop at second order (configured 35 Hz)",
              "bn15-t1": "the 15 Hz, 1 ms loop", "bn15-t20": "the 15 Hz, 20 ms loop", "bn5-t20": "the 5 Hz, 20 ms loop",
              "bn5-t1": "the 5 Hz, 1 ms loop"}  # fmt: skip


# E2K (confirmatory, code 3eaed0b) ended on a gate failure (G-warmup-lock) and so wrote no manifest: its summary is
# pinned by SHA-256. s30 rebuilt the K rule's tables from E2K's hash-checked unit files and simulated the rule's null.
G3_E2K_RUN = "0443516ca48c"
G3_E2K_SUMMARY_SHA256 = "802582093b0c79c0e5df1c9fcda8f7faae70ce2ebdd81c7c27c78b2b34aa51ed"
G3_S30 = RES / "s30_k_rule_null.json"
G3_S30_SHA256 = "8ea0104304f46233c63ae3f1186566564665ba5c38ecb31d9feda268d282d1ba"
G3_K_BAR = 0.2  # K = 51 if the median |sigma^2_101 / sigma^2_51 - 1| is at most this


class SourceRefused(ValueError):
    """A source is not the run or file the figures name."""


def checked_run(root: Path, experiment: str, run_id: str) -> Path:
    """root/experiment/run_id, refused unless it holds a manifest that names run_id (a finished run)."""
    run = root / experiment / run_id
    manifest = run / "manifest.json"
    if not manifest.is_file():
        raise SourceRefused(f"{run}: no manifest.json, so no finished run {run_id}")
    found = json.loads(manifest.read_text()).get("run_id")
    if found != run_id:
        raise SourceRefused(f"{run}: the manifest names run {found!r}, the figures name {run_id!r}")
    return run


def checked_file(path: Path, sha256: str) -> Path:
    """path, refused unless its SHA-256 is sha256."""
    digest = sha256_file(path)
    if digest != sha256:
        raise SourceRefused(f"{path}: SHA-256 {digest}, the figures name {sha256}")
    return path


def g3_sources(root: Path) -> dict[str, Any]:
    """Every source of the G3 figures, each refused unless it is the pinned one: run 2's summary, s29 (which must
    name run 2 and its summary's SHA-256), E2K's dry run (whose residual_pass must be run 2's per segment), the E0
    loop files, E2K's summary (no manifest: the run failed a gate) and s30 (which must name E2K and that summary)."""
    run2 = checked_run(root, "E2", G3_E2_RUN)
    summary = json.loads(checked_file(run2 / "summary.json", G3_E2_SUMMARY_SHA256).read_text())
    s29 = json.loads(checked_file(G3_S29, G3_S29_SHA256).read_text())
    named = (s29["e2_run2"]["run_id"], s29["e2_run2"]["summary_sha256"])
    if named != (G3_E2_RUN, G3_E2_SUMMARY_SHA256):
        raise SourceRefused(f"s29 reads run {named[0]} with summary SHA-256 {named[1]}, not run {G3_E2_RUN}")
    plan = json.loads(checked_file(root / G3_E2K_PLAN, G3_E2K_PLAN_SHA256).read_text())
    for seg in G3_SEGMENTS:
        if plan["front"][seg]["residual_pass"] != summary["segments"][seg]["residual_pass"]:
            raise SourceRefused(f"E2K's dry run: segment {seg}'s residual_pass is not run {G3_E2_RUN}'s")
    loops = {rid: [json.loads(p.read_text()) for p in sorted((checked_run(root, "E0b", rid) / "loop").glob("*.json"))]
             for rid, _ in G3_E0_RUNS}  # fmt: skip
    return {"summary": summary, "s29": s29, "plan": plan, "loops": loops, **g3_k_sources(root)}


def g3_k_sources(root: Path) -> dict[str, Any]:
    """E2K's summary, pinned by SHA-256 (the run failed a gate, so it has no manifest), and s30, which must name E2K
    and that summary's SHA-256."""
    e2k = json.loads(checked_file(root / "E2K" / G3_E2K_RUN / "summary.json", G3_E2K_SUMMARY_SHA256).read_text())
    s30 = json.loads(checked_file(G3_S30, G3_S30_SHA256).read_text())
    named = (s30["e2k"]["run_id"], s30["e2k"]["summary_sha256"])
    if named != (G3_E2K_RUN, G3_E2K_SUMMARY_SHA256):
        raise SourceRefused(f"s30 reads run {named[0]} with summary SHA-256 {named[1]}, not E2K run {G3_E2K_RUN}")
    return {"e2k": e2k, "s30": s30}


def paired_sums(cell: Mapping[str, Any]) -> dict[str, float]:
    """A front-end cell's Var(dPhi) and paired excess per mode, summed over its ghosts (R = excess_B / excess_A)."""
    keys = ("var_a", "excess_a", "var_b", "excess_b")
    return {k: math.fsum(g[k] for g in cell["excess"].values()) for k in keys}


def fig_g3_paired(summary: Mapping[str, Any]) -> Path:
    """Var(dPhi) against the paired excess, modes A and B, per segment, family and level (run 2's front_end)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.4), facecolor=SURFACE, sharex=True, sharey=True)
    lo, hi = 1.5e-6, 9e-4
    for row, fam in zip(axes, ("noise", "swept_cw"), strict=True):
        for ax, seg in zip(row, G3_SEGMENTS, strict=True):
            ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle=":")
            for lv in G3_LEVELS:
                s = paired_sums(summary["segments"][seg]["front_end"][fam][lv])
                ax.plot([s["excess_a"], s["excess_b"]], [s["var_a"], s["var_b"]], color=INK2, linewidth=1)
                for x, y, c, mk in ((s["excess_b"], s["var_b"], C2, "s"), (s["excess_a"], s["var_a"], C1, "o")):
                    ax.plot(x, y, linestyle="none", marker=mk, markersize=8, markerfacecolor=c,
                            markeredgecolor=SURFACE, markeredgewidth=1.5)  # fmt: skip
                ax.annotate(f"{float(lv):g}", (s["excess_b"], s["var_b"]), textcoords="offset points",
                            xytext=(-6, 6), fontsize=8, color=INK2, ha="right")  # fmt: skip
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_title(f"segment {seg}, {G3_FAMILIES[fam]}", fontsize=10)
            _style(ax)
    axes[0][0].text(7e-4, 2.5e-6, "dotted diagonal: Var(ΔΦ) = excess,\nnothing cancels against the clean twin",
                    fontsize=8, color=INK2, ha="right", va="bottom")  # fmt: skip
    for ax in axes[1]:
        ax.set_xlabel("paired excess Σ_g [Var(ΔΦ) + 2 Cov(e_c, ΔΦ)] (cycles²)")
    for ax in axes[:, 0]:
        ax.set_ylabel("twin-difference variance Σ_g Var(ΔΦ) (cycles²)")
    handles = [Line2D([], [], color=c, marker=mk, linestyle="none", markersize=8, label=lab)
               for c, mk, lab in ((C1, "o", "mode A"), (C2, "s", "mode B"))]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.955))  # fmt: skip
    fig.suptitle("Paired decomposition, E2 run 2: one marker pair per J/N₀ level (dB-Hz, labelled)", color=INK,
                 fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, OUT / "f10-1_paired_decomposition.png")


def fig_g3_yardstick(summary: Mapping[str, Any], s29: Mapping[str, Any]) -> Path:
    """R(B/A) from run 2 and R_TA from s29, each +- SE, against J/N0, with the +-0.10 band."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), facecolor=SURFACE, sharex=True, sharey=True)
    xs = [float(lv) for lv in G3_LEVELS]
    for row, fam in zip(axes, ("noise", "swept_cw"), strict=True):
        for ax, seg in zip(row, G3_SEGMENTS, strict=True):
            ax.axhspan(1 - G3_TOL, 1 + G3_TOL, color=GRID, alpha=0.6, linewidth=0)
            ax.axhline(1.0, color=INK2, linewidth=1)
            run = [summary["segments"][seg]["front_end"][fam][lv] for lv in G3_LEVELS]
            sim = [s29["cells"][seg][fam][lv] for lv in G3_LEVELS]
            series = (
                ([x - 0.4 for x in xs], [c["ratio"] for c in run], [c["ratio_se"] for c in run],
                 [c["verdict"] for c in run], C2, "s"),
                ([x + 0.4 for x in xs], [c["ratio_truth"] for c in sim], [c["ratio_truth_se"] for c in sim],
                 [c["verdict"] for c in sim], C1, "o"),
            )  # fmt: skip
            for x, y, se, verdicts, c, mk in series:
                ax.errorbar(x, y, yerr=se, fmt="none", ecolor=c, elinewidth=1.5, capsize=3)
                ax.plot(x, y, color=c, linewidth=1.2, alpha=0.5)
                for xi, yi, si, v in zip(x, y, se, verdicts, strict=True):
                    face = SURFACE if v == "unresolved" else c
                    ax.plot(xi, yi, linestyle="none", marker=mk, markersize=8, markerfacecolor=face,
                            markeredgecolor=c if v == "unresolved" else SURFACE, markeredgewidth=1.5)  # fmt: skip
                    if v == "fail":
                        ax.annotate("fail", (xi, yi - si), xytext=(0, -11), textcoords="offset points", fontsize=8,
                                    color=INK, ha="center")  # fmt: skip
            ax.set_ylim(0.68, 1.14)
            ax.set_xticks(xs)
            ax.set_title(f"segment {seg}, {G3_FAMILIES[fam]}", fontsize=10)
            _style(ax)
    axes[0][0].text(69.6, 1 + G3_TOL - 0.012, "±0.10", fontsize=8, color=INK2, ha="right", va="top")
    for ax in axes[1]:
        ax.set_xlabel("J/N₀ (dB-Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("ratio of paired excesses")
    handles = [
        Line2D([], [], color=C2, marker="s", markersize=8, label="R(B/A): mode B / mode A, E2 run 2 (the "
               "pre-registered yardstick)"),
        Line2D([], [], color=C1, marker="o", markersize=8, label="R_TA: the simulated true front end / mode A (the "
               "addendum)"),
        Line2D([], [], color=INK2, marker="s", markerfacecolor=SURFACE, linestyle="none", markersize=8,
               label="hollow: unresolved (SE > 0.05)"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=1, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.95))  # fmt: skip
    fig.suptitle("Front-end yardstick: ratio of paired excesses ± 1 SE (band: the ±0.10 tolerance)", color=INK,
                 fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    return save(fig, OUT / "f10-2_frontend_yardstick.png")


def b1_excess(summary: Mapping[str, Any], seg: str, fam: str) -> dict[str, list[float]]:
    """r - 1/((C/N0) T) per ghost PRN and level, from run 2's per-segment residual records."""
    res = summary["segments"][seg]["residual"][fam]
    prns = [str(p) for p in summary["segments"][seg]["ghost_prn"]]
    return {prn: [res[lv][prn]["r"] - res[lv][prn]["floor"] for lv in G3_LEVELS] for prn in prns}


def fig_g3_b1(summary: Mapping[str, Any], plan: Mapping[str, Any], s29: Mapping[str, Any]) -> Path:
    """r - 1/((C/N0) T) per ghost against J/N0, per family and segment (run 2's residual), with the 0.05 bar and L_B
    per segment and combined (E2K's dry run)."""
    fams = ("noise", "swept_cw", "chirp")
    fig, axes = plt.subplots(3, 2, figsize=(10, 9.6), facecolor=SURFACE, sharex=True)
    xs = [float(lv) for lv in G3_LEVELS]
    for row, fam in zip(axes, fams, strict=True):
        both = plan["ceiling"][fam]
        top = 1.15 * max(v for seg in G3_SEGMENTS for ys in b1_excess(summary, seg, fam).values() for v in ys)
        for ax, seg in zip(row, G3_SEGMENTS, strict=True):
            for (prn, y), c, mk in zip(b1_excess(summary, seg, fam).items(), (C1, C2), ("o", "s"), strict=True):
                ax.plot(xs, y, color=c, linewidth=2, marker=mk, markersize=8, markeredgecolor=SURFACE,
                        markeredgewidth=1.5, label=f"ghost PRN {prn}")  # fmt: skip
            ax.axhline(G3_B1_BAR, color=INK, linewidth=1)
            ceiling = plan["front"][seg]["ceiling_db_hz"][fam]
            if ceiling is None:
                ok = summary["segments"][seg]["residual_pass"][fam]
                first = next(float(lv) for lv in G3_LEVELS if not ok[lv])
                note = f"L_B({seg}) none: B1 fails from {first:g} dB-Hz"
            else:
                ax.axvline(ceiling, color=INK2, linewidth=1, linestyle=":")
                note = f"L_B({seg}) = {ceiling:g} dB-Hz"
            ax.text(0.02, 0.96, note, transform=ax.transAxes, fontsize=8.5, color=INK, va="top")
            ax.set_ylim(0, top)
            ax.set_xticks(xs)
            combined = "none" if both is None else f"{both:g} dB-Hz"
            ax.set_title(f"segment {seg}, {G3_FAMILIES[fam]}\naddendum's combined L_B: {combined}", fontsize=10)
            anchor = (0.0, 0.15) if fam == "chirp" else (0.0, 0.42)  # in the empty band of each row
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left", bbox_to_anchor=anchor)
            _style(ax)
        row[0].set_ylabel("r − 1/((C/N₀)·T)")
    axes[0][0].annotate("B1 bar 0.05", (55.3, G3_B1_BAR), xytext=(0, 4), textcoords="offset points", fontsize=8,
                        color=INK2)  # fmt: skip
    for ax in axes[2]:
        ax.set_xlabel("J/N₀ (dB-Hz)")
    grid_top = float(G3_LEVELS[-1])  # a J_max_TA at the top of the grid only says "at least this"

    def ta(fam: str) -> str:
        v = s29["decisions"]["families"][fam]["combined_db_hz"]
        return "none" if v is None else (f"≥ {v:g}" if v >= grid_top else f"{v:g}")

    jmax = ", ".join(f"{G3_FAMILIES[f]} {ta(f)}" for f in fams)
    d = summary["decisions"]
    if all(d["j_max_db_hz"][f] is None for f in fams):
        pre_text = "J_max, and so L_B, none for every family"
    else:
        pre_text = "L_B " + ", ".join(f"{G3_FAMILIES[f]} {d['ceiling_db_hz'][f]}" for f in fams)
    fig.suptitle(f"B1 residual above the thermal floor, mode A, E2 run 2\nL_B under the addendum "
                 f"(J_max_TA: {jmax} dB-Hz; {grid_top:g} is the top of the grid)\nunder the pre-registered "
                 f"rules: {pre_text}", color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1))
    return save(fig, OUT / "f10-3_b1_residual.png")


def fig_g3_identified_h(loops: Mapping[str, list[dict[str, Any]]]) -> Path:
    """Identified H_phi on real twins against the model per tone (E0's G-hz rows), per loop cell and signal."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), facecolor=SURFACE, sharex=True, sharey="row")
    for col, (rid, label) in enumerate(G3_E0_RUNS):
        for loop in loops[rid]:
            judged = [r for r in loop["rows"] if r["status"] in ("pass", "fail")]
            f = [r["f_hz"] for r in judged]
            c, mk = G3_CELLS[loop["cell"]]
            for ax, key in zip(axes[:, col], ("err_db", "err_deg"), strict=True):
                ax.plot(f, [r[key] for r in judged], color=c, linewidth=1.5, marker=mk, markersize=7,
                        markeredgecolor=SURFACE, markeredgewidth=1.2)  # fmt: skip
        axes[0][col].set_title(f"{label} (E0)", fontsize=10)
        for ax in axes[:, col]:
            ax.axhline(0.0, color=INK2, linewidth=1)
            ax.set_xscale("log")
            _style(ax)
        axes[1][col].set_xlabel("tone frequency (Hz)")
    axes[0][0].set_ylim(-0.02, 0.02)
    axes[1][0].set_ylim(-0.12, 0.12)
    axes[0][0].set_ylabel("gain error (dB)")
    axes[1][0].set_ylabel("phase error (degrees)")
    cells = [cell for cell in G3_CELLS if any(loop["cell"] == cell for ls in loops.values() for loop in ls)]
    handles = [Line2D([], [], color=G3_CELLS[cell][0], marker=G3_CELLS[cell][1], markersize=7,
                      label=LOOP_NAMES[cell].removeprefix("the ")) for cell in cells]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.925), title="loop", title_fontsize=8.5)  # fmt: skip
    fig.suptitle(f"Identified loop response H_φ on real twins against the model: identified / model per judged "
                 f"tone\n(the G-hz bars, ±{G3_GHZ[0]:g} dB and ±{G3_GHZ[1]:g}°, lie far outside these axes)",
                 color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    return save(fig, OUT / "f10-4_identified_h.png")


def spread_labels(values: Mapping[str, float], gap_decades: float) -> dict[str, float]:
    """Label heights for a log axis: each at its value unless that is within gap_decades of the label below it."""
    out: dict[str, float] = {}
    last = -math.inf
    for key in sorted(values, key=lambda k: values[k]):
        pos = max(math.log10(values[key]), last + gap_decades)
        out[key], last = 10**pos, pos
    return out


G3_K_ENSEMBLES = (("K = 51 (k-cond first 51)", "K = 51\nfirst 51 of the 101"), ("K = 101 (k-cond)", "K = 101"),
                  ("independent 51 (k-noise)", "K = 51\nan independent ensemble"))  # fmt: skip


def fig_g3_k(e2k: Mapping[str, Any], s30: Mapping[str, Any]) -> Path:
    """K's rule on E2K: sigma^2_oracle against K per satellite, and the per-epoch statistic against its Gaussian null
    (s30, which rebuilt E2K's tables; its K rule statistic must be E2K's own)."""
    obs, k = s30["e2k"], e2k["decisions"]["k_convergence"]
    if obs["designs"]["nested"]["median_rel_change"] != k["median_rel_change"]:
        raise SourceRefused("s30's K rule statistic is not E2K's decisions.k_convergence")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.9), facecolor=SURFACE,
                                      gridspec_kw={"width_ratios": (1.0, 1.55)})  # fmt: skip
    # left: sigma^2_oracle against K, per satellite (median over the epochs from onset + 2 s)
    xs = range(len(G3_K_ENSEMBLES))
    ends = {}
    for prn, by in obs["per_prn"].items():
        ys = [by[key]["median_var_cyc2_post_onset"] for key, _ in G3_K_ENSEMBLES]
        # K = 51 and 101 are nested (one ensemble); the independent 51 is another ensemble: no line to it
        left.plot(xs[:2], ys[:2], color=C1, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE,
                  markeredgewidth=1.5)  # fmt: skip
        left.plot(xs[2:], ys[2:], color=C1, linestyle="none", marker="o", markersize=8, markeredgecolor=SURFACE,
                  markeredgewidth=1.5)  # fmt: skip
        ends[prn] = ys[-1]
    for prn, y in spread_labels(ends, 0.035).items():
        left.annotate(f"PRN {prn}", (len(G3_K_ENSEMBLES) - 1, y), xytext=(10, 0), textcoords="offset points",
                      fontsize=8, color=INK, va="center")  # fmt: skip
    left.set_yscale("log")
    left.set_xticks(list(xs))
    left.set_xticklabels([lab for _, lab in G3_K_ENSEMBLES], fontsize=8)
    left.set_xlim(-0.3, len(G3_K_ENSEMBLES) - 0.4)
    left.set_ylabel("median σ²_oracle from onset + 2 s (cycles²)")
    left.set_title("σ²_oracle against K, per satellite", fontsize=10)
    _style(left)
    # right: the per-epoch statistic, stacked by the rows before and from the onset, with one Gaussian replication
    h = obs["histogram"]
    edges = h["edges"]
    lo, width = edges[:-1], [b - a for a, b in zip(edges[:-1], edges[1:], strict=True)]
    n = h["observed_nested"]["n"]
    before = [100 * c / n for c in h["observed_nested_before_onset"]["counts"]]
    after = [100 * c / n for c in h["observed_nested_from_onset"]["counts"]]
    right.bar(lo, after, width=width, align="edge", color=C1, edgecolor=SURFACE, linewidth=0.6,
              label="rows from the onset")  # fmt: skip
    right.bar(lo, before, width=width, bottom=after, align="edge", color=C2, edgecolor=SURFACE, linewidth=0.6,
              label="rows before the onset (receiver jitter)")  # fmt: skip
    g = h["gaussian_same_pattern"]
    right.stairs([100 * c / g["n"] for c in g["counts"]], edges, color=INK, linewidth=1.5,
                 label="one Gaussian replication, E2K's pattern")  # fmt: skip
    null = obs["realized_pattern"]["null"]
    right.axvspan(null["p05"], null["p95"], color=INK2, alpha=0.35, linewidth=0)
    right.axvline(G3_K_BAR, color=INK, linewidth=1.5)
    right.axvline(k["median_rel_change"], color=INK2, linewidth=1)
    top = right.get_ylim()[1]
    right.annotate(f"bar {G3_K_BAR:g}: K = 51\nif the median ≤ {G3_K_BAR:g}", (G3_K_BAR, 0.4 * top), xytext=(5, 0),
                   textcoords="offset points", fontsize=8, color=INK, va="top")  # fmt: skip
    above = (h["observed_nested"]["above"], h["observed_nested_before_onset"]["above"], g["above"])
    right.text(0.985, 0.66, f"E2K's median {k['median_rel_change']:.4f} ({k['epochs']:.0f} rows; thin line)\n"
               f"Gaussian null of the median, E2K's pattern: {null['median']:.4f}\n"
               f"its 5–95 % (shaded): {null['p05']:.4f}–{null['p95']:.4f}\n"
               f"{obs['realized_pattern']['reps_at_or_above_observed']} of {null['reps']} replications reach "
               f"{k['median_rel_change']:.4f}\n"
               f"beyond {edges[-1]:g}: {above[0]} rows ({above[1]} before the onset); Gaussian {above[2]}",
               transform=right.transAxes, fontsize=8, color=INK, ha="right", va="top")  # fmt: skip
    right.set_xlim(0, edges[-1])
    right.set_xlabel("per-epoch |σ²₁₀₁ / σ²₅₁ − 1| (K = 101 block against its first 51)")
    right.set_ylabel("share of epoch-satellite rows (%)")
    right.set_title("K's rule: the statistic per epoch, and its median", fontsize=10)
    right.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    _style(right)
    d = e2k["decisions"]
    fig.suptitle(f"K on E2K (segment A, noise at L_K = {d['k_level_db_hz']['noise']:g} dB-Hz, "
                 f"under the addendum): K = {d['k']}\nK's statistic lies near its Gaussian null value, at about half "
                 "the bar", color=INK, fontsize=11, y=0.98)  # fmt: skip
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.85, wspace=0.22)
    return save(fig, OUT / "f10-5_k_rule.png")


# ---------------------------------------------------------------------------------------- P2c: E2 run 3, f10-6 to f10-8
# Sources, pinned. E2 run 3 (confirmatory, code db790aa, ghost truth) and its summary's SHA-256 as s34 pinned it; s33
# (committed in a907825, before run 3 started) and s34 (committed in 2c809bd). Run 2 is G3_E2_RUN, pinned above.
P2C_E2_RUN = "9650dc00e766"
P2C_E2_SUMMARY_SHA256 = "f38389b07f8c025114d980d4c0cef1952f6f102b2f5d493e1eb19f717be2a88b"
P2C_S33 = RES / "s33_front_end_prediction.json"
P2C_S33_SHA256 = "cee73739dcc8b2c207ab5b2b9683ddecb92412e583d6c75e80a21b141e8579ac"
P2C_S34 = RES / "s34_front_end_acceptance.json"
P2C_S34_SHA256 = "b0a194d5163c10cb66e4bd46ef1ab9b2d6a0431750c0eb140bab14643374f1e9"
P2C_TAUS = (("0.001", "τ = 1 ms", C1, "o"), ("0.01", "τ = 10 ms", C2, "s"), ("0.1", "τ = 100 ms", C3, "D"))
P2C_S33_LEVELS = tuple(f"{lv:.1f}" for lv in range(50, 90, 5))
P2C_SE_MAX = 0.05  # a front-end cell with a larger SE(R) is unresolved
P2C_SLOPE_TOL = 0.10


def p2c_sources(root: Path) -> dict[str, Any]:
    """Every source of f10-6 to f10-8, each refused unless it is the pinned one: run 3's summary (a finished run), run
    2's summary, s33 (which must name run 2 and its summary's SHA-256) and s34 (which must name run 3's summary, s33 and
    run 2's summary by these SHA-256)."""
    run3 = json.loads(
        checked_file(checked_run(root, "E2", P2C_E2_RUN) / "summary.json", P2C_E2_SUMMARY_SHA256).read_text()
    )
    run2 = json.loads(
        checked_file(checked_run(root, "E2", G3_E2_RUN) / "summary.json", G3_E2_SUMMARY_SHA256).read_text()
    )
    s33 = json.loads(checked_file(P2C_S33, P2C_S33_SHA256).read_text())
    named = (s33["e2_run2"]["run_id"], s33["e2_run2"]["summary_sha256"])
    if named != (G3_E2_RUN, G3_E2_SUMMARY_SHA256):
        raise SourceRefused(f"s33 reads run {named[0]} with summary SHA-256 {named[1]}, not run {G3_E2_RUN}")
    s34 = json.loads(checked_file(P2C_S34, P2C_S34_SHA256).read_text())
    ins = s34["inputs"]
    judged = (ins["run3_summary"]["run_id"], ins["run3_summary"]["sha256"], ins["s33"]["sha256"],
              ins["run2_summary"]["sha256"])  # fmt: skip
    pinned = (P2C_E2_RUN, P2C_E2_SUMMARY_SHA256, P2C_S33_SHA256, G3_E2_SUMMARY_SHA256)
    if judged != pinned:
        raise SourceRefused(f"s34 judged run {judged[0]} (summary {judged[1]}), s33 {judged[2]} and run 2's summary "
                            f"{judged[3]}, not the pinned {pinned}")  # fmt: skip
    return {"run3": run3, "run2": run2, "s33": s33, "s34": s34}


def check_s34_z(run3: Mapping[str, Any], s33: Mapping[str, Any], s34: Mapping[str, Any]) -> None:
    """Refuse s34 unless each of its z is (R_run3 - R_B,s33) / sqrt(SE_run3^2 + SE_s33^2) from these two sources, and
    its chi2 (the sum of z^2), n (the cells present) and max_abs_z per segment are what those z give, so that f10-6
    draws and prints the values s34 judged."""
    for seg, rec in s34["segments"].items():
        mine: list[float] = []
        for key, z in rec["z"].items():
            fam, lv = key.split("/")
            r = run3["segments"][seg]["front_end"][fam][lv]
            p = s33["cells"][seg][fam][lv]
            mine.append((r["ratio"] - p["ratio_B"]) / math.sqrt(r["ratio_se"] ** 2 + p["ratio_B_se"] ** 2))
            if not math.isclose(mine[-1], z, rel_tol=1e-12, abs_tol=1e-12):
                raise SourceRefused(f"s34's z at segment {seg}, {key} is {z}; run 3 and s33 give {mine[-1]}")
        if rec["n"] != len(mine):
            raise SourceRefused(f"s34's n for segment {seg} is {rec['n']}; it holds {len(mine)} z")
        derived = {"chi2": math.fsum(z * z for z in mine), "max_abs_z": max(abs(z) for z in mine)}
        for field, value in derived.items():
            if not math.isclose(rec[field], value, rel_tol=1e-12, abs_tol=1e-12):
                raise SourceRefused(f"s34's {field} for segment {seg} is {rec[field]}; its z give {value}")


def _point(ax: Axes, x: float, y: float, se: float, c: str, mk: str, hollow: bool) -> None:
    ax.errorbar([x], [y], yerr=[se], fmt="none", ecolor=c, elinewidth=1.5, capsize=3)
    ax.plot(x, y, linestyle="none", marker=mk, markersize=8, markerfacecolor=SURFACE if hollow else c,
            markeredgecolor=c if hollow else SURFACE, markeredgewidth=1.5)  # fmt: skip


def fig_p2c_yardstick(run3: Mapping[str, Any], run2: Mapping[str, Any], s33: Mapping[str, Any],
                      s34: Mapping[str, Any]) -> Path:  # fmt: skip
    """Run 3's R(B/A) against run 2's and s33's predicted R_B, each +- SE, per segment, noise and swept CW, 50-70
    dB-Hz, with the +-0.10 band; each column carries s34's verdict on that segment."""
    check_s34_z(run3, s33, s34)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), facecolor=SURFACE, sharex=True, sharey=True)
    xs = [float(lv) for lv in G3_LEVELS]
    for row, fam in zip(axes, ("noise", "swept_cw"), strict=True):
        for ax, seg in zip(row, G3_SEGMENTS, strict=True):
            ax.axhspan(1 - G3_TOL, 1 + G3_TOL, color=GRID, alpha=0.6, linewidth=0)
            ax.axhline(1.0, color=INK2, linewidth=1)
            r3 = [run3["segments"][seg]["front_end"][fam][lv] for lv in G3_LEVELS]
            r2 = [run2["segments"][seg]["front_end"][fam][lv] for lv in G3_LEVELS]
            pb = [s33["cells"][seg][fam][lv] for lv in G3_LEVELS]
            series = (
                (-0.6, [c["ratio"] for c in r2], [c["ratio_se"] for c in r2], [c["verdict"] for c in r2], C2, "s"),
                (0.0, [c["ratio_B"] for c in pb], [c["ratio_B_se"] for c in pb], [None] * len(pb), C3, "D"),
                (0.6, [c["ratio"] for c in r3], [c["ratio_se"] for c in r3], [c["verdict"] for c in r3], C1, "o"),
            )
            for dx, y, se, verdicts, c, mk in series:
                x = [v + dx for v in xs]
                ax.plot(x, y, color=c, linewidth=1.2, alpha=0.5)
                for xi, yi, si, v in zip(x, y, se, verdicts, strict=True):
                    _point(ax, xi, yi, si, c, mk, v == "unresolved")
                    if v == "fail" and c == C1:
                        ax.annotate("fail", (xi, yi), xytext=(9, 0), textcoords="offset points", fontsize=8,
                                    color=INK, ha="left", va="center")  # fmt: skip
            ax.set_ylim(0.48, 1.14)
            ax.set_xticks(xs)
            ax.set_title(f"segment {seg}, {G3_FAMILIES[fam]}", fontsize=10)
            _style(ax)
    for ax, seg in zip(axes[0], G3_SEGMENTS, strict=True):
        rec = s34["segments"][seg]
        worst = max(rec["z"], key=lambda k: abs(rec["z"][k]))
        fam, lv = worst.split("/")
        verdict = "accepted" if rec["accepted"] else "rejected"
        ax.text(0.98, 0.04, f"acceptance test, segment {seg}: Σz² = {rec['chi2']:.2f} against {rec['chi2_bound']:.2f} "
                f"(n = {rec['n']}),\nmax |z| = {rec['max_abs_z']:.2f} ({G3_FAMILIES[fam]}, {float(lv):g} dB-Hz): "
                f"{verdict}",
                transform=ax.transAxes, fontsize=8, color=INK, ha="right", va="bottom")  # fmt: skip
    axes[0][0].text(69.6, 1 + G3_TOL - 0.012, "±0.10", fontsize=8, color=INK2, ha="right", va="top")
    for ax in axes[1]:
        ax.set_xlabel("J/N₀ (dB-Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("ratio of paired excesses, B / A")
    handles = [
        Line2D([], [], color=C1, marker="o", markersize=8, label="R(B/A), E2 run 3 (out of sample for the "
               "prediction; conditional, exploratory; front-end premise unresolved)"),
        Line2D([], [], color=C2, marker="s", markersize=8, label="R(B/A), E2 run 2 (in sample for the prediction)"),
        Line2D([], [], color=C3, marker="D", markersize=8, label="R_B predicted by the simulated front end (committed "
               "before run 3)"),
        Line2D([], [], color=INK2, marker="o", markerfacecolor=SURFACE, linestyle="none", markersize=8,
               label=f"hollow: unresolved (SE > {P2C_SE_MAX:g}); \"fail\" marks a failing run 3 cell"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=1, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.95))  # fmt: skip
    fig.suptitle("The registered yardstick in run 3 against the prediction made before it, ± 1 SE (band: the ±0.10 "
                 "tolerance)", color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return save(fig, OUT / "f10-6_run3_yardstick.png")


def ghost_excess(summary: Mapping[str, Any], seg: str, fam: str) -> dict[str, list[float]]:
    """The paired excess Var(e_u,g) - Var(e_c,g) of each ghost in mode A per level (cycles^2), keyed by ghost channel:
    segments.<s>.front_end.<family>.<level>.excess.<channel>.excess_a."""
    cells = summary["segments"][seg]["front_end"][fam]
    chans = list(cells[G3_LEVELS[0]]["excess"])
    return {ch: [cells[lv]["excess"][ch]["excess_a"] for lv in G3_LEVELS] for ch in chans}


def sci(x: float) -> str:
    """x as m × 10^e with two significant digits and a Unicode minus and superscripts, for figure labels."""
    m, e = f"{x:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m.replace('-', '−')} × 10{str(int(e)).translate(sup)}"


def fig_p2c_ghost_excess(run3: Mapping[str, Any]) -> Path:
    """The ghosts' paired excess in mode A per level and family, both segments (run 3), on a log axis; a value at or
    below 0 is drawn as a hollow triangle on the bottom edge and labelled."""
    fams = (("noise", C1), ("swept_cw", C2), ("chirp", C3))
    lo, hi = 3e-9, 1e-3
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), facecolor=SURFACE, sharey=True)
    xs = [float(lv) for lv in G3_LEVELS]
    for ax, seg in zip(axes, G3_SEGMENTS, strict=True):
        s = run3["segments"][seg]
        prn = {ch: int(s["channels"][ch][2]) for ch in s["front_end"]["noise"][G3_LEVELS[0]]["excess"]}
        for fam, c in fams:
            per = ghost_excess(run3, seg, fam)
            mean = [math.fsum(v) / len(v) for v in zip(*per.values(), strict=True)]
            ax.plot(xs, mean, color=c, linewidth=2)
            for (ch, ys), mk in zip(per.items(), ("o", "s"), strict=True):
                for x, y in zip(xs, ys, strict=True):
                    if y > 0:
                        ax.plot(x, y, linestyle="none", marker=mk, markersize=8, markerfacecolor=c,
                                markeredgecolor=SURFACE, markeredgewidth=1.5)  # fmt: skip
                    else:
                        ax.plot(x, lo * 1.25, linestyle="none", marker="v", markersize=8, markerfacecolor=SURFACE,
                                markeredgecolor=c, markeredgewidth=1.5, clip_on=False)  # fmt: skip
                        ax.annotate(f"PRN {prn[ch]}: {sci(y)} cycles² (≤ 0)", (x, lo * 1.25), xytext=(8, 0),
                                    textcoords="offset points", fontsize=8, color=INK, va="center")  # fmt: skip
            ax.annotate(G3_FAMILIES[fam], (xs[-1], mean[-1]), xytext=(12, 0), textcoords="offset points", fontsize=8,
                        color=INK, va="center")  # fmt: skip
        lost = [
            v for name, d in s["lost_ghost_s"].items() if "-grid-" in name and name.endswith("-A") for v in d.values()
        ]
        ax.text(0.98, 0.03, f"ghosts PRN {prn[min(prn)]} (circles) and PRN {prn[max(prn)]} (squares);\nline: their mean."
                f" Truth kept at every level:\nat most {max(lost):.3f} s lost per ghost\n(mode A grid units; bar 1.0 s)",
                transform=ax.transAxes, fontsize=8, color=INK, ha="right", va="bottom")  # fmt: skip
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_xlim(48.5, 76.5)
        ax.set_xticks(xs)
        ax.set_xlabel("J/N₀ (dB-Hz)")
        ax.set_title(f"segment {seg}", fontsize=10)
        _style(ax)
    axes[0].set_ylabel("paired excess Var(e_jammed) − Var(e_clean) (cycles²)")
    handles = [Line2D([], [], color=c, linewidth=2, marker="o", markersize=7, label=G3_FAMILIES[f]) for f, c in fams]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.92))  # fmt: skip
    fig.suptitle("Ghost truth in E2 run 3: the variance interference adds to each ghost's absolute error, mode A",
                 color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return save(fig, OUT / "f10-7_ghost_truth_excess.png")


def ta_verdict(cell: Mapping[str, Any], tau: str) -> str:
    """The front-end cell verdict on one s33 cell at one tau, by e2_frontend.cell_verdict as s34 judges s33's
    levels: R_TA against 1, its SE and its slope (tolerances 0.10 / 0.10 / 0.05)."""
    c = FrontEndCell(slopes=(cell["slope_TA"][tau],), ratio=cell["ratio_TA"][tau], ratio_se=cell["ratio_TA_se"][tau])
    return cell_verdict(c, tol=G3_TOL, slope_tol=P2C_SLOPE_TOL, se_max=P2C_SE_MAX, cell=f"s33 cell at tau {tau} s")


def fig_p2c_true_analog(s33: Mapping[str, Any]) -> Path:
    """s33's R_TA (true front end / mode A) per tau, 50-85 dB-Hz, per segment and family, +- SE, with the +-0.10
    band and run 3's top grid level."""
    fams = ("noise", "swept_cw", "chirp")
    fig, axes = plt.subplots(3, 2, figsize=(10, 10.2), facecolor=SURFACE, sharex=True)
    xs = [float(lv) for lv in P2C_S33_LEVELS]
    for row, fam in zip(axes, fams, strict=True):
        for ax, seg in zip(row, G3_SEGMENTS, strict=True):
            ax.axhspan(1 - G3_TOL, 1 + G3_TOL, color=GRID, alpha=0.6, linewidth=0)
            ax.axhline(1.0, color=INK2, linewidth=1)
            ax.axvline(float(G3_LEVELS[-1]), color=INK2, linewidth=1, linestyle=":")
            cells = [s33["cells"][seg][fam][lv] for lv in P2C_S33_LEVELS]
            for dx, (tau, _, c, mk) in zip((-0.8, 0.0, 0.8), P2C_TAUS, strict=True):
                x = [v + dx for v in xs]
                y = [cell["ratio_TA"][tau] for cell in cells]
                ax.plot(x, y, color=c, linewidth=1.2, alpha=0.5)
                for xi, yi, cell in zip(x, y, cells, strict=True):
                    v = ta_verdict(cell, tau)
                    _point(ax, xi, yi, cell["ratio_TA_se"][tau], c, mk, v == "unresolved")
            for xi, cell in zip(xs, cells, strict=True):
                if any(ta_verdict(cell, tau) == "fail" for tau, *_ in P2C_TAUS):
                    top = max(cell["ratio_TA"][t] + cell["ratio_TA_se"][t] for t, *_ in P2C_TAUS)
                    ax.annotate("fail", (xi, top), xytext=(0, 5), textcoords="offset points", fontsize=8, color=INK,
                                ha="center")  # fmt: skip
            ax.set_ylim((0.55, 1.42) if fam == "chirp" else (0.86, 1.17))
            ax.set_xticks(xs)
            ax.set_title(f"segment {seg}, {G3_FAMILIES[fam]}", fontsize=10)
            _style(ax)
        row[0].set_ylabel("R_TA: true front end / mode A")
    axes[0][0].text(70.6, 0.875, "run 3's grid ends at 70 dB-Hz", fontsize=8, color=INK2, ha="left", va="bottom")
    for ax in axes[2]:
        ax.set_xlabel("J/N₀ (dB-Hz)")
    handles = [Line2D([], [], color=c, marker=mk, markersize=8, label=lab) for _, lab, c, mk in P2C_TAUS]
    handles.append(Line2D([], [], color=INK2, marker="o", markerfacecolor=SURFACE, linestyle="none", markersize=8,
                          label=f"hollow: unresolved (SE > {P2C_SE_MAX:g})"))  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.955), title="time constant of the true front end's recursive AGC",
               title_fontsize=8.5)  # fmt: skip
    fig.suptitle("The simulated true front end against mode A, ± 1 SE, up to 85 dB-Hz (band: the ±0.10 tolerance)",
                 color=INK, fontsize=11)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return save(fig, OUT / "f10-8_s33_true_analog.png")


# ---------------------------------------------------------------------------------------------- E4-cal: f10-9 to f10-12
# Sources, pinned once E4-cal's data exist. Review s40 (G4 under both rules), s43 (reported beside G4) and s41 (E5-cal)
# as committed in review/results, and E4-cal's summary.json by the SHA-256 that all three record. This code was written
# before the data (P3 task 11): while any pin below is E4CAL_UNPINNED, `e4cal` refuses to draw.
E4CAL_UNPINNED = "unpinned: fill from the committed file after E4-cal's data (P3 task 11)"
# ---- the pin block: four SHA-256 values (hex), filled after the data on 10 Nov 2026 (P3 task 11), each of the
# file named above it
# results/E4/632fbcf2cf02/summary.json (each JSON's summary_json_sha256)
E4CAL_SUMMARY_SHA256 = "975fd51c51f416f5cbeace8307eb54159937de4861e4cfd72806ce1191f8fa14"
# review/results/s40_e4_cal.json
E4CAL_S40_SHA256 = "be0186a3643cd1f177c22c4620f469397251a931d519560ebc5037cac61c8b7f"
# review/results/s43_e4_beside.json
E4CAL_S43_SHA256 = "d8d524b459e5a8580ccc01e65f782aa9ca72709d01b45d8e4c25c25b2ad02df5"
# review/results/s41_e5_cal.json
E4CAL_S41_SHA256 = "e4b15989fc0da3b93145b96e719b6f9cada17a8123678f497a1f83820dbc93b6"
# ---- end of the pin block
E4CAL_RUN = "632fbcf2cf02"  # E4-cal's run id, review._e4_run.e4_cal_run_id() (tests/unit/test_figures_e4cal.py)
E4CAL_EXPERIMENT = "E4"
E4CAL_S40 = RES / "s40_e4_cal.json"
E4CAL_S43 = RES / "s43_e4_beside.json"
E4CAL_S41 = RES / "s41_e5_cal.json"
# the classes in s40's order (rules.classes), then the two controls, which are outside both rules
E4CAL_NAMES = {"noise": "noise", "cw": "CW", "swept_cw": "swept CW", "slow": "slow class", "chirp": "chirp",
               "slow_cw_0p1": "0.1 Hz CW"}  # fmt: skip
# E5's sides, as s41 GROUPS defines them (s41's and s45's JSON name their cells, .pairs.<pair>), in the paper's words
# (Section 5.4): a pair "<positive>-<negative>" is drawn as its two sides, never by its code
E5CAL_SIDES = {"P1": "ghost phase screen, σ_φ 0.6 rad", "P2": "ghost phase screen, σ_φ 0.1 rad",
               "P3": "common-mode oscillator phase, 0.875 rad", "P4": "common-mode oscillator phase, 0.146 rad",
               "N60": "noise at 60 dB-Hz and its slow envelope", "N50": "band-limited noise at 50 dB-Hz"}  # fmt: skip


def e5_pair(pair: str) -> tuple[str, str]:
    """An E5 pair's two sides in words ("P1-N60": the 0.6 rad ghost phase screen, noise at 60 dB-Hz and its slow
    envelope); refused for a pair that is not one of E5's."""
    pos, _, neg = pair.partition("-")
    if pos not in E5CAL_SIDES or neg not in E5CAL_SIDES:
        raise SourceRefused(f"{pair}: not one of E5's pairs")
    return E5CAL_SIDES[pos], E5CAL_SIDES[neg]


def iw_configuration(cfg: Mapping[str, Any]) -> str:
    """IW's configuration (review._e4_models.config_json) in words, as the paper reads its key (Section 5): W, the
    dynamics term, f_G and the two optional steps."""
    dyn = {"gate": f"z_g = {json_number(cfg.get('gate_z')):g}", "pospart": "the positive part of the dynamics term",
           "off": "no dynamics term"}[str(cfg["dyn"])]  # fmt: skip
    steps = ("both optional steps off" if (cfg["amp"], cfg["common_mode"]) == ("off", "off")
             else f"amplitude step {cfg['amp']}, common-mode step {cfg['common_mode']}")  # fmt: skip
    return (f"IW at W = {json_number(cfg['window_s']):g} s, {dyn}, f_G = {json_number(cfg['fg_mult']):g} B_n,eff, "
            f"{steps}" + (", causal" if cfg.get("causal") else ""))  # fmt: skip


def json_number(x: Any) -> float:
    """A number from a review JSON, NaN where it is missing: review._common writes a non-finite float as the string
    "nan", "inf" or "-inf", and a missing value is None."""
    if x is None:
        return math.nan
    if isinstance(x, str) and x in ("nan", "inf", "-inf"):
        return float(x)
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise SourceRefused(f"{x!r} is not a number")
    return float(x)


def e4cal_sources() -> dict[str, Any]:
    """s40, s43 and s41, each refused unless it is the pinned file and it scored E4-cal's run: all three name run
    E4CAL_RUN, experiment E4 and the pinned summary.json, s40 and s43 a confirmatory run; s43 read the pinned s40 (by its
    JSON's SHA-256) at s40's chosen configuration, and the s39 the rules pin (e4.S39_SHA256), whose bar f10-11 draws."""
    pins = {"E4CAL_SUMMARY_SHA256": E4CAL_SUMMARY_SHA256, "E4CAL_S40_SHA256": E4CAL_S40_SHA256,
            "E4CAL_S43_SHA256": E4CAL_S43_SHA256, "E4CAL_S41_SHA256": E4CAL_S41_SHA256}  # fmt: skip
    unfilled = [name for name, value in pins.items() if value == E4CAL_UNPINNED]
    if unfilled:
        raise SourceRefused(f"no SHA-256 pinned yet for {', '.join(unfilled)}: E4-cal's figures draw only pinned "
                            "sources (review/figures.py, the pin block)")  # fmt: skip
    docs = {"s40": json.loads(checked_file(E4CAL_S40, E4CAL_S40_SHA256).read_text()),
            "s43": json.loads(checked_file(E4CAL_S43, E4CAL_S43_SHA256).read_text()),
            "s41": json.loads(checked_file(E4CAL_S41, E4CAL_S41_SHA256).read_text())}  # fmt: skip
    for name, doc in docs.items():
        verdict = doc.get("verdict", "scored" if name == "s41" else None)  # s41 writes a verdict only when not scored
        if verdict != "scored":
            raise SourceRefused(f"{name} scored nothing ({verdict!r}): there is no figure to draw")
    provs = {"s40": docs["s40"]["provenance"], "s43": docs["s43"]["provenance"],
             "s41": docs["s41"]["meta"]["provenance"]}  # fmt: skip
    for name, p in provs.items():
        named = (p.get("run_id"), p.get("experiment"), p.get("summary_json_sha256"))
        if named != (E4CAL_RUN, E4CAL_EXPERIMENT, E4CAL_SUMMARY_SHA256):
            raise SourceRefused(f"{name} scored run {named[0]} of {named[1]} (summary SHA-256 {named[2]}), not E4-cal's "
                                f"{E4CAL_RUN} ({E4CAL_SUMMARY_SHA256})")  # fmt: skip
        if name != "s41" and p.get("confirmatory") is not True:
            raise SourceRefused(f"{name} scored an unconfirmatory run")
    read = (provs["s43"].get("s40_json") or {}).get("sha256")
    if read != E4CAL_S40_SHA256:
        raise SourceRefused(f"s43 read s40's JSON with SHA-256 {read}, not the pinned {E4CAL_S40_SHA256}")
    chosen, used = docs["s40"]["selection"]["chosen"]["key"], docs["s43"]["configuration"]["key"]
    if used != chosen:
        raise SourceRefused(f"s43 scored configuration {used}, s40 chose {chosen}")
    s39 = (provs["s43"].get("s39_json") or {}).get("sha256")
    if s39 != e4.S39_SHA256:
        raise SourceRefused(f"s43's K check read s39 with SHA-256 {s39}, not the one the rules pin ({e4.S39_SHA256})")
    return docs


def check_g4_table(g4: Mapping[str, Any], rules: Mapping[str, Any]) -> None:
    """Refuse s40's G4 record unless the U_k that f10-9 draws (g4.classes.<c>.comparisons.<b>.upper) are the table
    both verdicts were read from (g4.verdicts.upper_table.classes), and each outcome its panels print is what those U_k
    give against the bars (s40's rules): noise non-inferior under the amended rule when U < ni_margin_nats against
    every deployable baseline, a structured class won when U < 0 against every deployable baseline, and a class won
    under the original rule when U < 0 against all six; a missing or non-finite U shows nothing. Each class not
    assessed must carry its reason under both rules. So the figure draws and prints the values s40 judged."""
    v = g4["verdicts"]
    table = v["upper_table"]["classes"]
    deployable, every = tuple(rules["deployable"]), tuple(rules["baselines"]["models"])
    if set(table) != set(g4["classes"]):
        raise SourceRefused(f"s40's U table holds {sorted(table)}; its scored classes are {sorted(g4['classes'])}")
    for c, rec in g4["classes"].items():
        for b in every:
            drawn, judged = json_number(rec["comparisons"][b]["upper"]), json_number(table[c][b])
            if drawn != judged and not (math.isnan(drawn) and math.isnan(judged)):
                raise SourceRefused(f"s40's U for {c} against {b}: {drawn} in its comparisons, {judged} in its U table")
    unassessed = set(rules["classes"]) - set(table)
    for rule in ("amended", "original"):
        if set(v[rule]["not_assessed"]) != unassessed:
            raise SourceRefused(f"s40's {rule} rule gives reasons for {sorted(v[rule]['not_assessed'])}; the classes "
                                f"not assessed are {sorted(unassessed)}")  # fmt: skip

    def below(c: str, models: Sequence[str], bound: float) -> bool:
        return all(math.isfinite(u := json_number(table[c][b])) and u < bound for b in models)

    checks = [(f"the original rule's {c}", v["original"]["classes_won"].get(c), below(c, every, 0.0)) for c in table]
    checks += [(f"the amended rule's {c}", v["amended"]["structured_won"].get(c), below(c, deployable, 0.0))
               for c in rules["structured"] if c in table]  # fmt: skip
    if "noise" in table:
        margin = float(rules["ni_margin_nats"])
        checks.append(
            ("the amended rule's noise", v["amended"]["noise_noninferior"], below("noise", deployable, margin))
        )
    for what, stated, drawn in checks:
        if stated is not drawn:
            raise SourceRefused(f"s40 states {what} as {stated}; its U table gives {drawn}")


def _span(rs: Sequence[int]) -> str:
    """Realizations as 'a–b' when they run without a gap, else listed."""
    r = sorted(int(x) for x in rs)
    if len(r) > 1 and r == list(range(r[0], r[-1] + 1)):
        return f"{r[0]}–{r[-1]}"
    return ", ".join(map(str, r))


def _fill(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width, break_on_hyphens=False, break_long_words=False))


def _yes(flag: Any) -> str:
    return "yes" if flag else "no"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _minus(x: float, fmt: str) -> str:
    return format(x, fmt).replace("-", "−")


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")  # an exponent, as in 10⁻³


def _wrap(fig: Figure, text: str, size: float) -> list[str]:
    """text in lines that fit the figure's width at size points (DejaVu Sans, about 0.56 em per character); an
    equation ("p = 1") is never broken across lines: its spaces around "=" are no-break spaces."""
    return textwrap.wrap(text.replace(" = ", "\u00a0=\u00a0"), int(fig.get_figwidth() * 72 * 0.92 / (0.56 * size)),
                         break_on_hyphens=False, break_long_words=False)  # fmt: skip


def _head(fig: Figure, parts: Sequence[tuple[str, float, str, str | None]]) -> float:
    """Text blocks (text, size, colour, gid), each wrapped to the width, stacked down from the top; the figure
    fraction below the last."""
    y = 0.985
    for text, size, colour, gid in parts:
        lines = _wrap(fig, text, size)
        fig.text(0.5, y, "\n".join(lines), ha="center", va="top", fontsize=size, color=colour, gid=gid)
        y -= (len(lines) * 1.22 * size / 72 + 0.05) / fig.get_figheight()
    return y


def _legend(fig: Figure, handles: Sequence[Line2D], ncol: int, top: float) -> float:
    """A legend centred under `top`; the figure fraction below it."""
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.5, top))  # fmt: skip
    rows = -(-len(handles) // ncol)
    return top - (rows * 1.75 * 8.5 / 72 + 0.12) / fig.get_figheight()


def _foot(fig: Figure, lines: Sequence[str], *, centred: bool = True, gid: str | None = None) -> float:
    """Notes at the foot, 8 points, each wrapped to the width; the figure fraction above them."""
    text = [w for line in lines for w in _wrap(fig, line, 8.0)]
    fig.text(0.5 if centred else 0.03, 0.012, "\n".join(text), ha="center" if centred else "left", va="bottom",
             fontsize=8, color=INK2, gid=gid)  # fmt: skip
    return 0.012 + (len(text) * 1.22 * 8 / 72 + 0.08) / fig.get_figheight()


def _symlog_axis(ax: Axes, ys: Sequence[float], lin: float) -> None:
    """A symmetric log y-axis, linear within +-lin (G4's margin), so that U_k near 0 and the margin stay readable beside
    a baseline far worse than IW; ticks at 0, +-lin and the decades beyond."""
    lo, hi = min(min(ys), -lin), max(max(ys), lin)
    lo, hi = (lo * 1.8 if lo < -lin else -1.8 * lin), (hi * 1.8 if hi > lin else 1.8 * lin)
    ax.set_yscale("symlog", linthresh=lin, linscale=1.0)
    ax.set_ylim(lo, hi)
    ticks, k = {0.0, lin, -lin}, math.floor(math.log10(lin)) + 1
    while 10.0**k <= max(-lo, hi):
        ticks.update(t for t in (10.0**k, -(10.0**k)) if lo <= t <= hi)
        k += 1
    ax.set_yticks(sorted(ticks))
    ax.set_yticklabels([f"{t:g}".replace("-", "−") for t in sorted(ticks)])
    ax.minorticks_off()


def draw_e4cal_g4(s40: Mapping[str, Any]) -> Figure:
    """f10-9: per class (s40 rules.classes) and baseline (rules.baselines.models), the pooled mean LS(IW) - LS(Bk), its
    95 % crossed interval and U_k, the interval's upper end (g4.classes.<c>.comparisons.<b>: mean, lo, upper), against 0
    and, for noise, the margin (rules.ni_margin_nats). Each panel prints its class's outcome under both rules
    (g4.verdicts.amended.noise_noninferior, .structured_won, g4.verdicts.original.classes_won, .not_assessed), and the
    title both verdicts with their rule label (g4.verdicts.<rule>.name, .passes, .rule_label) and s40's label (its
    top-level `label`, which carries any deviation's)."""
    g4, rules = s40["g4"], s40["rules"]
    check_g4_table(g4, rules)
    v = g4["verdicts"]
    deployable, every = tuple(rules["deployable"]), tuple(rules["baselines"]["models"])
    tags = rules["baselines"]["model_labels"]
    margin = float(rules["ni_margin_nats"])
    dep, all6 = f"{deployable[0]}–{deployable[-1]}", f"{every[0]}–{every[-1]}"
    xs = {b: float(i) + (0.6 if b not in deployable else 0.0) for i, b in enumerate(every)}  # a gap before B6
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.4), facecolor=SURFACE)
    missing = False
    for i, (ax, c) in enumerate(zip(axes.flat, rules["classes"], strict=True)):
        _style(ax)
        if c not in g4["classes"]:
            ax.set_title(f"{E4CAL_NAMES[c]}: not assessed, under either rule", fontsize=9.5, loc="left")
            ax.text(0.5, 0.5, _fill(public(str(v["amended"]["not_assessed"][c])), 62), transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color=INK, gid=f"not-assessed/{c}")  # fmt: skip
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            continue
        comps = g4["classes"][c]["comparisons"]
        ax.axhline(0.0, color=INK, linewidth=1)
        ys = [0.0]
        if c == "noise":
            ax.axhline(margin, color=INK, linewidth=1, linestyle=":")
            ys.append(margin)
        ends: dict[str, float] = {}
        for b in every:
            r, x = comps[b], xs[b]
            col, filled = (C1, True) if b in deployable else (INK2, False)
            m, lo, u = json_number(r.get("mean")), json_number(r.get("lo")), json_number(r["upper"])
            if not (math.isfinite(u) and math.isfinite(lo) and math.isfinite(m)):
                missing = True
                ax.plot(x, 0.0, linestyle="none", marker="X", markersize=9, markerfacecolor=SURFACE,
                        markeredgecolor=INK, markeredgewidth=1.5, gid=f"missing/{c}/{b}")  # fmt: skip
                continue
            ends[b] = u
            ax.plot([x, x], [lo, u], color=col, linewidth=2, solid_capstyle="round", gid=f"ci/{c}/{b}")
            ax.plot([x - 0.2, x + 0.2], [u, u], color=col, linewidth=2.5, solid_capstyle="round", gid=f"U/{c}/{b}")
            ax.plot(x, m, linestyle="none", marker="o", markersize=8, markerfacecolor=col if filled else SURFACE,
                    markeredgecolor=SURFACE if filled else col, markeredgewidth=1.5, gid=f"mean/{c}/{b}")  # fmt: skip
            ys += [lo, u]
        # direct labels on the binding ends only: the largest U against the deployable baselines, and against all six
        # where that is another baseline's
        tops = {max(found, key=lambda b: ends[b]) for found in ([b for b in g if b in ends] for g in (deployable, every))
                if found}  # fmt: skip
        for top in sorted(tops):
            ax.annotate(f"U {ends[top]:+.4f}".replace("-", "−"), (xs[top] + 0.22, ends[top]), xytext=(2, 0),
                        textcoords="offset points", fontsize=8, color=INK, va="center",
                        gid=f"U-label/{c}/{top}")  # fmt: skip
        _symlog_axis(ax, ys, margin)
        ax.set_xlim(-0.5, max(xs.values()) + 1.1)
        if i % 2 == 0:
            ax.set_ylabel("LS(IW) − LS(Bk), nats\n(below 0 favours IW)")
        ax.set_xticks([xs[b] for b in every])
        ax.set_xticklabels([f"{b}\n({tags[b]})" if b in tags else b for b in every], fontsize=8.5)
        if c == "noise":
            first = f"amended rule (decides): non-inferior — {_yes(v['amended']['noise_noninferior'])}"
            ax.annotate(f"{margin:g} nats", (1.0, margin), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                        textcoords="offset points", fontsize=8, color=INK2, ha="right", va="bottom")  # fmt: skip
        else:
            first = f"amended rule (decides): won — {_yes(v['amended']['structured_won'].get(c))}"
        second = f"original rule (beside): won — {_yes(v['original']['classes_won'][c])}"
        ax.set_title(f"{E4CAL_NAMES[c]}\n{first}\n{second}", fontsize=9, loc="left")
    a, o = v["amended"], v["original"]
    top = _head(fig, (
        (f"G4 on E4-cal (realizations {_span(g4['realizations'])}; {iw_configuration(g4['configuration'])}): per "
         "class and baseline, the pooled mean LS(IW) − LS(Bk), its 95 % crossed interval and U_k, the interval's upper "
         "end (bar)", 10.5, INK, None),
        (f"The amended rule, which decides G4 — {'pass' if a['passes'] else 'fail'} ({public(v['consequence'])}). The "
         f"original rule, reported beside — {'pass' if o['passes'] else 'fail'}.", 10.0, INK, "verdicts"),
        (f"Both verdicts: {public(a['rule_label'])}. {_cap(public(s40['label']))}.", 8.5, INK2, "rule-label"),
    ))  # fmt: skip
    handles = [
        Line2D([], [], color=C1, marker="o", markersize=8, markeredgecolor=SURFACE, linewidth=2,
               label=f"deployable baseline ({', '.join(deployable)}): mean, 95 % interval, U_k"),
        Line2D([], [], color=INK2, marker="o", markersize=8, markerfacecolor=SURFACE, linewidth=2,
               label=f"{', '.join(b for b in every if b not in deployable)} (idealised, reads ghost truth): the "
                     "original rule only"),
        Line2D([], [], color=INK, linewidth=1, label="0: superiority, U_k < 0"),
        Line2D([], [], color=INK, linewidth=1, linestyle=":",
               label=f"{margin:g} nats: the noise class's non-inferiority margin (amended rule)"),
    ]  # fmt: skip
    if missing:
        handles.append(Line2D([], [], color=INK, marker="X", markerfacecolor=SURFACE, linestyle="none", markersize=9,
                              label="no interval: the comparison fails for IW"))  # fmt: skip
    top = _legend(fig, handles, 2, top)
    bottom = _foot(fig, [
        f"Amended rule: noise is non-inferior when U_k < {margin:g} nats against each of {dep}; a structured class "
        f"({', '.join(E4CAL_NAMES[c] for c in rules['structured'])}) is won when U_k < 0 against each of {dep}; pass = "
        "noise non-inferior and a strict majority of the structured classes assessed won. Original rule: a class is "
        f"won when U_k < 0 against each of {all6}; pass = a strict majority of the classes assessed won.",
        "The chirp and the 0.1 Hz CW are outside both rules (not drawn). Each y-axis is its own, on a "
        f"symmetric log scale, linear within ±{margin:g} nats.",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top))
    return fig


def draw_e4cal_phi(s43: Mapping[str, Any]) -> Figure:
    """f10-10: phi / phi_pred per G4 class and control (s43 oracle.classes.<c> and oracle.controls.<c>:
    phi_over_phi_pred and its crossed interval, interval_95.q), each cell's beside it (.cells.<key>.phi_over_phi_pred)
    and the K = 11 value (.k11.phi_over_phi_pred, labelled .k11.label), against 1; the classes' K labels (.k_labels)
    as footnotes, with the K check's reading (k_check.reading, .k_label)."""
    o, rules, k = s43["oracle"], s43["rules"], s43["k_check"]
    entries: list[tuple[str, Mapping[str, Any] | None, str]] = []
    for c in s43["assessment"]:
        rec = o["classes"].get(c)
        entries.append((c, rec, "" if rec else f"not assessed: {public(str(s43['assessment'][c]['reason']))}"))
    controls = [c for c in E4CAL_NAMES if c in o["controls"] or c in o["controls_absent"]]
    for c in controls:
        rec = o["controls"].get(c)
        entries.append((c, rec, "" if rec else f"absent: {public(str(o['controls_absent'][c]))}"))
    notes: list[str] = []
    for _, rec, _ in entries:
        for lab in map(public, (rec or {}).get("k_labels", [])):
            if lab not in notes:
                notes.append(lab)
    n_classes = len(s43["assessment"])
    xs = [float(i) + (0.8 if i >= n_classes else 0.0) for i in range(len(entries))]
    fig, ax = plt.subplots(figsize=(10.5, 6.4), facecolor=SURFACE)
    _style(ax)
    ax.axhline(1.0, color=INK2, linewidth=1, linestyle=":")
    ys, ticks, k11_label, absent = [1.0], [], "", []
    for x, (c, rec, why) in zip(xs, entries, strict=True):
        marks = sorted(notes.index(public(lab)) + 1 for lab in (rec or {}).get("k_labels", []))
        ticks.append(E4CAL_NAMES[c] + (f" [{', '.join(map(str, marks))}]" if marks else ""))
        if rec is None or not rec.get("computed"):
            absent.append(f"{E4CAL_NAMES[c]}: {why or public(str((rec or {}).get('reason')))}")
            ax.text(x, 0.03, "n/a", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, ha="center",
                    va="bottom", gid=f"phi-absent/{c}")  # fmt: skip
            continue
        y = json_number(rec["phi_over_phi_pred"])
        lo, hi = (json_number(q) for q in rec.get("interval_95", {}).get("q", [None, None]))
        cells = [json_number(cell.get("phi_over_phi_pred")) for cell in rec["cells"].values()]
        for cy in cells:
            if math.isfinite(cy):
                ax.plot(x - 0.24, cy, linestyle="none", marker="o", markersize=5.5, markerfacecolor=INK2,
                        markeredgecolor=SURFACE, markeredgewidth=1, gid=f"phi-cell/{c}")  # fmt: skip
                ys.append(cy)
        y11 = json_number(rec["k11"].get("phi_over_phi_pred"))
        k11_label = public(rec["k11"]["label"])
        if math.isfinite(y11):
            ax.plot(x + 0.24, y11, linestyle="none", marker="D", markersize=7, markerfacecolor=SURFACE,
                    markeredgecolor=INK2, markeredgewidth=1.5, gid=f"phi-k11/{c}")  # fmt: skip
            ys.append(y11)
        if math.isfinite(lo) and math.isfinite(hi):
            ax.plot([x, x], [lo, hi], color=C1, linewidth=2, solid_capstyle="round", gid=f"phi-ci/{c}")
            ys += [lo, hi]
        if math.isfinite(y):
            ax.plot(x, y, linestyle="none", marker="o", markersize=9, markerfacecolor=C1, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, gid=f"phi/{c}")  # fmt: skip
            above = hi if math.isfinite(hi) else y  # the value sits above its interval, clear of the side markers
            ax.annotate(_minus(y, ".3f"), (x, above), xytext=(0, 5), textcoords="offset points", fontsize=8.5,
                        color=INK, ha="center", va="bottom")  # fmt: skip
            ys.append(y)
    if controls:
        sep = (xs[n_classes - 1] + xs[n_classes]) / 2
        ax.axvline(sep, color=GRID, linewidth=1)
        ax.text(sep + 0.08, 0.98, "controls: outside both rules", transform=ax.get_xaxis_transform(), fontsize=8,
                color=INK2, va="top")  # fmt: skip
    lo_y, hi_y = min(ys), max(ys)
    pad = 0.12 * (hi_y - lo_y or 0.2)
    ax.set_ylim(lo_y - pad, hi_y + 1.6 * pad)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(ticks, fontsize=9)
    ax.set_ylabel("φ / φ_pred (IW's identifiable fraction over P5's)")
    label = f" — “{public(k['k_label'])}”" if k.get("k_label") else ""
    top = _head(fig, (
        (f"φ / φ_pred per class on E4-cal ({iw_configuration(s43['configuration'])}): IW's σ̂ on realizations "
         f"{_span(rules['g4_realizations'])}, the oracle over {_span(rules['oracle_realizations'])}, the clean "
         f"reference from the clean twins {_span(rules['clean_realizations'])}", 10.5, INK, None),
        (f"K check: {k.get('reading')}{label}", 9.5, INK, "k-reading"),
        (f"Decides {public(s43['decides'])}. {_cap(public(s43['label']))}.", 8.5, INK2, None),
    ))  # fmt: skip
    handles = [
        Line2D([], [], color=C1, marker="o", markersize=9, markeredgecolor=SURFACE, linewidth=2,
               label="the class pooled over its cells, with its 95 % crossed interval"),
        Line2D([], [], color=INK2, marker="o", markersize=5.5, markeredgecolor=SURFACE, linestyle="none",
               label="each cell of the class"),
        Line2D([], [], color=INK2, marker="D", markersize=7, markerfacecolor=SURFACE, linestyle="none",
               label=k11_label or "K = 11, not covered by the K check"),
        Line2D([], [], color=INK2, linewidth=1, linestyle=":", label="φ = φ_pred"),
    ]  # fmt: skip
    top = _legend(fig, handles, 2, top)
    foot = [f"[{i}] {lab}" for i, lab in enumerate(notes, 1)]
    cov = o["controls"].get("slow_cw_0p1", {})
    if "iw_coverage_95" in cov:
        c95, p5 = cov["iw_coverage_95"], cov["p5_coverage_forecast"]
        q = [json_number(x) for x in c95["interval_95"]]
        foot.append(f"0.1 Hz CW: IW's c(0.95) = {json_number(c95['c95']):.3f} [{q[0]:.3f}, {q[1]:.3f}] against P5's "
                    f"forecast {p5['value']:g}, made at W = {p5['forecast_window_s']:g} s (chosen W "
                    f"{p5['chosen_window_s']:g} s).")  # fmt: skip
    foot += absent
    foot.append("The interval resamples IW's rows with the oracle and the clean reference held fixed: their own "
                "sampling error is not propagated.")  # fmt: skip
    bottom = _foot(fig, foot, centred=False, gid="phi-notes")
    fig.tight_layout(rect=(0, bottom, 1, top))
    return fig


def draw_e4cal_k(s43: Mapping[str, Any]) -> Figure:
    """f10-11: the K check (s43 k_check) as three readings against their bars: T_W against s39's bar (.t_w, .bar,
    .bar_se), which decides it; F_W +- its jackknife SE against s39's ACF tolerance (.f_w, .f_w_se, .f_max), which
    decides how a fail reads; and the per-row statistic against its Gaussian bar (.per_row.median_rel_change,
    .per_row.bar), beside, deciding nothing. The title gives the reading and its label (.reading, .k_label)."""
    k = s43["k_check"]
    pr = k.get("per_row") or {}
    computed = bool(k.get("computed"))
    rows = (
        ("T_W", k.get("t_w"), None, k["bar"], f"bar {k['bar']:.5f} ± {k['bar_se']:.5f} (from the null simulation)",
         "decides the K check (a fail is T_W above its bar)", INK, "-"),
        ("F_W", k.get("f_w"), k.get("f_w_se"), k["f_max"], f"tolerance {k['f_max']:.6f} (from the null simulation)",
         "decides how a fail reads (beyond the tolerance: “not interpretable as a test”)", INK, "-"),
        ("per-row statistic", pr.get("median_rel_change"), None, pr.get("bar"),
         f"Gaussian bar {json_number(pr.get('bar')):.4f} (from the null simulation)",
         "reported beside, deciding nothing", INK2, ":"),
    )  # fmt: skip
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.8), facecolor=SURFACE)
    for ax, (name, val, se, bar, bar_text, role, bar_col, bar_ls) in zip(axes, rows, strict=True):
        _style(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.grid(False, axis="y")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        x, s, b = json_number(val), json_number(se), json_number(bar)
        top = max(v for v in (x + (s if math.isfinite(s) else 0.0), b, 0.0) if math.isfinite(v)) or 1.0
        if math.isfinite(b):
            ax.axvline(b, color=bar_col, linewidth=1.5, linestyle=bar_ls, gid=f"k-bar/{name}")
            ax.annotate(bar_text, (b, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -4),
                        textcoords="offset points", fontsize=8, color=INK2, va="top")  # fmt: skip
        if math.isfinite(x):
            if math.isfinite(s):
                ax.plot([x - s, x + s], [0.0, 0.0], color=C1, linewidth=2, solid_capstyle="round",
                        gid=f"k-se/{name}")  # fmt: skip
            ax.plot(x, 0.0, linestyle="none", marker="o", markersize=9, markerfacecolor=C1, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, gid=f"k-value/{name}")  # fmt: skip
            se_text = f" ± {s:.4f}" if math.isfinite(s) else ""
            ax.annotate(f"{name} = {x:.5f}{se_text}", (x, 0.0), xytext=(0, -14), textcoords="offset points",
                        fontsize=8.5, color=INK, ha="center", va="top")  # fmt: skip
        else:
            ax.text(0.5, 0.45, "not computed" if not computed else "no value", transform=ax.transAxes, fontsize=8.5,
                    color=INK2, ha="center")  # fmt: skip
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlim(0.0, 1.45 * top)
        ax.set_title(f"{name}: {role}", fontsize=9.5, loc="left")
    w = json_number(k["window_s"])
    if computed:
        flag = pr.get("converged")
        converged = "converged" if flag is True else "not converged" if flag is False else "not computed"
        info = (f"{k['complete_grid_points']} complete grid points, {k['keys']} (ghost, window) keys; κ̂ = "
                f"{_minus(json_number(k.get('kappa_hat')), '.3f')}; the per-row statistic (beside): {converged}.")  # fmt: skip
    else:
        info = f"Not computed: {public(str(k.get('reason')))}."
    label = f"Label on the oracle outputs: “{public(k['k_label'])}”." if k.get("k_label") else "No label."
    top = _head(fig, (
        (f"The K check on E4-cal: noise at 70 dB-Hz, K = {k['k_small']} within {k['k_large']}, at the chosen W = "
         f"{w:g} s — {k['reading']}", 10.5, INK, "k-head"),
        (f"{label} {info}", 8.5, INK, "k-label"),
    ))  # fmt: skip
    bottom = _foot(fig, [f"Decides {public(k['decides'])}. {_cap(public(s43['label']))}."])
    fig.tight_layout(rect=(0, bottom, 1, top), h_pad=1.6)
    return fig


def draw_e4cal_e5(s41: Mapping[str, Any]) -> Figure:
    """f10-12: E5-cal's window AUC per pair (s41 endpoint.pairs.<pair>: auc, ci95, n_positive, n_negative) and their
    mean (endpoint.mean: value, ci95) against the drop line (endpoint.drop_rule: threshold, dropped, reason), with the
    unit-level AUC beside, deciding nothing (unit_level.pairs.<pair>.auc)."""
    end, unit = s41["endpoint"], s41["unit_level"]
    rule, boot = end["drop_rule"], end["bootstrap"]
    thr = float(rule["threshold"])
    pairs = list(end["pairs"])
    ys = {p: 1.6 + (len(pairs) - 1 - i) for i, p in enumerate(pairs)}
    y_mean = 0.3
    fig, ax = plt.subplots(figsize=(10, 5.8), facecolor=SURFACE)
    _style(ax)
    ax.grid(False, axis="y")
    ax.axhline(0.95, color=GRID, linewidth=1)
    xs: list[float] = [0.5, thr]

    def point(name: str, y: float, value: Any, ci: Any, marker: str, size: float) -> None:
        v = json_number(value)
        lo, hi = (json_number(q) for q in (ci or [None, None]))
        if math.isfinite(lo) and math.isfinite(hi):
            ax.plot([lo, hi], [y, y], color=C1, linewidth=2, solid_capstyle="round", gid=f"auc-ci/{name}")
            xs.extend((lo, hi))
        if math.isfinite(v):
            ax.plot(v, y, linestyle="none", marker=marker, markersize=size, markerfacecolor=C1,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, gid=f"auc/{name}")  # fmt: skip
            ax.annotate(f"{v:.3f}", (v, y), xytext=(0, -7), textcoords="offset points", fontsize=8.5, color=INK,
                        ha="center", va="top")  # fmt: skip
            xs.append(v)
        else:
            ax.text(thr, y, "not computed", fontsize=8.5, color=INK2, ha="center", va="center", gid=f"auc-none/{name}")

    for p in pairs:
        rec = end["pairs"][p]
        point(p, ys[p], rec["auc"], rec["ci95"], "o", 8)
        u = json_number(unit["pairs"][p]["auc"])
        if math.isfinite(u):
            ax.plot(u, ys[p] + 0.28, linestyle="none", marker="D", markersize=6.5, markerfacecolor=SURFACE,
                    markeredgecolor=INK2, markeredgewidth=1.5, gid=f"auc-unit/{p}")  # fmt: skip
            xs.append(u)
    point("mean", y_mean, end["mean"]["value"], end["mean"]["ci95"], "s", 10)
    ax.axvline(thr, color=INK, linewidth=1.5, gid="auc-threshold")
    ax.axvline(0.5, color=INK2, linewidth=1, linestyle=":")
    ax.annotate(f"{thr:g}: Λ leaves the method claims\nif the mean is below", (thr, 1.0),
                xycoords=("data", "axes fraction"), xytext=(-5, -4), textcoords="offset points", fontsize=8,
                color=INK, ha="right", va="top")  # fmt: skip
    ax.annotate("0.5: no separation", (0.5, 0.0), xycoords=("data", "axes fraction"), xytext=(4, 4),
                textcoords="offset points", fontsize=8, color=INK2, va="bottom")  # fmt: skip

    def tick(p: str) -> str:
        pos, neg = e5_pair(p)
        rec = end["pairs"][p]
        return f"{pos}\nagainst {neg}\n{rec['n_positive']} / {rec['n_negative']} windows"

    ax.set_yticks([*ys.values(), y_mean])
    ax.set_yticklabels([*(tick(p) for p in pairs), "mean of the four\n(decides)"], fontsize=8.5)
    ax.set_ylim(-0.4, max(ys.values()) + 0.75)
    ax.set_xlim(min(xs) - 0.03, max(1.0, max(xs)) + 0.08)
    ax.set_xlabel("window AUC of Λ, positives against negatives (2 s ghost windows; 1 = complete separation)")
    m = json_number(end["mean"]["value"])
    stays = "Λ is dropped from the method claims" if rule["dropped"] else "Λ stays in the method claims"
    mean = "the mean is not computed" if not math.isfinite(m) else f"mean {m:.3f}"
    top = _head(fig, (
        (f"E5-cal on E4-cal: Λ's window AUC per pair, with its 95 % crossed interval — {mean}: {stays}", 10.5, INK,
         "e5-head"),
        (f"{_cap(public(rule['rule']).replace('Lambda', 'Λ'))}; here {public(rule['reason'])}. "
         f"{_cap(public(s41['label']))}.", 8.5, INK2, "e5-rule"),
    ))  # fmt: skip
    handles = [
        Line2D([], [], color=C1, marker="o", markersize=8, markeredgecolor=SURFACE, linewidth=2,
               label="window AUC, 95 % crossed interval"),
        Line2D([], [], color=C1, marker="s", markersize=10, markeredgecolor=SURFACE, linewidth=2,
               label="mean of the four pairs (the endpoint, which decides)"),
        Line2D([], [], color=INK2, marker="D", markersize=6.5, markerfacecolor=SURFACE, linestyle="none",
               label="unit-level AUC (each channel's mean Λ), beside, deciding nothing"),
    ]  # fmt: skip
    top = _legend(fig, handles, 2, top)
    bottom = _foot(fig, [f"Interval: crossed bootstrap, B = {boot['n_boot']}, seed {boot['seed']}, the cells as strata, "
                         f"each unit a realization, windows in moving blocks of {boot['block_windows']}."])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top))
    return fig


# ---------------------------------------------------------------------------------------------- set B: f10-13 to f10-16
# Set B's figures, f10-13 to f10-16, drawn after set B was scored, from review s45 (set B's record) and s47 (E6 on the
# calibration split) as committed, each pinned by SHA-256. They never read set B's run: only the record's own numbers.
SETB_S45 = RES / "s45_setb_score.json"
SETB_S45_SHA256 = "6f10cbacc9ab518d653e2812062ce6fa28a048547047539444b34ce2d868647c"  # scored once at 3433d8a
SETB_S47 = RES / "s47_e6_cal.json"
SETB_S47_SHA256 = "fda938cc15b005cd72238a9403974ebca92ac28bff281580dd25d71703a9bbb4"
SETB_RUN = "aa3a2726d355"  # set B's run (E4), under Amendment 1 (D-61)
SETB_AMENDMENT = "exploratory, under Amendment 1"  # every decision a CW-family cell enters
SETB_NAMES = {"noise": "band-limited noise", "cw": "CW", "swept_cw": "swept CW", "slow": "slow class",
              "pulsed_noise": "pulsed noise", "pulsed_cw": "pulsed CW"}  # fmt: skip
SETB_FIGURES = ("f10-13_setb_h1b_coverage.png", "f10-14_setb_h3_2_log_score.png", "f10-15_h5a_false_alarms.png",
                "f10-16_setb_h4_window_auc.png")  # fmt: skip


def setb_sources() -> dict[str, Any]:
    """s45 and s47, each refused unless it is the pinned file; s45 must have scored set B's confirmatory run, and s47
    E4-cal's."""
    s45 = json.loads(checked_file(SETB_S45, SETB_S45_SHA256).read_text())
    s47 = json.loads(checked_file(SETB_S47, SETB_S47_SHA256).read_text())
    if s45.get("verdict") != "scored":
        raise SourceRefused(f"s45 scored nothing ({s45.get('verdict')!r}): there is no figure to draw")
    run = s45["provenance"]["run"]
    if (run.get("run_id"), run.get("experiment"), run.get("confirmatory")) != (SETB_RUN, "E4", True):
        raise SourceRefused(f"s45 scored run {run.get('run_id')} of {run.get('experiment')}, not set B's {SETB_RUN}")
    p47 = s47["meta"]["provenance"]
    if (p47.get("run_id"), p47.get("experiment")) != (E4CAL_RUN, E4CAL_EXPERIMENT):
        raise SourceRefused(f"s47 read run {p47.get('run_id')}, not E4-cal's {E4CAL_RUN}")
    return {"s45": s45, "s47": s47}


def _setb_labels(rec: Mapping[str, Any], amended: bool) -> str:
    return _cap(public(str(rec["label"]))) + (f"; {SETB_AMENDMENT}" if amended else "") + "."


def _interval_line(ax: Axes, lo: float, hi: float, y: float, colour: str, gid: str) -> None:
    ax.plot([lo, hi], [y, y], color=colour, linewidth=2, solid_capstyle="round", gid=gid)


def draw_setb_h1b(s45: Mapping[str, Any]) -> Figure:
    """f10-13: H1b on set B, the baselines' c(0.95) per class and model (hypotheses.H1b.components: noise.models.<m> and
    structured.<c>.models.<m>: c95, interval_90, interval_95), against what each arm reads: the noise arm each model's
    90 % interval inside (0.92, 0.98), the structured arm each model's 95 % upper end below 0.90."""
    h = s45["hypotheses"]["H1b"]
    comp = h["components"]
    rows = [("noise", comp["noise"], "interval_90")]
    rows += [(c, comp["structured"][c], "interval_95") for c in comp["structured"]]
    models = list(comp["noise"]["models"])
    style = dict(zip(models, ((C1, "o"), (C2, "s"), (C3, "D")), strict=False))
    fig, ax = plt.subplots(figsize=(10, 6.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(False, axis="y")
    n = len(rows)
    base = {c: float(n - 1 - i) for i, (c, _, _) in enumerate(rows)}
    off = {m: 0.22 * (1 - j) for j, m in enumerate(models)}
    noise_y = base["noise"]
    ax.fill_betweenx([noise_y - 0.42, noise_y + 0.42], 0.92, 0.98, color=GRID, linewidth=0, gid="h1b-noise-band")
    ax.plot([0.90, 0.90], [-0.45, noise_y - 0.55], color=INK, linewidth=1.5, gid="h1b-structured-bar")
    ax.axvline(0.95, color=INK2, linewidth=1, linestyle=":")
    for c, rec, key in rows:
        for m in models:
            v = rec["models"][m]
            y = base[c] + off[m]
            col, mk = style[m]
            if not v.get("computed"):
                ax.text(0.95, y, f"{m}: not computed", fontsize=8, color=INK2, va="center", gid=f"h1b-none/{c}/{m}")
                continue
            iv = v[key]
            _interval_line(ax, json_number(iv["lo"]), json_number(iv["hi"]), y, col, f"h1b-ci/{c}/{m}")
            ax.plot(json_number(v["c95"]), y, linestyle="none", marker=mk, markersize=7.5, markerfacecolor=col,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, gid=f"h1b-c95/{c}/{m}")  # fmt: skip
    ax.annotate("(0.92, 0.98): the noise arm's band", (0.98, noise_y + 0.42), xytext=(3, 0), textcoords="offset points",
                fontsize=8, color=INK2, va="top")  # fmt: skip
    ax.annotate("0.90: the structured arm's bar", (0.90, -0.45), xytext=(4, 2), textcoords="offset points", fontsize=8,
                color=INK, va="bottom")  # fmt: skip

    def tick(c: str, rec: Mapping[str, Any]) -> str:
        arm = "noise arm, 90 % interval" if c == "noise" else "structured arm, 95 % interval"
        return f"{SETB_NAMES[c]}\n({arm}; K = {rec['models'][models[0]]['k']})"

    ax.set_yticks(list(base.values()))
    ax.set_yticklabels([tick(c, rec) for c, rec, _ in rows], fontsize=8.5)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0.885, 1.012)
    ax.set_xlabel("c(0.95): the share of ghost epochs inside the model's 95 % interval")
    held = [x["name"].split("/")[1] for x in comp["noise"]["components"] if x["holds"]]
    failed = [x["name"].split("/")[1] for x in comp["noise"]["components"] if not x["holds"]]
    below = [c for c, rec, _ in rows[1:] if rec["component"]["holds"]]
    outcome = "falsified" if h["falsified"] else ("supported" if h["rule_holds"] else "inconclusive")
    top = _head(fig, (
        (f"Set B, H1b: the C/N₀ baselines' c(0.95) per class and model — {outcome}, p = "
         f"{json_number(h['p']):.3g}", 10.5, INK, "h1b-head"),
        (f"Noise arm: inside the band for {', '.join(held) or 'none'}, not for {', '.join(failed) or 'none'}. "
         f"Structured arm: an upper end below 0.90 in {', '.join(SETB_NAMES[c] for c in below) or 'no class'}.",
         9.5, INK, "h1b-arms"),
        (f"{_setb_labels(h, False)[:-1]}; the structured arm {SETB_AMENDMENT}.", 8.5, INK2, "h1b-labels"),
    ))  # fmt: skip
    handles = [Line2D([], [], color=style[m][0], marker=style[m][1], markersize=7.5, markeredgecolor=SURFACE,
                      linewidth=2, label=f"{m}: c(0.95) and the arm's interval") for m in models]  # fmt: skip
    handles.append(Line2D([], [], color=INK2, linewidth=1, linestyle=":", label="0.95: nominal"))
    top = _legend(fig, handles, 4, top)
    bottom = _foot(fig, [
        f"Rule: {public(str(h['rule']))}.",
        "Intervals: t-calibrated with Hall's correction, crossed bootstrap, B = "
        f"{rows[0][1]['models'][models[0]]['n_boot']}, seed {rows[0][1]['models'][models[0]]['seed']}.",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top))
    return fig


def draw_setb_h3_2(s45: Mapping[str, Any]) -> Figure:
    """f10-14: H3.2 on set B, per class and baseline, the mean LS(IW) - LS(Bk) and its 95 % interval
    (hypotheses.H3.H3.2.classes.<c>.comparisons.<b>: theta, interval.lo, interval.hi, bound, holds, falsifies), against
    the class's bound; a comparison whose lower end is above the bound falsifies H3.2 and is drawn in C2."""
    h3 = s45["hypotheses"]["H3"]
    h = h3["H3.2"]
    classes = list(h["classes"])
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.6), facecolor=SURFACE)
    for i, (ax, c) in enumerate(zip(axes.flat, classes, strict=True)):
        _style(ax)
        rec = h["classes"][c]
        if not rec.get("assessed"):
            ax.set_title(f"{SETB_NAMES[c]}: not assessed", fontsize=9.5, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            continue
        comps = rec["comparisons"]
        bound = float(rec["bound"])
        ax.axhline(0.0, color=INK, linewidth=1)
        if bound != 0.0:
            ax.axhline(bound, color=INK, linewidth=1, linestyle=":")
        ys, bad = [0.0, bound], []
        for x, (b, r) in enumerate(comps.items()):
            m, lo, hi = json_number(r["theta"]), json_number(r["interval"]["lo"]), json_number(r["interval"]["hi"])
            col = C2 if r["falsifies"] else C1
            if r["falsifies"]:
                bad.append(b)
            ax.plot([x, x], [lo, hi], color=col, linewidth=2, solid_capstyle="round", gid=f"h32-ci/{c}/{b}")
            ax.plot(x, m, linestyle="none", marker="o", markersize=7.5, markerfacecolor=col, markeredgecolor=SURFACE,
                    markeredgewidth=1.2, gid=f"h32-mean/{c}/{b}")  # fmt: skip
            ys += [lo, hi]
        for x, (b, r) in enumerate(comps.items()):
            if r["falsifies"]:
                ax.annotate(f"{json_number(r['theta']):+.4f}".replace("-", "−"), (x, json_number(r["interval"]["hi"])),
                            xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK, ha="center",
                            va="bottom", gid=f"h32-label/{c}/{b}")  # fmt: skip
        _symlog_axis(ax, ys, 0.02)
        ax.set_xlim(-0.6, len(comps) - 0.4)
        ax.set_xticks(range(len(comps)))
        ax.set_xticklabels(list(comps), fontsize=8.5)
        if i % 3 == 0:
            ax.set_ylabel("LS(IW) − LS(Bk), nats\n(below 0 favours IW)")
        kind = "noise-like" if rec["kind"] == "noise-like" else "structured"
        verdict = f"falsifies (against {', '.join(bad)})" if bad else (
            "holds" if h["components"][c]["holds"] else "does not hold")  # fmt: skip
        ax.set_title(f"{SETB_NAMES[c]} ({kind}; bound {bound:g} nats)\n{verdict}", fontsize=9, loc="left")
    outcome = "falsified" if h["falsified"] else ("supported" if h["rule_holds"] else "inconclusive")
    top = _head(fig, (
        (f"Set B, H3.2: per class and baseline, the mean log-score difference LS(IW) − LS(Bk) and its "
         f"95 % interval — H3.2 {outcome}, and so H3 (p = {json_number(h3['p']):.3g})", 10.5, INK, "h32-head"),
        (_setb_labels(h3, True), 8.5, INK2, "h32-labels"),
    ))  # fmt: skip
    handles = [
        Line2D([], [], color=C1, marker="o", markersize=7.5, markeredgecolor=SURFACE, linewidth=2,
               label="mean and 95 % interval"),
        Line2D([], [], color=C2, marker="o", markersize=7.5, markeredgecolor=SURFACE, linewidth=2,
               label="lower end above the bound: falsifies H3.2"),
        Line2D([], [], color=INK, linewidth=1, label="0"),
        Line2D([], [], color=INK, linewidth=1, linestyle=":", label="0.02 nats: the noise-like classes' bound"),
    ]  # fmt: skip
    top = _legend(fig, handles, 4, top)
    bottom = _foot(fig, [
        "Support: H3.2 holds in every assessed class against every deployable baseline. Falsification: "
        f"{public(str(h['falsification']))}, whatever is assessed.",
        "LS = −log f, so IW scores better below 0. Each y-axis is its own, on a symmetric log scale, linear within "
        "±0.02 nats.",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top))
    return fig


def _alarms(rec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """From an H5a record (s45 hypotheses.H5a, or s47 all): per alpha_FA, the pairs scored and each weighting's false
    alarms, IW's from its clause (clause.decides.n_fa), each baseline's from its R_FA record (comparators.<b>.r_fa.n_cn0)
    and at 1e-2 from beside.alpha_1e-2; refused where IW's count disagrees between the two."""
    n = int(rec["clause"]["decides"]["n_pairs"])
    out: dict[str, dict[str, Any]] = {}
    for alpha, comps in (("1e-3", {b: v["r_fa"] for b, v in rec["comparators"].items()}),
                         ("1e-2", rec["beside"]["alpha_1e-2"]["comparators"])):  # fmt: skip
        iw = {int(v["n_iw"]) for v in comps.values()}
        if alpha == "1e-3":
            iw.add(int(rec["clause"]["decides"]["n_fa"]))
        if len(iw) != 1:
            raise SourceRefused(f"IW's false alarms at alpha_FA = {alpha} differ between the records: {sorted(iw)}")
        out[alpha] = {"n": n, "counts": {"IW": iw.pop(), **{b: int(v["n_cn0"]) for b, v in comps.items()}},
                      "falsifies": {b: bool(v.get("falsifies")) for b, v in comps.items()}}  # fmt: skip
    return out


def draw_h5a_alarms(s45: Mapping[str, Any], s47: Mapping[str, Any]) -> Figure:
    """f10-15 (F7, false alarms only): TDCP-RAIM false alarms per 1 000 fault-free epoch pairs for IW and each
    comparator, at alpha_FA = 1e-3 (deciding) and 1e-2 (beside), on E6-cal (s47 all) and set B (s45 hypotheses.H5a),
    against the nominal rate. No fault pair exists in either run, so the missed-detection half of F7 is undefined."""
    runs = (("E6 on the calibration split (E4-cal, decides nothing)", s47["all"]),
            ("Set B (held out)", s45["hypotheses"]["H5a"]))  # fmt: skip
    if any(int(rec["pairs"]["faults"]) != 0 for _, rec in runs):
        raise SourceRefused("a run with fault pairs: f10-15 draws false alarms only and would hide them")
    data = [_alarms(rec) for _, rec in runs]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), facecolor=SURFACE)
    for r, alpha in enumerate(("1e-3", "1e-2")):
        nominal = 1000 * float(alpha)
        widest = max(1000 * k / d[alpha]["n"] for d in data for k in d[alpha]["counts"].values())
        for col, ((name, _), d) in enumerate(zip(runs, data, strict=True)):
            ax = axes[r][col]
            _style(ax)
            ax.grid(False, axis="y")
            a = d[alpha]
            names = list(a["counts"])
            for j, w in enumerate(names):
                y = len(names) - 1 - j
                k = a["counts"][w]
                rate = 1000 * k / a["n"]
                falsifies = alpha == "1e-3" and a["falsifies"].get(w, False)
                colour = C1 if w == "IW" else (C2 if falsifies else INK2)
                ax.barh(y, rate, height=0.55, color=colour, linewidth=0, gid=f"fa/{col}/{alpha}/{w}")
                if falsifies and k == 0:  # no bar to colour: a mark at 0 carries the state
                    ax.plot(
                        0,
                        y,
                        linestyle="none",
                        marker="s",
                        markersize=9,
                        markerfacecolor=C2,
                        markeredgecolor=SURFACE,
                        clip_on=False,
                        zorder=3,
                        gid=f"fa-zero/{col}/{alpha}/{w}",
                    )
                note = " (never alarms; falsifies H5a)" if falsifies and k == 0 else (
                    " (falsifies H5a)" if falsifies else "")  # fmt: skip
                ax.annotate(f"{k}{note}", (rate, y), xytext=(9 if k == 0 else 4, 0), textcoords="offset points", fontsize=8.5,
                            color=INK, va="center", gid=f"fa-label/{col}/{alpha}/{w}")  # fmt: skip
            ax.axvline(nominal, color=INK, linewidth=1, linestyle=":", gid=f"fa-nominal/{col}/{alpha}")
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names[::-1], fontsize=9)
            ax.set_xlim(0, widest * 1.18)
            title = f"{name}\n" + f"{a['n']:,}".replace(",", " ") + " fault-free pairs"
            ax.set_title(f"{title}; α_FA = 10{alpha[2:].translate(_SUPERSCRIPT)}"
                         + (" (decides)" if alpha == "1e-3" else " (beside)"), fontsize=9, loc="left")  # fmt: skip
            if r == 1:
                ax.set_xlabel("false alarms per 1 000 fault-free epoch pairs (count at the bar's end)")
    s, c = s45["hypotheses"]["H5a"], s45["hypotheses"]["H5a"]["clause"]["decides"]
    outcome = "falsified" if s["falsified"] else ("supported" if s["rule_holds"] else "inconclusive")
    top = _head(fig, (
        (f"H5a: TDCP-RAIM false alarms per weighting — set B {outcome} (p = {json_number(s['p']):.3g}) by B2; "
         f"IW's own clause holds ({c['n_fa']} against λ₀ = {json_number(c['lambda0']):.1f}, p = "
         f"{json_number(c['p']):.2f})", 10.5, INK, "fa-head"),
        (f"Set B: {_setb_labels(s, True)} E6-cal: {_cap(public(str(s47['label'])))}; "
         f"{public(str(s47['deviation']['label']))}.", 8.5, INK2, "fa-labels"),
    ))  # fmt: skip
    handles = [
        Line2D([], [], color=C1, linewidth=6, label="IW"),
        Line2D([], [], color=C2, marker="s", markersize=9, linewidth=6,
               label="a comparator that falsifies H5a (D2's lower end above 0)"),
        Line2D([], [], color=INK2, linewidth=6, label="other comparators"),
        Line2D([], [], color=INK, linewidth=1, linestyle=":", label="nominal: 1 000 α_FA"),
    ]  # fmt: skip
    top = _legend(fig, handles, 2, top)
    bottom = _foot(fig, [
        "No fault pair exists in either run (no cycle slip, no ghost phase increment above the fault threshold of "
        "5 cm), so every missed-detection rate is undefined. A comparator that never alarms cannot be beaten on false "
        "alarms, and with no fault its missed detections cannot be measured. D2 = FA(IW) − 0.5 FA(Bk).",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top))
    return fig


def draw_setb_h4(s45: Mapping[str, Any]) -> Figure:
    """f10-16: H4 on set B, the window AUC per pair (hypotheses.H4.beside.pairs.<pair>: auc, ci95, n_positive,
    n_negative, positive_cells, negative_cells; beside) and their mean, which decides (hypotheses.H4.interval: theta,
    lo, hi), against 0.9 (support: the mean's lower end at least 0.9) and 0.75 (falsified: the mean below 0.75)."""
    h = s45["hypotheses"]["H4"]
    pairs = h["beside"]["pairs"]
    names = list(pairs)
    ys = {p: 1.6 + (len(names) - 1 - i) for i, p in enumerate(names)}
    y_mean = 0.3
    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=SURFACE)
    _style(ax)
    ax.grid(False, axis="y")
    xs = [0.5, 0.75, 0.9]

    def point(name: str, y: float, v: float, lo: float, hi: float, marker: str, size: float) -> None:
        _interval_line(ax, lo, hi, y, C1, f"h4-ci/{name}")
        ax.plot(v, y, linestyle="none", marker=marker, markersize=size, markerfacecolor=C1, markeredgecolor=SURFACE,
                markeredgewidth=1.5, gid=f"h4-auc/{name}")  # fmt: skip
        ax.annotate(f"{v:.3f}", (v, y), xytext=(0, -7), textcoords="offset points", fontsize=8.5, color=INK,
                    ha="center", va="top")  # fmt: skip
        xs.extend((lo, hi, v))

    for p in names:
        r = pairs[p]
        lo, hi = (json_number(q) for q in r["ci95"])
        point(p, ys[p], json_number(r["auc"]), lo, hi, "o", 8)
    iv = h["interval"]
    point("mean", y_mean, json_number(iv["theta"]), json_number(iv["lo"]), json_number(iv["hi"]), "s", 10)
    ax.axvline(0.9, color=INK, linewidth=1.5, gid="h4-support")
    ax.axvline(0.75, color=INK, linewidth=1, linestyle="--", gid="h4-falsify")
    ax.axvline(0.5, color=INK2, linewidth=1, linestyle=":")
    ax.annotate("0.9: supported if the mean's\n95 % lower end reaches it", (0.9, 1.0), xycoords=("data", "axes fraction"),
                xytext=(-5, -4), textcoords="offset points", fontsize=8, color=INK, ha="right", va="top")  # fmt: skip
    ax.annotate("0.75: falsified if\nthe mean is below", (0.75, 1.0), xycoords=("data", "axes fraction"),
                xytext=(-5, -4), textcoords="offset points", fontsize=8, color=INK, ha="right", va="top")  # fmt: skip
    ax.annotate("0.5: no separation", (0.5, 0.0), xycoords=("data", "axes fraction"), xytext=(4, 4),
                textcoords="offset points", fontsize=8, color=INK2, va="bottom")  # fmt: skip

    def tick(p: str) -> str:
        r = pairs[p]
        pos, neg = e5_pair(p)
        return f"{pos}\nagainst {neg}\n{r['n_positive']} / {r['n_negative']} windows"

    ax.set_yticks([*ys.values(), y_mean])
    ax.set_yticklabels([*(tick(p) for p in names), "mean of the four\n(decides)"], fontsize=7.5)
    ax.set_ylim(-0.4, max(ys.values()) + 0.75)
    ax.set_xlim(min(xs) - 0.03, 1.02)
    ax.set_xlabel("window AUC, positives against negatives (1 = complete separation)")
    outcome = "falsified" if h["falsified"] else ("supported" if h["rule_holds"] else "inconclusive")
    top = _head(fig, (
        (f"Set B, H4: the window AUC per pair and their mean, with 95 % intervals — {outcome}, "
         f"p = {json_number(h['p']):.3g}", 10.5, INK, "h4-head"),
        (_cap(str(h["reason"])) + ".", 9.5, INK, "h4-reason"),
        (_setb_labels(h, False), 8.5, INK2, "h4-labels"),
    ))  # fmt: skip
    handles = [
        Line2D([], [], color=C1, marker="o", markersize=8, markeredgecolor=SURFACE, linewidth=2,
               label="window AUC per pair, 95 % interval (beside)"),
        Line2D([], [], color=C1, marker="s", markersize=10, markeredgecolor=SURFACE, linewidth=2,
               label="mean of the four pairs, 95 % interval (decides)"),
    ]  # fmt: skip
    top = _legend(fig, handles, 2, top)
    bottom = _foot(fig, [
        f"Interval of the mean: {public(str(iv['method']))}, K = {iv['k']}.",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.subplots_adjust(left=max(fig.subplotpars.left, 0.27))  # the cells' names, which tight_layout clips
    return fig


def setb_figures() -> list[Path]:
    src = setb_sources()
    drawn = (draw_setb_h1b(src["s45"]), draw_setb_h3_2(src["s45"]), draw_h5a_alarms(src["s45"], src["s47"]),
             draw_setb_h4(src["s45"]))  # fmt: skip
    return [save(fig, OUT / name) for fig, name in zip(drawn, SETB_FIGURES, strict=True)]


E3_UNPINNED = "unpinned: fill from the committed file after s50 scores E3 (P4 task 9)"
E3_S50 = RES / "s50_e3.json"
E3_S50_SHA256 = "4183fd11d9f263cc53f7277986a0d42ce2eff14665d18290c84e709dc128814b"  # s50 at f4f1156, 14 Nov 2026
E3_RUN = "8e38fa9eaa18"  # E3's confirmatory run of experiments/E3.yaml, started 2026-11-13T20:11:53Z
E3_ANALYSIS = "registry/e3-analysis.yaml"  # the analysis record s50 checks before it scores
E3_BASELINE = "bn15-t1-a0.002"  # s50.BASELINE
E3_RIDGE_BAR, E3_FLAT, E3_BAND = 0.5, 0.15, (0.8, 1.25)  # s50.RIDGE_BAR, FLAT and BAND
E3_WIDE = "99 %"  # 1 - 0.05 / 5, the interval an intervention's "changes" reads (s50.N_INTERVENTIONS)
E3_BESIDE_IV = ("M2-unsmoothed",)  # s50.BESIDE_INTERVENTIONS: read and drawn, deciding nothing
E3_INTERVENTIONS = {
    "M1-alpha": "M1-α: the C/N₀ smoother's α\n0.05 against 0.002",
    "M1-T": "M1-T: T = 20 ms against 1 ms",
    "M2-unsmoothed": "M2: C/N₀ re-estimated offline,\nunsmoothed, against the reported",
    "M2-NWPR": "M2: C/N₀ re-estimated offline\nby NWPR, against the reported",
    "M3": "M3: CW on ghost 0's strongest code\nline against its weakest (55 dB-Hz)",
}  # fmt: skip
E3_GRIDS = {"swept_cw": ("swept CW", ("0p1ms", "2ms", "10ms"), ("1M", "10M")),
            "chirp": ("chirp", ("10us", "20us", "50us"), ("10M", "20M")),
            "noise": ("band-limited noise", ("",), ("2M", "10M"))}  # fmt: skip
E3_FIGURES = ("f10-17_e3_ridge_maps.png", "f10-18_e3_interventions.png")
# f10-18's reading of an intervention, (changes, insensitive): s50 reads the two apart, and with no effect-size floor
# an interval can exclude 1 and lie inside the band at once, so both are drawn
E3_READINGS = {(True, False): "changes", (False, True): "insensitive", (True, True): "changes; insensitive",
               (False, False): "neither"}  # fmt: skip
E3_READING_COLOURS = {"changes": C1, "insensitive": C2, "changes; insensitive": C3, "neither": INK2}


def e3_sources() -> dict[str, Any]:
    """s50's JSON, refused unless it is the pinned file and it scored E3's confirmatory run after checking E3's analysis
    record."""
    if E3_S50_SHA256 == E3_UNPINNED:
        raise SourceRefused("no SHA-256 pinned yet for E3_S50_SHA256: E3's figures draw only the committed s50 "
                            "(review/figures.py, the E3 pin block)")  # fmt: skip
    s50 = json.loads(checked_file(E3_S50, E3_S50_SHA256).read_text())
    p = s50["meta"]["provenance"]
    if (p.get("run_id"), p.get("confirmatory")) != (E3_RUN, True):
        raise SourceRefused(
            f"s50 scored run {p.get('run_id')} (confirmatory {p.get('confirmatory')}), not E3's {E3_RUN}"
        )
    if (p.get("analysis") or {}).get("path") != E3_ANALYSIS:
        raise SourceRefused(f"s50 did not check {E3_ANALYSIS} before it scored")
    if s50.get("outcome") not in ("supported", "falsified", "inconclusive", "not tested"):
        raise SourceRefused(f"s50 holds no outcome ({s50.get('outcome')!r})")
    return {"s50": s50}


def e3_cell(name: str) -> tuple[str, str, str]:
    """A grid cell's (kind, span or bandwidth, period) from s50's cell name: "swept_cw-1M-0p1ms@70" gives ("swept_cw",
    "1M", "0p1ms"), "noise-2M@70" ("noise", "2M", ""); an M3 cell ("m3-on-b0@55") gives ("m3", "", "")."""
    family = name.split("@", 1)[0]
    parts = family.split("-")
    if parts[0] in ("swept_cw", "chirp") and len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if parts[0] == "noise" and len(parts) == 2:
        return "noise", parts[1], ""
    if parts[0] == "m3":
        return "m3", "", ""
    raise SourceRefused(f"{name}: not a cell of E3's grid")


def _e3_unit(x: str) -> str:
    """'0p1ms' -> '0.1 ms', '10us' -> '10 µs', '1M' -> '1 MHz'."""
    x = x.replace("p", ".")
    for suffix, unit in (("ms", " ms"), ("us", " µs"), ("M", " MHz")):
        if x.endswith(suffix):
            return x[: -len(suffix)] + unit
    return x


def e3_prns(s50: Mapping[str, Any]) -> list[int]:
    """The ghosts' PRNs in ghost order, from the ridge maps' keys (`<configuration>/PRN<prn>`, s50 writes ghost 0
    first)."""
    prns: list[int] = []
    for key in s50["beside"]["ridge_maps"]:
        prn = int(key.rsplit("/PRN", 1)[1])
        if prn not in prns:
            prns.append(prn)
    if len(prns) != len(s50["per_ghost"]):
        raise SourceRefused(f"the ridge maps name PRNs {prns}, for {len(s50['per_ghost'])} ghosts")
    return prns


def e3_configuration(key: str) -> str:
    """An E3 configuration key in words: "bn15-t1-a0.002" is "the 15 Hz, 1 ms loop, α = 0.002"; refused for a loop
    LOOP_NAMES does not name."""
    loop, sep, alpha = key.rpartition("-a")
    if not sep or loop not in LOOP_NAMES:
        raise SourceRefused(f"{key}: not one of E3's configurations")
    return f"{LOOP_NAMES[loop]}, α = {alpha}"


def p_text(p: float) -> str:
    """A p-value to three significant digits, written 3.37 × 10⁻⁹ below 0.001."""
    if not math.isfinite(p) or p == 0 or p >= 1e-3:
        return f"{p:.3g}"
    mantissa, exponent = f"{p:.2e}".split("e")
    return f"{mantissa} × 10{str(int(exponent)).translate(_SUPERSCRIPT)}"


def e3_p_reading(s50: Mapping[str, Any]) -> tuple[float, str] | None:
    """H2's p and, in the paper's words (Section 4.4), what sets it, when H2's noise clause does: H2's p is twice the
    smaller ghost p, a ghost's p is the largest of its three clauses', and the noise clause's is a t tail of a
    bootstrap-studentized statistic on K - 1 degrees of freedom (K: the noise cells' realizations). None when another
    clause sets it or it is 1; refused when it is not twice a ghost's or the noise cells' K differ."""
    p = json_number(s50["triple"]["p"])
    ghosts = {g: json_number(rec["p"]) for g, rec in enumerate(s50["per_ghost"]) if rec.get("assessed")}
    if not ghosts or not p < 1.0:
        return None
    g = min(ghosts, key=lambda i: ghosts[i])
    if not math.isclose(p, 2 * ghosts[g], rel_tol=1e-12):
        raise SourceRefused(f"H2's p is {p}, not twice ghost {g}'s ({ghosts[g]})")
    noise = s50["per_ghost"][g]["noise"]
    if not math.isclose(json_number(noise["p"]), ghosts[g], rel_tol=1e-12):
        return None
    ks = {int(iv["k"]) for iv in noise["intervals_90"].values()}
    if len(ks) != 1:
        raise SourceRefused(f"ghost {g}'s noise cells hold K = {sorted(ks)}: one t distribution cannot read them")
    return p, (f"H2's p is twice ghost {g}'s, which H2's noise clause sets (an equivalence test on the noise cells, "
               f"each within ±{E3_FLAT} by two one-sided tests): a t tail ({ks.pop() - 1} degrees of freedom) of a "
               f"bootstrap-studentized statistic, which measures how firmly band-limited noise stays within "
               f"±{E3_FLAT}, not the ridge.")  # fmt: skip


def _e3_ghost_line(g: int, prn: int, rec: Mapping[str, Any]) -> str:
    """One ghost's reading in words: its clauses and what they make of it."""
    if not rec["assessed"]:
        return f"Ghost {g} (PRN {prn}): not assessed, {public(str(rec['reason']))}."
    ex, noise = rec["existence"], rec["noise"]
    iv = ex["interval_97_5"]
    moved = [n.replace("alpha", "α") for n, v in rec["interventions"].items()
             if v.get("changes") and n not in E3_BESIDE_IV]  # fmt: skip
    state = ("supported" if rec["supported"] else "insensitive" if rec["insensitive"] else "flat" if rec["flat"]
             else "not supported")  # fmt: skip
    return (f"Ghost {g} (PRN {prn}), {state}: the ridge's maximum is {_minus(json_number(ex['maximum']), '+.2f')}, "
            f"97.5 % [{_minus(json_number(iv['lo']), '+.2f')}, {_minus(json_number(iv['hi']), '+.2f')}], so existence "
            f"{'holds' if ex['holds'] else 'fails'} (lower end at least {E3_RIDGE_BAR}); the noise clause "
            f"{'holds' if noise['holds'] else 'fails'} (±{E3_FLAT}); "
            + (f"{', '.join(moved)} change{'s' if len(moved) == 1 else ''} the height." if moved
               else "no intervention changes the height."))  # fmt: skip


def _e3_outcome_head(s50: Mapping[str, Any], gid: str) -> list[tuple[str, float, str, str | None]]:
    """The head's reading: s50's outcome, before Holm's correction (H2's own is s53's), with H2's p where e3_p_reading
    words it."""
    reading = e3_p_reading(s50)
    p = f", p = {p_text(reading[0])}" if reading else ""
    return [(f"H2's reading before Holm's correction: {s50['outcome']}{p}", 10.5, INK, gid),
            *([(reading[1], 8.8, INK, f"{gid}-p")] if reading else [])]  # fmt: skip


def draw_e3_ridge(s50: Mapping[str, Any]) -> Figure:
    """f10-17 (F3): log10 r per cell of E3's grid at the baseline configuration, per ghost (per_ghost.<g>.cells, the
    point values the clauses read), as heat maps of period against span for swept CW and the chirp, with the noise
    cells and their 90 % intervals (per_ghost.<g>.noise.intervals_90) beside; the cell holding the maximum, which
    existence reads, outlined (per_ghost.<g>.existence)."""
    per, prns = s50["per_ghost"], e3_prns(s50)
    values = [{n: json_number(v) for n, v in (rec.get("cells") or {}).items()} for rec in per]
    finite = [abs(v) for vals in values for v in vals.values() if math.isfinite(v)]
    vmax = max(1.0, math.ceil(max(finite, default=1.0) * 4) / 4)
    cmap = LinearSegmentedColormap.from_list("e3", [C1, "#efeee9", C2])
    norm = Normalize(-vmax, vmax)
    kinds = list(E3_GRIDS)
    fig, axes = plt.subplots(len(per), len(kinds), figsize=(11, 3.1 * len(per) + 3.0), facecolor=SURFACE,
                             squeeze=False)  # fmt: skip
    stroke = [withStroke(linewidth=2.5, foreground=SURFACE)]
    for g, rec in enumerate(per):
        cells = {e3_cell(n): n for n in values[g] if e3_cell(n)[0] in E3_GRIDS}
        structured = {n: v for n, v in values[g].items() if e3_cell(n)[0] in ("swept_cw", "chirp") and math.isfinite(v)}
        top_cell = max(structured, key=lambda n: structured[n]) if structured else None
        for col, kind in enumerate(kinds):
            ax = axes[g][col]
            title, periods, spans = E3_GRIDS[kind]
            grid = [[values[g].get(cells.get((kind, s, p), ""), math.nan) for s in spans] for p in periods]
            ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
            for i, p in enumerate(periods):
                for j, s in enumerate(spans):
                    name = cells.get((kind, s, p))
                    v = values[g].get(name, math.nan) if name else math.nan
                    if not math.isfinite(v):
                        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=SURFACE, edgecolor=INK2, hatch="///",
                                               linewidth=0))  # fmt: skip
                        ax.text(j, i, "no truth" if name else "not run", ha="center", va="center", fontsize=8,
                                color=INK2, gid=f"e3-cell/{g}/{name or kind + s + p}")  # fmt: skip
                        continue
                    text = _minus(v, "+.2f")
                    if kind == "noise" and name in rec.get("noise", {}).get("intervals_90", {}):
                        iv = rec["noise"]["intervals_90"][name]
                        text += (f"\n90 %\n[{_minus(json_number(iv['lo']), '+.2f')}, "
                                 f"{_minus(json_number(iv['hi']), '+.2f')}]")  # fmt: skip
                    t = ax.text(j, i, text, ha="center", va="center", fontsize=9.5 if kind != "noise" else 8.5,
                                color=INK, gid=f"e3-cell/{g}/{name}")  # fmt: skip
                    t.set_path_effects(stroke)
                    if name == top_cell:
                        ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor=INK, linewidth=2,
                                               gid=f"e3-max/{g}"))  # fmt: skip
            ax.set_xticks(range(len(spans)), [_e3_unit(s) for s in spans])
            ax.set_yticks(range(len(periods)), [_e3_unit(p) for p in periods] if kind != "noise" else [""])
            ax.tick_params(colors=INK2, labelsize=9, length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlabel({"swept_cw": "sweep span", "chirp": "chirp span", "noise": "noise bandwidth"}[kind],
                          fontsize=9, color=INK)  # fmt: skip
            if kind != "noise":
                ax.set_ylabel({"swept_cw": "sweep period", "chirp": "chirp period"}[kind], fontsize=9, color=INK)
            ax.set_title(f"Ghost {g} (PRN {prns[g]}): {title}", fontsize=9.5, color=INK, loc="left")
    top = _head(fig, (
        (f"E3, H2: log₁₀ r per cell at the baseline ({e3_configuration(E3_BASELINE)}), 70 dB-Hz", 10.5, INK, None),
        *_e3_outcome_head(s50, "e3-ridge-head"),
        *((_e3_ghost_line(g, prns[g], rec), 8.8, INK, f"e3-ridge-ghost/{g}") for g, rec in enumerate(per)),
        (_cap("; ".join(s50["labels"])) + ".", 8.5, INK2, "e3-ridge-labels"),
    ))  # fmt: skip
    bottom = _foot(fig, [
        "r = σ²_oracle / σ²_th, σ²_th being B3's thermal variance at the reported C/N₀; log₁₀ r = 0 where C/N₀ "
        "predicts the phase variance. Outlined: the cell holding the ridge's maximum, which existence reads. The "
        "reported C/N₀ drop is not contoured: it was not computed, and a 3 × 2 grid carries no contour. H2's own "
        "outcome is the dated re-run of Holm's correction beside set B's record.",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 0.84, top))
    cax = fig.add_axes((0.855, bottom + 0.15 * (top - bottom), 0.015, 0.7 * (top - bottom)))
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.set_label("log₁₀ r", color=INK, fontsize=9)
    bar.ax.tick_params(colors=INK2, labelsize=8)
    step = next(st for st in (0.5, 1.0, 2.0, 5.0) if 2 * vmax / st <= 10)  # at most 11 ticks, and the bar's
    ticks = sorted({k * step for k in range(-int(vmax / step), int(vmax / step) + 1)} | {E3_RIDGE_BAR})
    bar.set_ticks(ticks, labels=[f"{t:g}: the ridge's bar" if t == E3_RIDGE_BAR else _minus(t, "g") for t in ticks])
    bar.ax.axhline(E3_RIDGE_BAR, color=INK, linewidth=1.5)
    bar.outline.set_visible(False)
    return fig


def draw_e3_interventions(s50: Mapping[str, Any]) -> Figure:
    """f10-18 (F4): each intervention's ratio of ridge heights, after over before, per ghost (per_ghost.<g>.
    interventions.<m>: ratio, interval_bonferroni, which "changes" reads against 1, and interval_90, which
    "insensitive" reads against [0.8, 1.25])."""
    per, prns = s50["per_ghost"], e3_prns(s50)
    names = list(E3_INTERVENTIONS)
    ys = {n: len(names) - 1 - i for i, n in enumerate(names)}
    fig, axes = plt.subplots(1, len(per), figsize=(11, 7.8), facecolor=SURFACE, squeeze=False)
    for g, rec in enumerate(per):
        ax = axes[0][g]
        _style(ax)
        ax.grid(False, axis="y")
        ax.axvspan(*E3_BAND, color=GRID, alpha=0.7, zorder=0, linewidth=0)
        ax.axvline(1.0, color=INK, linewidth=1)
        ends = [0.5, 1.5] + [json_number(v["interval_bonferroni"][k]) for v in (rec.get("interventions") or {}).values()
                             if v.get("assessed") for k in ("lo", "hi")]  # fmt: skip
        lo_x = max(-1.0, min(e for e in ends if math.isfinite(e)) - 0.1)
        hi_x = min(3.0, max(e for e in ends if math.isfinite(e)) + 0.1)
        ax.set_xlim(lo_x, hi_x)
        ax.set_title(f"Ghost {g} (PRN {prns[g]})", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("ridge height after the intervention over before (1: no effect)", fontsize=9)
        if not rec["assessed"]:
            ax.text(0.5, 0.5, f"not assessed:\n{_fill(str(rec['reason']), 40)}", transform=ax.transAxes, ha="center",
                    va="center", fontsize=9, color=INK2, gid=f"e3-unassessed/{g}")  # fmt: skip
            continue
        for n in names:
            y, v = ys[n], rec["interventions"].get(n)
            if v is None or not v.get("assessed"):
                why = ("M3 is read on ghost 0 only" if n == "M3" and v is None else
                       "not in the run" if v is None else "not assessed: no cell keeps truth before and after")  # fmt: skip
                ax.text(1.0, y, f"  {why}", fontsize=8, color=INK2, va="center", gid=f"e3-none/{g}/{n}")
                continue
            reading = E3_READINGS[bool(v["changes"]), bool(v["insensitive"])]
            colour = E3_READING_COLOURS[reading]
            wide, band = v["interval_bonferroni"], v["interval_90"]
            w = [min(max(json_number(wide[k]), lo_x), hi_x) for k in ("lo", "hi")]
            b = [min(max(json_number(band[k]), lo_x), hi_x) for k in ("lo", "hi")]
            ax.plot(w, [y, y], color=colour, linewidth=1.2, gid=f"e3-wide/{g}/{n}")
            ax.plot(b, [y, y], color=colour, linewidth=5, solid_capstyle="butt", gid=f"e3-band90/{g}/{n}")
            ratio = json_number(v["ratio"])
            inside = lo_x <= ratio <= hi_x
            beside = n in E3_BESIDE_IV
            # three decimals where two would print a narrow interval as [0.99, 0.99]
            f = ".3f" if json_number(wide["hi"]) - json_number(wide["lo"]) < 0.02 else ".2f"
            ax.plot(min(max(ratio, lo_x), hi_x), y, linestyle="none", marker="o" if inside else ">" if ratio > hi_x
                    else "<", markersize=8 if inside else 10, markerfacecolor=SURFACE if beside else colour,
                    markeredgecolor=colour, markeredgewidth=1.5, gid=f"e3-ratio/{g}/{n}")  # fmt: skip
            ax.annotate(f"{_minus(ratio, f)}; {E3_WIDE} [{_minus(json_number(wide['lo']), f)}, "
                        f"{_minus(json_number(wide['hi']), f)}], 90 % [{_minus(json_number(band['lo']), f)}, "
                        f"{_minus(json_number(band['hi']), f)}]; K = {v['k']};\n{reading}"
                        + ("; beside, decides nothing" if beside else ""),
                        (0.02, y), xycoords=("axes fraction", "data"), xytext=(0, -9), textcoords="offset points",
                        fontsize=7.5, color=INK, ha="left", va="top", gid=f"e3-label/{g}/{n}")  # fmt: skip
    for g in range(len(per)):
        axes[0][g].set_yticks(list(ys.values()), [E3_INTERVENTIONS[n] for n in names] if g == 0 else [], fontsize=8.5)
        axes[0][g].set_ylim(-1.05, len(names) - 0.4)  # room under the last row for its two-line label
    top = _head(fig, (
        ("E3, H2: each intervention's effect on the ridge height, per ghost", 10.5, INK, None),
        *_e3_outcome_head(s50, "e3-iv-head"),
        *((_e3_ghost_line(g, prns[g], rec), 8.8, INK, f"e3-iv-ghost/{g}") for g, rec in enumerate(per)),
        (_cap("; ".join(s50["labels"])) + ".", 8.5, INK2, "e3-iv-labels"),
    ))  # fmt: skip
    handles = [
        Line2D([], [], color=E3_READING_COLOURS["changes"], marker="o", markeredgecolor=SURFACE, linewidth=2,
               label=f"changes: the {E3_WIDE} interval (thin) excludes 1"),
        Line2D([], [], color=E3_READING_COLOURS["insensitive"], marker="o", markeredgecolor=SURFACE, linewidth=2,
               label=f"insensitive: the 90 % interval (thick) lies inside [{E3_BAND[0]}, {E3_BAND[1]}]"),
        Line2D([], [], color=E3_READING_COLOURS["changes; insensitive"], marker="o", markeredgecolor=SURFACE,
               linewidth=2, label="changes; insensitive: both at once"),
        Line2D([], [], color=E3_READING_COLOURS["neither"], marker="o", markeredgecolor=SURFACE, linewidth=2,
               label="neither"),
        Line2D([], [], color=INK2, marker="o", markerfacecolor=SURFACE, markeredgecolor=INK2, linewidth=2,
               label="hollow: read beside, deciding nothing"),
        Line2D([], [], color=GRID, linewidth=8, label=f"[{E3_BAND[0]}, {E3_BAND[1]}], the insensitivity band"),
    ]  # fmt: skip
    top = _legend(fig, handles, 2, top)
    bottom = _foot(fig, [
        f"The ridge height is the 95th percentile of log₁₀ r over the 12 structured cells; the {E3_WIDE} interval is "
        f"Bonferroni over the five interventions. M2-unsmoothed is read beside and decides nothing: its estimate's "
        f"noise raises the mean thermal variance with no mechanism behind it. The reading is H2's before Holm's "
        f"correction; H2's own outcome is the dated re-run of Holm's correction beside set B's record. Intervals "
        f"beyond the axis are cut at its edge, and a ratio beyond it is an arrow there; the label gives the values.",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.subplots_adjust(left=max(fig.subplotpars.left, 0.2))
    return fig


def _e3_height(maps: Mapping[str, Any], key: str, kinds: Sequence[str]) -> float | None:
    """The ridge height (95th percentile, linear) over the finite cells of `kinds` in one ridge map; None if none."""
    vals = [json_number(v) for n, v in (maps.get(key) or {}).items() if e3_cell(n)[0] in kinds]
    vals = [v for v in vals if math.isfinite(v)]
    return float(np.percentile(np.asarray(vals, dtype=np.float64), 95, method="linear")) if vals else None


def e3_t2(s50: Mapping[str, Any]) -> str:
    """T2, mechanism attribution, as a Markdown table: each intervention's ratio per ghost with both intervals and its
    reading (deciding), then, beside and deciding nothing, ratios of point heights from the ridge maps: M1 per class,
    the B_n,eff contrast (s50 `beside.contrasts`) and the default-loop anchor against the baseline."""
    per, prns, maps = s50["per_ghost"], e3_prns(s50), s50["beside"]["ridge_maps"]

    def cell(rec: Mapping[str, Any], n: str) -> str:
        if not rec["assessed"]:
            return "not assessed"
        v = rec["interventions"].get(n)
        if v is None:
            return "not read on this ghost" if n == "M3" else "not in the run"
        if not v["assessed"]:
            return "not assessed"
        w, b = v["interval_bonferroni"], v["interval_90"]
        reading = "changes" if v["changes"] else "insensitive" if v["insensitive"] else "neither"
        return (
            f"{json_number(v['ratio']):.3f}; {E3_WIDE} [{json_number(w['lo']):.3f}, {json_number(w['hi']):.3f}]; "
            f"90 % [{json_number(b['lo']):.3f}, {json_number(b['hi']):.3f}]; **{reading}**"
        ).replace("-", "−") + ("; beside, decides nothing (D-64)" if n in E3_BESIDE_IV else "")

    def point(after: str, before: str, prn: int, kinds: Sequence[str]) -> str:
        a, b = _e3_height(maps, f"{after}/PRN{prn}", kinds), _e3_height(maps, f"{before}/PRN{prn}", kinds)
        return "—" if a is None or b is None or b == 0 else f"{a / b:.3f} ({a:.3f} / {b:.3f})".replace("-", "−")

    head = "| Intervention | " + " | ".join(f"Ghost {g} (PRN {p})" for g, p in enumerate(prns)) + " |"
    rows = [head, "|---" * (len(prns) + 1) + "|"]
    rows += [f"| {E3_INTERVENTIONS[n].replace(chr(10), ' ')} | " + " | ".join(cell(r, n) for r in per) + " |"
             for n in E3_INTERVENTIONS]  # fmt: skip
    beside: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("*Beside:* M1-α, swept CW only", "bn15-t1-a0.05", E3_BASELINE, ("swept_cw",)),
        ("*Beside:* M1-α, chirp only", "bn15-t1-a0.05", E3_BASELINE, ("chirp",)),
        ("*Beside:* M1-T, swept CW only", "bn15-t20-a0.002", E3_BASELINE, ("swept_cw",)),
        ("*Beside:* M1-T, chirp only", "bn15-t20-a0.002", E3_BASELINE, ("chirp",)),
        ("*Beside:* B_n,eff, 5 Hz against 15 Hz at T = 20 ms", "bn5-t20-a0.002", "bn15-t20-a0.002",
         ("swept_cw", "chirp")),
        ("*Beside:* the default loop (35 Hz, 1 ms) against the baseline", "default-a0.002", E3_BASELINE,
         ("swept_cw", "chirp")),
    ]  # fmt: skip
    rows += [f"| {label} | " + " | ".join(point(a, b, p, k) for p in prns) + " |" for label, a, b, k in beside]
    return "\n".join(rows)


def e3_figures() -> list[Path]:
    src = e3_sources()
    drawn = (draw_e3_ridge(src["s50"]), draw_e3_interventions(src["s50"]))
    return [save(fig, OUT / name) for fig, name in zip(drawn, E3_FIGURES, strict=True)]


E3_S54 = RES / "s54_e3_capture.json"
E3_S54_SHA256 = "a2cc366880bcf229da01a8fa9e4416997f2b2571fbb32fe90cda59f4f219d98c"  # s54 at a12ce20, 14 Nov 2026
E3_S54_S50 = "review/results/s50_e3.json"  # s54 records under this path the SHA-256 of the s50 it read
E3_CAPTURE_FAMILY = "swept_cw-1M-0p1ms"  # the swept CW whose baseline receives s54 finds captured
E3_CAPTURE_FIGURE = "f10-19_e3_capture_lines.png"
E3_CAPTURE_ROWS = {"lines": 3, "locks": 2, "ghost": 1, "carrier": 0}  # y of each kind of mark in f10-19


def e3_capture_sources() -> dict[str, Any]:
    """s54's JSON, refused unless it is the pinned file and it read E3's confirmatory run and the committed s50."""
    s54 = json.loads(checked_file(E3_S54, E3_S54_SHA256).read_text())
    p = s54["meta"]["provenance"]
    if (p.get("run_id"), p.get("confirmatory")) != (E3_RUN, True):
        raise SourceRefused(f"s54 read run {p.get('run_id')} (confirmatory {p.get('confirmatory')}), not E3's {E3_RUN}")
    read = (p.get("sources_sha256") or {}).get(E3_S54_S50)
    if read != E3_S50_SHA256:
        raise SourceRefused(f"s54 read {E3_S54_S50} with SHA-256 {read}, not the committed s50's {E3_S50_SHA256}")
    return {"s54": s54}


def _held(doc: Any, *keys: str | int, study: str = "s54") -> Any:
    """doc[k1][k2]...; refused, naming the study whose record it is, when a key is missing or the value is null."""
    x = doc
    for i, k in enumerate(keys):
        try:
            x = x[k]
        except KeyError, IndexError, TypeError:
            x = None
        if x is None:
            raise SourceRefused(f"{study} holds no {'.'.join(map(str, keys[: i + 1]))}")
    return x


def e3_capture_geometry(s54: Mapping[str, Any]) -> dict[str, Any]:
    """What f10-19 draws, read from s54: for E3_CAPTURE_FAMILY the despread jammer's lines, the Costas loop's lock
    points and, per ghost, its Doppler, nearest lines and nearest lock point; at the baseline, per ghost, the captured
    realizations and the range of the receiver's carrier at the end over them. Refused when a value is missing, when the
    line table's ghosts are not receives.ghosts in order, or when the receives ran at another T than the lock points'."""
    fam = ("line_structure", "families", E3_CAPTURE_FAMILY)
    t_s = json_number(_held(s54, *fam, "costas", "t_s"))
    rx_ghosts = _held(s54, "receives", "ghosts")
    ghosts = []
    for g in range(len(_held(s54, *fam, "ghosts"))):
        here = (*fam, "ghosts", g)
        prn, doppler = int(_held(s54, *here, "prn")), json_number(_held(s54, *here, "doppler_hz"))
        rx = rx_ghosts[g] if g < len(rx_ghosts) else {}
        if (rx.get("ghost"), rx.get("prn"), rx.get("doppler_hz")) != (g, prn, doppler):
            raise SourceRefused(
                f"the line table's ghost {g} is PRN {prn} at {doppler:g} Hz; receives.ghosts gives {rx}"
            )
        summary = ("receives", "summary", f"{E3_CAPTURE_FAMILY}/{E3_BASELINE}/ghost{g}")
        captured = int(_held(s54, *summary, "captured"))
        carrier = [json_number(x) for x in _held(s54, *summary, "rx_carrier_hz_captured")] if captured else None
        ghosts.append({
            "prn": prn, "doppler": doppler,
            "below": {k: json_number(_held(s54, *here, "line_below", k)) for k in ("hz", "offset_hz")},
            "above": {k: json_number(_held(s54, *here, "line_above", k)) for k in ("hz", "offset_hz")},
            "lock": {"hz": json_number(_held(s54, *here, "lock_point", "hz")),
                     "offset_hz": json_number(_held(s54, *here, "lock_point", "offset_hz")),
                     "kind": str(_held(s54, *here, "lock_point", "kind"))},
            "captured": captured, "realizations": int(_held(s54, *summary, "realizations")), "carrier": carrier,
            "unsettled": [int(r) for r in _held(s54, *summary, "unsettled_realizations")],
        })  # fmt: skip
    if len(ghosts) != len(rx_ghosts):
        raise SourceRefused(f"the line table has {len(ghosts)} ghosts; receives.ghosts has {len(rx_ghosts)}")
    ran = {json_number(r.get("t_s")) for r in _held(s54, "receives", "rows")
           if (r.get("cell"), r.get("config")) == (E3_CAPTURE_FAMILY, E3_BASELINE)}  # fmt: skip
    if ran != {t_s}:
        raise SourceRefused(f"the lock points are at T = {t_s:g} s; {E3_CAPTURE_FAMILY}'s receives at {E3_BASELINE} "
                            f"ran at T = {sorted(ran)} s")  # fmt: skip
    rule = ("definitions", "capture")
    return {
        "run": str(_held(s54, "meta", "provenance", "run_id")), "label": str(_held(s54, "label")),
        "lines_label": str(_held(s54, "line_structure", "label")),
        "span_hz": json_number(_held(s54, *fam, "span_hz")), "period_s": json_number(_held(s54, *fam, "period_s")),
        "spacing": json_number(_held(s54, *fam, "despread_spacing_hz")),
        "offset": json_number(_held(s54, *fam, "despread_offset_hz")),
        "t_s": t_s, "grid": json_number(_held(s54, *fam, "costas", "grid_hz")), "ghosts": ghosts,
        "window_s": json_number(_held(s54, "definitions", "offset_window_s")),
        "final_windows": int(_held(s54, *rule, "final_windows")), "tol_hz": json_number(_held(s54, *rule, "tol_hz")),
        "min_offset_hz": json_number(_held(s54, *rule, "min_offset_hz")),
    }  # fmt: skip


def _comb(offset: float, step: float, lo: float, hi: float) -> list[float]:
    """offset + k step for every whole k that puts it in [lo, hi]."""
    return [offset + k * step for k in range(math.ceil((lo - offset) / step), math.floor((hi - offset) / step) + 1)]


def _e3_capture_extent(g: Mapping[str, Any]) -> tuple[float, float]:
    """The lowest and highest of a ghost's Doppler, its lock point and its captured carrier."""
    xs = [g["doppler"], g["lock"]["hz"], *(g["carrier"] or [])]
    return min(xs), max(xs)


def _e3_hz(x: float) -> str:
    return _minus(x, "g")


def _e3_capture_count(g: Mapping[str, Any]) -> str:
    unsettled = f" (unsettled: {_span(g['unsettled'])})" if g["unsettled"] else ""
    return f"captured in {g['captured']} of {g['realizations']} realizations{unsettled}"


def draw_e3_capture(s54: Mapping[str, Any]) -> Figure:
    """f10-19: on a carrier-frequency axis, the despread jammer's lines and the Costas loop's lock points, each ghost's
    injected Doppler, and where the receiver's carrier sat at the end in the captured realizations at the baseline, with
    their count; one view over both ghosts and one per ghost, wide enough to show its Doppler apart from the lock
    point."""
    geo = e3_capture_geometry(s54)
    gh, grid, t_ms = geo["ghosts"], geo["grid"], geo["t_s"] * 1e3
    fig = plt.figure(figsize=(11, 3.0 + 2.3 * (1 + len(gh))), facecolor=SURFACE)
    spec = fig.add_gridspec(1 + len(gh), 1)
    over = fig.add_subplot(spec[0])
    zooms = [fig.add_subplot(spec[1 + i]) for i in range(len(gh))]
    lo = min(min(g["below"]["hz"], _e3_capture_extent(g)[0]) for g in gh) - grid / 2
    hi = max(max(g["above"]["hz"], _e3_capture_extent(g)[1]) for g in gh) + grid / 2
    half = max((b - a) / 2 for a, b in map(_e3_capture_extent, gh)) + grid / 5  # one scale for every ghost's view
    centres = [sum(_e3_capture_extent(g)) / 2 for g in gh]
    views = [("all", over, lo, hi, list(range(len(gh))))]
    views += [(f"g{i}", ax, c - half, c + half, [i]) for i, (ax, c) in enumerate(zip(zooms, centres, strict=True))]
    ring = {"markeredgecolor": SURFACE, "markeredgewidth": 1.5, "linestyle": "none"}
    hz = _e3_hz
    for name, ax, x0, x1, shown in views:
        _style(ax)
        ax.grid(False)
        ax.set_xlim(x0, x1)
        ax.set_ylim(-0.7, 3.6)
        lines, locks = _comb(geo["offset"], geo["spacing"], x0, x1), _comb(geo["offset"], grid, x0, x1)
        ax.plot(lines, [E3_CAPTURE_ROWS["lines"]] * len(lines), marker="|", markersize=18, markeredgewidth=2,
                color=INK2, linestyle="none", gid=f"e3cap-lines/{name}")  # fmt: skip
        ax.plot(locks, [E3_CAPTURE_ROWS["locks"]] * len(locks), marker="D", markersize=8, color=C1, **ring,
                gid=f"e3cap-locks/{name}")  # fmt: skip
        for i in shown:
            g = gh[i]
            if name != "all":  # guides: is the carrier at the ghost's Doppler or at the lock point?
                for x in (g["doppler"], g["lock"]["hz"]):
                    ax.axvline(x, color=INK2, linewidth=0.8, alpha=0.45, zorder=0)
            ax.plot([g["doppler"]], [E3_CAPTURE_ROWS["ghost"]], marker="v", markersize=11, color=C2, **ring,
                    gid=f"e3cap-ghost/{name}/{i}")  # fmt: skip
            if g["carrier"] is not None:
                ax.plot(g["carrier"], [E3_CAPTURE_ROWS["carrier"]] * 2, color=INK, linewidth=2,
                        gid=f"e3cap-carrier-range/{name}/{i}")  # fmt: skip
                ax.plot([sum(g["carrier"]) / 2], [E3_CAPTURE_ROWS["carrier"]], marker="o", markersize=10, color=INK,
                        **ring, gid=f"e3cap-carrier/{name}/{i}")  # fmt: skip
        ax.set_yticks(list(E3_CAPTURE_ROWS.values()), ["jammer lines", "lock points", "ghost's Doppler",
                                                       "captured carrier"])  # fmt: skip
        ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=INK)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("carrier frequency relative to L1 (Hz)", fontsize=9)
    for i, g in enumerate(gh):
        z, x0, x1 = zooms[i], centres[i] - half, centres[i] + half
        over.axvspan(x0, x1, color=GRID, alpha=0.8, zorder=0, linewidth=0, gid=f"e3cap-view/{i}")
        right = g["doppler"] < (lo + hi) / 2  # the label goes where there is room
        side = {"xytext": (9 if right else -9, 0), "textcoords": "offset points", "ha": "left" if right else "right",
                "va": "center", "fontsize": 8.5, "color": INK}  # fmt: skip
        over.annotate(f"ghost {i} (PRN {g['prn']}): {hz(g['doppler'])} Hz", (g["doppler"], E3_CAPTURE_ROWS["ghost"]),
                      gid=f"e3cap-ghost-label/all/{i}", **side)  # fmt: skip
        if g["carrier"] is not None:
            over.annotate(f"{_minus(sum(g['carrier']) / 2, '.1f')} Hz, {g['captured']} of {g['realizations']} captured",
                          (sum(g["carrier"]) / 2, E3_CAPTURE_ROWS["carrier"]), gid=f"e3cap-carrier-label/all/{i}",
                          **side)  # fmt: skip
        z.set_title(f"Ghost {i} (PRN {g['prn']}), {_minus(x0, '.0f')} to {_minus(x1, '.0f')} Hz (shaded above)", fontsize=9.5, color=INK,
                    loc="left")  # fmt: skip
        up = g["doppler"] >= g["lock"]["hz"]  # the ghost's label on its own side, the lock point's on the other
        near = {"textcoords": "offset points", "va": "center", "fontsize": 8.5, "color": INK}
        z.annotate(
            f"injected Doppler {hz(g['doppler'])} Hz",
            (g["doppler"], E3_CAPTURE_ROWS["ghost"]),
            xytext=(10 if up else -10, 0),
            ha="left" if up else "right",
            gid=f"e3cap-ghost-label/g{i}",
            **near,
        )
        off, kind = g["lock"]["offset_hz"], {"midpoint": "a midpoint", "line": "a line"}.get(g["lock"]["kind"],
                                                                                          g["lock"]["kind"])  # fmt: skip
        z.annotate(f"lock point {hz(g['lock']['hz'])} Hz ({kind}),\n{hz(abs(off))} Hz {'below' if off < 0 else 'above'} "
                   f"the ghost", (g["lock"]["hz"], E3_CAPTURE_ROWS["locks"]), xytext=(-10 if up else 10, 0),
                   ha="right" if up else "left", gid=f"e3cap-lock-label/g{i}", **near)  # fmt: skip
        count = _e3_capture_count(g)
        if g["carrier"] is not None:
            a, b = g["carrier"]
            z.annotate(f"{count};\ncarrier at the end {_minus(a, '.3f')} to {_minus(b, '.3f')} Hz",
                       (sum(g["carrier"]) / 2, E3_CAPTURE_ROWS["carrier"]), xytext=(-10 if up else 10, 0),
                       ha="right" if up else "left", gid=f"e3cap-count/{i}", **near)  # fmt: skip
        else:
            z.text(centres[i], E3_CAPTURE_ROWS["carrier"], count, ha="center", va="center", fontsize=8.5, color=INK,
                   gid=f"e3cap-count/{i}")  # fmt: skip
        z.text(centres[i], E3_CAPTURE_ROWS["lines"], f"nearest lines {hz(g['below']['hz'])} and {hz(g['above']['hz'])} "
               f"Hz ({_minus(g['below']['offset_hz'], '+g')} and {_minus(g['above']['offset_hz'], '+g')} Hz from the "
               f"ghost)", ha="center", va="center", fontsize=8.5, color=INK2, gid=f"e3cap-nearest/{i}",
               path_effects=[withStroke(linewidth=2.5, foreground=SURFACE)])  # fmt: skip
    over.set_title(f"Both ghosts, {hz(lo)} to {hz(hi)} Hz", fontsize=9.5, color=INK, loc="left")
    top = _head(fig, (
        (f"E3, swept CW of {hz(geo['span_hz'] / 1e6)} MHz span and {hz(geo['period_s'] * 1e3)} ms period at the "
         f"baseline ({e3_configuration(E3_BASELINE)}): the receiver's carrier at the end of the captured "
         f"realizations, against the despread jammer's lines and the {hz(t_ms)} ms Costas loop's lock points", 10.5,
         INK, "e3cap-head"),
        (_cap(public(geo["label"])) + ".", 8.5, INK2, "e3cap-labels"),
    ))  # fmt: skip
    handles = [
        Line2D([], [], color=INK2, marker="|", markersize=12, markeredgewidth=2, linestyle="none",
               label=f"despread jammer line (every {hz(geo['spacing'])} Hz)"),
        Line2D([], [], color=C1, marker="D", markersize=7, markeredgecolor=SURFACE, linestyle="none",
               label=f"{hz(t_ms)} ms Costas lock point (every {hz(grid)} Hz: the lines and the midpoints)"),
        Line2D([], [], color=C2, marker="v", markersize=9, markeredgecolor=SURFACE, linestyle="none",
               label="a ghost's injected Doppler"),
        Line2D([], [], color=INK, marker="o", markersize=8, markeredgecolor=SURFACE, linestyle="none",
               label="the receiver's carrier at the end, captured realizations"),
        Line2D([], [], color=GRID, linewidth=8, label="shaded: the per-ghost views below"),
    ]  # fmt: skip
    top = _legend(fig, handles, 3, top)
    bottom = _foot(fig, [
        f"Lines and lock points ({public(geo['lines_label'])}): a lock point is a carrier frequency at which every "
        f"despread line turns by "
        f"a whole number of half cycles per {hz(t_ms)} ms record. A ghost's Doppler is the run's survey of it, as the "
        f"injector drew it. Captured: the final receiver-minus-ghost frequency (the median of the last "
        f"{geo['final_windows']} windows of {hz(geo['window_s'])} s) settled, those windows within "
        f"{hz(geo['tol_hz'])} Hz of it, and more than {hz(geo['min_offset_hz'])} Hz from 0; the receiver's carrier at "
        f"the end is the ghost's Doppler plus that offset. A dot sits at the middle of that carrier's range over the "
        f"captured realizations, which its label gives.",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top), h_pad=2.0)
    return fig


def e3_capture_figures() -> list[Path]:
    return [save(draw_e3_capture(e3_capture_sources()["s54"]), OUT / E3_CAPTURE_FIGURE)]


# ------------------------------------------------------------------------------------------- E7, the capture test (P7)
# f10-20 draws E7's four deciding questions at the baseline from s58's JSON as committed: every number is s58's, and no
# statistic is computed here. Its form was fixed before any E7 data, and tested on s58's reading of synthetic E7 runs
# (tests/unit/test_figures_e7.py). Until s58 has scored E7 the pin block holds None and `e7` refuses. The pin, E7's run
# id and the Makefile's `figures` line (`uv run python -I review/figures.py e7`) are added in the commit that records
# E7's score, so that `make figures` stays byte-identical until then.
E7_S58 = RES / "s58_e7.json"
# ---- the E7 pin block: both None until the commit that records E7's score
E7_S58_SHA256: str | None = "a21b33e7e2fc96b050a969618b9ca24d28122bd466f119154c7501811bfbd025"  # s58 at 9ead4ec
E7_RUN: str | None = "75f8534d44be"  # E7's confirmatory run of experiments/E7.yaml, 15 Nov 2026
# ---- end of the E7 pin block
E7_EXPERIMENT = "E7"
E7_ANALYSIS = "registry/e7-analysis.yaml"  # s58.ANALYSIS: the record s58 checks before it scores
E7_BASELINE = "bn15-t1-a0.002"  # s58.BASELINE, the configuration that decides
E7_SHIFT = "shift"  # s58.SHIFT
E7_BLOCKS = ("shift", "level", "geometry", "fast")  # s58's jammed blocks, in its order (s58.SHIFT ... FAST)
E7_STATUSES = ("holds", "does not hold", "not assessed")  # s58.HOLDS, FAILS and NOT_ASSESSED
E7_OUTCOMES = ("capture confirmed", "refuted", "partly confirmed")  # s58.CONFIRMED, REFUTED and PARTLY
# the questions as the paper names them (Section 4.6, Table 4.3), and the panel that draws each
E7_QUESTIONS = {"C1": "where", "C2": "the code", "C3": "the distance", "C4": "the geometry"}
E7_PANELS = {"C3": "a", "C1": "b", "C2": "c", "C4": "d"}
E7_FIGURE = "f10-20_e7_capture_questions.png"
E7_GHOST_STYLE = ((C1, "o"), (C2, "s"))  # ghost 0, ghost 1
E7_DODGE_HZ = 3.5  # (a): cells at the same |δ| are drawn side by side, this far apart
E7_WORDS = (("|delta|", "|δ|"), (" <= ", " ≤ "), (" >= ", " ≥ "))  # s58's reasons in the paper's symbols
E7_WIDE, E7_NARROW = 104, 44  # characters per line of a panel's readings, in (a) and in the other panels
E7_AXES = {  # each panel's (x, y) axis labels, drawn also when its question is not assessed
    "C3": ("|δ|, the ghost's distance to its nearest lock point of the shifted comb (Hz)", "captured fraction"),
    "C1": (
        "the carrier at the end minus its nearest\nlock point of the shifted comb (Hz)",
        "receives C1 reads, by ghost",
    ),
    "C2": ("the replica's code Doppler (chips/s)", "|code error| at the end (chips)"),
    "C2b": ("block", "largest |code error| after onset (chips)"),
    "C4": ("captured fraction and its upper bound", ""),
}


def e7_sources() -> dict[str, Any]:
    """s58's JSON, refused while E7 is not scored (the pin block holds None), unless it is the pinned file, and unless
    it scored E7's confirmatory run after checking E7's analysis record."""
    sha, run = E7_S58_SHA256, E7_RUN
    if sha is None or run is None:
        raise SourceRefused("E7 is not scored yet: f10-20 draws only s58's committed JSON, and its SHA-256 and E7's run "
                            "id are pinned in the commit that records E7's score (review/figures.py, the E7 pin block)")  # fmt: skip
    s58 = json.loads(checked_file(E7_S58, sha).read_text())
    p = s58["meta"]["provenance"]
    named = (p.get("run_id"), p.get("experiment"), p.get("confirmatory"))
    if named != (run, E7_EXPERIMENT, True):
        raise SourceRefused(f"s58 scored run {named[0]} of {named[1]} (confirmatory {named[2]}), not E7's {run}")
    if (p.get("analysis") or {}).get("path") != E7_ANALYSIS:
        raise SourceRefused(f"s58 did not check {E7_ANALYSIS} before it scored")
    if (s58.get("outcome") or {}).get("outcome") not in E7_OUTCOMES:
        raise SourceRefused(f"s58 holds no outcome ({s58.get('outcome')!r})")
    return {"s58": s58}


def _e7(doc: Any, *keys: str | int) -> Any:
    return _held(doc, *keys, study="s58")


def _e7_and(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _e7_share(k: int, n: int, share: Any) -> str:
    return f"{k} of {n}" + ("" if share is None else f", {json_number(share):.3f}")


def e7_reason(text: str) -> str:
    """A not-assessed question's reason as s58 gives it, in the paper's symbols and without internal ids; refused when
    nothing printable is left."""
    for old, new in E7_WORDS:
        text = text.replace(old, new)
    out = public(text)
    if not out:
        raise SourceRefused(f"a reason with nothing a figure may print: {text!r}")
    return out


def e7_question(s58: Mapping[str, Any], q: str) -> dict[str, Any]:
    """questions.<q>, refused unless its status is one of s58's."""
    rec = _e7(s58, "questions", q)
    if rec.get("status") not in E7_STATUSES:
        raise SourceRefused(f"s58's {q} has no status of s58's ({rec.get('status')!r})")
    return rec


def e7_ghosts(s58: Mapping[str, Any]) -> dict[int, tuple[int, float]]:
    """Each ghost's PRN and survey Doppler, from the rows (ghost, prn, doppler_hz); refused unless the rows give one
    of each per ghost, and at most two ghosts (one palette slot each)."""
    seen = {(int(r["ghost"]), int(r["prn"]), json_number(r["doppler_hz"])) for r in _e7(s58, "rows")}
    ghosts = {g: (prn, dop) for g, prn, dop in seen}
    if len(ghosts) != len(seen) or sorted(ghosts) != list(range(len(ghosts))) or not 0 < len(ghosts) <= 2:
        raise SourceRefused(f"the rows give ghosts {sorted(seen)}")
    return dict(sorted(ghosts.items()))


def e7_c3_cells(s58: Mapping[str, Any]) -> list[dict[str, Any]]:
    """(a)'s cells: per shift and ghost of the shift block at the baseline, the ghost's δ, the shift f and the receives'
    counts (evaluated, captured, fraction), in order of |δ|, ghost and f; each with x, its |δ| or, beside cells at the
    same |δ|, E7_DODGE_HZ apart around it."""
    cells = []
    for key, counts in _e7(s58, "summary").items():
        block, family, _level, config, ghost = key.split("/")
        if (block, config) != (E7_SHIFT, E7_BASELINE):
            continue
        g = int(ghost.removeprefix("ghost"))
        lock = ("lock_points", family)
        cells.append({"family": family, "ghost": g, "f_hz": json_number(_e7(s58, *lock, "f_hz")),
                      "delta": json_number(_e7(s58, *lock, "ghosts", g).get("delta_hz")),
                      "evaluated": int(counts["evaluated"]), "captured": int(counts["captured"]),
                      "fraction": json_number(counts["fraction"])})  # fmt: skip
    cells.sort(key=lambda c: (abs(c["delta"]), c["ghost"], c["f_hz"]))
    groups: dict[float, list[dict[str, Any]]] = {}
    for c in cells:
        groups.setdefault(round(abs(c["delta"]), 6), []).append(c)
    for at, group in groups.items():
        for i, c in enumerate(group):
            c["x"] = at + (i - (len(group) - 1) / 2) * E7_DODGE_HZ
    return cells


def e7_c2_pools(s58: Mapping[str, Any], c2: Mapping[str, Any]) -> tuple[list[Any], list[Any]]:
    """C2's two pools from the rows: baseline receives off the lock point (|δ| at least on_lock_hz, or no lock grid),
    those captured with a replica code Doppler and those in a jammed cell, read and not captured. Refused unless each
    pool's size is C2's n for it."""
    on = json_number(_e7(c2, "thresholds", "on_lock_hz"))
    base = [r for r in _e7(s58, "rows") if r["config"] == E7_BASELINE
            and (r["delta_hz"] is None or abs(json_number(r["delta_hz"])) >= on)]  # fmt: skip
    read = [r for r in base if r["truth"].get("computed") and "captured" in r["truth"]]
    drift = [
        r for r in read if r["truth"]["captured"] and r["truth"]["code"]["replica_code_doppler_chips_s"] is not None
    ]
    held = [r for r in read if r["jammed"] and not r["truth"]["captured"]]
    for name, pool in (("captured", drift), ("held", held)):
        if len(pool) != int(_e7(c2, name, "n")):
            raise SourceRefused(f"the rows give {len(pool)} receives in C2's {name} pool; s58's C2 counts "
                                f"{c2[name]['n']}")  # fmt: skip
    return drift, held


def _e7_spread(k: int) -> float:
    """The k-th point's place across a strip, within +-0.25, the same on every draw (golden-ratio steps)."""
    return ((k * 0.6180339887498949) % 1.0 - 0.5) * 0.5


def _e7_symlog(ax: Axes, axis: Literal["x", "y"], values: Sequence[float], lin: float, marks: Sequence[float], *,
               signed: bool, floor: float) -> None:  # fmt: skip
    """A symmetric log axis, linear within +-lin, reaching 1.6 times the largest |value| (floor at least); ticks at 0,
    the marks (a question's thresholds), +-lin and the decades from 10 lin; below 0 only when signed."""
    hi = 1.6 * max([abs(v) for v in values if math.isfinite(v)] + [floor / 1.6])
    lo = -hi if signed else -0.12 * lin
    at, k = {0.0, lin, *marks}, math.ceil(math.log10(10 * lin) - 1e-9)
    while 10.0**k <= hi:
        at.add(10.0**k)
        k += 1
    ticks = sorted(t for t in (at | {-t for t in at} if signed else at) if lo <= t <= hi)
    labels = [_minus(t, "g") for t in ticks]
    if axis == "x":
        ax.set_xscale("symlog", linthresh=lin, linscale=1.0)
        ax.set_xlim(lo, hi)
        ax.set_xticks(ticks, labels)
    else:
        ax.set_yscale("symlog", linthresh=lin, linscale=1.0)
        ax.set_ylim(lo, hi)
        ax.set_yticks(ticks, labels)
    ax.minorticks_off()


def _e7_title(ax: Axes, q: str, rec: Mapping[str, Any], readings: Sequence[str], width: int) -> None:
    """The panel's title, its question and s58's status, above the panel's readings (each wrapped to width)."""
    lines = [w for r in readings if r for w in _fill(r, width).split("\n")]
    ax.set_title(f"({E7_PANELS[q]}) {q}, {E7_QUESTIONS[q]}: {rec['status']}", loc="left", fontsize=10, color=INK,
                 pad=(len(lines) * 1.22 * 8 + 9) if lines else 6)  # fmt: skip
    _e7_readings(ax, lines, f"e7-readings/{q}")


def _e7_readings(ax: Axes, lines: Sequence[str], gid: str) -> None:
    if lines:
        ax.annotate("\n".join(lines), (0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8, color=INK2, gid=gid)  # fmt: skip


def _e7_blank(ax: Axes, panel: str) -> None:
    """A panel's axes, named, with no marks."""
    _style(ax)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(E7_AXES[panel][0], fontsize=9)
    ax.set_ylabel(E7_AXES[panel][1], fontsize=9)


def _e7_unassessed(ax: Axes, q: str, rec: Mapping[str, Any]) -> None:
    """A question s58 did not assess: its axes named, no marks, and its reason."""
    _e7_blank(ax, q)
    _e7_title(ax, q, rec, [], E7_NARROW)
    ax.text(0.5, 0.5, _fill(f"not assessed: {e7_reason(str(_e7(rec, 'reason')))}", 40), transform=ax.transAxes,
            ha="center", va="center", fontsize=9, color=INK2, gid=f"e7-unassessed/{q}")  # fmt: skip


def _e7_marker(ax: Axes, xs: Sequence[float], ys: Sequence[float], g: int, gid: str, *, size: float = 6.0,
               hollow: bool = False) -> None:  # fmt: skip
    colour, mk = E7_GHOST_STYLE[g]
    ax.plot(xs, ys, linestyle="none", marker=mk, markersize=size, markerfacecolor=SURFACE if hollow else colour,
            markeredgecolor=colour if hollow else SURFACE, markeredgewidth=1.4 if hollow else 1.0, gid=gid,
            zorder=3)  # fmt: skip


def _e7_c3(ax: Axes, s58: Mapping[str, Any], rec: Mapping[str, Any]) -> None:
    """(a) C3: per cell of the shift block, the captured fraction against |δ| (e7_c3_cells), the lock-point cells
    hollow; C3's bands as steps; the near band shaded; the slope, p and the near band's fraction with their rules.
    Refused unless the cells off the lock point add up to C3's n and its near band's counts."""
    if rec["status"] == "not assessed":
        _e7_unassessed(ax, "C3", rec)
        return
    th = rec["thresholds"]
    on, near_hz = json_number(th["on_lock_hz"]), json_number(th["c3_near_hz"])
    cells = e7_c3_cells(s58)
    read = [c for c in cells if math.isfinite(c["delta"]) and abs(c["delta"]) >= on]
    near = [c for c in read if abs(c["delta"]) <= near_hz]
    got = (sum(c["evaluated"] for c in read), sum(c["evaluated"] for c in near), sum(c["captured"] for c in near))
    want = (int(rec["n"]), int(rec["near"]["n"]), int(rec["near"]["captured"]))
    if got != want:
        raise SourceRefused(f"the shift block's cells give n, near n and near captured {got}; s58's C3 gives {want}")
    _style(ax)
    ax.axvspan(on, near_hz, color=GRID, linewidth=0, zorder=0, gid="e7-c3-near")
    ax.axvline(on, color=INK2, linewidth=0.8, zorder=1)
    for i, b in enumerate(rec["bands"]):
        if not b["n"]:
            continue
        lo, hi, y = json_number(b["lo_hz"]), json_number(b["hi_hz"]), json_number(b["fraction"])
        ax.plot([lo, hi], [y, y], color=INK2, linewidth=2, solid_capstyle="butt", zorder=2, gid=f"e7-c3-band/{i}")
        ax.annotate(f"{b['captured']} of {b['n']}", ((lo + hi) / 2, y), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5, color=INK2, gid=f"e7-c3-band-label/{i}",
                    path_effects=[withStroke(linewidth=2.5, foreground=SURFACE)])  # fmt: skip
    for c in cells:
        if math.isfinite(c["fraction"]):
            _e7_marker(ax, [c["x"]], [c["fraction"]], c["ghost"], f"e7-c3-cell/{c['family']}/{c['ghost']}",
                       hollow=not abs(c["delta"]) >= on)  # fmt: skip
    ax.set_xlim(-6, max(255.0, max((c["x"] for c in cells), default=0.0) + 8))
    ax.set_ylim(-0.06, 1.16)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(E7_AXES["C3"][0], fontsize=9)
    ax.set_ylabel(E7_AXES["C3"][1], fontsize=9)
    slope = json_number(rec["slope"])
    slope_text = (f"{'−' if slope < 0 else '+'}∞ per Hz (|δ| separates the outcomes)" if math.isinf(slope)
                  else f"{_minus(slope, '.3g')} per Hz")  # fmt: skip
    ex, nb = rec["excluded"], rec["near"]
    _e7_title(ax, "C3", rec, [
        f"Logistic slope of captured on |δ|: {slope_text}; one-sided permutation p = {p_text(json_number(rec['p']))} "
        f"(rule: p < {json_number(th['c3_alpha']):g}; {rec['permutations']} permutations).",
        f"{on:g} to {near_hz:g} Hz: {_e7_share(nb['captured'], nb['n'], nb['fraction'])} captured (rule: at least "
        f"{json_number(th['c3_near_min']):g}). n = {rec['n']} receives in {rec['units']} units; set aside: "
        f"{ex['on_lock_point']} on the lock point (|δ| < {on:g} Hz), {ex['no_truth']} without truth.",
    ], E7_WIDE)  # fmt: skip


def _e7_c1(ax: Axes, rec: Mapping[str, Any], ghosts: Mapping[int, tuple[int, float]]) -> None:
    """(b) C1: each receive C1 read, its carrier's end offset from its own shifted lock point, one strip per ghost, the
    +-c1_tol_hz band shaded; the share and n with their rules."""
    if rec["status"] == "not assessed":
        _e7_unassessed(ax, "C1", rec)
        return
    rows = {g: len(ghosts) - 1 - g for g in ghosts}
    th = rec["thresholds"]
    tol = json_number(th["c1_tol_hz"])
    recs = _e7(rec, "receives")
    if len(recs) != int(rec["n"]):
        raise SourceRefused(f"s58's C1 lists {len(recs)} receives for its n = {rec['n']}")
    xs = [json_number(r["end_lock_offset_hz"]) for r in recs]
    _style(ax)
    ax.grid(False, axis="y")
    _e7_symlog(ax, "x", xs, 2 * tol, (tol,), signed=True, floor=10.0)
    ax.axvspan(-tol, tol, color=GRID, linewidth=0, zorder=0, gid="e7-c1-band")
    for g in ghosts:
        mine = [
            (x, k) for k, (r, x) in enumerate(zip(recs, xs, strict=True)) if int(r["ghost"]) == g and math.isfinite(x)
        ]
        _e7_marker(ax, [x for x, _ in mine], [rows[g] + _e7_spread(k) for _, k in mine], g, f"e7-c1-points/g{g}",
                   size=5.5)  # fmt: skip
    ax.set_yticks([rows[g] for g in ghosts], [f"ghost {g}\n(PRN {prn})" for g, (prn, _) in ghosts.items()])
    ax.tick_params(axis="y", length=0, labelsize=8.5, labelcolor=INK)
    ax.set_ylim(-0.6, len(ghosts) - 0.4)
    ax.set_xlabel(E7_AXES["C1"][0], fontsize=9)
    ax.set_ylabel(E7_AXES["C1"][1], fontsize=9)
    none = sum(not math.isfinite(x) for x in xs)
    ex = rec["excluded"]
    _e7_title(ax, "C1", rec, [
        f"Within ±{tol:g} Hz: {_e7_share(rec['within'], rec['n'], rec['share'])} (rule: at least "
        f"{json_number(th['c1_min_share']):g}, with {th['c1_min_n']} receives or more)"
        + (f"; {none} without an end offset." if none else "."),
        f"Set aside: {ex['on_lock_point']} on the lock point, {ex['no_grid']} without a lock grid.",
    ], E7_NARROW)  # fmt: skip


def _e7_c2(left: Axes, right: Axes, s58: Mapping[str, Any], rec: Mapping[str, Any]) -> None:
    """(c) C2: left, the captured pool: each receive's replica code Doppler against its |code error| at the end, the
    passing region shaded; right, the jammed, not captured pool: each receive's largest |code error| after onset by
    block, at most c2_max_held_chips shaded; both shares with their rule (e7_c2_pools)."""
    if rec["status"] == "not assessed":
        _e7_unassessed(left, "C2", rec)
        _e7_blank(right, "C2b")
        right.text(0.5, 0.5, "not assessed: its reason is at left", transform=right.transAxes, ha="center",
                   va="center", fontsize=9, color=INK2, gid="e7-unassessed/C2b")  # fmt: skip
        return
    th = rec["thresholds"]
    tol, end_min = json_number(th["c2_code_doppler_tol"]), json_number(th["c2_min_end_chips"])
    held_max, share_min = json_number(th["c2_max_held_chips"]), json_number(th["c2_min_share"])
    drift, held = e7_c2_pools(s58, rec)
    code = [r["truth"]["code"] for r in drift]
    xs = [json_number(c["replica_code_doppler_chips_s"]) for c in code]
    ys = [json_number(c["abs_end_chips"]) for c in code]
    _style(left)
    _e7_symlog(left, "x", xs, tol, (), signed=True, floor=1.0)
    _e7_symlog(left, "y", ys, 1.0, (end_min,), signed=False, floor=10.0)
    left.fill_between([-tol, tol], end_min, left.get_ylim()[1], color=GRID, linewidth=0, zorder=0, gid="e7-c2a-pass")
    for g in sorted({int(r["ghost"]) for r in drift}):
        mine = [k for k, r in enumerate(drift) if int(r["ghost"]) == g]
        _e7_marker(left, [xs[k] for k in mine], [ys[k] for k in mine], g, f"e7-c2a-points/g{g}", size=5.5)
    left.set_xlabel(E7_AXES["C2"][0], fontsize=9)
    left.set_ylabel(E7_AXES["C2"][1], fontsize=9)
    a, b = rec["captured"], rec["held"]
    _e7_title(left, "C2", rec, [
        f"First share, captured: {_e7_share(a['passing'], a['n'], a['share'])} within ±{tol:g} chips/s of zero code "
        f"Doppler and more than {end_min:g} chips off at the end (rule: at least {share_min:g}); {a['no_drift']} "
        f"without a drift set aside.",
    ], E7_NARROW)  # fmt: skip
    blocks = [x for x in E7_BLOCKS if any(r["block"] == x for r in held)]
    blocks += sorted({str(r["block"]) for r in held} - set(blocks))
    maxes = [json_number(r["truth"]["code"]["max_abs_after_onset_chips"]) for r in held]
    _style(right)
    right.grid(False, axis="x")
    _e7_symlog(right, "y", maxes, held_max, (), signed=False, floor=10.0)
    right.axhspan(right.get_ylim()[0], held_max, color=GRID, linewidth=0, zorder=0, gid="e7-c2b-pass")
    for g in sorted({int(r["ghost"]) for r in held}):
        mine = [k for k, r in enumerate(held) if int(r["ghost"]) == g and math.isfinite(maxes[k])]
        _e7_marker(right, [blocks.index(held[k]["block"]) + _e7_spread(k) for k in mine], [maxes[k] for k in mine], g,
                   f"e7-c2b-points/g{g}", size=5.5)  # fmt: skip
    right.set_xticks(range(len(blocks)), blocks)
    right.set_xlim(-0.6, len(blocks) - 0.4)
    right.set_xlabel(E7_AXES["C2b"][0], fontsize=9)
    right.set_ylabel(E7_AXES["C2b"][1], fontsize=9)
    none = sum(not math.isfinite(m) for m in maxes)
    _e7_readings(right, [w for line in [
        f"Second share, jammed and not captured: {_e7_share(b['passing'], b['n'], b['share'])} within {held_max:g} "
        f"chip after onset (rule: at least {share_min:g}); {b['no_truth']} without truth"
        + (f", {none} without a record after onset" if none else "") + "; "
        f"{rec['excluded']['on_lock_point']} on the lock point set aside from both shares.",
    ] for w in _fill(line, E7_NARROW).split("\n")], "e7-readings/C2b")  # fmt: skip


def _e7_c4(ax: Axes, s58: Mapping[str, Any], rec: Mapping[str, Any]) -> None:
    """(d) C4: the geometry family's captured fraction and its one-sided Clopper-Pearson upper bound, the region at most
    c4_max shaded; the family named by its sweep."""
    if rec["status"] == "not assessed":
        _e7_unassessed(ax, "C4", rec)
        return
    th = rec["thresholds"]
    conf, top = json_number(th["c4_conf"]), json_number(th["c4_max"])
    frac, upper = json_number(rec["fraction"]), json_number(rec["upper"])
    _style(ax)
    ax.grid(False, axis="y")
    ax.axvspan(0, top, color=GRID, linewidth=0, zorder=0, gid="e7-c4-pass")
    ax.plot([0, upper], [0, 0], color=INK2, linewidth=6, solid_capstyle="butt", zorder=2, gid="e7-c4-upper")
    ax.plot([frac], [0], linestyle="none", marker="o", markersize=9, color=INK, markeredgecolor=SURFACE,
            markeredgewidth=1.5, zorder=3, gid="e7-c4-fraction")  # fmt: skip
    ax.annotate(f"{conf * 100:g} % upper bound {upper:.3f}", (upper, 0), xytext=(0, 10), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, color=INK, gid="e7-c4-upper-label")  # fmt: skip
    ax.annotate(f"{rec['captured']} of {rec['n']} captured", (frac, 0), xytext=(0, -12), textcoords="offset points",
                ha="center", va="top", fontsize=8.5, color=INK, gid="e7-c4-fraction-label")  # fmt: skip
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks(sorted({0.0, top, 0.4, 0.6, 0.8, 1.0}), [f"{t:g}" for t in sorted({0.0, top, 0.4, 0.6, 0.8, 1.0})])
    ax.set_ylim(-1, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(E7_AXES["C4"][0], fontsize=9)
    sweeps = [f"the {_minus(json_number(_e7(s58, 'lock_points', f, 'span_hz')) / 1e6, 'g')} MHz sweep at "
              f"{_minus(json_number(_e7(s58, 'lock_points', f, 'period_s')) * 1e3, 'g')} ms"
              + ("" if v.get("grid_hz") is not None else ", which has no lock grid")
              for f, v in rec["families"].items()]  # fmt: skip
    _e7_title(ax, "C4", rec, [
        f"Captured: {_e7_share(rec['captured'], rec['n'], rec['fraction'])}; one-sided {conf * 100:g} % "
        f"Clopper–Pearson upper bound {upper:.3f} (rule: at most {top:g}, with {th['c4_min_n']} receives or more).",
        f"The geometry family: {_e7_and(sweeps)}." if sweeps else "",
    ], E7_NARROW)  # fmt: skip


def draw_e7(s58: Mapping[str, Any]) -> Figure:
    """f10-20: E7's deciding questions at the baseline, each panel titled with its question and s58's status, from
    s58's JSON alone: (a) C3, (b) C1, (c) C2's two shares, (d) C4; a question not assessed draws its axes and its
    reason. The head gives the outcome and E7's labels; the foot the capture rule, δ, and how the points are laid
    out."""
    base = _e7(s58, "definitions", "configurations", "baseline")
    if base != E7_BASELINE:
        raise SourceRefused(f"s58's baseline is {base}, not {E7_BASELINE}")
    recs = {q: e7_question(s58, q) for q in E7_QUESTIONS}
    ghosts = e7_ghosts(s58)
    fig = plt.figure(figsize=(11, 10.2), facecolor=SURFACE)
    spec = fig.add_gridspec(2, 6)
    axes = {"C3": fig.add_subplot(spec[0, 0:4]), "C1": fig.add_subplot(spec[0, 4:6]),
            "C2": fig.add_subplot(spec[1, 0:2]), "C2b": fig.add_subplot(spec[1, 2:4]),
            "C4": fig.add_subplot(spec[1, 4:6])}  # fmt: skip
    for name, ax in axes.items():
        ax.set_gid(f"e7-panel/{name}")
    _e7_c3(axes["C3"], s58, recs["C3"])
    _e7_c1(axes["C1"], recs["C1"], ghosts)
    _e7_c2(axes["C2"], axes["C2b"], s58, recs["C2"])
    _e7_c4(axes["C4"], s58, recs["C4"])
    out = _e7(s58, "outcome")
    reading = [f"E7's outcome: {out['outcome']}"]
    if out["failed"]:
        reading.append(f"{_e7_and(out['failed'])} {'does' if len(out['failed']) == 1 else 'do'} not hold")
    if out["not_assessed"]:
        reading.append(f"{_e7_and(out['not_assessed'])} not assessed")
    top = _head(fig, (
        (f"E7, its four deciding questions at the baseline ({e3_configuration(E7_BASELINE)}). "
         + "; ".join(reading) + ".", 10.5, INK, "e7-head"),
        (_cap("; ".join(public(str(x)) for x in _e7(s58, "labels"))) + ".", 8.5, INK2, "e7-labels"),
    ))  # fmt: skip
    on = json_number(_e7(recs["C1"], "thresholds", "on_lock_hz"))
    handles = [Line2D([], [], color=E7_GHOST_STYLE[g][0], marker=E7_GHOST_STYLE[g][1], markersize=6.5,
                      markeredgecolor=SURFACE, linestyle="none",
                      label=f"ghost {g} (PRN {prn}, survey Doppler {_minus(dop, 'g')} Hz)")
               for g, (prn, dop) in ghosts.items()]  # fmt: skip
    handles += [
        Line2D([], [], color=INK2, marker="o", markersize=6.5, markerfacecolor=SURFACE, markeredgewidth=1.4,
               linestyle="none", label=f"(a) a cell on the lock point, |δ| < {on:g} Hz: set aside"),
        Line2D([], [], color=INK2, linewidth=2, label="(a) captured fraction per |δ| band"),
        Line2D([], [], color=GRID, linewidth=8, label="shaded: (a) the near band; (b) to (d) what passes"),
    ]  # fmt: skip
    top = _legend(fig, handles, 3, top)
    cap = _e7(s58, "definitions", "capture")
    c3 = recs["C3"]
    bottom = _foot(fig, [
        f"A receive is one ghost's channel in one twin at the baseline. Captured: the final receiver-minus-ghost "
        f"frequency (the median of the last {cap['final_windows']} windows of {json_number(cap['window_s']):g} s) "
        f"settled, those windows within {json_number(cap['tol_hz']):g} Hz of it, and more than "
        f"{json_number(cap['min_offset_hz']):g} Hz from 0. δ: the ghost's survey Doppler minus its nearest "
        f"{json_number(_e7(s58, 'definitions', 'lock_points_t_s')) * 1e3:g} ms lock point of the jammer's shifted "
        f"comb; a receive with |δ| < {on:g} Hz cannot show capture in its carrier and is set aside from C1 to C3. The "
        f"replica's code Doppler is the ghost's code Doppler minus the code error's drift from "
        f"{json_number(cap['captured_from_s_after_capture']):g} s after capture to the end, over "
        f"{json_number(cap['drift_min_s']):g} s at least.",
        f"(a) One point per shift and ghost, its captured fraction over the receives with truth; points at the same |δ| "
        f"are drawn side by side, {E7_DODGE_HZ:g} Hz apart. C3's p permutes the shift values across the shift block's "
        f"units, each unit's two ghosts together" + (f", from seed {c3['seed']}" if c3.get("seed") is not None else "")
        + ". (b) and (c): points are spread across their strip for legibility only.",
        "Outcome: " + public(str(out["rule"])).replace(" iff ", " if ") + ".",
    ])  # fmt: skip
    fig.tight_layout(rect=(0, bottom, 1, top), h_pad=1.5, w_pad=1.2)
    return fig


def e7_figures() -> list[Path]:
    return [save(draw_e7(e7_sources()["s58"]), OUT / E7_FIGURE)]


E4CAL_FIGURES = ("f10-9_g4_upper_ends.png", "f10-10_phi_ratio.png", "f10-11_k_check.png",
                 "f10-12_e5cal_window_auc.png")  # fmt: skip


def e4cal_figures() -> list[Path]:
    src = e4cal_sources()
    drawn = (draw_e4cal_g4(src["s40"]), draw_e4cal_phi(src["s43"]), draw_e4cal_k(src["s43"]),
             draw_e4cal_e5(src["s41"]))  # fmt: skip
    return [save(fig, OUT / name) for fig, name in zip(drawn, E4CAL_FIGURES, strict=True)]


def p2c_figures(root: Path) -> list[Path]:
    src = p2c_sources(root)
    return [
        fig_p2c_yardstick(src["run3"], src["run2"], src["s33"], src["s34"]),
        fig_p2c_ghost_excess(src["run3"]),
        fig_p2c_true_analog(src["s33"]),
    ]


def g3_figures(root: Path) -> list[Path]:
    src = g3_sources(root)
    return [
        fig_g3_paired(src["summary"]),
        fig_g3_yardstick(src["summary"], src["s29"]),
        fig_g3_b1(src["summary"], src["plan"], src["s29"]),
        fig_g3_identified_h(src["loops"]),
        fig_g3_k(src["e2k"], src["s30"]),
    ]


def main() -> None:
    if sys.argv[1:] == ["g3"]:
        for path in g3_figures(results_root()):
            print(f"figure at {path}")
        return
    if sys.argv[1:] == ["p2c"]:
        for path in p2c_figures(results_root()):
            print(f"figure at {path}")
        return
    if sys.argv[1:] == ["e4cal"]:
        for path in e4cal_figures():
            print(f"figure at {path}")
        return
    if sys.argv[1:] == ["e3"]:
        for path in e3_figures():
            print(f"figure at {path}")
        return
    if sys.argv[1:] == ["e3-capture"]:
        for path in e3_capture_figures():
            print(f"figure at {path}")
        return
    if sys.argv[1:] == ["e7"]:
        for path in e7_figures():
            print(f"figure at {path}")
        return
    if sys.argv[1:] == ["e3-t2"]:
        print(e3_t2(e3_sources()["s50"]))
        return
    if sys.argv[1:] == ["setb"]:
        for path in setb_figures():
            print(f"figure at {path}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fig_resonance()
    fig_identifiable()
    fig_beat()
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
