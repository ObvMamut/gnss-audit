# The preprint (unsubmitted draft)

This draft was not posted to arXiv. It is published here with the code and records it describes.

*Is C/N₀-Based Carrier-Phase Uncertainty Calibrated Under Interference? Twin-Run Truth, a Two-Filter Mismatch Law
and a Pre-Registered Test of GNSS-SDR*: two-column IEEE (`IEEEtran`, journal mode), at most 20 pages including the
appendices and references.

## Build

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The PDF is `build/main.pdf`, and `build/` is git-ignored. You need a TeX Live with `IEEEtran`, `siunitx`, `cleveref`,
`microtype` and `latexmk`. The figures come unchanged from `../figures/` (`\graphicspath` in `main.tex`). They are the
committed PNGs that `make figures` draws. Nothing here redraws them.

## Layout

| File | Contents |
|---|---|
| `main.tex` | Preamble, macros (`\CNo`, `\labelA`, `\labelB`, ...), title, section order |
| `sections/*.tex` | One file per section, plus `appendix-record.tex` and `appendix-p6.tex` |
| `references.bib` | The bibliography. Each entry records how it was checked |

## Where the numbers come from

Every number in the text has a LaTeX comment beside it:

```
% src: <file> : <key path> = <value>
```

It names the committed record (`review/results/`, `run-summaries/`, `registry/`, `experiments/`) and the key that holds
the number. `computed:` marks a value derived from the named keys. The comments are in the source, not in the PDF.

Visible text carries no internal ids (study ids, decision ids, run ids). Those appear only in Appendix A and in the
comments.

## Posting to arXiv

arXiv compiles a flat bundle, so `../figures/` will not exist there. Before uploading:

1. Copy the nine figures `main.tex` uses into the bundle:
   - `f14-1_doppler_resonance.png`, `f14-3_mismatch_vs_beat.png`;
   - `f10-6_run3_yardstick.png`, `f10-9_g4_upper_ends.png`;
   - `f10-13_setb_h1b_coverage.png`, `f10-14_setb_h3_2_log_score.png`;
   - `f10-17_e3_ridge_maps.png`, `f10-18_e3_interventions.png`, `f10-20_e7_capture_questions.png`.
2. Set `\graphicspath{{./}}` in the bundle's copy of `main.tex`.
3. Include `build/main.bbl`.

Posting is the author's step.

## Still to fill in

These are marked `[Owner: ...]` or `[Owner.]` in the source:

- affiliation and contact (`main.tex`);
- funding and competing interests (`sections/conclusion.tex`).
