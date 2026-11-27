# gnss-audit

GNSS receivers report carrier-phase uncertainties, and many processing chains derive them from C/N₀ instead. This
project asks two questions:

1. Are those uncertainties still calibrated under radio-frequency interference?
2. Can a receiver's in-phase correlator arm (the one the PLL does not close on) give an uncertainty that stays
   calibrated?

The truth comes from two sources:
- twin runs of a patched GNSS-SDR v0.0.22 on public jamming recordings, one without injected interference and one
  with it;
- synthetic "ghost" satellites whose phase is known exactly.

## Status

**This is a finished study, and most of its results are negative.**
- The gate on the injector's front-end model failed twice. That model is what the truth rests on, so every
  truth-based result is *conditional and exploratory*.
- The scope is one receiver, GPS L1 C/A, and one measurement campaign.
- A preprint draft is in [`paper/`](paper/). It was not posted to arXiv.

This repository holds the code, the experiment specifications, the summaries of the finished runs, every study result
and every figure. They are published as a record of the work.

## Results

The theory held up. A two-filter law (P6) explains how C/N₀ can stay flat while the phase error grows: the despread
interference falls inside the loop bandwidth but varies too slowly for the C/N₀ estimator to count it as noise. P6
matched closed-loop simulation within 0.033 in log₁₀ over 56 cells.

The pre-registered tests on a held-out recording mostly did not support the method:

| Hypothesis | Outcome | Record (`review/results/`) |
|---|---|---|
| H1b: C/N₀ models are calibrated in noise but not under structured interference | **inconclusive**: in the classes the test covered, two C/N₀ baselines were near nominal coverage. Outside the test, CW and slow interference cut their 95 % coverage to 0.68–0.78 | `s45_setb_score.json` |
| H3: the in-phase witness is calibrated and beats the C/N₀ baselines | **falsified**, by a small margin and under a post-freeze amendment | `s45_setb_score.json` |
| H4: the circularity diagnostic Λ detects non-circular disturbances | **inconclusive** | `s45_setb_score.json` |
| H5a: witness-weighted TDCP-RAIM beats C/N₀ comparators | **falsified**, but only because the receiver's own variance, one of the comparators, raised no false alarms | `s45_setb_score.json` |
| H2: the mechanism of the mismatch (experiment E3) | **supported**: under a 1 MHz swept CW the mismatch reached 10⁸–10¹⁰, while noise stayed calibrated | `s50_e3.json`, `s53_holm_rerun.json` |
| E7: E3's ridge is carrier capture | **refuted** | `s58_e7.json` |

After Holm's correction over all seven hypotheses of the held-out test, every p is 1.

![Held-out test, H1b: the C/N₀ baselines' 95 % coverage per interference class](figures/f10-13_setb_h1b_coverage.png)

The 23 figures are in [`figures/`](figures/). Each study's numbers are in its JSON under
[`review/results/`](review/results/).

## What's here

| Path | Contents |
|---|---|
| `src/gnssaudit/` | The Python package. It has these parts: the interference injector, the GNSS-SDR configuration and runner, the simulators, the twin/ghost/oracle truth, the uncertainty models and the scoring. It also provides the `gnssaudit` command |
| `experiments/` | One YAML specification per experiment run. The run id is a hash of the specification |
| `review/` | The numbered studies (`sNN_*.py`), their results in `review/results/`, and `figures.py` |
| `figures/` | Every figure, drawn by `review/figures.py` from the committed results |
| `run-summaries/` | The small pinned files from the finished runs |
| `registry/` | Dataset URLs, licences and checksums, the admitted clean intervals, and the pre-registration and analysis records |
| `containers/` | The Dockerfile and the three patches for the GNSS-SDR image |
| `configs/gnss-sdr/` | The receiver configuration templates |
| `tests/` | Unit, property, known-answer and integration tests |
| `paper/` | The unsubmitted preprint draft (LaTeX). Every number in it cites the record it comes from |

The `CLAUDE.md` files hold the detailed working notes: the glossary, the gates, the run pipeline, and which study
feeds which figure. Start with [`CLAUDE.md`](CLAUDE.md), then [`src/CLAUDE.md`](src/CLAUDE.md) and
[`review/CLAUDE.md`](review/CLAUDE.md).

## Running it

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.14 and the locked dependencies.

```sh
uv sync
make check          # ruff, pyright and the fast tests
make figures        # redraw every figure from the committed results; git status stays clean
```

The full test suite (`make check-full`) needs three more things:
- Docker, with the patched GNSS-SDR image. Build it with `make image-patched`, which needs network access and about
  8 GB of disk.
- The recordings, in `$GNSSAUDIT_DATA`. `uv run gnssaudit stream-prefix` fetches the first seconds of a recording.
- The run directories, in `$GNSSAUDIT_RESULTS`.

Data and container tests skip when their inputs are missing.

**What this release cannot do.** It has no development history and no design notes, so some checks refuse by design:
- The pinned scorers refuse to re-score: s45 (held-out test), s50 (E3) and s58 (E7). Their analysis records pin files
  from commits that are not here. The set-B scorer files themselves are in
  [`registry/setb-scorer-511bcb9/`](registry/setb-scorer-511bcb9/), so that pin can still be checked.
- The committed specifications in `experiments/` record runs that are already finished. Re-running one either collides
  with its run id or refuses as a confirmatory run. To run an experiment, write a new specification.
- Everything in `review/results/`, `run-summaries/`, `figures/`, `experiments/` and `registry/` is a record and is
  pinned by hash. Don't regenerate it in place.

## Data

No recordings are included. The runs used two public datasets from the Finnish Geospatial Research Institute (FGI),
both under CC-BY-4.0:
- FGI Jammer Test 2023 Repository: <https://doi.org/10.23729/fd-06d27736-45cb-3ca2-aff8-725d42c6caeb>
- FGI GNSS Spoofing Dataset Repository (FGI-SpoofRepo): <https://doi.org/10.23729/7a648509-2ca8-4a7d-8223-0b429182f857>

`registry/datasets.yaml` lists the exact files, their published checksums, and the SHA-256 of each prefix that was
kept.

## Licence

- The code is under the MIT licence ([`LICENSE`](LICENSE)).
- `containers/` holds the Dockerfile and the patches to GNSS-SDR. It is under GPL-3.0, like GNSS-SDR
  ([`containers/LICENSE`](containers/LICENSE)).
- The datasets keep their own licences.

## Citation

If you use the code or the results, please cite the software as described in [`CITATION.cff`](CITATION.cff). GitHub
shows it under "Cite this repository".

## Acknowledgements

This project was made with the help of Claude, Anthropic's AI model, used through Claude Code. Claude helped write the
code, the tests and the analysis studies, and draft the documentation and the paper. The `CLAUDE.md` files are the
working notes it read. Julian Woroszylski directed the work and is responsible for it.

The study was also a proof of concept. It tested how much an AI model can help with software development and research,
and how fast the work can go with that help. The timestamps of the committed study results run from 9 October 2026,
the first study, to 15 November 2026, the last scored experiment: about five weeks. Speed is not evidence that the
results are right. They rest on the records and the tests in this repository.

Thanks also to the Finnish Geospatial Research Institute for the public jamming and spoofing recordings, and to the
GNSS-SDR developers for the receiver.
