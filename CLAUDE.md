# gnss-audit

**The question.** Are the carrier-phase uncertainties GNSS receivers report, and the C/N₀-based ones, still calibrated
under radio-frequency interference? Can a receiver's in-phase correlator arm, the one the PLL does not close on, give
one that is?

**The truth.** It comes from twin runs of a patched GNSS-SDR v0.0.22 on public jamming recordings, with and without
injected interference, and from synthetic ghost satellites whose phase is known exactly.

More notes load when you work below them:
- `src/CLAUDE.md`: the package and the run pipeline.
- `review/CLAUDE.md`: the studies, their results, the figures and their pins.

## Where the research stands

G3, the gate on the injector's front-end model and the truth it supports, failed twice: after E2 run 2 with E2K,
and after E2 run 3. So every truth-based result carries the label
"conditional, exploratory; front-end premise unresolved" (`registry/preregistration.yaml`, key `label`). E3 and E7 add
"design committed locally; no third-party timestamp".

| Test | Record (`review/results/`) | Outcome |
|---|---|---|
| H1b: C/N₀ models calibrated in noise, not under structured interference | `s45_setb_score.json` | inconclusive |
| H3: the in-phase witness is calibrated and better than the baselines | `s45_setb_score.json` | falsified |
| H4: Λ detects non-circular disturbances | `s45_setb_score.json` | inconclusive |
| H5a: IW-based TDCP-RAIM against C/N₀ comparators | `s45_setb_score.json` | falsified |
| H2: the mismatch's mechanism (E3) | `s50_e3.json`, `s53_holm_rerun.json` | supported. The Holm re-run sits beside set B's record and never replaces it |
| E7: E3's "capture" reading of the ridge | `s58_e7.json` | refuted (C2 does not hold) |

- In set B's own record, Holm over seven hypotheses gives p_holm = 1 for every one.
- H1a, H1a′ and H2 are "not tested" in that record.

## Commands

```sh
uv sync                # Python 3.14 and the locked dependencies
make check             # ruff, pyright and the fast tests
make figures           # redraw every figure from the committed results
make review            # re-run the studies nothing pins: s01 to s16, s27, s28 (rewrites their JSONs; see Rules)
make check-full        # every test: needs Docker, the patched GNSS-SDR image and the recordings
make image-patched     # build the patched image (network, about 8 GB of Docker space; MAKE_JOBS=n limits the compile)
uv run gnssaudit run <new-spec>.yaml [--resume]            # one experiment run; never a committed spec (see below)
uv run gnssaudit stream-prefix <dataset> <file> --seconds S --bytes-per-second B   # fetch a recording's first seconds
```

**`make figures`**
- It runs `review/figures.py` with `python -I`.
  - No subcommand: draws f14-*.
  - `g3` and `p2c`: run with `GNSSAUDIT_RESULTS=run-summaries`.
  - Then `e4cal`, `setb`, `e3`, `e3-capture` and `e7`.
- Every draw except f14-* is checked by run id and SHA-256 first (`review/CLAUDE.md`).
- `review/run_all.py`'s usage line sets `OPENBLAS_NUM_THREADS=1`; `make review` does not.

**Environment**
- `GNSSAUDIT_DATA` holds the recordings. `GNSSAUDIT_RESULTS` holds the run directories. Defaults are in `src/gnssaudit/paths.py`.
- Optional:
  - `GNSSAUDIT_POCKETSDR_HARNESS`: the Pocket SDR harness, for E7's second receiver;
  - `GNSSAUDIT_CRX2RNX`: a `crx2rnx` binary for one byte-for-byte test;
  - `GNSSAUDIT_{E3,E4}_SMOKE_RECORD` and `GNSSAUDIT_GHOST_PHASE_RECORD`: integration tests.

**Disk**
- Runs write injected streams to `/dev/shm`.
- Runs and fetches keep 40 GB free on their file system (`gnssaudit.io.fairdata.require_free`, `RESERVE_BYTES`).
- The tests leave several GB of temporary files. Point pytest at a disk with room, using a folder used for nothing else, since pytest empties it: `PYTEST_ADDOPTS="--basetemp=..."`.

**`gnssaudit run` exit codes**

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | a runner refused, as an uncaught exception, after the run directory and `started.json` were written |
| 2 | confirmatory run on a dirty tree (the flag or the spec's `confirmatory` key) |
| 3 | the run directory exists (with `--resume`: only once `manifest.json` exists); results are write-once |
| 4 | resume refused |
| 5 | the spec's `receiver_patch` is not `sdr.images.PATCH_ID` |

**Test markers.** `make check` deselects all four:
- `slow`: Monte Carlo;
- `container`: Docker, and the image whose id is `sdr.images.PATCHED`;
- `data`: recordings under `$GNSSAUDIT_DATA`, or runs under `$GNSSAUDIT_RESULTS`;
- `pocketsdr`: the harness.

Data and container tests mostly skip, rather than fail, when their inputs are missing.

## Layout

| Path | Contents |
|---|---|
| `src/gnssaudit/` | The package. Top-level modules: `paths`, `provenance` (run ids, manifests), `registry`, `gates`, `screen` (admission of clean intervals), `geometry`, `signals`. Subpackages: `io` readers, `inject` the interference injector, `sdr` GNSS-SDR configuration and running, `sim` simulators, `truth` twin, ghost and oracle truth, `uq` the uncertainty models, `eval` scores, `experiments` the experiment drivers, `cli` the `gnssaudit` command. Map: `src/CLAUDE.md` |
| `experiments/` | One YAML specification per experiment run; the run id hashes it |
| `review/` | The numbered studies (`sNN_*.py`), their helpers (`_e3_*`, `_e4_*`, `_e7_run`, `_setb_*`), `run_all.py`, their results in `review/results/`, and `figures.py`. Map: `review/CLAUDE.md` |
| `figures/` | Every figure, drawn by `review/figures.py` |
| `run-summaries/` | The small pinned files of finished runs: see the experiments table |
| `registry/datasets.yaml` | Dataset URLs, DOIs, licences, published checksums, the kept prefixes' SHA-256 and local paths |
| `registry/intervals.yaml` | The admitted clean intervals: segment A, segment B, the L5 segment, the UGE intervals |
| `registry/preregistration.yaml`, `d20.yaml` | The frozen pre-registration record of 10 Nov 2026 (its pins, the IW defaults, the label) and the freeze record |
| `registry/heldout-manifest.yaml` | Set B's recording, seeds and draws; its bytes are pinned by `experiments/e4.py` `MANIFEST_SHA256` |
| `registry/setb-analysis.yaml`, `setb-external.yaml` | Set B scorer's analysis commit and its 120 pinned files; H2's result for the dated Holm re-run |
| `registry/e3-analysis.yaml`, `e7-analysis.yaml` | The analysis commits and per-file SHA-256 of E3's and E7's scorers |
| `registry/setb-scorer-511bcb9/` | The 120 pinned scorer files themselves (`git archive`) and their list: the stand-in for the unpublished history |
| `registry/*.sha256` | Checksums of the fetched broadcast ephemerides and RGP files |
| `containers/` | The patched GNSS-SDR image: Dockerfile and three patches (float64 accumulated phase; a dump every loop update; the L5 XB period) |
| `configs/gnss-sdr/` | Receiver templates `1C` (GPS L1 C/A), `L5`, `1B` (Galileo E1, unused by any spec). The `*.loop.json` files are copies of E0b's loop files, and no code reads them |
| `tests/` | `unit/`, `property/`, `known_answer/`, `integration/`, and `helpers.py` |

## Glossary

- **Twin.** One recorded interval received twice: the *clean twin* (injector at zero gain) and the *jammed twin*
  (interference added). Their phase difference is the interference error (Route B, `truth.twin`).
- **Ghost.** A synthetic C/A satellite added to the recording with exactly known phase. *Ghost truth* is its tracked
  phase minus the known phase: the total error (`truth.ghost`). The stock dump stores the accumulated phase as float32,
  too coarse for that, so ghost truth refuses it; patch 0001 writes float64.
- **Oracle.** Moments over K jammed twins that differ only in the interference draw (`truth.oracle`). *Conditional*
  fixes the jammer's timing; *marginal* draws it too. The *K rule* chooses K.
- **Routes.**
  - A: simulation (`sim`).
  - B: twin difference.
  - C: double-difference arcs (`truth.arcs`).
  - D: time-differenced carrier phase at a known position (`truth.route_d`), on real receiver data.
- **Front-end modes.**
  - A: add in float, then scale to int16.
  - B: reconstruct each sample's analog value, add, AGC, then requantise to the recording's own alphabet.
- **J/N₀.** Jammer power over noise density, in dB-Hz.
  - *J_max*: the highest level at which the front-end rule accepts mode B.
  - *J_max_TA*: the same against a true-analog front end (s29).
- **Segment A / B.** The admitted clean windows of FGI Jammer Test 2023 recordings JT23_4.1.5 (120 s) and JT23_16.1.1 (119 s).
- **Set A / B.** The configuration set of the calibration split (segment A) and of the held-out test (segment B, which adds pulsed classes).
- **r.** The mismatch ratio: the true phase variance over the variance the reported C/N₀ implies.
  - *P6*: the two-filter law that predicts r from the despread interference spectrum.
  - *P6′*: P6 with data bits and secondary codes.
- **Uncertainty models** (`uq.baselines`):
  - IW: the in-phase witness, the windowed error-variance estimator of `uq.iw`. Frozen configuration `W2-gate5-fG4-off-off`.
  - Λ: the circularity diagnostic (`uq.circularity`).
  - V_d: the discriminator-only estimator, compared in s44.
  - B0: elevation.
  - B1: σ² = `C_i·10^(−C/N₀/10)` (m²). `C_i` is fitted on clean-twin errors: set A's in E4-cal, set B's own in s45.
  - B2: GNSS-SDR's SNR penalty.
  - B3: thermal PLL jitter; B3c is B3 on the bias-corrected C/N₀.
  - B4: u-blox cpStdev.
  - B5: windowed discriminator variance.
  - B6: residual-adaptive, after Mehra.
- **Gates** (`gnssaudit.gates`). A failed gate aborts the run, or marks it failed.
  - G-identity, G-null, G-repeat, G-hz (loop identification), G-phase-precision, G-warmup-lock: per-run gates.
  - G3: truth gate after E2.
  - G4: E4-cal's gate on the IW.
- **Hypotheses.** H1b, H2, H3 (H3.1 to H3.4), H4, H5a. C1 to C4 are E7's deciding questions; C5 to C10 are read beside and decide nothing.
- **`docs/N`, `D-NN`, `R-P*`, "owner", "controller".** Section, decision and rule ids, and roles, from development
  notes this release does not ship. In records, in strings the code writes into results or figures, and in strings
  tests assert, they are data and stay as written. Only comments and docstrings may be reworded.

## Experiments, runs, studies and figures

| Spec(s) | Run (`run-summaries/`) | Scored or read by | Figures | Outcome |
|---|---|---|---|---|
| `admit-*` | none (run ids in `intervals.yaml` notes) | `screen`, `experiments.admit` | | segments A, B and L5 admitted |
| `E0a`, `E1a`, `E1c-scout` | none (E1a's result is private: UGE data, GPL-3.0) | s56 refuses without it | | |
| `E0b-fgi-A`, `E0b-spoofrepo-L5` | `E0b/fee767ba3538`, `E0b/46b76d4b47d9` | | f10-4 | all gates pass on both |
| `E2-A`, `E2post-A` (run 1) | none | | | |
| `E2-v2` (run 2) | `E2/6214cf52489f` | s29, s32, s33 | f10-1 to f10-3 | J_max none on every family |
| `E2K` | `E2K/0443516ca48c` (summary only: a gate failed); its dry run `dev/e2k-dryrun-task13.json` | s30, s31 | f10-3, f10-5 | G-warmup-lock failed; G3 fails (first time) |
| `E2-v3` (run 3) | `E2/9650dc00e766` | s34, s35, s38, s42 | f10-6 to f10-8 | G3 fails again |
| `E4-pilot` | none | | | development only |
| `E4-cal` (set A) | `E4/632fbcf2cf02` | s40, s41, s43, s44, s47, s55 | f10-9 to f10-12 | G4 passes; Λ kept |
| `E4-heldout` (set B) | none here (run `aa3a2726d355`, named in s45) | s45, s46, s53 | f10-13 to f10-16 | see the outcome table |
| `E3-dev`, `E3-dev-m3` | none | s49, s52 | | development only |
| `E3` | `E3/8e38fa9eaa18` | s50, s53, s54 | f10-17 to f10-19 | H2 supported |
| `E7-dev`, `E7` | `E7/75f8534d44be` | s57, s58 | f10-20 | refuted |

## What this release does not hold

The development history and notes are not here. Several checks therefore refuse by design:

- **Never run a committed spec, and never pass `--confirmatory`.**
  - The committed specs are records of finished runs. Most of them, 19 of 27, set `confirmatory: true`, which the CLI ORs with the flag.
  - A spec that is unchanged hashes to its finished run's id (exit 3 if that directory exists).
  - A confirmatory start of E3, E4 or E7 refuses only after `started.json` is written, leaving a write-once directory behind. It needs files and commits that are absent:
    - `docs/12` and, for set B, `docs/15` (`e4.PREREGISTERED` / `PREREGISTERED_B`, `e3.PREREGISTERED_E3`, `e7.PREREGISTERED_E7`);
    - E3's design branch `p4`;
    - E7's branch `p7` and its analysis pins.
- **The pinned scorers refuse here:** s45, s50 and s58. So do s49, s52 and s57, which run `git log -S` on `docs/12`.
  - The analysis records pin files from the development history, and this tree's files differ.
  - `registry/setb-scorer-511bcb9/` holds set B's pinned scorer files, so the pin can still be checked (its README).
- **The pinned scorers hash all of `src/gnssaudit` as one path** (s40, s43–s45, s50, s58).
  - They also hash named review files (`SCORER_PATHS` in s45, `ANALYSIS_PATHS` in s50), `pyproject.toml`, `uv.lock` and `registry/intervals.yaml`. s50 and s58 refuse untracked and ignored files there too.
  - Put no new file under `src/gnssaudit` that is not code. Notes go in `src/CLAUDE.md`.
  - Any edit to a pinned file, a docstring included, moves the tree further from its analysis record. The pins verify against `registry/setb-scorer-511bcb9/`, never against this tree.
- **Some tests assert strings that name the notes.** Keep those strings as written: `tests/unit/test_s41_e5_cal.py`, `test_e4_preregistered_b.py`, `test_heldout_manifest.py`.

## Rules

- **The committed results are records. Do not edit or regenerate them.** That is `review/results/`,
  `run-summaries/`, `figures/`, and every YAML under `experiments/` and `registry/`.
  - Run ids hash the parsed specifications.
  - The seed guards read the specs committed at HEAD.
  - `review/figures.py` pins results by SHA-256.
- **Never re-run a frozen study.**
  - Frozen: the NAMED_ONLY studies (s29 to s35, s37, s38, s39, s42), s33 (also PREREGISTERED), and every study `review/run_all.py` does not register (s17 to s26, s36, s40, s41, s43 to s58).
  - A re-run rewrites `meta.generated`, so every pin on the file refuses.
- **`make review` rewrites the s01 to s16, s27 and s28 JSONs.**
  - At least `meta.generated` changes. f14-* read s02, s06, s07 and s14 unpinned.
  - Run it in a throwaway `git worktree`, and compare the JSONs with `meta` ignored.
- **A change must not change an output.** After any change, `make check` passes and `make figures` leaves
  `git status` clean.
- **Keep results bit-identical.** Keep the order of floating-point operations and of random draws.
- **Keep the import boundary** (`tests/unit/test_import_boundary.py`; transitive, on the import graph):
  - `uq` never imports `truth` or `experiments`;
  - `sdr`, `inject`, `screen` and `io.fairdata` import neither `truth` nor `uq`. The one exception: `sdr` may import `uq.loop`.
  - Everything else may import anything.
- **Figure text must pass `review/figures.py` `FORBIDDEN`:** no run ids, study ids, `docs/`, rule or decision ids, or paths.
- **No new dependency.** Ruff and pyright stay as configured; do not add `# noqa` or `# type: ignore`.

## Before saying done

- `make check` passed, with its output read.
- `make figures` left `git status` clean under `figures/`.
- Say which checks ran and which did not. A container or data test that skipped is not a pass.
