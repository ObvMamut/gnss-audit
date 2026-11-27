# review/: the studies, their results and the figures

Each `sNN_*.py` study writes `review/results/<study>.json` through `_common.save`:
- `{"meta": {...}, **payload}`;
- `meta` holds `study`, `generated` (local time), `python`, `platform`, `numpy`, `packages`, plus any `meta_extra`;
- non-finite floats become strings.

`generated` changes on every run, so any re-run changes the file's SHA-256 and breaks every pin on it.

Provenance is in two places:
- `meta.provenance`: s41, s47, s49 to s58;
- the payload's `provenance`: s40, s43, s44, s45.

Two extra files:
- `s47_setb_mechanics.json` (s47 `--mechanics`);
- `s48_e3_closed_loop_check.json` (s48 `check`).

## What may run

| Status | Studies | How |
|---|---|---|
| default (`make review`) | s01 to s16, s27, s28 | `uv run python -m review.run_all`. Unpinned, but it rewrites their JSONs, and f14-* read s02, s06, s07 and s14 |
| NAMED_ONLY (frozen) | s29 to s35, s37, s38, s39, s42 | only when named by whole id; never do it |
| PREREGISTERED (frozen) | s33 | also needs `--overwrite-preregistered`; its code hash cannot be reproduced |
| not registered (frozen) | s17 to s26, s36, s40, s41, s43 to s58 | by hand (`python -m review.sNN`); never do it |

Most frozen studies also need Docker, the recordings, a run directory, or development history that is not here.

## The studies, by topic

Headline numbers are from each study's JSON.

**A. Theory and simulation** (pure computation)
- s01: the loop GNSS-SDR v0.0.22 runs; the C/A default gives B_n,eff 30.26 Hz.
- s02: IW window statistics and P5's identifiable fraction.
- s03: Route D and TDCP truth.
- s04: the structure of despread interference by class.
- s05: whether coverage is the right endpoint.
- s06: **P6**, the two-filter mismatch law. 56 cells, r from 0.39 to 359, max |log10 sim/pred| 0.033.
- s07: the pilot–data witness.
- s08: gate bias.
- s09: the ensemble oracle and the errors-in-variables slope.
- s10: statistical checks: Λ's null inflation, SE under pooling, n_eff.
- s11: the M2M4 short-buffer bias.
- s12: alternatives to the gate.
- s13: the Le Cam bound; non-identifiability.
- s14: Doppler resonance of a chirp, r up to about 456.
- s15: Tikhonov slip theory against simulation.
- s16: the lock test.
- s26: the B1 residual floor.
- s27: one loop-SNR offset does not fit s15 (reads s15).

**B. GNSS-SDR identification** (Docker)
- s17: G-hz loop identification.
- s18: M2M4 bias and P6 on the binary.
- s19: **P6′** with data bits (reads s18).
- s20: the binary drops channels that still track.
- s21: secondary-code whitening.
- s22: Galileo E1 pilot.
- s23: GPS L5 pilot.
- s24: GNSS-SDR is not deterministic on identical input.
- s25: E1 BOC coupling.

**C. Truth and G3** (E2 runs and raw IQ; s28 is pure simulation)
- s28: mode B against a true analog front end; P3 fails, mode B overstates by 15.6 to 30.3 %.
- s29: J_max_TA.
- s30: the K rule's null.
- s31: E2K's warm-up unlocks.
- s32: the G3 re-run forecast.
- s33: the front-end prediction committed before run 3.
- s34: its acceptance rule, rejected on both segments.
- s35: run 3 against run 2.
- s36: six cores give the same bytes as one; needs a worktree of a commit that is not here.

**D. Calibration: E4-cal, E5-cal, E6-cal**
- s37: IW constants at the default loop.
- s38: E4's design inputs from run 3.
- s39: the null of E4's K check.
- s42: segment A's clean structure.
- s40: **G4 passes**; frozen IW `W2-gate5-fG4-off-off`.
- s41: Λ's AUC 0.768, so Λ is kept.
- s43: readings beside G4.
- s44: G4 fails once V_d is a baseline, so the gain is loop-aware estimation, not the witness.
- s47: H5a's code run on E4-cal, exploratory.
- s55: no capture in E4-cal.

**E. Held-out set B**
- s46: s39's null at segment B's layout.
- s45: **the set B scorer**: H1b inconclusive, H3 falsified, H4 inconclusive, H5a falsified; Holm p = 1 for all.
- s53: the dated Holm re-run with H2 from s50.
- s56: reporting numbers; refuses here, since `results-private/` is absent.

**F. E3 and H2**
- s48: E3's design.
- s49: the E3-dev pilot.
- s51: M3's design.
- s52: M3's lock check.
- s50: **H2 supported**, p 3.37e-9; ridge maximum log10 r 8.18 and 10.10.
- s54: the capture reading, exploratory.

**G. E7**
- s57: the E7-dev pilot.
- s58: **E7 refuted**: C2 is 78 of 127 = 0.614, against a bar of 0.9.

**Helpers**
- `_e3_cn0`, `_e3_ratio`, `_e3_run`: E3's offline C/N₀, its ratio and ridge height, its loader.
- `_e4_models`, `_e4_run`: the model predictions and paired scoring; E4-cal's loader and its exclusion.
- `_e7_run`: E7's loader.
- `_setb_*`: set B's modules: one per hypothesis, plus `decide` (Holm), `frozen`, `guard`, `design`, `oracle`, `stats`, `run` and `c4`.

## figures.py

| Subcommand | Figures | Sources and pins |
|---|---|---|
| (none) | f14-1 to f14-3 | s14, s02 + s07, s06. **No pin** |
| `g3` | f10-1 to f10-5 | E2 run 2, s29, the E2K dry run, E0b's loop files, E2K, s30. With `GNSSAUDIT_RESULTS=run-summaries` |
| `p2c` | f10-6 to f10-8 | run 3, run 2, s33, s34; `check_s34_z` recomputes s34's z |
| `e4cal` | f10-9 to f10-12 | s40, s43, s41. Each must name E4-cal's run; `check_g4_table` |
| `setb` | f10-13 to f10-16 | f10-13, f10-14 and f10-16 from s45; f10-15 from s47 and s45. Both are pinned (`SETB_S45_SHA256`, `SETB_S47_SHA256`), and each is refused unless s47 names E4-cal's run and s45 names the confirmatory run `aa3a2726d355` |
| `e3`, `e3-t2` | f10-17, f10-18; the T2 table | s50; it must name run `8e38fa9eaa18` and `registry/e3-analysis.yaml` |
| `e3-capture` | f10-19 | s54; it must record s50's pinned SHA |
| `e7` | f10-20 | s58 and `E7_RUN` |

How the checks work:
- `checked_run` accepts only a finished run: its `manifest.json` names the run id.
- `checked_file` refuses a file whose SHA-256 is not the pinned constant.
- The cross-checks require each JSON to name its pinned upstream.
- `save` refuses any figure whose visible text matches `FORBIDDEN`: run ids or SHAs, `sNN`, `docs/`, decision and rule ids, file paths, record keys, and words such as "integrity".

## Checks that refuse in this release

| Check | What it does | Why it refuses here |
|---|---|---|
| s33 `code_hash`, `require_code` | hashes the code it loads | that code has changed since |
| s34 `check_order` | s33's commit must precede run 3 | the release commit postdates run 3 |
| s45 `read_analysis`, `check_tree`, `own_package` | HEAD's files under `SCORER_PATHS` must equal `registry/setb-analysis.yaml` `scorer_files` | this tree's files differ. `registry/setb-scorer-511bcb9/` holds the pinned files, and `tests/unit/test_s45_setb_score.py` checks that archive, list and record agree |
| s50, s58 `check_analysis` | the analysis commit must be an ancestor of HEAD, with the same files | that commit is not here |
| s49, s52, s57 | `git log -S` on `docs/12` | `docs/12` is absent |
| `_setb_guard.require_frozen` | checks `registry/d20.yaml`; the history check runs only when `docs/` exists | — |

Strings such as `docs15`, `ITEM37`, `REF_*` and `R-P*` inside the studies are written into the result JSONs. They are
data, so leave them. Many of those files (`_setb_*.py`, s45, s50 and their helpers) are pinned scorer paths too.
