# src/: the gnssaudit package

This file sits outside `src/gnssaudit` on purpose. The pinned scorers hash that whole folder as one path, and any new
file in it would join that hash (root `CLAUDE.md`, "What this release does not hold").

## Package map

**Top level**

| Module | What it does |
|---|---|
| `paths` | `data_root()` and `results_root()`, from `$GNSSAUDIT_DATA` and `$GNSSAUDIT_RESULTS` |
| `provenance` | `run_id` (SHA-256 of the canonical JSON of the parsed spec, first 12 hex), `git_describe`, `is_dirty`, `create_run_dir` (write-once), `write_manifest` |
| `registry` | Reads `registry/`: `load_intervals`, `dataset_file`, `published_file` |
| `gates` | `GateReport`, `GateFailure`, `require`, `identity_gate`, `null_gate`, `repeat_gate`, `ghz_verdict` |
| `screen` | Admission of a clean prefix: `admit` (spectrum, C/N₀ steps, acquisition), `sky_check` (S1 to S3) |
| `geometry` | Broadcast orbits, predicted Doppler, elevation |
| `signals` | Carrier frequencies, wavelengths |

**`io/`**

| Module | What it does |
|---|---|
| `schemas` | The pyarrow schemas (`OBS_EPOCH_SAT`, `TRUTH_EPOCH_SAT`, `TRACK_STREAM`, `ORACLE_MOMENTS`, …). `validate` never coerces |
| `gnsssdr` | Dump readers: `read_tracking_dump` (stock 108-byte records or patched 112-byte records), `read_observables_dump`, PVT |
| `fetch` | Checksummed downloads via `.part`, read-only results |
| `fairdata` | Etsin streaming of a verified prefix (`stream_prefix`) and the 40 GB guard (`require_free`, `RESERVE_BYTES`) |
| `rinex`, `hatanaka`, `ubx`, `uge`, `rgp`, `kp` | RINEX 2 and 3, an in-house `crx2rnx`, UBX RAWX, UGE Jammertest 2024 side files, IGN RGP, GFZ Kp |

**`inject/`**

| Module | What it does |
|---|---|
| `source` | Read-only memmap of the recording |
| `calibrate` | N₀ and gain |
| `families` | `Disturbance`, `GhostSpec`, `disturbance_seed`, `ghost_specs`, `render`. Every waveform is deterministic per absolute sample index |
| `pipeline` | `inject` and `clean_twin`: front-end mode A or B, the decimation FIR, int16 scaling. Any clip raises `ClipError`. The output's SHA-256 does not depend on chunking or worker count |
| `sink` | `.part`-then-rename writes, by default under `/dev/shm` |
| `realif` | Real-IF int8 to int16 IQ |

**`sdr/`**

| Module | What it does |
|---|---|
| `images` | `STOCK` (by digest), `PATCHED` (a local image id), `PATCH_ID` |
| `config` | `ReceiverSpec`, which refuses an unpinned image. `render_config`: template `configs/gnss-sdr/<1C\|L5\|1B>.conf`, then the source keys, channels and overrides. Every key must be one v0.0.22 reads (`keys.GNSS_SDR_KEYS`) |
| `run` | `run_receiver`: `docker run` with `/data` (run directory) and `/in` (the recording, read-only). Collects `trk_<ch>.dat` and `observables.dat`, and kills the container on timeout |
| `lock` | Replays the stock lock rule on patched dumps |
| `pocket` | Pocket SDR's libsdr as E7's second receiver; needs `$GNSSAUDIT_POCKETSDR_HARNESS` |

**`sim/`** (Route A)

| Module | What it does |
|---|---|
| `correlator` | Closed-loop correlator-level tracking |
| `despread` | C/A code, CW, swept CW, pulsed |
| `recording` | Synthetic C/A recordings with known phase |

**`truth/`** (`uq` never imports it)

| Module | What it does |
|---|---|
| `twin` | `twin_difference`, Route B |
| `ghost` | `ghost_truth`; needs the float64 phase |
| `oracle` | `oracle_moments`, `k_convergence` |
| `rxtime` | `retime`: tracks put on recording time |
| `route_d` | Route D residuals |
| `arcs` | Route C double differences |
| `vce` | Variance-component estimation; only a property test uses it |

**`uq/`**

| Module | What it does |
|---|---|
| `loop` | `CarrierLoop`: GNSS-SDR's loop, its transfers and effective bandwidth |
| `iw` | `iw_windows_multi` is the production IW (its docstring lists the steps). `iw_windows` is the form the early studies ran |
| `prompts` | `block_series`, `wipe_bits` |
| `baselines` | B0 to B6 and `IWModel`, each with `.predict(obs)` |
| `circularity` | Λ |
| `p9` | `p9_windows`: P9, the differenced witness, the variance of an epoch-pair increment that TDCP-RAIM needs |

**`eval/`**

| Module | What it does |
|---|---|
| `scores` | Coverage, PIT, log score, CRPS |
| `ghost_scoring` | `score_windows` and reliability |
| `oracle_cal` | Errors-in-variables slope, identifiable fraction |
| `bootstrap` | Hierarchical and crossed bootstraps |
| `dependence` | τ_int |
| `route_d` | Route D scoring |
| `multiplicity`, `tost`, `raim` | Holm and BH, TOST, TDCP-RAIM with fault exclusion |

**`experiments/`**

`REGISTRY` maps a spec's `id` to its runner:
- `Admit`, `E0a`, `E0b`, `E1a`, `E1c-scout`, `E2`, `E2K`, `E2post`;
- `E3` and `E3-dev`, `E4` and `E4-dev`, `E7` and `E7-dev`.

`twin` holds the shared twin machinery. `common` and `uge` serve E0a and E1a. `e1c_acquire` is a separate
network step (`python -m`). It writes a `registry/rgp-*.sha256` sidecar into the repository.

**`cli/main.py`**

`gnssaudit run` and `gnssaudit stream-prefix`. The exit codes are in the module docstring.

## One run, end to end (E4 as the full case)

1. **Start.**
   - `cli.main._run` loads the YAML and refuses a foreign `receiver_patch` (exit 5), or a confirmatory run on a dirty tree (exit 2).
   - Confirmatory means the `--confirmatory` flag OR the spec's `confirmatory` key; most committed specs set the key.
   - It computes `run_id(spec)`. The parsed YAML is hashed, so comments do not count and every key does.
   - `create_run_dir` creates `$GNSSAUDIT_RESULTS/<id>/<rid>/` (exit 3 if it exists).
   - `started.json` records `git_describe`, the start time and the effective confirmatory flag.
2. **Runner.** `experiments.e4.run_e4`:
   - `refuse_heldout`, then `check_spec`;
   - `preregistered_for` on every start, then `record_preregistration` on a confirmatory start only;
   - a refusal here is an uncaught exception (exit 1), after the run directory exists;
   - the work folder is `$GNSSAUDIT_RESULTS/<id>-work/<rid>`.
3. **Survey.** `e2._segment_survey` runs a zero-gain twin, and `check_survey` checks it. `stock_receiver: true` waives only the lock-deviation requirement: it still runs the patched image.
   - Then, in order: `plan_e4`, `record_pulsed_cw_reading` (set B), `require_free(...)` for the storage the run will need, and `lock_reserve`, which runs the units.
4. **Each unit.**
   - `e2._inject_receive` holds the `/dev/shm` budget (`e2.ShmBudget`).
   - Injection: `twin.inject_twin`, then `inject.pipeline.inject`, which writes an int16 stream to `/dev/shm`.
   - Reception: `twin.receive`, retried up to `rx_attempts`, with the warm-up lock check `twin.warmup_stats`.
     - `twin.receiver_spec` always uses `PATCHED` and `PATCH_ID`. It refuses a twin spec whose `receiver_overrides` lack the lock deviation (`TWIN_LOCK_DEVIATION`: the carrier-lock-fail limit raised, FLL pull-in on); it does not add it.
     - Then `sdr.config.render_config`, then `sdr.run.run_receiver`.
   - Parsing: `twin.parse_run`, `io.gnsssdr.read_tracking_dump(..., "patched112")`, then `truth.rxtime.retime`.
   - Truth: `e4.reduce_e4_unit` calls `truth.ghost.ghost_truth` on each ghost's own track and `truth.twin.twin_difference` against the clean twin. It writes the IW input columns built by `uq.prompts.block_series`.
   - `e2.mark_done` writes `done.json`: the code version and each file's SHA-256.
5. **End.** `e4.aggregate` and `twin.finish_run` write `summary.json` and remove the work folder. The CLI writes `manifest.json`: spec, inputs' SHA-256, host, timings, counts and summary.
6. **Scoring.**
   - E0a and E1a score inside their runners and write `result.json`.
   - For E3, E4 and E7 the runners produce truth and IW inputs only. Models and scores run in `review/`:
     - E4-cal (s40, s43, s44): `review/_e4_run.load_run` → `review/_e4_models` → `uq.iw.iw_windows_multi` and `eval.ghost_scoring.score_windows`;
     - set B (s45): `review/_setb_run.load_setb_run` → the `review/_setb_h*` modules;
     - E3 (s50): `review/_e3_run`;
     - E7 (s58): `review/_e7_run`.
   - Then `review/figures.py`.

**E3 and E7.**
- `e3.run_e3` → `run_unit`: one injection, then `receive_one` per receiver configuration, into `units/<u>/<config>/`.
- `e7.run_e7` adds `second_receive`, the Pocket SDR receiver.

## Run directory

```
started.json  manifest.json (present = finished)  summary.json | result.json
units/<name>/unit.json  done.json  *.parquet  <run>.gnss-sdr.log
```

**Parquet per experiment**
- E2: `track_ch*`, `obs`, `ghost_ch*`, `ghost_slips_ch*`, `truth_obs`, `slips_obs`, `excl_obs`, `ghost_abs_ch*`.
- E4: `iw_ch*`, `excluded_ch*`, `ghost_truth_ch*`.
- E3 and E7: one folder per configuration, and E7's `second_receiver/`.

**E4 extras:** `lock_reserve/round_<n>.json` and `pulsed_cw_reading.json`.

**Not kept:** the receiver run folders (`receiver.conf`, dumps, `pvt/`) are deleted, and only the logs stay.

**In `run-summaries/`:** copies of the small files. They are records.

## Integrity mechanisms

| Mechanism | Where | Works here? |
|---|---|---|
| Run id = hash of the parsed spec; write-once directory; resume only under the same `git_describe` | `provenance`, `cli.main` | yes |
| Confirmatory needs a clean tracked tree | `cli.main._run` | yes |
| `receiver_patch` must equal `PATCH_ID`; images pinned by SHA-256; only known receiver keys | `cli.main`, `sdr.config` | yes |
| Twin specs must carry the lock deviation (else `stock_receiver: true`) | `twin.receiver_spec` | yes |
| `done.json` per unit; the manifest hashes every input | `e2.mark_done`, `provenance.write_manifest` | yes |
| Published checksums, `.part` / `.unverified`, read-only files; 40 GB reserve; `/dev/shm` budget | `io.fetch`, `io.fairdata`, `e2.ShmBudget` | yes |
| Injector byte identity; G-repeat | `inject.pipeline`, `gates.repeat_gate` | yes |
| Seeds unique against the specs committed at HEAD | `e4.confirmatory_roots`, `e3.other_roots` | yes |
| Set B: `d20_exists` (`preregistration.yaml` frozen, `d20.yaml` unedited); `refuse_heldout`; `write_set_b_spec` checks `MANIFEST_SHA256` | `experiments.e4` | the guard yes; running set B no |
| Files that must be committed before a confirmatory start: `PREREGISTERED`, `PREREGISTERED_B`, `PREREGISTERED_E3`, `PREREGISTERED_E7` | `e4`, `e3`, `e7` | **no**: they name `docs/12` and `docs/15` |
| Design branches `p4` / `p7`; E7's analysis pins | `e3`, `e7` | **no** |
| Pocket SDR harness (`tools/pocketsdr/build.sh`) | `sdr.pocket` | **no**: not shipped |

`sdr.images.PATCHED` is the id of a local image. `make image-patched` builds the same patches, but its id will likely
differ, and the container tests check that exact id.
