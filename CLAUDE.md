# gnss-audit

## Commands

```sh
uv sync                # Python 3.14 and the locked dependencies
make check             # ruff, pyright and the fast tests
make figures           # redraw every figure from the committed results
make review            # re-run the studies that nothing pins: s01 to s16, s27, s28
make check-full        # every test: needs Docker, the patched GNSS-SDR image and the recordings
```

- `make check-full` reads the recordings from `$GNSSAUDIT_DATA`.
- The tests leave several GB of temporary files. Point pytest at a disk with room: `PYTEST_ADDOPTS="--basetemp=..."`.

## Layout

| Path | Contents |
|---|---|
| `src/gnssaudit/` | The package: `io` readers, `inject` the interference injector, `sdr` GNSS-SDR configuration and running, `sim` simulators, `truth` twin, ghost and oracle truth, `uq` the uncertainty models, `eval` scores, `experiments` the experiment drivers, `cli` the `gnssaudit` command |
| `experiments/` | One YAML specification per experiment run |
| `review/` | The numbered studies (`sNN_*.py`), their results in `review/results/`, and `figures.py` |
| `figures/` | Every figure, drawn by `review/figures.py` |
| `run-summaries/` | The small pinned files of finished runs |
| `registry/` | Dataset URLs and checksums, the admitted intervals, the pre-registration and the analysis records |
| `containers/` | The patched GNSS-SDR image: Dockerfile and patches |
| `configs/gnss-sdr/` | Receiver configurations |
| `tests/` | Unit, property, known-answer and integration tests |

## Rules

- **The committed results are records. Do not edit or regenerate them.** That is `review/results/`,
  `run-summaries/`, `figures/`, and every YAML under `experiments/` and `registry/`. Run ids hash the specifications,
  and `review/figures.py` pins results by SHA-256.
- **Never re-run a pinned study** (s29 to s35, and s37 and later). A re-run rewrites its result file and breaks the
  pins that follow it. Only `make review` is safe to run.
- **A change must not change an output.** After any change, `make check` passes and `make figures` leaves
  `git status` clean.
- Keep the order of floating-point operations and of random draws: results must stay bit-identical.
- No new dependency. Ruff and pyright stay as configured; do not add `# noqa` or `# type: ignore`.
