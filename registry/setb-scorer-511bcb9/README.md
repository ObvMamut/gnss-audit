# Set B's scorer at its analysis commit

`registry/setb-analysis.yaml` pins, by SHA-256, the 120 files set B's scorer (`review/s45_setb_score.py`) ran from:
every file its `scorer_paths` match at the development repository's commit
`511bcb933f42df9f01fb98cb79ced7ab70b5106c`. That history is not published, and this release holds the later code, so
the files in this tree are not the pinned ones. This folder holds the pinned files themselves.

- `scorer.tar.gz`: `git archive` of exactly those 120 files at `511bcb9`.
- `scorer_files.sha256`: the record's `scorer_files`, in `sha256sum`'s format and sorted by path. Its own SHA-256,
  `17d3d91f834ab6e8a055c8405865822b72ccc583833b6aecf85c208d3f6a7ac9`, is the `scorer_files_sha256` that
  `review/results/s45_setb_score.json` records under `provenance.setb_analysis.unchanged_since`.

To check, from this folder:

```sh
sha256sum scorer_files.sha256    # 17d3d91f834ab6e8a055c8405865822b72ccc583833b6aecf85c208d3f6a7ac9
here=$PWD; d=$(mktemp -d)
tar -xzf scorer.tar.gz -C "$d"
(cd "$d" && sha256sum -c --strict "$here/scorer_files.sha256")    # 120 files: OK
```

`tests/unit/test_s45_setb_score.py` checks that the archive, the list and the record agree. The archive is a record:
s45 is not re-run, and its files are not this release's code.
