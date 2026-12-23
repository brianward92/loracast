# Agent notes for LoRACast

This repository is public. Keep private data out of it: no podcast corpus,
transcripts, extracted pairs, private registries, or host-specific paths.

## Public examples

Keep the [seven study feeds](README.md#podcasts-in-the-study) fixed.
Add other shows only to a local registry outside this repository. Never
copy a local registry into the package or disclose additional sources
in documentation, tests, reports, logs, issues or commit messages.
Use synthetic names and example.org URLs for new fixtures.

## Where the data is

Everything a run produces lives under `$LORACAST_DATA` (default
`~/.loracast`), never in the clone. Extractions are JSONL files under
`podcasts/`; see the Catalog section of README.md for the three trees.

## Answering questions about the data

Start from the catalog, not by walking files:

1. `loracast catalog sync` (about a second; safe at any time).
2. Query `podcasts/catalog.sqlite3` (tables `episodes`, `configs`, `runs`,
   `extractions`, `pairs`), or read the newest report in
   `reports/catalog/latest.md`.

Rows written before a provenance field existed carry `''` for it, and their
runs are inferred per day from file times (`runs.recorded = 0`).

## Changing extractions

* Never edit or delete files in `training_examples/` by hand. Replace
  production extractions with `loracast catalog backfill`, which archives the
  old file first.
* Delete archived files only with `loracast catalog purge-archive`, one
  podcast at a time, and only when the owner has asked for it.
* Keep the provenance fields in `extract/run.py` complete; the catalog
  depends on them.

## Tests

`python -m unittest discover -s tests` from the clone.
