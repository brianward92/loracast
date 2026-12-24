# Adding and importing podcasts

These tools run from a source checkout. The registry, snapshots, logs,
artifacts and receipts stay under `$LORACAST_DATA`, outside Git.

## Add podcasts

~~~sh
loracast add "Name of the show" https://example.org/feed.xml
~~~

This takes any number of names or feed URLs. New releases join the regular
schedule at once. The full history is downloaded, transcribed, extracted
with Opus, checked and merged in the same command. It waits for usage
limits and disk space. Run `loracast add` with no arguments to resume an
interrupted batch.

An episode that stays unavailable after several attempts is left out and
listed at the end with its reason. The batch stops for attention when more
than 5% of a show fails (at least four episodes). A long episode without
any pairs gets one more attempt. Each batch and its logs stay in
`~/.loracast/ops/add-*`.

The sections below describe the individual stages for manual runs.

## Import a complete history

Use a separate private workspace for each batch of new feeds. These
commands run in the LoRACast Python environment from the checkout. Set WORK to the absolute path of the batch directory. Place
only the additions in WORK/history/registry.toml. Use the
[registry format](../docs/registry.md) with the two methods rss_transcript
and asr. Check the publisher, title, first release, enclosure coverage
and expected item count for each feed. Validate that the feed covers
the requested history before running inference.

~~~sh
umask 077
python -u ops/history_sources.py "$WORK" --capture > "$WORK/history-sources.log"
python -u ops/history_download.py "$WORK" > "$WORK/audio-download.log"
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 10 python -u ops/history_asr.py "$WORK" > "$WORK/history-asr.log"
~~~

The first command retains the original snapshots across restarts and
checks every item. It stops on pagination. An unusable publisher transcript
queues audio. Downloads check size and duration and store a digest before
transcription. Retain at least 65 GiB of free space. Speech recognition
uses an existing local base.en model. A single parent writes the SQLite
results from the CPU workers. Use fewer workers on a busy host.

To limit storage, pass `--compact` to `history_download.py` with ffmpeg
and libopus available on PATH. This option streams each source directly
to 16 kHz mono Opus at 40 kb/s for speech recognition. The recording is
lossy. The ledger retains the byte counts and SHA-256 digests of the
original response and the saved audio. Only the saved audio can be replayed.
Without this option the archive keeps the full download.

Create `WORK/pause-download` to drain active requests. Move the file
aside to resume. The downloader checks its ledger before scheduling more
requests, including recordings reserved by an accelerator. Keep the same
workspace for retries. Both speech workers recognize either format and
verify recordings against the ledger before inference.

The stages can overlap after publisher collection finishes. Use
--follow for speech recognition while the downloader is still writing
downloads.jsonl. Use --follow for extraction while speech recognition
is running. Keep the log filenames shown above for those runs.

### Optional GPU transcription on Apple Silicon

A GPU worker can run alongside the CPU workers. It uses [Parakeet MLX](https://github.com/senstella/parakeet-mlx)
with [NVIDIA Parakeet TDT v3](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3),
converted for MLX by mlx-community under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The local decoder batches overlapping 48-second windows. Very short clips
use the library decoder. The verifier checks the selected model and revision,
the captured audio digest, the archived segments and the canonical text.

Use a separate Python 3.12 environment with parakeet-mlx 0.8.2, mlx 0.33.0,
NumPy 2.5.5 and ffmpeg on PATH. Place the model files from revision
ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15 in WORK/gpu-model. The worker
checks all five input digests before loading the model. The following command
assumes the environment is in WORK/gpu and the working directory is this
checkout.

~~~sh
HF_HUB_OFFLINE=1 PYTHONPATH="$PWD" PATH="$WORK/gpu/bin:$PATH" \
  nice -n 7 "$WORK/gpu/bin/python" -u ops/history_gpu.py "$WORK" \
  --model "$WORK/gpu-model" --keep 16 >> "$WORK/history-gpu.log"
~~~

Add `--follow` to the GPU command to start while the downloader is running.
Use `--prefetch-workers 2` to decode up to two recordings in parallel with
inference when the CPU has spare capacity. The default is one.

For long queues on a Mac with enough free memory, try
`--gpu-workers 2 --decoder-batch 96`. The parent reserves each recording
once, validates results as they arrive and writes to SQLite. Each spawned
process loads its own model and reads its own audio. Compare total hours
processed per minute before using three workers. A single process with
48 windows per batch remains the default. Encoder batches stay within
48 windows even when the decoder takes up to 96. Use one invocation per
workspace so every worker sees the same CPU fallback queue.

The GPU processes older episodes first, leaving a buffer of newer ones for
the CPU. Use --keep 0 for a standalone GPU run. Locks prevent concurrent use
of the same file. The GPU reserves audio in a separate staging directory.
The importer restores the normal path. An alignment, length or repetition
failure returns the episode to the CPU queue. Check gpu-outcomes.jsonl and
run history_asr.py again if pending items remain. WORK/pause-gpu stops new
reservations before the worker exits. Move it aside to resume.

For scheduled ingestion, put the same dedicated Python environment under
~/.loracast/engines/parakeet-mlx/env, ffmpeg in its bin directory, and
the pinned model files in ~/.loracast/engines/parakeet-mlx/model. Override
the parent directory with LORACAST_PARAKEET_HOME if needed. Select
asr_backend = "parakeet_mlx" in the relevant local source blocks. The
runtime uses an isolated environment, runs offline and gets a four-minute
limit per file. Whisper remains available on the original recording if
this engine fails. Other sources keep the usual Whisper path.

### Subscription extraction

~~~sh
(
  set -eu
  unset ANTHROPIC_API_KEY
  test -s "$HOME/.claude/oauth-token"
  export CLAUDE_CODE_OAUTH_TOKEN="$(cat "$HOME/.claude/oauth-token")"
  nice -n 8 python -u ops/history_extract.py "$WORK" --workers 10 >> "$WORK/history-extract.log"
)
python ops/history_verify.py "$WORK" --check-audio
~~~

The subscription run uses Opus 5.6 with xhigh effort. It stops for
authentication failures. A quota error pauses new calls for 20 minutes.
One episode then probes availability before full concurrency resumes.
The queue refills each available slot independently. WORK/pause-extraction
stops dispatch and lets active requests finish. A restart skips completed
results. Use --allow-pending with the verifier to audit
completed episodes while work continues.

Review each empty marker and the associated transcript. Record legitimate
empty results in WORK/empty-review.json as a map from episode ID to
an object with sha256 of the marker bytes and a short note. Leave
unresolved failures unapproved. The verifier checks release identities,
selected text, source artifacts, model, effort, prompt, input hashes and
the structure of every pair.

## Add verified shows to production

Check that no production run is in progress. Rehearse on a database
copy, inspect the receipt and run with --apply once. Use the same volume
for the batch and the destination. Audio files share storage through
hard links. Treat audio as immutable. Each run retains its own backup,
registry snapshot and verification results in the batch directory.

~~~sh
python ops/history_promote.py "$WORK" --destination "$HOME/.loracast"
python ops/history_promote.py "$WORK" --destination "$HOME/.loracast" --apply
loracast catalog sync
loracast catalog report --model claude-opus-5-6 --effort xhigh \
  --replace-model claude-opus-4-8 --history-model claude-fable-5-2 \
  --history-model claude-opus-5-5 --history-model claude-opus-4-8
~~~

By default the importer adds new shows. It refuses existing directories,
duplicate registry entries, ID collisions and incomplete inputs.

For feeds that already collect new releases, add `--registered` to both
promotion commands. The live registry must set `published_since` for each
of these sources. Include frozen copies of the comparison feeds in
`WORK/feeds/` when the registry filters cross-posts. The importer checks
the exact set of eligible releases before each cutoff against the live
editorial rules. An episode at the cutoff belongs to scheduled ingestion.

This mode leaves the registry intact. It adds individual files without
overwriting any existing paths. A conflicting ID or alternate extraction
marker blocks the merge. The staged audit is strict. For a separate audit
of the resulting library use `history_verify.py --registered --root` with
the live podcasts directory and the original workspace. Scheduled releases
remain outside that audit. Keep source details outside the checkout.
