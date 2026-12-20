# LoRACast

LoRACast turns podcast transcripts into reasoning exercises for fine-tuning
language models. It discovers episodes from RSS, looks for publisher
transcripts and YouTube captions, and can transcribe audio locally with
Whisper. An LLM then writes standalone questions and answers. On Apple
Silicon, you can train a LoRA adapter with [mlx-lm](https://github.com/ml-explore/mlx-lm)
and compare it with the base model on held-out answers.

[Install](#install) · [Quickstart](#quickstart) · [Results](#results) · [Opus vs. Fable study](docs/opus-fable-ablation.md) · [Documentation](docs/README.md)

## The buyer has to sell the decision, too

A retailer's shelf is full. To stock a new product, the buyer has to
drop an existing one. In our study, Claude Opus 5.5 and Fable 5.2 both
explained why a supplier needs to show that the new product deserves
that space.

Fable followed the buyer into the next meeting. The buyer has to defend
the swap to management. The supplier can help by bringing a side-by-side
comparison of expected sales and profit margins for both products.

**What will the person I persuade have to explain to someone else?**
An engineer proposing a new database can ask the same question about
the team lead who has to justify the migration budget. That's the kind
of transfer LoRACast aims to teach.

## Install

LoRACast needs Python 3.12 or newer.

From a clone:

```sh
git clone https://github.com/brianward92/loracast
cd loracast
pip install -e '.[asr,youtube]'
```

Without a clone:

```sh
pip install 'loracast[asr,youtube] @ git+https://github.com/brianward92/loracast.git'
```

The clone also carries `scripts/setup.sh`, which creates a virtualenv at
`~/.loracast/env`, installs the `asr` and `youtube` extras into it, and adds
that virtualenv's `bin` directory to your `PATH`.

Once installed, the `loracast` command works from any directory. No command
in this README needs you to be inside the repository.

The core ingest path is stdlib-only. Optional extras:

| extra | enables | extra system requirement |
|---|---|---|
| `asr` | Whisper transcription fallback (faster-whisper) | `ffmpeg` on `PATH` (see below) |
| `youtube` | Official-channel caption acquisition (yt-dlp) | — |
| `train` | LoRA fine-tuning (mlx-lm, transformers) | Apple Silicon |
| `api` | Anthropic API extraction backend (anthropic) | `ANTHROPIC_API_KEY` |
| `dev` | Test suite (pytest) | — |

### ffmpeg

The ASR fallback splits audio into short chunks before transcribing it. It
uses `ffmpeg` to do that. If `ffmpeg` is not on `PATH`, LoRACast does not
fail: it transcribes each episode as a single unsplit file, which is slower
and uses much more memory on long episodes, and it prints no warning. Install
it if you plan to use ASR:

```sh
brew install ffmpeg            # macOS
sudo apt install ffmpeg        # Debian / Ubuntu
```

## Quickstart

All state lives under `$LORACAST_DATA` (default `~/.loracast`) — nothing is
written inside the repo tree.

```sh
# Optional: put the data somewhere other than ~/.loracast
export LORACAST_DATA="$HOME/.loracast"

# 1. Write an editable copy of the built-in example registry to
#    $LORACAST_DATA/registry.toml. The command prints the path it wrote.
#    Edit that file to add your own shows — see docs/registry.md.
loracast ingest init-registry

# 2. Pull transcripts for the sources in the registry
loracast ingest run --limit-per-source 5

# 3. Extract Q&A training pairs. This calls an LLM — read "LLM backends"
#    below before you run it.
loracast extract --limit 20

# 4. Build the dataset and fine-tune an adapter (Apple Silicon only)
pip install -e '.[train]'   # or: pip install 'loracast[train] @ git+https://github.com/brianward92/loracast.git'
loracast train

# 5. Score adapter vs base NLL on the held-out test split
loracast eval
```

Step 1 is optional. If `$LORACAST_DATA/registry.toml` does not exist,
`loracast ingest run` falls back to the example registry that ships inside
the package — the two NPR shows, Planet Money and The Indicator. Run
`init-registry` when you want to edit the source list. It refuses to
overwrite an existing registry unless you pass `--force`.

`loracast ingest --registry PATH` reads any registry file you name and takes
precedence over both the per-user file and the built-in example.

`loracast ingest status` and `loracast ingest manifest` report coverage and
export the transcript manifest. `loracast ingest reparse` re-derives every
official-site transcript from the raw page saved at fetch time using the
current parser, without contacting the publisher; use it after a parser
improvement. Pass `--dry-run` to see the counts first. An episode whose saved
page turns out to have no transcript body returns to `no_transcript_found`.

### Adding your own shows

See [docs/registry.md](docs/registry.md) for every registry key, its default,
and a worked example.

## Transcript acquisition

For each episode, LoRACast tries acquisition strategies in order and stops at
the first one that returns a transcript. The default order is:

1. `official_site` — the transcript page linked from the episode page.
2. `official_youtube` — captions from the show's own YouTube channel or
   playlist (needs the `youtube` extra and a YouTube key in the registry).
3. `asr` — local Whisper transcription of the episode audio (needs the `asr`
   extra).

A fourth strategy, `apple_podcasts`, exists but is **not** in the default
order. It runs only if a source sets `strategy_order` explicitly and names
it, and it also needs that source's `apple_podcast_id`.

The valid strategy names are `official_site`, `official_youtube`,
`apple_podcasts`, and `asr`.

## LLM backends

`loracast extract` sends each transcript to an LLM. Two backends are
available.

**`cli` (the default).** LoRACast runs the `claude` binary — Claude Code — as
a subprocess. This backend needs Claude Code installed, on your `PATH`, and
already signed in. It draws on a paid Claude subscription, and a large
extraction run can consume a meaningful part of that quota. Extraction fails
straight away with `claude CLI not found on PATH` if the binary is missing.
Default model: `sonnet`.

**`api`.** LoRACast calls the Anthropic API directly. This backend needs
`pip install 'loracast[api]'` and an `ANTHROPIC_API_KEY` in the environment.
It is billed per token against that API key. Default model:
`claude-opus-5`.

```sh
loracast extract --backend api --limit 20
```

`--model` overrides the model for either backend. `--effort` sets the
reasoning effort and applies to the `cli` backend only. `--parallel`
(default 4) and `--timeout` (default 600 seconds) control concurrency and the
per-episode time budget.

Successful extraction records the requested model, backend, effort setting,
run ID (`--run-id`), UTC start and write times, and SHA-256 of the packaged
extraction prompt. Successful rows store these under `source`, and dataset
builds carry them through. Empty-output markers record the same fields plus
the start of the reply.
The recorded model may be an alias. For reproducible scheduled runs, pass an
explicit model version with `--model`. Older rows with fewer provenance fields
remain readable.

Extraction is idempotent: one output file per episode, and an episode that
already has one is skipped, so a re-run does not spend quota twice. An
episode whose reply contains no usable pairs gets no output file. It gets a
`<episode_id>.empty.json` marker that keeps the start of the reply, and it is
skipped until you pass `--retry-empty`. A run in which no episode produces a
pair exits non-zero, unless it dispatched a single episode.

To keep a second model's extractions beside production, write them to a
version directory: `loracast extract --model M --effort E --out-dir
extraction_versions/<label> --since YYYY-MM-DD`. `--since` bounds which
episodes are dispatched.

## Catalog

`loracast catalog sync` indexes every extraction on disk into
`$LORACAST_DATA/podcasts/catalog.sqlite3`: one row per episode (with its
publish-order number and year), per configuration (model, context size,
backend, effort, prompt hash), per run (start and end times), per extraction,
and per Q&A pair. Sync rebuilds the index from JSONL files and empty markers.
It indexes three persistent trees and a staging area.

| Directory | Role |
|---|---|
| `training_examples/` | Production: one extraction per episode, used by `train` |
| `extraction_versions/` | Side-by-side extractions kept for comparison |
| `archive/<model>/` | Production files a backfill replaced |
| `staging/` | Pending backfill results, including parked empty replies |

`loracast catalog report --model M --effort E [--replace-model R]` writes a
QA report to `$LORACAST_DATA/reports/catalog/`: coverage, extractions by
configuration, a podcast-by-configuration grid, the date from which every
episode is in the target configuration, the backfill backlog by
(podcast, year), and a completion table by podcast and month. Pass
`--compare-model` to add a column for another model at the target effort
and prompt. Use `--history-model` for a model whose prompt or effort changed
over time or was never recorded. Both comparison options count each episode
once across production, versions and archives. Staged results are excluded.

`loracast catalog backfill --model M --effort E --limit 10` re-extracts the
newest episodes that are not yet good, where good means extracted by model
`M` at effort `E` with the current prompt. The report names the date from
which every episode is good; each backfill moves it further back. With
`--order podcast --replace-model R` it instead replaces model `R`'s files a
podcast at a time, smallest backlog first, newest year first. Replaced files
move to `archive/<old model>/`. By default, an empty reply parks the episode
in `staging/` if production has pairs. Pass `--replace-on-empty` to retry
parked episodes and replace old pairs even when the new result is empty.
Only production results, including empty markers, count toward target coverage.
Repeated replacements under the same model retain all earlier results with
numbered filenames in the archive.

Use `loracast catalog backfill --order empty --model M --effort E --run-id ID`
to retry only production empty markers matching that model, effort and the
current prompt. Reuse the same run ID across batches to skip episodes that
already returned empty during this pass. Earlier markers remain in the archive.

The CLI backend records the context window and token usage
that `claude -p --output-format json` reports for each call.
`loracast catalog purge-archive --replace-model R --podcast P` deletes a
podcast's archived files, and refuses while any of its production files still
come from `R`. To purge only archived JSONL files for episodes whose
current production result came from a specific replacement run, add
`--run-id ID`. This checks each replacement individually, so other episodes
in the podcast can still use `R`.
For a fully replaced podcast, use `--empty-sha256 DIGEST` once per
empty marker to remove only those exact files. Every digest must match
one marker before the command removes any of them.

## Training

`loracast train` builds the dataset and fine-tunes with mlx-lm, so it needs
Apple Silicon. The default base model is
`mlx-community/gemma-4-26b-a4b-it-4bit`, about 15 GB to download on first use.
Fine-tuning needs noticeably more unified memory than inference does, so on a
smaller machine use `--model` to pick a lighter base model, for example a
4-bit 2B or 4B model from the same `mlx-community` collection.

Other flags: `--config` (LoRA config YAML override), `--adapter-dir`,
`--max-seq-length` (default 2048), and `--seed` (default 42). Unrecognized
arguments pass straight through to mlx-lm.

## Scheduling

Two crontab lines keep the corpus fresh and extraction caught up. The
registry now resolves from `$LORACAST_DATA` (or from the packaged example),
so cron no longer needs to `cd` into a clone:

```cron
LORACAST_DATA=/path/to/loracast-data
0 6 * * *  /path/to/loracast/env/bin/loracast ingest run >> "$LORACAST_DATA/cron.log" 2>&1
0 7 * * *  /path/to/loracast/env/bin/loracast extract --limit 20 >> "$LORACAST_DATA/cron.log" 2>&1
```

Use the absolute path to the `loracast` binary in your virtualenv: cron runs
with a minimal `PATH`.

## Results

### Opus 5.5 vs. Fable 5.2

We ran both extractors at high effort with the same prompt specification
on **1,326 episodes from seven shows** published April 1 through December
20, 2026. With the model names hidden, one AI reviewer graded a randomly
chosen pair from each model on each of 210 episodes. A strong answer had
to explain a mechanism, ground it in the transcript and show why it mattered.

| Measure | Opus 5.5 | Fable 5.2 |
| --- | ---: | ---: |
| Q&A pairs across all episodes | 5,927 | 6,559 |
| Usable without substantive edits, including strong | 182 of 210 | 185 of 210 |
| Strong | 99 of 210 (47.1%) | 132 of 210 (62.9%) |
| Wins on 189 shared lessons, with 50 ties | 52 | 87 |
| API equivalent per retained pair on 684 episodes with usage logs | 4.58¢ | 9.28¢ |

**Fable produced 33 more strong examples and only three more usable
examples** in the sample. It also cost about twice as much per retained
pair. Our recommendation is to keep comparing the models on new
episodes and test the training benefit before regenerating the archive.

The review also changed the [extraction prompt](loracast/extract/prompt.md).
Fable began its final sentence with “The implication is” in 54.1% of
answers. We asked it to explain whose options change and let the
consequence emerge naturally. In a separate run on 153 March episodes,
**none of 828 answers** used that ending. The episodes differed, so this
comparison alone can't tell us how much of the change came from the prompt.

### Does the reasoning transfer?

The [full study](docs/opus-fable-ablation.md) documents the model settings,
grading method and costs. The [proposed LoRA ablation](docs/opus-fable-ablation.md#the-lora-ablation)
would compare base Gemma 4 with three adapters trained on Opus examples,
Fable examples or a curated mix. Each adapter would get the same budget
of answer tokens. Entire episodes would stay together in one split.

No adapters were trained for this study. `loracast eval` measures how well
the model predicts held-out answers using negative log-likelihood (NLL)
per token. Testing whether the model can apply the reasoning to a new
situation also requires independent questions.

## Content and rights

LoRACast ships no transcripts and no model weights. It ships code and an
example registry that names two public podcast feeds.

Everything the tool downloads — feed metadata, transcript pages, captions,
audio, and ASR output — is written to your own machine under
`$LORACAST_DATA`. LoRACast uploads nothing, and publishes nothing. The one
exception is extraction, which sends transcript text to whichever LLM backend
you choose.

You are responsible for the terms of service and the copyright of every feed
you add to your registry, and for what you do with the transcripts, datasets,
and adapters that come out of the pipeline. Podcast transcripts are usually
someone else's copyrighted work, and a publisher's terms may restrict
automated access, redistribution, or use as training data. Check before you
add a source.

The `allowed_domains` and `forbidden_terms` registry fields are convenience
checks, not legal compliance:

- `allowed_domains` is an exact hostname allowlist. It stops the
  official-transcript-page strategy from following a link off the hosts you
  listed. It does not cover YouTube captions, Apple Podcasts, or the audio
  download used by ASR.
- `forbidden_terms` is a case-insensitive substring search over the fetched
  page text. If a term appears, that episode's acquisition aborts. It only
  finds the exact strings you put in the list, it only runs on the
  official-transcript-page strategy, and it has no knowledge of
  `robots.txt`, of any licence, or of any terms of service.

Neither field makes a source safe to scrape, and neither is legal advice.

## Tests

```sh
git clone https://github.com/brianward92/loracast
cd loracast
pip install -e '.[dev]'
pytest
```

The suite must pass offline: no network access and no API credentials.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports go through the
process in [SECURITY.md](SECURITY.md).

## Design notes

The [design notes](docs/writeup.md) explain how LoRACast chooses and
upgrades transcripts, validates extracted pairs and assigns examples to
dataset splits. The [documentation index](docs/README.md) also links to
the source registry reference and the extraction study.

## License

Apache-2.0
