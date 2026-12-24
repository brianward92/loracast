"""LoRACast command line: ingest, extract, train, eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .paths import data_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="loracast")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser(
        "ingest", help="Discover episodes and acquire transcripts."
    )
    ingest.add_argument(
        "action",
        choices=["run", "status", "manifest", "init-registry", "reparse"],
        help=(
            "Ingest action. `reparse` re-derives official-site transcripts from "
            "the saved raw pages with the current parser; no request is made."
        ),
    )
    ingest.add_argument(
        "--registry",
        default=None,
        help=(
            "Path to the source registry TOML. Defaults to "
            "$LORACAST_DATA/registry.toml when that file exists, otherwise the "
            "built-in example registry."
        ),
    )
    ingest.add_argument("--source", action="append", default=None)
    ingest.add_argument("--limit-per-source", type=int, default=None)
    ingest.add_argument("--episode-limit", type=int, default=None)
    ingest.add_argument("--skip-asr", action="store_true")
    ingest.add_argument(
        "--force",
        action="store_true",
        help="init-registry: overwrite an existing registry file.",
    )
    ingest.add_argument(
        "--dry-run",
        action="store_true",
        help="reparse: report what would change without writing anything.",
    )

    add = subparsers.add_parser(
        "add",
        help="Add podcasts with their full history and keep them up to date.",
        description=(
            "Add each podcast, import its past episodes and collect new ones on "
            "the usual schedule. Run it again without a name to resume."
        ),
    )
    add.add_argument("podcast", nargs="*", help="Podcast name or RSS feed URL.")
    add.add_argument(
        "--workers", type=int, default=32, help="Concurrent Claude requests."
    )

    extract = subparsers.add_parser(
        "extract", help="Extract training Q&A pairs from ready transcripts."
    )
    extract.add_argument("--backend", choices=["cli", "api"], default="cli")
    extract.add_argument("--model", default=None, help="Backend model override (default claude-opus-5-6).")
    extract.add_argument(
        "--effort", default=None, help="Effort level (default xhigh for claude-opus-5-6)."
    )
    extract.add_argument("--source", default=None, help="Restrict to one slug.")
    extract.add_argument(
        "--study-only",
        action="store_true",
        help="Limit extraction to the fixed study feeds, even with a larger local registry.",
    )
    extract.add_argument("--limit", type=int, default=None)
    extract.add_argument("--parallel", type=int, default=4)
    extract.add_argument("--timeout", type=int, default=600)
    extract.add_argument(
        "--retry-empty",
        action="store_true",
        help=(
            "Dispatch again the episodes that produced zero pairs before "
            "(those with a <episode_id>.empty.json marker)."
        ),
    )

    extract.add_argument(
        "--run-id", default=None, help="Run identifier recorded on every output."
    )
    extract.add_argument(
        "--since", default=None, help="Only episodes published on or after this date."
    )
    extract.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Write outputs here instead of production, e.g. "
            "extraction_versions/<label> (relative to the podcasts directory) "
            "to keep a second model's extractions beside production."
        ),
    )

    catalog = subparsers.add_parser(
        "catalog",
        help="Index every extraction by episode and model configuration.",
    )
    catalog.add_argument(
        "action",
        choices=["sync", "report", "backfill", "purge-archive"],
        help=(
            "Use sync to rebuild the catalog, report to write a QA report, "
            "backfill to re-extract episodes, or purge-archive to remove "
            "archived results for one model and podcast."
        ),
    )
    catalog.add_argument("--backend", choices=["cli", "api"], default="cli")
    catalog.add_argument("--model", default=None, help="Target model.")
    catalog.add_argument("--effort", default=None, help="Target reasoning effort.")
    catalog.add_argument(
        "--replace-model", default=None, help="Model whose production files to replace."
    )
    catalog.add_argument("--podcast", default=None, help="purge-archive: podcast slug.")
    catalog.add_argument(
        "--empty-sha256", action="append",
        help="purge-archive: delete only empty markers with these exact SHA-256 digests.",
    )
    catalog.add_argument(
        "--order",
        choices=["recent", "podcast", "empty"],
        default="recent",
        help=(
            "Use recent to backfill missing results newest first, podcast to "
            "replace --replace-model's files one podcast at a time, or empty "
            "to retry production empty markers matching the target model, "
            "effort and current prompt."
        ),
    )
    catalog.add_argument(
        "--since", default=None, help="backfill: only episodes published on or after this date."
    )
    catalog.add_argument(
        "--until", default=None, help="backfill: only episodes published before this date."
    )
    catalog.add_argument(
        "--replace-on-empty",
        action="store_true",
        help=(
            "backfill: an empty reply replaces production too, archiving the old "
            "file; parked episodes are retried."
        ),
    )
    catalog.add_argument("--limit", type=int, default=10)
    catalog.add_argument("--parallel", type=int, default=4)
    catalog.add_argument("--timeout", type=int, default=600)
    catalog.add_argument(
        "--run-id", default=None,
        help="backfill: assign a run ID. purge-archive: only purge archived JSONL files "
        "whose current production replacement came from this run.",
    )
    catalog.add_argument(
        "--out-dir",
        default=None,
        help="report: directory for dated reports (default $LORACAST_DATA/reports/catalog).",
    )
    catalog.add_argument(
        "--compare-model",
        action="append",
        default=[],
        help="report: also count episodes extracted by this model at the target effort.",
    )
    catalog.add_argument(
        "--history-model", action="append", default=[],
        help="report: count distinct episodes for this model across all prompts and efforts.",
    )
    catalog.add_argument(
        "--months", type=int, default=12, help="report: months in the completion table."
    )

    train = subparsers.add_parser(
        "train", help="Build the dataset and fine-tune a LoRA adapter (mlx-lm)."
    )
    train.add_argument("--model", default=None, help="Base model identifier.")
    train.add_argument("--config", default=None, help="LoRA config YAML override.")
    train.add_argument("--adapter-dir", default=None)
    train.add_argument("--max-seq-length", type=int, default=2048)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--episode-groups", type=Path, default=None,
        help="Keep episodes and matched repeats together using frozen episode groups.",
    )

    eval_ = subparsers.add_parser(
        "eval", help="Score base vs adapter NLL on the test split."
    )
    eval_.add_argument("--model", default=None, help="Base model identifier.")
    eval_.add_argument("--adapter-dir", default=None)
    eval_.add_argument("--test-file", default=None)
    eval_.add_argument("--out-dir", default=None)
    eval_.add_argument("--limit", type=int, default=None)

    return parser


def main() -> None:
    args, passthrough = build_parser().parse_known_args()

    if args.command == "add":
        checkout = Path(__file__).resolve().parents[1]
        if not (checkout / "ops/history_add.py").is_file():
            raise SystemExit("loracast add needs a source checkout")
        sys.path.insert(0, str(checkout))
        from ops.history_add import main as add_podcasts

        raise SystemExit(add_podcasts(args.podcast, workers=args.workers))

    if args.command == "train":
        from .train.run import DEFAULT_MODEL, run_train

        podcasts = data_root() / "podcasts"
        raise SystemExit(
            run_train(
                examples_dir=podcasts / "training_examples",
                data_dir=data_root() / "combined",
                adapter_dir=Path(args.adapter_dir)
                if args.adapter_dir
                else data_root() / "adapters" / "run_001",
                model=args.model or DEFAULT_MODEL,
                config=Path(args.config) if args.config else None,
                max_seq_length=args.max_seq_length,
                seed=args.seed,
                extra_args=passthrough,
                episode_groups=args.episode_groups,
            )
        )

    if args.command == "eval":
        from .train import eval_score
        from .train.run import DEFAULT_MODEL

        adapter_dir = (
            Path(args.adapter_dir)
            if args.adapter_dir
            else data_root() / "adapters" / "run_001"
        )
        argv = [
            "--model", args.model or DEFAULT_MODEL,
            "--adapter-dir", str(adapter_dir),
            "--test-file",
            args.test_file or str(data_root() / "combined" / "test.jsonl"),
            "--out-dir", args.out_dir or str(adapter_dir),
        ]
        if args.limit is not None:
            argv += ["--limit", str(args.limit)]
        sys.argv = ["loracast-eval", *argv]
        eval_score.main()
        return

    if args.command == "catalog":
        from . import catalog

        podcasts = data_root() / "podcasts"
        state_db = podcasts / "state.sqlite3"
        if args.action == "sync":
            result = catalog.sync(podcasts, state_db)
        elif args.action == "report":
            if not args.model:
                raise SystemExit("report needs --model (the target configuration)")
            print(
                catalog.report(
                    podcasts,
                    catalog.target_key(args.model, args.backend, args.effort),
                    args.replace_model,
                    Path(args.out_dir) if args.out_dir
                    else data_root() / "reports" / "catalog",
                    compare_models=args.compare_model,
                    months=args.months,
                    history_models=args.history_model,
                )
            )
            return
        elif args.action == "backfill":
            if not args.model:
                raise SystemExit("backfill needs --model")
            if args.order == "podcast" and not args.replace_model:
                raise SystemExit("backfill --order podcast needs --replace-model")
            from .extract.backends import get_backend

            result = catalog.backfill(
                backend=get_backend(args.backend, args.model, args.effort),
                podcasts=podcasts,
                state_db=state_db,
                replace_model=args.replace_model,
                limit=args.limit,
                parallel=args.parallel,
                timeout_s=args.timeout,
                run_id=args.run_id,
                order=args.order,
                since=args.since,
                until=args.until,
                replace_on_empty=args.replace_on_empty,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            if result["episodes"] and not (result["replaced"] or result["empty"]):
                raise SystemExit("backfill replaced nothing; see the errors above")
            return
        else:
            if not (args.replace_model and args.podcast):
                raise SystemExit("purge-archive needs --replace-model and --podcast")
            result = catalog.purge_archive(
                podcasts, args.replace_model, args.podcast,
                run_id=args.run_id, empty_sha256=args.empty_sha256,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    if args.command == "extract":
        from .extract.backends import get_backend
        from .extract.run import run_extract

        podcasts = data_root() / "podcasts"
        stats = run_extract(
            backend=get_backend(args.backend, args.model, args.effort),
            db_path=podcasts / "state.sqlite3",
            out_root=podcasts / (args.out_dir or "training_examples"),
            source=args.source,
            study_only=args.study_only,
            limit=args.limit,
            parallel=args.parallel,
            timeout_s=args.timeout,
            retry_empty=args.retry_empty,
            run_id=args.run_id,
            since=args.since,
        )
        print(json.dumps(stats, indent=2, sort_keys=True))
        # No episode produced a pair, so the cause is systemic rather than a
        # bad transcript: an expired subscription, an exhausted rate limit, a
        # missing binary, or a backend that prints an error and exits 0 (that
        # one shows up as every episode empty, with the reply kept in its
        # .empty.json marker). Exit non-zero so a scheduler shows the run as
        # failed. A single empty episode is a normal outcome and stays
        # successful, as does any partial failure: extraction is idempotent
        # and failed episodes are retried on the next run.
        episodes = stats["episodes"]
        failed = stats["failed"]
        empty = stats.get("empty", 0)
        all_failed = bool(episodes) and failed == episodes
        none_succeeded = episodes >= 2 and failed + empty == episodes
        if all_failed or none_succeeded:
            raise SystemExit(
                f"no pairs from any of the {episodes} dispatched episode(s): "
                f"{failed} failed, {empty} empty; see the errors above and the "
                ".empty.json markers"
            )
        return

    from .ingest.registry import (
        default_registry_text,
        load_registry,
        user_registry_path,
    )

    if args.action == "init-registry":
        target = user_registry_path()
        if target.exists() and not args.force:
            raise SystemExit(
                f"registry already exists: {target}\n"
                "Edit it, or pass --force to overwrite it with the built-in "
                "example registry."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(default_registry_text(), encoding="utf-8")
        print(f"wrote registry: {target}")
        print("Edit it to add or remove sources, then run: loracast ingest run")
        return

    from .ingest import reports
    from .ingest.pipeline import PodcastPipeline

    try:
        config = load_registry(args.registry)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    pipeline = PodcastPipeline(config=config, root_dir=data_root() / "podcasts")

    if args.action == "reparse":
        stats = pipeline.reparse_official_site(
            source_slugs=args.source, dry_run=args.dry_run
        )
        # An episode whose saved page had no transcript body goes back to
        # acquisition; drop its empty-extraction marker so a transcript found
        # later is extracted rather than skipped.
        if not args.dry_run:
            out_root = data_root() / "podcasts" / "training_examples"
            for episode_id in stats["emptied_ids"]:
                for marker in out_root.glob(f"*/{episode_id}.empty.json"):
                    marker.unlink()
        print(json.dumps(stats, indent=2, sort_keys=True))
        return

    if args.action == "run":
        stats = pipeline.run(
            limit_per_source=args.limit_per_source,
            episode_limit=args.episode_limit,
            source_slugs=args.source,
            skip_asr=args.skip_asr,
        )
    elif args.action == "status":
        stats = reports.status(pipeline, source_slugs=args.source)
    else:
        stats = reports.export_manifest(pipeline, source_slugs=args.source)

    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
