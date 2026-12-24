"""Merge audited history. Default to a rehearsal on a database copy."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path

from loracast.catalog import _catalog_lock
from loracast.ingest.db import connect, connect_readonly
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.registry import load_registry

if __package__:
    from .history_verify import require, skipped_episodes, snapshot, verify
else:
    from history_verify import require, skipped_episodes, snapshot, verify

TABLES = ("episodes", "episode_transcripts", "transcript_attempts", "feed_transcripts")


def save_snapshot(source, target):
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not target.exists(), "snapshot already exists")
    with (
        closing(connect_readonly(source)) as src,
        closing(sqlite3.connect(target)) as dest,
    ):
        src.backup(dest)
        require(
            dest.execute("PRAGMA quick_check").fetchone()[0] == "ok", "invalid backup"
        )


def destination_path(rel):
    """Remove the temporary audio reservation directory when installing files."""
    if (
        len(rel.parts) == 4
        and rel.parts[0] == "audio"
        and rel.parts[1] in {"accelerated", "offload"}
    ):
        return Path("audio", *rel.parts[2:])
    return rel


def remap(value, src, dest):
    if value is None:
        return None
    path = Path(value)
    require(
        path.resolve().is_relative_to(src) and path.is_file() and not path.is_symlink(),
        "staged file missing or outside its tree",
    )
    return str(dest / destination_path(path.resolve().relative_to(src)))


def check_destination(dest, rel):
    path = dest / rel
    require(
        path.parent.resolve() == path.parent, "destination contains a symbolic link"
    )
    require(not path.exists() and not path.is_symlink(), "destination collision")
    if rel.parts[0] == "training_examples":
        key = path.name.partition(".")[0]
        other = path.with_name(
            key + (".empty.json" if path.suffix == ".jsonl" else ".jsonl")
        )
        require(
            not other.exists() and not other.is_symlink(), "other extraction exists"
        )


def prepare(work, target, scratch, *, registered=False, library=None):
    """Copy mutable files. Share verified, immutable audio on the same volume."""
    src = work / "history/podcasts"
    dest = target / "podcasts"
    staged = scratch / "prepared"
    original = (target / "registry.toml").read_bytes()
    live = load_registry(target / "registry.toml")["sources"]
    new = load_registry(work / "history/registry.toml")["sources"]
    if registered:
        new_registry = None
        combined = live
        snapshot(work, registered=target / "registry.toml")
    else:
        additions = (work / "history/registry.toml").read_bytes()
        new_registry = scratch / "registry.next.toml"
        new_registry.write_bytes(original + b"\n\n" + additions + b"\n")
        combined = load_registry(new_registry)["sources"]
        require(combined == live + new, "registry mismatch")
    require(len({s["feed_url"] for s in combined}) == len(combined), "duplicate feed")
    slugs = {s["slug"] for s in new}
    installs = set()
    files = set()
    rows = {}
    skipped = skipped_episodes(work)
    with closing(connect_readonly(src / "state.sqlite3")) as db:
        for table in TABLES:
            rows[table] = []
            for record in db.execute(f"SELECT * FROM {table}"):
                row = dict(record)
                if row["episode_id"] in skipped:
                    continue
                if table == "transcript_attempts":
                    row.pop("id")
                for key, value in list(row.items()):
                    if key.endswith("_path") and value is not None:
                        row[key] = remap(value, src, dest)
                        files.add(Path(value).resolve().relative_to(src))
                rows[table].append(row)
    ids = {row["episode_id"]: row["podcast_slug"] for row in rows["episodes"]}
    require(
        {row["podcast_slug"] for row in rows["episodes"]} == slugs, "unexpected shows"
    )
    require(
        all(row["episode_id"] in ids for batch in rows.values() for row in batch),
        "orphan record",
    )
    for record in rows["episodes"]:
        folder = Path("training_examples") / record["podcast_slug"]
        key = record["episode_id"]
        name = key + ".jsonl"
        if not (src / folder / name).is_file():
            name = key + ".empty.json"
        files.add(folder / name)
    for rel in sorted(files):
        require(
            ids.get(rel.name.partition(".")[0]) == rel.parent.name,
            "unrecognized staged path",
        )
        require(
            rel.parts[0]
            in {
                "artifacts",
                "audio",
                "transcripts",
                "transcript_metadata",
                "training_examples",
            },
            "unsupported artifact",
        )
        first = src / rel
        rel = destination_path(rel)
        out = staged / rel
        require(not out.exists(), "duplicate staged destination")
        if registered:
            check_destination(dest, rel)
            if library is not None and library != dest:
                check_destination(library, rel)
        else:
            require(not (dest / rel.parent).exists(), "show directory already exists")
        require(
            (dest / rel.parent).resolve().is_relative_to(dest),
            "destination outside library",
        )
        out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        installs.add(rel if registered else rel.parent)
        if rel.parts[0] == "audio":
            os.link(first, out)
        elif rel.parts[0] == "transcript_metadata":
            metadata = json.loads(first.read_text())
            for field in ("artifact_path", "audio_path"):
                metadata[field] = remap(metadata.get(field), src, dest)
            out.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        else:
            shutil.copy2(first, out)
    return original, new_registry, rows, sorted(installs)


def merge_rows(db, rows):
    for table in TABLES:
        batch = rows[table]
        if not batch:
            continue
        columns = tuple(batch[0])
        known = {r["name"] for r in db.execute(f"PRAGMA table_info({table})")}
        require(set(columns) <= known, f"schema mismatch {table}")
        marks = ",".join("?" for column in columns)
        before = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        db.executemany(
            f"INSERT INTO {table} ({','.join(columns)}) VALUES ({marks})",
            (tuple(r[key] for key in columns) for r in batch),
        )
        after = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        require(after == before + len(batch), f"row count mismatch {table}")
    require(
        db.execute("PRAGMA quick_check").fetchone()[0] == "ok", "integrity check failed"
    )


def migrate(work, target, scratch, *, registered=False, library=None):
    dest = target / "podcasts"
    pipe = PodcastPipeline(load_registry(target / "registry.toml"), dest)
    original, new_registry, rows, installs = prepare(
        work, target, scratch, registered=registered, library=library
    )
    registry = target / "registry.toml"
    installed = []
    with pipe._writer_lock("history"), _catalog_lock(dest):
        require(
            registry.read_bytes() == original, "registry changed during preparation"
        )
        (scratch / "registry.before.toml").write_bytes(original)
        save_snapshot(pipe.db_path, scratch / "state.before.sqlite3")
        with closing(connect(pipe.db_path)) as db:
            registry_installed = False
            try:
                db.execute("BEGIN IMMEDIATE")
                merge_rows(db, rows)
                for rel in installs:
                    directory = dest / rel
                    if registered:
                        check_destination(dest, rel)
                        directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        os.link(scratch / "prepared" / rel, directory)
                        installed.append(rel)
                        continue
                    require(
                        not directory.exists() and not directory.is_symlink(),
                        "destination collision",
                    )
                    directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    (scratch / "prepared" / rel).rename(directory)
                    installed.append(rel)
                require(
                    registry.read_bytes() == original, "registry changed during merge"
                )
                if registered:
                    check = verify(work, dest, registered=True, connection=db)
                    require(
                        check["complete"], "installed history could not be verified"
                    )
                    require(
                        registry.read_bytes() == original,
                        "registry changed during verification",
                    )
                else:
                    new_registry.replace(registry)
                    registry_installed = True
                db.commit()
            except BaseException:
                db.rollback()
                if registry_installed:
                    restore = scratch / "registry.restore.toml"
                    restore.write_bytes(original)
                    restore.replace(registry)
                for rel in reversed(installed):
                    if registered:
                        # Reclaim only the links we installed, never a replacement.
                        if (
                            (dest / rel).is_file()
                            and not (dest / rel).is_symlink()
                            and (dest / rel).samefile(scratch / "prepared" / rel)
                        ):
                            saved = scratch / "rolled-back" / rel
                            saved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                            (dest / rel).rename(saved)
                    else:
                        (dest / rel).rename(scratch / "prepared" / rel)
                raise
    return {table: len(batch) for table, batch in rows.items()}


def run(work, destination, *, apply=False, registered=False):
    work = work.resolve()
    destination = destination.resolve()
    require(
        not work.is_relative_to(destination / "podcasts"),
        "workspace must be outside library",
    )
    require(destination != work / "history", "cannot merge into staging")
    require(
        (destination / "podcasts/state.sqlite3").is_file()
        and (destination / "registry.toml").is_file(),
        "existing library required",
    )
    require(
        work.stat().st_dev == (destination / "podcasts").stat().st_dev,
        "same volume required",
    )
    with ExitStack() as stack:
        for name in (
            "history-extract",
            "history-retry",
            "history-asr",
            "history-gpu",
            "history-aux",
            "audio-download",
            "history-sources",
            "history-promotion",
        ):
            lock = stack.enter_context((work / (name + ".lock")).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = verify(work, check_audio=True)
        require(receipt["complete"], "staged history incomplete or invalid")
        prefix = "applied-" if apply else "preview-"
        scratch = Path(tempfile.mkdtemp(prefix=prefix, dir=work))
        (scratch / "verified.json").write_text(json.dumps(receipt, indent=2) + "\n")
        target = destination
        if not apply:
            target = scratch / "rehearsal"
            target.mkdir(mode=0o700)
            shutil.copy2(destination / "registry.toml", target / "registry.toml")
            save_snapshot(
                destination / "podcasts/state.sqlite3",
                target / "podcasts/state.sqlite3",
            )
        counts = migrate(
            work,
            target,
            scratch,
            registered=registered,
            library=destination / "podcasts",
        )
        result = verify(work, target / "podcasts", registered=registered)
        require(
            result["complete"] and result["by_show"] == receipt["by_show"],
            "post-merge verification failed",
        )
        result.update(
            applied=apply, registered=registered, inserted=counts, receipt=str(scratch)
        )
        (scratch / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--registered",
        action="store_true",
        help="Add history before each existing source's publication cutoff.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.workspace,
                args.destination,
                apply=args.apply,
                registered=args.registered,
            ),
            indent=2,
        )
    )
