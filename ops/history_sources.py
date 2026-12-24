"""Read the feed snapshot once and collect the transcript links for the staged episodes."""

from __future__ import annotations

import argparse
import fcntl
import time
from pathlib import Path

if __package__:
    from .history_verify import snapshot
else:
    from history_verify import snapshot

from loracast.ingest.db import connect
from loracast.ingest.fetch import StageTimeout, fetch_text, time_limit, utcnow
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.registry import load_registry
from loracast.ingest.store import upsert_episode
from loracast.ingest.syndicated import from_feed


def capture(root):
    """Create missing snapshots once. A resumed batch reuses the original files."""
    sources = load_registry(root / "history/registry.toml")["sources"]
    feeds = root / "feeds"
    feeds.mkdir(mode=0o700, exist_ok=True)
    for source in sources:
        path = feeds / (source["slug"] + ".xml")
        if path.exists():
            continue
        with time_limit(120):
            data = fetch_text(source["feed_url"])
        temp = path.with_suffix(".partial")
        temp.write_text(data, encoding="utf-8")
        temp.replace(path)


def read_snapshot(root):
    pipe = PodcastPipeline(
        load_registry(root / "history/registry.toml"), root / "history/podcasts"
    )
    db = connect(pipe.db_path)
    seeds = snapshot(root)
    with db:
        for entry in seeds.values():
            upsert_episode(db, entry)
            if not entry.feed_transcripts:
                db.execute(
                    "UPDATE episodes SET pull_status='asr_pending' WHERE episode_id=? AND pull_status='discovered'",
                    (entry.episode_id,),
                )
        if db.execute("SELECT count(*) FROM episodes").fetchone()[0] != len(seeds):
            raise ValueError("Unexpected episodes in staging")
    return pipe, db


def run(root):
    pipe, db = read_snapshot(root)
    rows = [
        dict(r)
        for r in db.execute(
            "SELECT * FROM episodes e WHERE e.pull_status!='transcript_ready' "
            "AND EXISTS (SELECT 1 FROM feed_transcripts l WHERE l.episode_id=e.episode_id) "
            "ORDER BY e.published_at DESC"
        )
    ]
    print(utcnow(), len(rows), "with transcript links", flush=True)
    good = 0
    for ep in rows:
        try:
            with time_limit(100):
                response = from_feed(pipe, db, pipe.get_source(ep["podcast_slug"]), ep)
        except StageTimeout:
            response = None
        if response:
            pipe._store_result(db, ep, "rss_transcript", response, response["content"])
            good += 1
            if good < 4 or good % 10 == 0:
                print(
                    utcnow(),
                    "ready",
                    good,
                    ep["episode_id"],
                    len(response["content"].split()),
                    flush=True,
                )
        else:
            db.execute(
                "UPDATE episodes SET pull_status='asr_pending' WHERE episode_id=?",
                (ep["episode_id"],),
            )
            print(utcnow(), "queued audio", ep["episode_id"], flush=True)
        db.commit()
        time.sleep(0.70)
    print(utcnow(), "complete", good, "of", len(rows), flush=True)
    db.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument(
        "--capture",
        action="store_true",
        help="Capture any missing RSS snapshots first.",
    )
    args = parser.parse_args()
    work = args.workspace.resolve()
    with (work / "history-sources.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.capture:
            capture(work)
        raise SystemExit(run(work))
