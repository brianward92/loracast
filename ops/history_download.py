"""Download missing RSS enclosures from frozen feed snapshots for a bounded backfill."""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import deque
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from loracast.ingest.db import connect_readonly

if __package__:
    from .history_audio import COMPACT, checked_stream, encode, file_name
    from .history_verify import snapshot
else:
    from history_audio import COMPACT, checked_stream, encode, file_name
    from history_verify import snapshot

from loracast.ingest.fetch import utcnow


FLOOR = 65 * 1024**3


def low_disk(root):
    return shutil.disk_usage(root).free < FLOOR


def shortest_allowed(seconds):
    """Feeds may count up to about three minutes of ads missing from this copy."""
    seconds = seconds or 0
    return max(12, min(seconds * 0.78, max(seconds * 0.5, seconds - 200)))


def validate(path, seconds):
    import av

    with av.open(str(path)) as media:
        if not media.streams.audio or not media.duration:
            raise ValueError("no measurable audio")
        duration = media.duration / av.time_base
        if duration < shortest_allowed(seconds):
            raise ValueError(f"short audio {duration:.0f}s expected {seconds}s")
        return round(duration, 2)


def fetch(job, *, ffmpeg=None):
    root, seed = job
    directory = root / "audio" / seed.podcast_slug
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    result = {
        "show": seed.podcast_slug,
        "id": seed.episode_id,
        "seconds": seed.duration_seconds,
        "start": utcnow(),
    }
    target = directory / file_name(seed.episode_id, COMPACT if ffmpeg else {})
    try:
        if target.is_symlink():
            raise ValueError("unexpected audio link")
        if not target.exists():
            url = seed.audio_url or ""
            if url.startswith("http://"):
                url = "https://" + url[len("http://") :]
            if urlsplit(url).scheme != "https":
                raise ValueError("missing HTTPS enclosure")
            req = Request(
                url,
                headers={
                    "User-Agent": "LoRACast/0.1 podcast client",
                    "Accept": "audio/*",
                },
            )
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                partial = Path(scratch) / target.name
                with urlopen(req, timeout=65) as response:
                    if (
                        response.status != 200
                        or response.headers.get_content_type().startswith("text/")
                    ):
                        raise ValueError("unusable audio response")
                    if ffmpeg:
                        result.update(encode(response, partial, ffmpeg))
                    else:
                        with partial.open("xb") as stream:
                            checked_stream(response, stream, 512 * 1024**2)
                result["duration"] = validate(partial, seed.duration_seconds)
                os.link(partial, target)
        elif ffmpeg:
            raise ValueError("compact recording without matching receipt")
        else:
            result["duration"] = validate(target, seed.duration_seconds)
        with target.open("rb") as audio:
            result.update(
                bytes=target.stat().st_size,
                sha256=hashlib.file_digest(audio, "sha256").hexdigest(),
            )
        result["state"] = "ok"
    except Exception as exc:  # noqa: BLE001 - record one failure and keep independent jobs running
        result.update(state="error", reason=f"{type(exc).__name__} {str(exc)[:140]}")
    result["end"] = utcnow()
    return result


def listing(work):
    seeds = snapshot(work)
    with closing(connect_readonly(work / "history/podcasts/state.sqlite3")) as db:
        rows = db.execute(
            "SELECT episode_id FROM episodes WHERE pull_status IN ('asr_pending','asr_error') ORDER BY published_at DESC"
        )
        queues = {}
        for (key,) in rows:
            seed = seeds[key]
            queues.setdefault(seed.podcast_slug, deque()).append(seed)
    while any(queues.values()):
        for queue in queues.values():
            if queue:
                yield queue.popleft()


def remaining(workspace):
    """Resume by ID even when a concurrent ASR worker has moved the input."""
    workspace = workspace.resolve()
    root = workspace / "history/podcasts"
    finished = {}
    ledger = workspace / "downloads.jsonl"
    if ledger.exists():
        with ledger.open(encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                if row.get("state") == "ok":
                    finished[row["id"]] = row
    for episode in listing(workspace):
        receipt = finished.get(episode.episode_id)
        if receipt is None:
            yield root, episode
            continue
        name = file_name(episode.episode_id, receipt)
        paths = [
            root / "audio" / sub / episode.podcast_slug / name
            for sub in ("", "accelerated", "offload")
        ]
        if receipt["show"] != episode.podcast_slug or not any(
            p.is_file() for p in paths
        ):
            raise ValueError("download ledger does not match archived audio")


def dispatch(pool, jobs, workers, ffmpeg, workspace):
    """Keep available slots filled without queuing the whole batch."""
    pending = iter(jobs)
    running = {}
    waiting = False
    while True:
        while len(running) < workers and not (workspace / "pause-download").is_file():
            if low_disk(workspace):
                # Record active downloads first, then wait for space.
                if running:
                    break
                if not waiting:
                    print(utcnow(), "waiting for disk space", flush=True)
                waiting = True
                time.sleep(30)
                continue
            waiting = False
            job = next(pending, None)
            if job is None:
                break
            running[pool.submit(fetch, job, ffmpeg=ffmpeg)] = job
            time.sleep(0.12)
        if not running:
            return
        done, _ = concurrent.futures.wait(
            running, return_when=concurrent.futures.FIRST_COMPLETED
        )
        for entry in done:
            yield running.pop(entry), entry.result()


def run(args):
    if args.workers < 1:
        raise ValueError("expected at least one download worker")
    ffmpeg = None
    if getattr(args, "compact", False):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise SystemExit("ffmpeg with libopus is required for compact audio")
    todo = list(remaining(args.workspace))
    total = len(todo)
    if ffmpeg:
        # A crash can leave a recording without its receipt. Fetch it again.
        for root, seed in todo:
            name = file_name(seed.episode_id, COMPACT)
            (root / "audio" / seed.podcast_slug / name).unlink(missing_ok=True)
    print(utcnow(), "total enclosures", total, flush=True)
    with (
        (args.workspace / "downloads.jsonl").open("a") as log,
        concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        for attempt in range(3):
            if not todo:
                break
            if attempt:
                time.sleep(30 * attempt)
            failed = []
            results = dispatch(pool, todo, args.workers, ffmpeg, args.workspace)
            for count, (job, row) in enumerate(results, 1):
                print(json.dumps(row), file=log, flush=True)
                if row["state"] == "error":
                    failed.append(job)
                    print(utcnow(), row["show"], row["id"], row["reason"], flush=True)
                if count == 1 or count % 20 == 0:
                    print(
                        utcnow(),
                        "attempt",
                        attempt + 1,
                        count,
                        "of",
                        len(todo),
                        "errors",
                        len(failed),
                        flush=True,
                    )
            if (args.workspace / "pause-download").is_file():
                print(utcnow(), "paused", flush=True)
                return 0
            todo = failed
    print(utcnow(), "done", total - len(todo), "missing", len(todo), flush=True)
    return int(bool(todo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Stream to mono Opus instead of retaining the original audio.",
    )
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    with (args.workspace / "audio-download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(run(args))
