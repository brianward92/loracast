"""Process one closed, staged history with bounded workers and quota-aware retries."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import fcntl
import hashlib
import json
import os
import re
import time
from pathlib import Path

from loracast.extract.backends import ClaudeCLIBackend
from loracast.extract.run import extract_one, iter_pending, load_spec, utc_now
from loracast.ingest.db import connect_readonly

QUOTA = re.compile(
    r"rate.?limit|usage.?limit|limit (?:reached|resets)|hit (?:your|the).*limit|quota|overloaded|\b429\b|resets? (?:at|in|\d)",
    re.I,
)
AUTH = re.compile(
    r"not logged in|invalid (?:api key|token)|authentication|access token expired|please run /login",
    re.I,
)


def extract(backend, spec, ep, run):
    t = time.monotonic()
    record = dict(show=ep["podcast_slug"], id=ep["episode_id"], started=utc_now())
    try:
        _, n = extract_one(backend, spec, ep, 1000, run)
        out_path = Path(ep["output_path"] if n else ep["empty_marker"])
        data = (
            json.loads(out_path.read_text().splitlines()[0])["source"]
            if n
            else json.loads(out_path.read_text())
        )
        if data["effort"] != backend.effort or data["model"] != backend.model:
            raise ValueError("unexpected model settings")
        if {s.split("[")[0] for s in data["resolved_models"]} != {backend.model}:
            raise ValueError("unexpected model response")
        transcript = Path(ep["transcript_path"]).read_text(encoding="utf-8")
        if data["transcript_sha256"] != hashlib.sha256(transcript.encode()).hexdigest():
            raise ValueError("transcript changed during extraction")
        record.update(
            state="ok" if n else "empty",
            pairs=n,
            model=data["model"],
            effort=data["effort"],
        )
    except Exception as exc:
        error = str(exc).replace("\n", " ")[:310]
        state = (
            "auth"
            if AUTH.search(error)
            else "quota"
            if QUOTA.search(error)
            else "error"
        )
        record.update(state=state, reason=error)
    return dict(record, finished=utc_now(), seconds=round(time.monotonic() - t, 2))


def run(args):
    if args.workers < 1:
        raise ValueError("positive worker count required")
    args.workspace = args.workspace.resolve()
    root = args.workspace / "history" / "podcasts"
    db = root / "state.sqlite3"
    output = root / "training_examples"
    lock = (args.workspace / "history-extract.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        raise SystemExit("Claude subscription is required")
    if os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("This run uses the subscription only")
    backend = ClaudeCLIBackend("claude-opus-5-6", "xhigh")
    spec = load_spec()
    run_id = "history-" + utc_now().replace(":", "")
    print(
        utc_now(),
        run_id,
        backend.model,
        backend.effort,
        hashlib.sha256(spec.encode()).hexdigest()[:10],
        flush=True,
    )
    held = {}
    failures = {}
    done = pairs = 0
    connections = connect_readonly(db)
    count = connections.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
    if count <= 0:
        raise SystemExit("empty input")
    with (
        (args.workspace / "extractions.jsonl").open("a") as log,
        futures.ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        active = {}
        stopping = None
        cooldown = 0
        probing = False
        while True:
            if stopping is None and (args.workspace / "pause-extraction").is_file():
                stopping = 0
            if stopping is not None and not active:
                print(utc_now(), "workers drained", stopping, flush=True)
                return stopping
            now = time.monotonic()
            capacity = 1 if probing else args.workers
            if stopping is None and now >= cooldown and len(active) < capacity:
                # Count before enumerating files to avoid missing the last arrival.
                ready = connections.execute(
                    "SELECT COUNT(*) FROM episodes WHERE pull_status='transcript_ready'"
                ).fetchone()[0]
                pending = iter_pending(db, output, None, None)
                busy = set(active.values())
                for ep in pending:
                    key = ep["episode_id"]
                    if (
                        key in busy
                        or failures.get(key, 0) >= 3
                        or held.get(key, 0) > now
                    ):
                        continue
                    active[pool.submit(extract, backend, spec, ep, run_id)] = key
                    busy.add(key)
                    if len(active) >= capacity:
                        break
                if not active:
                    if not pending and ready == count:
                        print(utc_now(), "all episodes complete", ready, flush=True)
                        return 0
                    audio_log = args.workspace / "history-asr.log"
                    gpu_log = args.workspace / "history-gpu.log"
                    finished = (
                        audio_log.exists()
                        and " complete " in audio_log.read_text()[-240:]
                        and (
                            not gpu_log.exists()
                            or " complete "
                            in gpu_log.read_text().strip().splitlines()[-1]
                        )
                    )
                    if ready == count or not args.follow or finished:
                        if not pending:
                            print(
                                utc_now(),
                                "finished available transcripts",
                                ready,
                                "of",
                                count,
                                flush=True,
                            )
                            return 2
                        if all(
                            failures.get(ep["episode_id"], 0) >= 3 for ep in pending
                        ):
                            print(
                                utc_now(), "held for review", len(pending), flush=True
                            )
                            return 3
            if not active:
                time.sleep(3 if now >= cooldown else min(15, cooldown - now))
                continue
            completed, _ = futures.wait(
                active, timeout=3, return_when=futures.FIRST_COMPLETED
            )
            for task in completed:
                del active[task]
                row = task.result()
                print(json.dumps(row), file=log, flush=True)
                state = row["state"]
                if state in {"ok", "empty"}:
                    if time.monotonic() >= cooldown:
                        probing = False
                    done += 1
                    pairs += row["pairs"]
                elif state == "quota":
                    if time.monotonic() >= cooldown:
                        cooldown = time.monotonic() + 1200
                        print(utc_now(), "quota pause 1200, then one probe", flush=True)
                    probing = True
                elif state == "auth":
                    print(utc_now(), "subscription authentication failed", flush=True)
                    stopping = 4
                else:
                    key = row["id"]
                    failures[key] = failures.get(key, 0) + 1
                    held[key] = time.monotonic() + 60 * failures[key]
                if done <= 8 or done % 10 == 0 or state != "ok":
                    print(
                        utc_now(),
                        row["show"],
                        row["id"],
                        state,
                        "done",
                        done,
                        "pairs",
                        pairs,
                        row.get("reason", "")[:175],
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument(
        "--follow", action="store_true", help="Wait for in-progress ASR."
    )
    parser.add_argument("--workers", type=int, default=3)
    raise SystemExit(run(parser.parse_args()))
