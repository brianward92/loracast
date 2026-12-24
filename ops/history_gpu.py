"""Use local Metal for older pending audio while Whisper processes newest-first."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from loracast.ingest.db import connect
from loracast.ingest.fetch import utcnow
from loracast.ingest.parakeet import MODEL, REVISION, validate, verify_model
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.registry import load_registry
from loracast.ingest.store import record_attempt, write_raw_artifact

if __package__:
    from .history_audio import download_finished, file_name
else:
    from history_audio import download_finished, file_name


def ready_first(stream, depth, *, completed_first=False):
    """Submit bounded decode work ahead of inference, draining on stalls and exit."""
    if depth < 1:
        raise ValueError("positive prefetch depth required")
    buffer = deque()

    def take():
        if not completed_first:
            return buffer.popleft()
        done, _ = wait([task[-1] for task in buffer], return_when=FIRST_COMPLETED)
        index = next(i for i, task in enumerate(buffer) if task[-1] in done)
        task = buffer[index]
        del buffer[index]
        return task

    for task in stream:
        if task is None:
            if not buffer:
                time.sleep(2)
            while buffer:
                yield take()
            continue
        buffer.append(task)
        if len(buffer) >= 2 * depth:
            yield take()
    while buffer:
        yield take()


def reserve(root, ep, conn=None, *, receipt=None):
    """Move an unstarted enclosure out of the CPU worker's input directory."""
    slug, key = ep["podcast_slug"], ep["episode_id"]
    local = root / "audio" / slug / file_name(key, receipt or {})
    gpu = root / "audio/accelerated" / slug / local.name
    gpu.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if gpu.is_file():
        if local.exists():
            raise ValueError("duplicate audio reservation")
    else:
        with local.open("rb") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if conn is not None:
                row = conn.execute(
                    "SELECT pull_status FROM episodes WHERE episode_id=?", (key,)
                ).fetchone()
                if not row or row[0] != "asr_pending":
                    raise BlockingIOError("audio already processed")
            local.rename(gpu)
    return local, gpu


def prefetch(path, expected):
    from loracast.ingest._tdt import read_pcm

    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError("bad input digest")
    return read_pcm(path)


def save(pipe, db, ep, gpu, download, lines, text):
    key = ep["episode_id"]
    db.execute("BEGIN IMMEDIATE")
    try:
        state = db.execute(
            "SELECT pull_status FROM episodes WHERE episode_id=?", (key,)
        ).fetchone()[0]
        if state != "asr_pending":
            raise ValueError("unexpected ownership change")
        raw = write_raw_artifact(
            pipe.artifact_dir,
            ep,
            ".json",
            json.dumps(
                {
                    "audio_sha256": download["sha256"],
                    "model": MODEL,
                    "revision": REVISION,
                    "segments": lines,
                },
                ensure_ascii=False,
            ),
            namespace="asr",
        )
        result = {
            "source_url": ep["audio_url"],
            "source_type": "asr_parakeet_mlx",
            "resolution_note": f"NVIDIA Parakeet TDT via {MODEL} ({REVISION}), MLX local greedy decoding",
            "artifact_path": str(raw),
            "audio_path": str(gpu),
            "is_machine_generated": True,
        }
        record_attempt(
            db,
            key,
            "audio_archive",
            ep["audio_url"],
            "success",
            audio_path=str(gpu),
            content_hash=download["sha256"],
        )
        pipe._store_result(db, ep, "asr", result, text)
        db.commit()
    except BaseException:
        db.rollback()
        raise


def _load_model(model_path, batch):
    from loracast.ingest._tdt import BatchASR

    return BatchASR(model_path, batch=batch)


def _init_worker(model_path, batch):
    # Spawn gives each worker its own Metal context. Only the parent opens
    # the episode database, reserves audio, validates results and writes files.
    global _worker_model
    _worker_model = _load_model(model_path, batch)


def _recognize(gpu, digest):
    pcm = prefetch(gpu, digest)
    return _worker_model.transcribe(gpu, pcm)


def main(
    work, model_path, keep, limit, *, follow=False, prefetch_workers=1,
    gpu_workers=1, decoder_batch=48,
):
    if gpu_workers not in (1, 2, 3) or decoder_batch not in (48, 96):
        raise ValueError("unsupported number of GPU workers or decoder batch size")
    if prefetch_workers not in (1, 2, 3):
        raise ValueError("unsupported prefetch depth")
    work = work.resolve()
    lock = (work / "history-gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root = work / "history/podcasts"
    pipe = PodcastPipeline(load_registry(work / "history/registry.toml"), root)
    conn = connect(pipe.db_path)
    if keep < 0 or (limit is not None and limit < 1):
        raise ValueError("expected nonnegative buffer and positive limit")
    verify_model(model_path)
    parallel = gpu_workers > 1
    if parallel:
        pool = ProcessPoolExecutor(
            max_workers=gpu_workers, mp_context=mp.get_context("spawn"),
            initializer=_init_worker, initargs=(model_path, decoder_batch),
        )
    else:
        asr = _load_model(model_path, decoder_batch)
        pool = ThreadPoolExecutor(max_workers=prefetch_workers)
    progress = 0
    log_path = work / "gpu-outcomes.jsonl"
    bad = set()
    if log_path.is_file():
        for line in log_path.read_text().splitlines():
            entry = json.loads(line)
            if "fallback" in entry:
                bad.add(entry["id"])
    previous_errors = len(bad)
    start = time.monotonic()
    duration = 0
    print(utcnow(), "GPU ready", MODEL, flush=True)
    with (
        pool,
        (work / "gpu-outcomes.jsonl").open("a") as outcomes,
    ):

        def candidates():
            seen = set(bad)
            while True:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE pull_status='asr_pending' ORDER BY published_at DESC,episode_id"
                ).fetchall()
                if len(rows) <= keep:
                    break
                successes = {}
                ledger = work / "downloads.jsonl"
                for line in ledger.read_text().splitlines() if ledger.exists() else []:
                    if not line.endswith("}"):
                        continue
                    d = json.loads(line)
                    if d["state"] == "ok":
                        successes[d["id"]] = d
                # Keep a buffer of newer jobs for concurrently active CPU workers.
                options = [
                    dict(r)
                    for r in reversed(rows[keep:])
                    if r["episode_id"] in successes and r["episode_id"] not in seen
                ]
                counts = Counter(r["podcast_slug"] for r in options)
                options.sort(
                    key=lambda r: (
                        not (
                            root
                            / "audio/accelerated"
                            / r["podcast_slug"]
                            / file_name(r["episode_id"], successes[r["episode_id"]])
                        ).is_file(),
                        counts[r["podcast_slug"]] > 2,
                    )
                )
                if not options:
                    if (
                        follow
                        and not (work / "pause-gpu").is_file()
                        and not download_finished(work)
                    ):
                        yield None
                        continue
                    break
                for ep in options[: min(16, len(rows) - keep)]:
                    if limit and len(seen) - previous_errors >= limit:
                        return
                    if (work / "pause-gpu").is_file():
                        return
                    n = conn.execute(
                        "SELECT count(*) FROM episodes WHERE pull_status='asr_pending'"
                    ).fetchone()[0]
                    if n <= keep:
                        return
                    key = ep["episode_id"]
                    seen.add(key)
                    try:
                        local, gpu = reserve(root, ep, conn, receipt=successes[key])
                    except (FileNotFoundError, BlockingIOError):
                        continue
                    dl = successes[key]
                    job = _recognize if parallel else prefetch
                    submitted = time.monotonic()
                    yield ep, local, gpu, dl, submitted, pool.submit(job, gpu, dl["sha256"])

        depth = max(prefetch_workers, gpu_workers)
        for ep, local, gpu, dl, submitted, future in ready_first(
            candidates(), depth, completed_first=parallel
        ):
            t = submitted if parallel else time.monotonic()
            rec = {
                "show": ep["podcast_slug"],
                "id": ep["episode_id"],
                "method": "asr_parakeet_mlx",
            }
            try:
                if parallel:
                    lines, seconds = future.result()
                else:
                    lines, seconds = asr.transcribe(gpu, future.result())
                text = validate(lines, seconds, dl["duration"])
            except BrokenProcessPool:
                # Leave reservations intact for restart, as for a parent crash.
                raise
            except Exception as exc:  # noqa: BLE001 - return invalid GPU results to the CPU queue
                if not local.exists() and gpu.exists():
                    gpu.rename(local)
                bad.add(ep["episode_id"])
                rec.update(
                    error=str(exc)[:160], fallback="asr_faster_whisper", time=utcnow()
                )
                print(json.dumps(rec), file=outcomes, flush=True)
                print(utcnow(), "returned to CPU", rec["id"], rec["error"], flush=True)
                if len(bad) - previous_errors >= 5 and not progress:
                    raise SystemExit("GPU validation failure")
                continue
            save(pipe, conn, ep, gpu, dl, lines, text)
            progress += 1
            duration += seconds
            rec.update(
                time=utcnow(),
                seconds=round(seconds, 2),
                words=len(text.split()),
                wpm=round(60 * len(text.split()) / seconds, 1),
                elapsed=round(time.monotonic() - t, 2),
            )
            print(json.dumps(rec), file=outcomes, flush=True)
            if progress <= 5 or progress % 20 == 0:
                print(
                    utcnow(),
                    "saved",
                    progress,
                    "fallback",
                    len(bad),
                    "speed",
                    round(duration / (time.monotonic() - start), 1),
                    flush=True,
                )
    print(utcnow(), "complete", progress, "fallback", len(bad), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--keep", type=int, default=24)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--follow", action="store_true", help="Wait for in-progress downloads."
    )
    parser.add_argument("--prefetch-workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--gpu-workers", type=int, choices=(1, 2, 3), default=1,
        help="Local model processes sharing one reservation queue and database writer.",
    )
    parser.add_argument(
        "--decoder-batch", type=int, choices=(48, 96), default=48,
        help="Maximum windows per decoder batch. Encoder batches stay at 48.",
    )
    args = parser.parse_args()
    main(
        args.workspace,
        args.model,
        args.keep,
        args.limit,
        follow=args.follow,
        prefetch_workers=args.prefetch_workers,
        gpu_workers=args.gpu_workers,
        decoder_batch=args.decoder_batch,
    )
