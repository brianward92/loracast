"""Finite, restartable audio transcription for a staged history. One SQLite writer."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import time
from concurrent import futures
from pathlib import Path

from loracast.ingest.db import connect
from loracast.ingest.fetch import StageTimeout, time_limit, utcnow
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.registry import load_registry
from loracast.ingest.store import record_attempt, write_raw_artifact

if __package__:
    from .history_audio import download_finished, file_name
else:
    from history_audio import download_finished, file_name


def initialize(threads):
    global recognizer
    import faster_whisper

    model = faster_whisper.WhisperModel(
        "base.en",
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        num_workers=1,
        local_files_only=True,
    )
    recognizer = faster_whisper.BatchedInferencePipeline(model=model)


def speech(path, beam):
    started = time.monotonic()
    try:
        with time_limit(1800):
            parts, audio = recognizer.transcribe(
                str(path),
                language="en",
                vad_filter=True,
                without_timestamps=True,
                batch_size=12,
                beam_size=beam,
                condition_on_previous_text=False,
                repetition_penalty=1.1,
                no_repeat_ngram_size=5,
            )
            lines = []
            for seg in parts:
                if seg.text.strip():
                    lines.append(
                        {
                            "start": round(seg.start, 2),
                            "end": round(seg.end, 2),
                            "text": seg.text.strip(),
                            "logprob": round(seg.avg_logprob, 4),
                        }
                    )
            text = "\n".join(s["text"] for s in lines)
            words = len(text.split())
            duration = float(audio.duration)
            wpm = words * 60 / max(duration, 1)
            if words < 20 or not 38 <= wpm <= 295:
                raise ValueError(f"review ASR length {words} words, {wpm:.1f} wpm")
            if duration > 120 and lines[-1]["end"] < duration * 0.79:
                raise ValueError("ASR missing tail")
            return {
                "text": text,
                "lines": lines,
                "seconds": round(duration, 2),
                "wpm": round(wpm, 1),
                "words": words,
                "elapsed": round(time.monotonic() - started, 2),
            }
    except (Exception, StageTimeout) as exc:  # noqa: BLE001 - isolate recognizer failures by episode
        return {"error": str(exc)[:260] or type(exc).__name__}


def persist(pipe, conn, ep, local, data, stats, beam):
    info = {"time": utcnow(), "show": ep["podcast_slug"], "id": ep["episode_id"]}
    if "error" in stats:
        record_attempt(
            conn,
            ep["episode_id"],
            "asr",
            ep["audio_url"],
            "error",
            error=stats["error"],
            audio_path=str(local),
            is_machine_generated=True,
        )
        conn.execute(
            "UPDATE episodes SET pull_status='asr_error', skip_reason=? WHERE episode_id=?",
            (stats["error"], ep["episode_id"]),
        )
        conn.commit()
        return dict(info, **stats)
    raw = write_raw_artifact(
        pipe.artifact_dir,
        ep,
        ".json",
        json.dumps(
            {"audio_sha256": data["sha256"], "segments": stats.pop("lines")},
            ensure_ascii=False,
        ),
        namespace="asr",
    )
    content = stats.pop("text")
    note = f"faster_whisper base.en batched int8 beam={beam} VAD; duration={stats['seconds']}s"
    result = {
        "source_url": ep["audio_url"],
        "source_type": "asr_faster_whisper",
        "resolution_note": note,
        "artifact_path": str(raw),
        "audio_path": str(local),
        "is_machine_generated": True,
    }
    record_attempt(
        conn,
        ep["episode_id"],
        "audio_archive",
        ep["audio_url"],
        "success",
        audio_path=str(local),
        content_hash=data["sha256"],
    )
    pipe._store_result(conn, ep, "asr", result, content)
    conn.commit()
    return dict(info, **stats)


def main(args):
    workspace = args.workspace.resolve()
    root = workspace / "history" / "podcasts"
    pipe = PodcastPipeline(load_registry(workspace / "history/registry.toml"), root)
    lock = (workspace / "history-asr.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    conn = connect(pipe.db_path)
    source = conn.execute(
        "SELECT * FROM episodes WHERE pull_status IN ('asr_pending','asr_error') "
        "ORDER BY published_at DESC,episode_id"
    )
    todo = {r["episode_id"]: dict(r) for r in source}
    downloads = {}
    running = {}
    gpu_complete = 0
    failures = 0
    completed = 0
    print(utcnow(), "waiting for", len(todo), "workers", args.workers, flush=True)
    (workspace / "downloads.jsonl").touch(exist_ok=True)
    with (
        (workspace / "downloads.jsonl").open() as stream,
        (workspace / "asr-outcomes.jsonl").open("a") as outcomes,
        futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=initialize,
            initargs=(args.threads,),
            mp_context=mp.get_context("spawn"),
        ) as pool,
    ):
        while todo or running:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(offset)
                    break
                entry = json.loads(line)
                if entry.get("state") == "ok":
                    downloads[entry["id"]] = entry
            for key in list(todo):
                if len(running) >= args.workers:
                    break
                if key not in downloads:
                    continue
                ep = todo[key]
                local = (
                    root / "audio" / ep["podcast_slug"] / file_name(key, downloads[key])
                )
                if not local.is_file():
                    continue
                # Keep ownership until the result has been committed. An optional
                # Metal worker can reserve the other files while this job runs.
                try:
                    lease = local.open("rb")
                except FileNotFoundError:
                    continue
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                if not local.is_file():
                    lease.close()
                    continue
                if (
                    hashlib.file_digest(lease, "sha256").hexdigest()
                    != downloads[key]["sha256"]
                ):
                    lease.close()
                    raise ValueError("bad input digest")
                running[pool.submit(speech, local, args.beam)] = (
                    todo.pop(key),
                    local,
                    downloads[key],
                    lease,
                )
            if not running or (completed and completed % 20 == 0):
                other = {
                    r[0]
                    for r in conn.execute(
                        "SELECT episode_id FROM episodes WHERE pull_status='transcript_ready' AND transcript_source_type='asr_parakeet_mlx'"
                    )
                }
                for key in other.intersection(todo):
                    todo.pop(key)
                    gpu_complete += 1
            if not running:
                if not args.follow or download_finished(workspace):
                    break
                time.sleep(5)
                continue
            done, _ = futures.wait(
                running, timeout=8, return_when=futures.FIRST_COMPLETED
            )
            for task in done:
                ep, local, row, lease = running.pop(task)
                with lease:
                    result = persist(
                        pipe, conn, ep, local, row, task.result(), args.beam
                    )
                failures += int("error" in result)
                completed += 1
                print(json.dumps(result), file=outcomes, flush=True)
                if completed <= 10 or completed % 10 == 0 or "error" in result:
                    print(
                        utcnow(),
                        completed,
                        "failed",
                        failures,
                        "remaining",
                        len(todo) + len(running),
                        result.get("error", result.get("elapsed")),
                        flush=True,
                    )
            if completed >= 4 and failures == completed:
                raise SystemExit("stopped after consecutive failures")
    print(
        utcnow(),
        "complete",
        completed,
        "failed",
        failures,
        "concurrent GPU",
        gpu_complete,
        "unavailable",
        len(todo),
        flush=True,
    )
    return int(bool(failures or todo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument(
        "--follow", action="store_true", help="Wait for in-progress audio downloads."
    )
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--beam", type=int, default=2)
    raise SystemExit(main(parser.parse_args()))
