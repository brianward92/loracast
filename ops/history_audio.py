"""Read original and compact recordings from a private history ledger."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path

MAX_SOURCE_BYTES = 1024**3
COMPACT = {"codec": "libopus", "rate": 40_000, "channels": 1}


def file_name(key, receipt):
    """Keep file extensions under application control, never from an enclosure URL."""
    codec = receipt.get("codec")
    if codec is None:
        return key + ".mp3"
    if codec != "libopus":
        raise ValueError("unknown recording codec")
    return key + ".opus"


def checked_stream(source, sink, limit):
    digest = hashlib.sha256()
    count = 0
    while chunk := source.read(256 * 1024):
        count += len(chunk)
        if count > limit:
            raise ValueError("enclosure exceeded size limit")
        digest.update(chunk)
        sink.write(chunk)
    length = source.headers.get("Content-Length")
    if not count or length and count != int(length):
        raise ValueError("incomplete response")
    return {"original_bytes": count, "original_sha256": digest.hexdigest()}


def encode(source, target: Path, ffmpeg):
    """Stream one HTTPS response into a speech archive without retaining raw audio."""
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-filter_threads",
        "1",
        "-filter_complex_threads",
        "1",
        "-threads",
        "1",
        "-protocol_whitelist",
        "pipe",
        "-i",
        "pipe:0",
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-map_metadata",
        "-1",
        "-c:a",
        "libopus",
        "-vbr",
        "constrained",
        "-b:a",
        str(COMPACT["rate"]),
        "-application",
        "voip",
        "-compression_level",
        "4",
        "-threads",
        "1",
        "-f",
        "opus",
        "-n",
        str(target),
    ]
    with (
        tempfile.TemporaryFile() as err,
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=err,
        ) as proc,
    ):
        try:
            with proc.stdin as sink:
                source_stats = checked_stream(source, sink, MAX_SOURCE_BYTES)
            if proc.wait(timeout=90):
                raise ValueError("audio encoding failed")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise
    return {**COMPACT, **source_stats}


def download_finished(workspace):
    """A completed earlier attempt does not mark a resumed batch as finished."""
    log = workspace / "audio-download.log"
    if not log.exists():
        return False
    with log.open("rb") as handle:
        handle.seek(max(0, handle.seek(0, 2) - 1024))
        return b" done " in handle.read().rstrip().rpartition(b"\n")[-1]
