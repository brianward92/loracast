"""Optional local speech recognition in a separate, offline Apple Silicon runtime."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path

MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
REVISION = "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15"


def verify_model(directory):
    """Do not label another set of weights as the pinned model."""
    digests = {
        "model.safetensors": "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592",
        "config.json": "f320f1292511f34ec47f513755fe20fd01dbfc09a925d42730e66059a6e1ef4c",
        "tokenizer.model": "eacec2b0a77f336d4a2ca4a25a7047575d3c2b74de47e997f4c205126ed3135e",
        "tokenizer.vocab": "41130ff456706304a1adec782ccc9e003c4d417e8e324353d281be958cac4e17",
        "vocab.txt": "3cde1409fd78783a79b29ed4d32da57c746993856f7c8263bcb905d2e5839db7",
    }
    for name, digest in digests.items():
        with (directory / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected {name} for {MODEL} at {REVISION}")


def validate(lines, seconds, reported=None):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid decoded duration")
    if reported is not None and (
        not math.isfinite(reported)
        or reported <= 0
        or abs(seconds - reported) > max(8, reported * 0.01)
    ):
        raise ValueError("decoded duration mismatch")
    if any(not 0 <= item["start"] <= item["end"] <= seconds + 2 for item in lines):
        raise ValueError("invalid segment times")
    text = "\n".join(item["text"] for item in lines)
    n = len(text.split())
    if n < 20 or not 38 <= 60 * n / seconds <= 295:
        raise ValueError("implausible word count")
    if lines[-1]["end"] < seconds * 0.88 or lines[0]["start"] > 30:
        raise ValueError("missing start or tail")
    if any(
        b["start"] - a["end"] > 30 or b["start"] < a["start"] - 1
        for a, b in zip(lines, lines[1:])
    ):
        raise ValueError("time discontinuity")
    # Ignore very short repetitions such as a host's interjections.
    repeats = Counter(
        s["text"].casefold() for s in lines if len(s["text"].split()) >= 12
    )
    if repeats and max(repeats.values()) > 6:
        raise ValueError("repetitive ASR output")
    return text


def engine_home():
    return (
        Path(
            os.environ.get("LORACAST_PARAKEET_HOME", "~/.loracast/engines/parakeet-mlx")
        )
        .expanduser()
        .resolve()
    )


def transcribe(audio: Path, expected: int | None = None) -> dict:
    """Run the pinned model in an isolated process. Whisper can recover from failure."""
    root = engine_home()
    model = root / "model"
    binaries = root / "env/bin"
    verify_model(model)
    with audio.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    command = [
        str(binaries / "python"),
        "-I",
        str(Path(__file__).with_name("_tdt.py")),
        str(model),
        str(audio.resolve()),
    ]
    result = subprocess.run(
        command,
        cwd=root,
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=240,
        text=True,
        encoding="utf-8",
        env={
            "HOME": str(Path.home()),
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PATH": str(binaries) + os.pathsep + "/usr/bin:/bin",
        },
    )
    payload = json.loads(result.stdout)
    lines = payload["segments"]
    duration = float(payload["duration"])
    # Some distributors insert additional advertisements into the enclosure.
    if expected and duration < expected * 0.75:
        raise ValueError("recording substantially shorter than feed")
    text = validate(lines, duration)
    return {
        "content": text,
        "source_type": "asr_parakeet_mlx",
        "resolution_note": f"NVIDIA Parakeet TDT via {MODEL} ({REVISION}), MLX local greedy decoding",
        "is_machine_generated": True,
        "raw": {
            "audio_sha256": digest,
            "model": MODEL,
            "revision": REVISION,
            "segments": lines,
        },
    }
