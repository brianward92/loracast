"""Check the per-feed decoder choice, offline process and CPU recovery."""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from loracast.ingest import parakeet, strategies
from loracast.ingest.adapters import EpisodeSeed
from loracast.ingest.db import connect
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.registry import load_registry
from loracast.ingest.store import upsert_episode

TEXT = (
    "Shipping prices rose after bad weather in the North Atlantic delayed deliveries to several ports. "
    * 5
).strip()
AUDIO = b"synthetic audio"
RESULT = {"duration": 30, "segments": [{"start": 0, "end": 30, "text": TEXT}]}


class TestLocalSpeech(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = {
            "name": "Local",
            "slug": "local",
            "feed_url": "https://example.org/feed",
            "adapter": "rss_html",
        }
        self.pipe = PodcastPipeline({"sources": [self.cfg]}, self.root)
        self.url = "https://example.org/episode.mp3"
        self.seed = EpisodeSeed(
            "local",
            "abc",
            "Trade",
            "2025-01-01",
            "https://example.org/page",
            self.url,
            "one",
            30,
        )
        self.fetch = patch.object(self.pipe, "fetch_bytes", return_value=AUDIO)
        self.download = self.fetch.start()
        self.addCleanup(self.fetch.stop)

    def decode(self):
        with closing(connect(self.pipe.db_path)) as db, db:
            upsert_episode(db, self.seed)
            episode = dict(db.execute("SELECT * FROM episodes").fetchone())
            state = self.pipe._run_asr_episode(db, episode)
            row = dict(db.execute("SELECT * FROM episodes").fetchone())
            attempts = [
                dict(r)
                for r in db.execute("SELECT * FROM transcript_attempts ORDER BY id")
            ]
            return state, row, attempts

    def test_isolated_engine(self):
        self.cfg["asr_backend"] = "parakeet_mlx"
        with (
            patch.dict(
                os.environ,
                {
                    "ANTHROPIC_API_KEY": "sentinel",
                    "LORACAST_PARAKEET_HOME": str(self.root),
                },
            ),
            patch.object(parakeet, "verify_model") as verify,
            patch.object(
                parakeet.subprocess,
                "run",
                return_value=SimpleNamespace(stdout=json.dumps(RESULT)),
            ) as invoke,
            patch.object(strategies, "load_whisper_model") as cpu,
        ):
            state, row, attempts = self.decode()
        self.assertEqual(state, "transcript_ready")
        self.assertEqual(row["transcript_source_type"], "asr_parakeet_mlx")
        self.assertEqual(row["transcript_source_url"], self.url)
        self.assertEqual(Path(row["transcript_path"]).read_text().strip(), TEXT)
        artifact = json.loads(Path(row["raw_path"]).read_text())
        self.assertEqual(artifact["model"], parakeet.MODEL)
        self.assertEqual(artifact["revision"], parakeet.REVISION)
        self.assertEqual(artifact["segments"], RESULT["segments"])
        self.assertEqual(artifact["audio_sha256"], hashlib.sha256(AUDIO).hexdigest())
        self.assertEqual(attempts[0]["content_hash"], artifact["audio_sha256"])
        self.assertNotIn("ANTHROPIC_API_KEY", invoke.call_args.kwargs["env"])
        self.assertEqual(invoke.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
        self.assertIn("-I", invoke.call_args.args[0])
        verify.assert_called_once()
        cpu.assert_not_called()
        self.download.assert_called_once_with(self.url)

    def test_whisper_is_default(self):
        with (
            patch.object(parakeet, "transcribe") as gpu,
            patch.object(
                strategies, "load_whisper_model", return_value=object()
            ) as cpu,
            patch.object(
                strategies,
                "transcribe_audio",
                return_value={
                    "content": TEXT,
                    "source_type": "asr_faster_whisper",
                    "is_machine_generated": True,
                },
            ),
        ):
            state, row, _ = self.decode()
        self.assertEqual(state, "transcript_ready")
        self.assertEqual(row["transcript_source_type"], "asr_faster_whisper")
        gpu.assert_not_called()
        cpu.assert_called_once_with("base.en")

    def test_timeout_reuses_audio_and_records_both_attempts(self):
        self.cfg.update(asr_backend="parakeet_mlx", asr_model="small.en")
        with (
            patch.object(
                parakeet,
                "transcribe",
                side_effect=subprocess.TimeoutExpired("hidden", 240),
            ) as gpu,
            patch.object(
                strategies, "load_whisper_model", return_value=object()
            ) as cpu,
            patch.object(
                strategies,
                "transcribe_audio",
                return_value={
                    "content": TEXT,
                    "source_type": "asr_faster_whisper",
                    "is_machine_generated": True,
                },
            ) as transcribe,
        ):
            state, row, attempts = self.decode()
        self.assertEqual(state, "transcript_ready")
        self.assertEqual(row["transcript_source_type"], "asr_faster_whisper")
        self.download.assert_called_once_with(self.url)
        self.assertEqual(
            gpu.call_args.args[0], transcribe.call_args.kwargs["audio_path"]
        )
        cpu.assert_called_once_with("small.en")
        self.assertEqual(
            [(r["attempt_type"], r["outcome"]) for r in attempts],
            [
                ("audio_archive", "success"),
                ("asr_parakeet_mlx", "error"),
                ("asr", "success"),
            ],
        )
        self.assertEqual(attempts[1]["error"], "TimeoutExpired")

    def test_reject_empty_download(self):
        self.download.return_value = b""
        with self.assertRaisesRegex(ValueError, "empty audio"):
            self.decode()
        self.assertFalse(list(self.pipe.audio_dir.rglob("*.mp3")))

    def test_reject_bad_engine_name(self):
        path = self.root / "registry.toml"
        path.write_text(
            '[[sources]]\nslug="local"\nname="Local"\nadapter="rss_html"\nfeed_url="https://example.org"\nasr_backend="unknown"\n'
        )
        with self.assertRaisesRegex(ValueError, "invalid asr_backend"):
            load_registry(path)

    def test_incomplete_recording(self):
        file = self.root / "file.mp3"
        file.write_bytes(AUDIO)
        with (
            patch.object(parakeet, "verify_model"),
            patch.object(
                parakeet.subprocess,
                "run",
                return_value=SimpleNamespace(stdout=json.dumps(RESULT)),
            ),
            self.assertRaisesRegex(ValueError, "shorter than feed"),
        ):
            parakeet.transcribe(file, 100)
