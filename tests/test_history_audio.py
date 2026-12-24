import hashlib
import io
import json
import shutil
import tempfile
import unittest
import wave
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ops.history_audio import COMPACT, checked_stream, download_finished, file_name
from ops.history_download import fetch, remaining, run
from ops.history_gpu import ready_first, reserve


class Response(io.BytesIO):
    status = 200

    def __init__(self, body):
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Type"] = "audio/mpeg"
        self.headers["Content-Length"] = str(len(body))


class MediaHistory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.root = self.work / "history/podcasts"
        self.root.mkdir(parents=True)
        self.ep = SimpleNamespace(
            podcast_slug="show",
            episode_id="1234567890abcdef",
            duration_seconds=14,
            audio_url="https://example.org/sample.mp3",
        )
        self.out = self.root / "audio/show/1234567890abcdef.opus"
        self.job = (self.root, self.ep)

    def test_original_digest_and_size_guard(self):
        source = b"123456"
        with io.BytesIO() as sink:
            info = checked_stream(Response(source), sink, len(source))
            self.assertEqual(sink.getvalue(), source)
        self.assertEqual(
            info,
            {
                "original_bytes": 6,
                "original_sha256": hashlib.sha256(source).hexdigest(),
            },
        )
        with self.assertRaisesRegex(ValueError, "size limit"):
            checked_stream(Response(source), io.BytesIO(), 5)
        partial = Response(source)
        partial.headers.replace_header("Content-Length", "7")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            checked_stream(partial, io.BytesIO(), 8)

    def test_unknown_codec_cannot_supply_an_extension(self):
        self.assertEqual(file_name("key", {}), "key.mp3")
        self.assertEqual(file_name("key", COMPACT), "key.opus")
        with self.assertRaisesRegex(ValueError, "codec"):
            file_name("key", {"codec": "../../other"})

    def test_invalid_recording_never_enters_audio_queue(self):
        def corrupt(response, path, ffmpeg):
            path.write_bytes(b"broken")
            return COMPACT

        with (
            patch("ops.history_download.urlopen", return_value=Response(b"sample")),
            patch("ops.history_download.encode", side_effect=corrupt),
            patch(
                "ops.history_download.validate", side_effect=ValueError("bad duration")
            ),
        ):
            receipt = fetch(self.job, ffmpeg="/example/ffmpeg")
        self.assertEqual(receipt["state"], "error")
        self.assertIn("bad duration", receipt["reason"])
        self.assertFalse(self.out.exists())

    def test_compact_restart_recognizes_accelerator_reservation(self):
        self.out.parent.mkdir(parents=True)
        self.out.write_bytes(b"retained")
        receipt = {
            "id": self.ep.episode_id,
            "show": self.ep.podcast_slug,
            "state": "ok",
            **COMPACT,
        }
        (self.work / "downloads.jsonl").write_text(json.dumps(receipt) + "\n")
        episode = {
            "episode_id": self.ep.episode_id,
            "podcast_slug": self.ep.podcast_slug,
        }
        with patch("ops.history_download.listing", return_value=[self.ep]):
            self.assertEqual(list(remaining(self.work)), [])
            local, other = reserve(self.root, episode, receipt=receipt)
            self.assertEqual(local, self.out)
            self.assertEqual(other.parent, self.root / "audio/accelerated/show")
            self.assertEqual(other.read_bytes(), b"retained")
            self.assertEqual(list(remaining(self.work)), [])
            other.rename(other.with_suffix(".unexpected"))
            with self.assertRaisesRegex(ValueError, "ledger"):
                list(remaining(self.work))

    def test_prefetch_is_bounded_and_drains_on_stall(self):
        seen = []

        def entries():
            for index in [1, 2, 3, 4, 5, None, 6, 7]:
                seen.append(index)
                yield index

        stream = ready_first(entries(), 2)
        self.assertEqual(next(stream), 1)
        self.assertEqual(seen, [1, 2, 3, 4])
        self.assertEqual(list(stream), [2, 3, 4, 5, 6, 7])
        with self.assertRaisesRegex(ValueError, "positive"):
            list(ready_first([], 0))

    def test_finish_signal_only_matches_last_download_attempt(self):
        log = self.work / "audio-download.log"
        self.assertFalse(download_finished(self.work))
        log.write_text("12:00 done 3 missing 0\n")
        self.assertTrue(download_finished(self.work))
        with log.open("a") as stream:
            stream.write("12:20 total enclosures 5\n12:22 paused\n")
        self.assertFalse(download_finished(self.work))

    def test_paused_download_stops_before_new_submission(self):
        (self.work / "pause-download").touch()
        with (
            patch("ops.history_download.listing", return_value=[self.ep]),
            patch("ops.history_download.fetch") as download,
        ):
            self.assertEqual(
                run(SimpleNamespace(workspace=self.work, workers=2, compact=False)), 0
            )
            download.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg unavailable")
    def test_compact_recording_matches_both_digests(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV unavailable")
        with io.BytesIO() as source:
            with wave.open(source, "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(b"\x00\x00" * 14 * 16000)
            data = source.getvalue()
        with patch("ops.history_download.urlopen", return_value=Response(data)):
            row = fetch(self.job, ffmpeg=shutil.which("ffmpeg"))
        self.assertEqual(row["state"], "ok", row)
        self.assertEqual(row["original_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(
            row["sha256"], hashlib.sha256(self.out.read_bytes()).hexdigest()
        )
        self.assertAlmostEqual(row["duration"], 14, delta=0.1)
        self.assertEqual(row["codec"], "libopus")
        with av.open(str(self.out)) as f:
            self.assertIn("opus", f.streams.audio[0].codec.name)
        with patch("ops.history_download.urlopen") as urlopen:
            second = fetch(self.job, ffmpeg=shutil.which("ffmpeg"))
            self.assertEqual(second["state"], "error")
            urlopen.assert_not_called()
