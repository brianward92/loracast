"""Exercise the optional local decoder and subscription queue without network access."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import unittest
from argparse import Namespace
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from loracast.ingest.adapters import EpisodeSeed
from loracast.ingest.db import connect
from loracast.ingest.store import upsert_episode
from ops import history_extract as worker
from ops import history_gpu as gpu

SENTENCE = (
    "Inventories dropped after a storm and customers had to wait for more supplies. "
)
TEXT = SENTENCE * 8
LINES = [dict(start=0, end=60, text=TEXT.strip())]


class Workers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.root = self.work / "history/podcasts"
        self.root.mkdir(parents=True)
        self.db = self.root / "state.sqlite3"
        (self.work / "history/registry.toml").write_text("""
[[sources]]
slug = "fixture"
name = "Fixture"
adapter = "rss_html"
feed_url = "https://example.org/rss"
strategy_order = ["rss_transcript","asr"]
""")
        self.args = Namespace(workspace=self.work, follow=False, workers=3)
        self.auth = patch.dict(
            os.environ, {"CLAUDE_CODE_OAUTH_TOKEN": "offline", "ANTHROPIC_API_KEY": ""}
        )
        backend = patch.object(
            worker,
            "ClaudeCLIBackend",
            side_effect=lambda model, effort: SimpleNamespace(
                model=model, effort=effort
            ),
        )
        backend.start()
        self.addCleanup(backend.stop)
        self.auth.start()
        self.addCleanup(self.auth.stop)

    def setup_audio(self, count):
        logs = []
        data = b"fixture"
        digest = hashlib.sha256(data).hexdigest()
        folder = self.root / "audio/fixture"
        folder.mkdir(parents=True)
        with closing(connect(self.db)) as conn, conn:
            for i in range(count):
                key = f"{i:016x}"
                seed = EpisodeSeed(
                    "fixture",
                    key,
                    "Example",
                    f"2025-01-{i + 1:02}",
                    "https://example.org/article",
                    "https://example.org/media",
                    key,
                    60,
                )
                upsert_episode(conn, seed)
                (folder / (key + ".mp3")).write_bytes(data)
                logs.append(
                    json.dumps(dict(id=key, state="ok", duration=60, sha256=digest))
                )
            conn.execute("UPDATE episodes SET pull_status='asr_pending'")
        (self.work / "downloads.jsonl").write_text("\n".join(logs) + "\n")

    def gpu_run(self, keep=0, limit=None, lines=LINES):
        decoder = SimpleNamespace(transcribe=lambda path, pcm: (lines, 60))
        fake = SimpleNamespace(
            BatchASR=lambda path, *, batch: decoder, read_pcm=lambda path: None
        )
        with (
            patch.dict("sys.modules", {"loracast.ingest._tdt": fake}),
            patch.object(gpu, "verify_model"),
        ):
            gpu.main(self.work, self.work, keep, limit)

    def test_completed_first_does_not_wait_for_oldest(self):
        slow, fast = Future(), Future()
        fast.set_result(2)
        # A producer stall should also drain whichever task is ready.
        queue = gpu.ready_first(
            iter([("a", slow), ("b", fast), None]), 2, completed_first=True
        )
        self.assertEqual(next(queue), ("b", fast))
        slow.set_result(1)
        self.assertEqual(list(queue), [("a", slow)])

    def test_parallel_gpu_single_writer_and_retry(self):
        self.setup_audio(8)
        active = threading.Barrier(2, timeout=8)
        calls = []
        writes = []
        parent = threading.get_ident()

        def transcribe(path, pcm):
            self.assertNotEqual(threading.get_ident(), parent)
            self.assertEqual(pcm, path.name)
            calls.append(path.stem)
            if int(path.stem, 16) < 2:
                active.wait()
            if path.stem.endswith("3"):
                return [], 60
            return LINES, 60

        def fake_pool(*, max_workers, mp_context, initializer, initargs):
            self.assertEqual(mp_context.get_start_method(), "spawn")
            self.assertEqual(max_workers, 2)
            self.assertEqual(initargs, (self.work, 96))
            return ThreadPoolExecutor(
                max_workers=max_workers, initializer=initializer, initargs=initargs
            )

        save = gpu.save

        def checked_save(*args):
            writes.append(threading.get_ident())
            return save(*args)

        decoder = SimpleNamespace(transcribe=transcribe)
        fake = SimpleNamespace(
            BatchASR=lambda path, *, batch: decoder, read_pcm=lambda path: path.name
        )
        with (
            patch.dict("sys.modules", {"loracast.ingest._tdt": fake}),
            patch.object(gpu, "ProcessPoolExecutor", side_effect=fake_pool),
            patch.object(gpu, "verify_model"),
            patch.object(gpu, "save", side_effect=checked_save),
            patch.object(gpu, "_worker_model", None, create=True),
        ):
            for limit in (5, None, None):
                gpu.main(
                    self.work, self.work, 0, limit, gpu_workers=2, decoder_batch=96
                )
        self.assertCountEqual(calls, [f"{i:016x}" for i in range(8)])
        self.assertEqual(writes, [parent] * 7)
        self.assertTrue((self.root / "audio/fixture/0000000000000003.mp3").is_file())
        with closing(connect(self.db)) as db:
            self.assertEqual(
                dict(db.execute("SELECT pull_status, count(*) FROM episodes GROUP BY 1")),
                {"asr_pending": 1, "transcript_ready": 7},
            )

    def test_pool_crash_keeps_reservations_for_restart(self):
        self.setup_audio(3)

        def fail(*args):
            raise gpu.BrokenProcessPool("worker exited")

        with (
            patch.object(
                gpu, "ProcessPoolExecutor", return_value=ThreadPoolExecutor(max_workers=2)
            ),
            patch.object(gpu, "_recognize", side_effect=fail),
            patch.object(gpu, "verify_model"),
            self.assertRaises(gpu.BrokenProcessPool),
        ):
            gpu.main(self.work, self.work, 0, None, gpu_workers=2)
        log = self.work / "gpu-outcomes.jsonl"
        self.assertEqual(log.read_text(), "")
        self.assertEqual(len(list((self.root / "audio/accelerated").glob("*/*.mp3"))), 3)
        self.gpu_run()
        self.assertEqual(len(log.read_text().splitlines()), 3)

    def test_gpu_rejects_unbounded_parallel_options(self):
        for args in (
            {"gpu_workers": 0}, {"gpu_workers": 4}, {"prefetch_workers": 0},
            {"decoder_batch": 97},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                gpu.main(self.work, self.work, 0, None, **args)

    def test_distinct_prefetch_and_resume(self):
        self.setup_audio(22)
        self.gpu_run(keep=3, limit=17)
        self.gpu_run(keep=3)
        self.gpu_run(keep=0)
        entries = [
            json.loads(line)
            for line in (self.work / "gpu-outcomes.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(entries), 22)
        self.assertEqual(len({e["id"] for e in entries}), 22)
        self.assertFalse(any("error" in e for e in entries))
        self.assertEqual(entries[0]["id"], "0" * 16)
        with closing(connect(self.db)) as conn:
            self.assertEqual(
                conn.execute(
                    "SELECT COUNT(*) FROM episodes WHERE pull_status='transcript_ready'"
                ).fetchone()[0],
                22,
            )

    def test_invalid_output_returns_audio_to_cpu(self):
        self.setup_audio(1)
        self.gpu_run(lines=[])
        result = json.loads((self.work / "gpu-outcomes.jsonl").read_text())
        self.assertEqual(result["fallback"], "asr_faster_whisper")
        self.assertTrue((self.root / "audio/fixture" / ("0" * 16 + ".mp3")).is_file())
        with closing(connect(self.db)) as conn:
            self.assertEqual(
                conn.execute("SELECT pull_status FROM episodes").fetchone()[0],
                "asr_pending",
            )

    def test_live_cpu_file_cannot_be_reserved(self):
        import fcntl

        self.setup_audio(1)
        ep = dict(podcast_slug="fixture", episode_id="0" * 16)
        audio = self.root / "audio/fixture" / ("0" * 16 + ".mp3")
        with audio.open("rb") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                gpu.reserve(self.root, ep)
            self.assertTrue(audio.is_file())
        previous, claimed = gpu.reserve(self.root, ep)
        self.assertFalse(previous.exists())
        self.assertTrue(claimed.is_file())
        self.assertEqual(gpu.reserve(self.root, ep), (previous, claimed))

    def test_model_hash_before_work(self):
        (self.work / "model.safetensors").write_bytes(b"not the model")
        with self.assertRaisesRegex(ValueError, "Unexpected model.safetensors"):
            gpu.verify_model(self.work)

    def test_checks_alignment_duration_and_repetition(self):
        self.assertEqual(gpu.validate(LINES, 60, 60), TEXT.strip())
        for rows, duration in [
            ([], 60),
            (LINES, 10),
            ([dict(LINES[0], end=35)], 60),
            ([dict(LINES[0], start=40)], 60),
            ([dict(LINES[0], end=1), dict(LINES[0], start=48)], 60),
            ([dict(start=5 * i, end=5 * i + 5, text=SENTENCE) for i in range(12)], 60),
        ]:
            with (
                self.subTest(rows=len(rows), duration=duration),
                self.assertRaises(ValueError),
            ):
                gpu.validate(rows, 60, duration)

    def test_queue_dispatches_once_and_skips_existing(self):
        self.setup_audio(12)
        self.gpu_run()
        calls = []
        gate = threading.Event()

        def fake(backend, spec, ep, run_id):
            calls.append(ep["episode_id"])
            if len(calls) == 1:
                self.assertTrue(gate.wait(5))
            elif len(calls) >= 4:
                gate.set()
            path = Path(ep["output_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            return dict(show="fixture", id=ep["episode_id"], state="ok", pairs=1)

        with patch.object(worker, "extract", side_effect=fake):
            self.assertEqual(worker.run(self.args), 0)
            self.assertEqual(worker.run(self.args), 0)
        self.assertEqual(len(calls), 12)
        self.assertEqual(len(set(calls)), 12)

    def test_single_probe_after_quota_and_resume(self):
        self.setup_audio(6)
        self.gpu_run()
        self.args.workers = 2
        now = [0.0]
        calls = []

        def fake(backend, spec, ep, run_id):
            calls.append(now[0])
            if now[0] < 1200:
                return dict(show="fixture", id=ep["episode_id"], state="quota")
            path = Path(ep["output_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            return dict(show="fixture", id=ep["episode_id"], state="ok", pairs=1)

        def advance(dt):
            now[0] += dt

        with (
            patch.object(
                worker, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=advance)
            ),
            patch.object(worker, "extract", side_effect=fake),
        ):
            self.assertEqual(worker.run(self.args), 0)
        self.assertEqual(calls[:3], [0.0, 0.0, 1200.0])
        self.assertEqual(len(calls), 8)

    def test_auth_failure_drains_and_stops(self):
        self.setup_audio(5)
        self.gpu_run()
        with patch.object(
            worker,
            "extract",
            return_value=dict(show="fixture", id="sample", state="auth"),
        ) as calls:
            self.assertEqual(worker.run(self.args), 4)
            self.assertLessEqual(calls.call_count, self.args.workers)

    def test_no_api_key_or_empty_pool(self):
        self.setup_audio(1)
        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "disabled"}),
            self.assertRaises(SystemExit),
        ):
            worker.run(self.args)
        self.args.workers = 0
        with self.assertRaises(ValueError):
            worker.run(self.args)
