from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

from loracast import catalog
from loracast.ingest.db import connect


class FakeBackend:
    name = "cli"
    model = "new-model"
    effort = "high"

    def __init__(self, response: str) -> None:
        self.response = response

    def complete(self, prompt: str, timeout_s: int) -> str:
        return self.response


def _pair(question: str = "Why X?", answer: str = "Because Y.") -> dict:
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


class CatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.podcasts = Path(self._tmp.name)
        self.state_db = self.podcasts / "state.sqlite3"
        with connect(self.state_db) as conn:
            for episode_id, pod, published in [
                ("a1", "pod-a", "2024-05-01T00:00:00+00:00"),
                ("a2", "pod-a", "2025-05-01T00:00:00+00:00"),
                ("b1", "pod-b", "2025-06-01T00:00:00+00:00"),
            ]:
                transcript = self.podcasts / f"{episode_id}.txt"
                transcript.write_text("A substantive discussion.\n")
                conn.execute(
                    "INSERT INTO episodes (episode_id, podcast_slug, title, episode_url, "
                    "published_at, pull_status, transcript_path) "
                    "VALUES (?, ?, 'Ep', 'https://example.com', ?, 'transcript_ready', ?)",
                    (episode_id, pod, published, str(transcript)),
                )
        self._write("training_examples/pod-a/a1.jsonl", "old-model")
        self._write("training_examples/pod-a/a2.jsonl", "old-model")
        self._write("training_examples/pod-b/b1.jsonl", "big-model[1m]", effort="low")
        self._write("extraction_versions/v1/batch/pod-b/b1.jsonl", "other-model")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, model: str, effort: str | None = None) -> None:
        path = self.podcasts / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        source = {"model": model, "effort": effort}
        path.write_text(json.dumps({**_pair(), "source": source}) + "\n")

    def _query(self, sql: str, params: tuple = ()) -> list:
        with sqlite3.connect(catalog.catalog_path(self.podcasts)) as conn:
            return conn.execute(sql, params).fetchall()

    def test_catalog_distinguishes_input_hashes_and_later_upgrades(self) -> None:
        import hashlib

        path = self.podcasts / "training_examples/pod-a/a1.jsonl"
        output = json.loads(path.read_text())
        original = (self.podcasts / "a1.txt").read_bytes()
        output["source"].update(
            transcript_sha256=hashlib.sha256(original).hexdigest(),
            resolved_models=["new-model"],
        )
        path.write_text(json.dumps(output) + "\n")
        with connect(self.state_db) as db:
            db.execute(
                "INSERT INTO transcript_attempts(episode_id,attempt_type,outcome,created_at) "
                "VALUES('a2','official_site','upgraded','2099-01-01T00:00:00+00:00')"
            )
        query = "SELECT episode_id,transcript_status FROM extractions WHERE role='prod'"
        catalog.sync(self.podcasts,self.state_db)
        self.assertEqual(dict(self._query(query)),{"a1":"same","a2":"later_upgrade","b1":"unrecorded"})
        (self.podcasts / "a1.txt").write_text("Different text.\n")
        catalog.sync(self.podcasts,self.state_db)
        self.assertEqual(dict(self._query(query))["a1"],"changed")
        report = catalog.report(self.podcasts, ("new-model", "", "cli", "high", "x"), None, None)
        self.assertIn("1 have a different hash",report)
        self.assertIn("1 predate a recorded transcript upgrade",report)
        self.assertEqual(json.loads(path.read_text()),output)

    def test_sync_indexes_roles_configs_and_sequence(self) -> None:
        stats = catalog.sync(self.podcasts, self.state_db)
        self.assertEqual(stats["files"], 4)
        self.assertEqual(stats["unknown_episodes"], 0)
        roles = dict(self._query("SELECT role, COUNT(*) FROM extractions GROUP BY role"))
        self.assertEqual(roles, {"prod": 3, "version": 1})
        ctx = self._query("SELECT model, context, effort FROM configs WHERE model = 'big-model'")
        self.assertEqual(ctx, [("big-model", "1m", "low")])
        seq = dict(self._query("SELECT episode_id, seq FROM episodes WHERE podcast_slug = 'pod-a'"))
        self.assertEqual(seq, {"a1": 1, "a2": 2})
        self.assertEqual(self._query("SELECT COUNT(*) FROM pairs")[0][0], 4)

    def test_backfill_replaces_newest_first_and_archives(self) -> None:
        backend = FakeBackend(json.dumps(_pair("New?", "New.")))
        stats = catalog.backfill(
            backend, self.podcasts, self.state_db, "old-model",
            limit=1, parallel=1, timeout_s=10, run_id="r1", order="podcast",
        )
        self.assertEqual(stats["replaced"], 1)
        self.assertEqual(stats["cells"], ["pod-a/2025"])
        prod = self.podcasts / "training_examples/pod-a/a2.jsonl"
        self.assertEqual(json.loads(prod.read_text())["source"]["model"], "new-model")
        self.assertTrue((self.podcasts / "archive/old-model/pod-a/a2.jsonl").exists())
        runs = self._query("SELECT run_id, recorded FROM runs WHERE run_id = 'r1'")
        self.assertEqual(runs, [("r1", 1)])

        with self.assertRaises(SystemExit):
            catalog.purge_archive(self.podcasts, "old-model", "pod-a")
        catalog.backfill(
            backend, self.podcasts, self.state_db, "old-model",
            limit=5, parallel=1, timeout_s=10, order="podcast",
        )
        result = catalog.purge_archive(self.podcasts, "old-model", "pod-a")
        self.assertEqual(result["deleted"], 2)

    def test_run_scoped_purge_checks_live_replacement(self) -> None:
        for run in ("first", "second"):
            catalog.backfill(FakeBackend(json.dumps(_pair())), self.podcasts, self.state_db,
                             "old-model", limit=1, parallel=1, timeout_s=10,
                             order="podcast", run_id=run)
        archive = self.podcasts / "archive/old-model/pod-a"
        prod = self.podcasts / "training_examples/pod-a/a2.jsonl"
        original = prod.read_text()
        prod.write_text(original.replace("first", "changed"))
        with self.assertRaises(SystemExit):
            catalog.purge_archive(self.podcasts, "old-model", "pod-a", "first")
        self.assertTrue((archive / "a2.jsonl").exists())
        prod.write_text(original)
        result = catalog.purge_archive(self.podcasts, "old-model", "pod-a", "first")
        self.assertEqual(result["deleted"], 1)
        self.assertFalse((archive / "a2.jsonl").exists())
        self.assertTrue((archive / "a1.jsonl").exists())
        self.assertEqual(prod.read_text(), original)

    def test_selective_marker_purge_verifies_all_digests_before_deleting(self) -> None:
        folder = self.podcasts / "archive/unknown/pod-a"
        folder.mkdir(parents=True)
        first = folder / "a1.empty.json"
        first.write_text('{"episode_id":"a1"}')
        second = folder / "a2.empty.json"
        second.write_text('{"episode_id":"a2"}')
        self._write("archive/unknown/pod-a/a2.jsonl", "prior")
        catalog.sync(self.podcasts, self.state_db)
        digest = hashlib.sha256(first.read_bytes()).hexdigest()
        args = (self.podcasts, "unknown", "pod-a")
        for invalid in ([], [digest, "missing"], [digest, digest]):
            with self.assertRaises(SystemExit):
                catalog.purge_archive(*args, empty_sha256=invalid)
            self.assertTrue(first.exists())
        self.assertEqual(catalog.purge_archive(*args, empty_sha256=[digest])["deleted"], 1)
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())
        self.assertTrue((folder / "a2.jsonl").exists())

    def test_empty_reply_parks_episode_and_keeps_production(self) -> None:
        stats = catalog.backfill(
            FakeBackend("no pairs here"), self.podcasts, self.state_db, "old-model",
            limit=1, parallel=1, timeout_s=10, order="podcast",
        )
        self.assertEqual(stats["empty"], 1)
        prod = self.podcasts / "training_examples/pod-a/a2.jsonl"
        self.assertEqual(json.loads(prod.read_text())["source"]["model"], "old-model")
        again = catalog.backfill(
            FakeBackend(json.dumps(_pair())), self.podcasts, self.state_db, "old-model",
            limit=1, parallel=1, timeout_s=10, order="podcast",
        )
        self.assertEqual(again["cells"], ["pod-a/2024"])

    def test_report_names_clean_from_date(self) -> None:
        catalog.backfill(
            FakeBackend(json.dumps(_pair())), self.podcasts, self.state_db, "old-model",
            limit=5, parallel=1, timeout_s=10, order="podcast",
        )
        target = catalog.target_key("new-model", "cli", "high")
        conn = sqlite3.connect(catalog.catalog_path(self.podcasts))
        # b1 (newest) is still on big-model, so nothing is clean yet.
        self.assertIsNone(catalog.clean_from(conn, target))
        conn.close()
        text = catalog.report(self.podcasts, ("new-model", "", "cli", "high", "x"), "old-model", None)
        self.assertIn("Archived results retained for fully replaced podcasts: pod-a (2)", text)

    def test_recent_order_moves_clean_date_back(self) -> None:
        backend = FakeBackend(json.dumps(_pair()))
        target = catalog.target_key("new-model", "cli", "high")
        stats = catalog.backfill(
            backend, self.podcasts, self.state_db, None,
            limit=1, parallel=1, timeout_s=10,
        )
        self.assertEqual(stats["cells"], ["pod-b/2025"])
        self.assertTrue((self.podcasts / "archive/big-model/pod-b/b1.jsonl").exists())
        conn = sqlite3.connect(catalog.catalog_path(self.podcasts))
        self.assertEqual(catalog.clean_from(conn, target), "2025-06-01")
        conn.close()
        catalog.backfill(backend, self.podcasts, self.state_db, None,
                         limit=5, parallel=1, timeout_s=10)
        conn = sqlite3.connect(catalog.catalog_path(self.podcasts))
        self.assertEqual(catalog.clean_from(conn, target), "2024-05-01")
        conn.close()

    def test_clean_from_requires_the_whole_day(self) -> None:
        catalog.backfill(FakeBackend(json.dumps(_pair())), self.podcasts, self.state_db, None,
                         limit=1, parallel=1, timeout_s=10)
        target = catalog.target_key("new-model", "cli", "high")
        with sqlite3.connect(catalog.catalog_path(self.podcasts)) as conn:
            conn.execute("UPDATE episodes SET published_at='2025-06-01T12:00:00+00:00' "
                         "WHERE episode_id='b1'")
            conn.execute("UPDATE episodes SET published_at='2025-06-01T09:00:00+00:00' "
                         "WHERE episode_id='a2'")
            self.assertIsNone(catalog.clean_from(conn, target))

    def test_recent_replace_on_empty_retries_parked_episode(self) -> None:
        catalog.backfill(FakeBackend("nothing"), self.podcasts, self.state_db, None,
                         limit=1, parallel=1, timeout_s=10)
        conn = sqlite3.connect(catalog.catalog_path(self.podcasts))
        target = catalog.target_key("new-model", "cli", "high")
        self.assertIsNone(catalog.clean_from(conn, target))
        conn.close()

        stats = catalog.backfill(
            FakeBackend("still empty"), self.podcasts, self.state_db, None,
            limit=1, parallel=1, timeout_s=10, replace_on_empty=True, run_id="retry",
        )
        self.assertEqual(stats["cells"], ["pod-b/2025"])
        self.assertEqual(stats["empty"], 1)
        self.assertEqual(self._query(
            "SELECT role, status FROM extractions WHERE episode_id='b1' "
            "AND role != 'version' ORDER BY role"
        ), [("archive", "ok"), ("prod", "empty")])
        marker = self.podcasts / "training_examples/pod-b/b1.empty.json"
        self.assertEqual(json.loads(marker.read_text())["run_id"], "retry")
        conn = sqlite3.connect(catalog.catalog_path(self.podcasts))
        self.assertEqual(catalog.clean_from(conn, target), "2025-06-01")
        conn.close()

    def test_replace_on_empty_archives_and_respects_dates(self) -> None:
        catalog.backfill(FakeBackend("nothing"), self.podcasts, self.state_db, "old-model",
                         limit=5, parallel=1, timeout_s=10, order="podcast")
        stats = catalog.backfill(
            FakeBackend("nothing"), self.podcasts, self.state_db, "old-model",
            limit=5, parallel=1, timeout_s=10, order="podcast",
            since="2025-01-01", replace_on_empty=True,
        )
        self.assertEqual(stats["cells"], ["pod-a/2025"])
        prod = self.podcasts / "training_examples/pod-a"
        self.assertFalse((prod / "a2.jsonl").exists())
        self.assertTrue((prod / "a2.empty.json").exists())
        self.assertTrue((prod / "a1.jsonl").exists())
        self.assertTrue((self.podcasts / "archive/old-model/pod-a/a2.jsonl").exists())

    def test_empty_order_retries_only_matching_markers_once_per_run(self) -> None:
        backend = FakeBackend("nothing")
        args = (backend, self.podcasts, self.state_db, None)
        catalog.backfill(*args, limit=2, parallel=1, timeout_s=10, replace_on_empty=True,
                         run_id="original")
        opts = dict(limit=10, parallel=1, timeout_s=10, order="empty", run_id="retry")
        backend.effort = "low"
        self.assertEqual(catalog.backfill(*args, **opts)["episodes"], 0)
        backend.effort = "high"
        stats = catalog.backfill(*args, since="2025-06-01", **opts)
        self.assertEqual(stats["empty"], 1)
        backend.response = json.dumps(_pair())
        stats = catalog.backfill(*args, **opts)
        self.assertEqual(stats["replaced"], 1)
        self.assertEqual(stats["cells"], ["pod-a/2025"])
        self.assertEqual(catalog.backfill(*args, **opts)["episodes"], 0)
        self.assertEqual(self._query(
            "SELECT episode_id, status FROM extractions WHERE role='prod' ORDER BY episode_id"
        ), [("a1", "ok"), ("a2", "ok"), ("b1", "empty")])
        self.assertEqual(self._query(
            "SELECT COUNT(*) FROM extractions WHERE role='archive' AND run_id='original'"
        ), [(2,)])

        stats = catalog.backfill(*args, **{**opts, "run_id": "next-pass"})
        self.assertEqual(stats["replaced"], 1)
        self.assertEqual(self._query(
            "SELECT run_id FROM extractions WHERE role='archive' AND status='empty' "
            "AND episode_id='b1' ORDER BY run_id"
        ), [("original",), ("retry",)])

    def test_completion_rows_count_target_and_compare_models(self) -> None:
        catalog.backfill(FakeBackend(json.dumps(_pair())), self.podcasts, self.state_db, None,
                         limit=1, parallel=1, timeout_s=10)
        target = catalog.target_key("new-model", "cli", "high")
        conn = sqlite3.connect(catalog.catalog_path(self.podcasts))
        rows = catalog.completion_rows(conn, target, ["other-model"], 24)
        conn.close()
        self.assertIn(["pod-b", "2025-06", 1, 1, 0], rows)
        self.assertIn(["pod-a", "2024-05", 1, 0, 0], rows)

    def test_history_counts_each_episode_once_across_roles_and_efforts(self) -> None:
        self._write("extraction_versions/prior/pod-a/a1.jsonl", "old-model", "low")
        self._write("staging/pod-b/b1.jsonl", "old-model")
        catalog.backfill(FakeBackend(json.dumps(_pair())), self.podcasts, self.state_db,
                         "old-model", limit=1, parallel=1, timeout_s=10, order="podcast")
        target = catalog.target_key("new-model", "cli", "high")
        with sqlite3.connect(catalog.catalog_path(self.podcasts)) as conn:
            rows = catalog.completion_rows(conn, target, ["old-model"], 24, ["old-model"])
        self.assertIn(["pod-a", "2024-05", 1, 0, 0, 1], rows)
        self.assertIn(["pod-a", "2025-05", 1, 1, 0, 1], rows)
        self.assertIn(["pod-b", "2025-06", 1, 0, 0, 0], rows)
        text = catalog.report(self.podcasts, target, None, None, history_models=["old-model"])
        self.assertIn("old-model (historical)", text)

    def test_backfill_preserves_prior_archived_pairs_for_the_same_model(self) -> None:
        path = self.podcasts / "archive/old-model/pod-a/a2.jsonl"
        self._write("archive/old-model/pod-a/a2.jsonl", "old-model", "low")
        earlier = path.read_bytes()
        original = (self.podcasts / "training_examples/pod-a/a2.jsonl").read_bytes()
        catalog.backfill(FakeBackend(json.dumps(_pair())), self.podcasts, self.state_db,
                         "old-model", limit=1, parallel=1, timeout_s=10,
                         order="podcast", run_id="replace")
        self.assertEqual(path.read_bytes(), earlier)
        self.assertEqual(path.with_name("a2.2.jsonl").read_bytes(), original)
        self.assertEqual(self._query(
            "SELECT COUNT(*) FROM extractions WHERE role='archive' AND episode_id='a2'"
        ), [(2,)])
        with self.assertRaises(SystemExit):
            catalog.purge_archive(self.podcasts, "old-model", "pod-a", "replace")

    @unittest.skipIf(catalog.fcntl is None, "requires advisory locks")
    def test_refresh_during_backfill_sees_whole_replacement(self) -> None:
        moved, release, refresh_started = Event(), Event(), Event()
        archive = catalog._archive_result

        def pause_after_move(path, directory):
            archive(path, directory)
            if path.suffix == ".jsonl":
                moved.set()
                self.assertTrue(release.wait(10))

        def refresh():
            refresh_started.set()
            return catalog.sync(self.podcasts, self.state_db)

        with patch.object(catalog, "_archive_result", pause_after_move), ThreadPoolExecutor(2) as pool:
            job = pool.submit(catalog.backfill, FakeBackend(json.dumps(_pair())),
                              self.podcasts, self.state_db, None, 1, 1, 10)
            try:
                self.assertTrue(moved.wait(10))
                snapshot = pool.submit(refresh)
                self.assertTrue(refresh_started.wait(10))
                with self.assertRaises(TimeoutError):
                    snapshot.result(timeout=0.1)
            finally:
                release.set()
            self.assertEqual(snapshot.result(timeout=10)["unreadable"], [])
            self.assertEqual(job.result(timeout=10)["replaced"], 1)
        self.assertEqual(self._query(
            "SELECT role, model FROM extractions JOIN configs USING (config_id) "
            "WHERE episode_id='b1' AND role != 'version' ORDER BY role"
        ), [("archive", "big-model"), ("prod", "new-model")])


class ParseCliJsonTests(unittest.TestCase):
    def test_reads_reply_window_and_usage(self) -> None:
        from loracast.extract.backends import parse_cli_json

        text, meta = parse_cli_json(json.dumps({
            "result": "hello", "is_error": False,
            "usage": {"input_tokens": 3, "output_tokens": 5},
            "modelUsage": {"m": {"contextWindow": 1000000}},
        }))
        self.assertEqual(text, "hello")
        self.assertEqual(meta["context_window"], 1000000)
        self.assertEqual(meta["usage"]["output_tokens"], 5)
        self.assertEqual(parse_cli_json("plain")[0], "plain")
        self.assertEqual(catalog.window_label(1000000), "1m")


if __name__ == "__main__":
    unittest.main()
