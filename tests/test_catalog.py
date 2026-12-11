from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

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
        self.assertIn("Archived files ready to purge (podcast fully replaced): pod-a (2)", text)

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

    def test_parked_empty_counts_as_good(self) -> None:
        catalog.backfill(FakeBackend("nothing"), self.podcasts, self.state_db, None,
                         limit=1, parallel=1, timeout_s=10)
        conn = sqlite3.connect(catalog.catalog_path(self.podcasts))
        target = catalog.target_key("new-model", "cli", "high")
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

    def test_completion_rows_count_target_and_compare_models(self) -> None:
        catalog.backfill(FakeBackend(json.dumps(_pair())), self.podcasts, self.state_db, None,
                         limit=1, parallel=1, timeout_s=10)
        target = catalog.target_key("new-model", "cli", "high")
        conn = sqlite3.connect(catalog.catalog_path(self.podcasts))
        rows = catalog.completion_rows(conn, target, ["other-model"], 24)
        conn.close()
        self.assertIn(["pod-b", "2025-06", 1, 1, 0], rows)
        self.assertIn(["pod-a", "2024-05", 1, 0, 0], rows)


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
