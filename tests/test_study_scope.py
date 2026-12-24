import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from loracast.extract.run import iter_pending
from loracast.ingest.registry import load_registry, study_slugs

EXTRA = """
[[sources]]
slug = "extra"
name = "Extra"
adapter = "rss_html"
feed_url = "https://example.org/feed"
"""


class StudyScope(unittest.TestCase):
    def test_study_ignores_local_registry_and_filters_before_limit(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"LORACAST_DATA": tmp}),
        ):
            root = Path(tmp)
            db = root / "state.sqlite3"
            (root / "registry.toml").write_text(EXTRA)
            self.assertEqual(len(study_slugs()), 7)
            self.assertNotIn("extra", study_slugs())
            with sqlite3.connect(db) as conn:
                conn.execute(
                    "CREATE TABLE episodes(episode_id,podcast_slug,title,published_at,transcript_path,pull_status)"
                )
                conn.executemany(
                    "INSERT INTO episodes VALUES(?,?,'test',?,'file','transcript_ready')",
                    [
                        ("a", "extra", "2026-12-10"),
                        ("b", "the-indicator", "2026-12-03"),
                        ("c", "planet-money", "2026-04-10"),
                    ],
                )
            conn.close()
            self.assertEqual(iter_pending(db, root, None, 1)[0]["episode_id"], "a")
            selected = iter_pending(db, root, None, 1, study_only=True)
            self.assertEqual([e["episode_id"] for e in selected], ["b"])
            self.assertEqual(iter_pending(db, root, "extra", None, study_only=True), [])
            self.assertEqual(
                len(
                    iter_pending(
                        db, root, None, None, since="2026-07-01", study_only=True
                    )
                ),
                1,
            )

    def test_rejects_bad_config_before_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.toml"
            for config in [
                EXTRA + EXTRA,
                EXTRA.replace('"extra"', '"../a"'),
                EXTRA + 'strategy_order=["wrong"]',
                EXTRA + 'strategy_order=["asr","asr"]',
                EXTRA + 'strategy_order=["official_inline"]',
                EXTRA + 'transcript_domains="example.org"',
            ]:
                path.write_text(config)
                with self.assertRaises(ValueError):
                    load_registry(path)
