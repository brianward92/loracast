import sqlite3
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

from loracast.ingest.adapters import EpisodeSeed
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.registry import load_registry
from loracast.ingest.selection import select_episodes
from ops.history_verify import snapshot

START = "2025-03-12T12:00:00Z"
NOW = datetime(2025, 3, 12, 15, tzinfo=UTC)
BASE = EpisodeSeed(
    "one",
    "1234567890abcdef",
    "A full interview about public transport",
    START,
    "https://example.org/show",
    "https://example.org/audio/one.mp3?v=1",
    "a",
)
PEER = EpisodeSeed(
    "two",
    "0000000000000001",
    "A second interview about bridges",
    START,
    "https://example.org/show",
    "https://example.org/audio/two.mp3",
    "b",
)
RSS = """<rss><channel>
<item><guid>early</guid><title>Older</title><pubDate>Sun, 09 Mar 2025 12:00:00 +0000</pubDate></item>
<item><guid>hide</guid><title>Elsewhere: sample</title><pubDate>Thu, 13 Mar 2025 13:00:00 +0000</pubDate></item>
<item><guid>copy</guid><title>Another headline</title><description>&lt;p&gt;From the partner show&lt;/p&gt;</description><pubDate>Thu, 13 Mar 2025 13:00:00 +0000</pubDate></item>
<item><guid>new</guid><title>New</title><pubDate>Thu, 13 Mar 2025 11:00:00 +0000</pubDate></item>
<item><guid>last</guid><title>Last</title><pubDate>Thu, 13 Mar 2025 10:00:00 +0000</pubDate></item>
</channel></rss>"""
SOURCE = {
    "slug": "one",
    "name": "One",
    "adapter": "rss_html",
    "feed_url": "https://example.org/a",
    "homepage_url": "https://example.org/",
}
PEER_SOURCE = dict(SOURCE, slug="two", name="Two", feed_url="https://example.org/b")


class SelectionTests(unittest.TestCase):
    def test_time_boundaries_and_no_setting(self):
        old = replace(BASE, published_at="2025-03-12T13:59:59+02:00")
        boundary = replace(BASE, published_at="2025-03-12T07:00:00-05:00")
        unpublished = replace(BASE, published_at="2025-03-12T15:00:01Z")
        missing = replace(BASE, published_at=None)
        entries = [old, boundary, unpublished, missing, BASE]
        load = Mock()
        self.assertEqual(select_episodes({}, entries, load, now=NOW), entries)
        settings = {"published_since": START}
        self.assertEqual(
            select_episodes(settings, entries, load, now=NOW), [boundary, BASE]
        )
        load.assert_not_called()

    def test_label_boundaries_and_exact_exceptions(self):
        label = {"exclude_title_prefixes": ["Special Series"]}
        copies = [
            replace(BASE, title=t)
            for t in (
                "Special Series: Extra",
                "SPECIAL — series",
                "Special SeriesX",
                "On Special Series",
            )
        ]
        self.assertEqual(select_episodes(label, copies, Mock()), copies[2:])
        self.assertFalse(
            select_episodes({"exclude_episode_ids": [BASE.episode_id]}, [BASE], Mock())
        )

    def test_peer_matching(self):
        rule = {"exclude_duplicates_from": ["two"]}
        for variant in (
            {"episode_id": BASE.episode_id},
            {"audio_url": "https://example.org/audio/one.mp3?v=2"},
            {"title": "Series: A full interview about public transport"},
            {"title": "A full interview about public transport | Series"},
        ):
            with self.subTest(variant=variant):
                peer = replace(PEER, **variant)
                self.assertFalse(
                    select_episodes(rule, [BASE], lambda slug, peer=peer: [peer])
                )
        intro = " ".join(f"word{i}" for i in range(35))
        first = replace(BASE, description="<p>" + intro + "</p> Additional information")
        second = replace(PEER, description=intro + " More text")
        self.assertFalse(select_episodes(rule, [first], lambda slug: [second]))
        # Short recurring titles and a shared landing page alone are weak evidence.
        first, second = (replace(s, title="Weekly update") for s in (BASE, PEER))
        self.assertEqual(select_episodes(rule, [first], lambda slug: [second]), [first])
        with self.assertRaisesRegex(ValueError, "empty comparison"):
            select_episodes(rule, [first], lambda slug: [])

    def test_rules_precede_limit_and_replays_are_idempotent(self):
        source = dict(
            SOURCE,
            published_since=START,
            exclude_title_prefixes=["elsewhere"],
            exclude_description_prefixes=["from the partner"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = PodcastPipeline({"sources": [source]}, Path(tmp))
            p.fetch_text = Mock(return_value=RSS)
            first = p.discover(limit_per_source=1)
            self.assertEqual(first["discovered"], 1)
            self.assertEqual(first["sources"]["one"]["episodes_excluded"], 3)
            self.assertEqual(p.discover()["discovered"], 1)
            self.assertEqual(p.discover()["discovered"], 0)
            with sqlite3.connect(p.db_path) as c:
                self.assertEqual(
                    c.execute("select guid from episodes order by guid").fetchall(),
                    [("last",), ("new",)],
                )
            c.close()

    def test_peer_order_and_scope(self):
        other = dict(PEER_SOURCE, published_since="2100-01-01T00:00:00Z")
        primary = dict(SOURCE, exclude_duplicates_from=["two"])
        for sources in ([primary, other], [other, primary]):
            with (
                self.subTest(first=sources[0]["slug"]),
                tempfile.TemporaryDirectory() as tmp,
            ):
                p = PodcastPipeline({"sources": sources}, Path(tmp))
                p.fetch_text = Mock(return_value=RSS)
                result = p.discover()
                self.assertFalse(result["errors"])
                self.assertEqual(result["discovered"], 0)
                self.assertEqual(p.fetch_text.call_count, 2)
                p.fetch_text = Mock(
                    side_effect=lambda url: RSS if url.endswith("/a") else "<rss/>"
                )
                result = p.discover(source_slugs=["one"])
                self.assertEqual(result["discovered"], 0)
                self.assertEqual(len(result["errors"]), 1)
                self.assertNotIn("two", result["sources"])

    def test_staged_snapshot_obeys_the_same_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "history").mkdir()
            (root / "feeds").mkdir()
            (root / "history/registry.toml").write_text(
                '[[sources]]\nslug="one"\nname="One"\nadapter="rss_html"\n'
                'feed_url="https://example.org/a"\npublished_since="' + START + '"\n'
                'exclude_title_prefixes=["Elsewhere"]\n'
                'exclude_description_prefixes=["From the partner"]\n'
            )
            (root / "feeds/one.xml").write_text(RSS)
            self.assertEqual([e.guid for e in snapshot(root).values()], ["new", "last"])

    def test_bad_policy_fails_before_network_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.toml"
            for line in (
                'published_since="2025-01-01"',
                'published_since="yesterday"',
                "published_since=2025-01-01",
                'exclude_title_prefixes=["..."]',
                'exclude_description_prefixes="bad"',
                'exclude_episode_ids=["foo"]',
                'exclude_duplicates_from=["one"]',
                'exclude_duplicates_from=["missing"]',
            ):
                with self.subTest(line=line), self.assertRaises(ValueError):
                    path.write_text(
                        '[[sources]]\nslug="one"\nname="One"\nadapter="rss_html"\nfeed_url="https://example.org/a"\n'
                        + line
                    )
                    load_registry(path)
