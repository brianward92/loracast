from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from loracast.ingest.adapters import RSSHTMLAdapter
from loracast.ingest.db import connect
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.store import upsert_episode
from loracast.ingest.syndicated import check_url, parse_payload

WORDS = (
    "An example about a supply constraint that made buyers consider alternatives. " * 25
)
SRT = f"1\r\n00:00:00,000 --> 00:04:58,001\r\n{WORDS}\r\n"
VTT = f"WEBVTT - Example\n\n0:00:01.135 --> 0:04:53.020\n<v Host>{WORDS}</v>\n"
SOURCE = {
    "slug": "study",
    "name": "Study",
    "adapter": "rss_html",
    "feed_url": "https://rss.example.org/feed",
    "strategy_order": ["rss_transcript", "asr"],
    "transcript_domains": ["text.example.org"],
}
FEED = """<rss xmlns:podcast="https://podcastindex.org/namespace/1.0"
  xmlns:atom="http://www.w3.org/2005/Atom" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
<channel><item><title>Example</title><guid>g-123</guid><link>https://www.example.org/q</link>
<enclosure url="https://audio.example.org/episode.mp3"/><itunes:duration>300</itunes:duration>
<podcast:transcript url="https://text.example.org/fr" type="application/srt" language="fr"/>
<podcast:transcript url="https://text.example.org/s" type="application/srt" language="en-US"/>
<podcast:transcript url="https://text.example.org/s" type="application/srt" language="en-US"/>
<atom:link href="https://text.example.org/v" rel="transcript" type="text/vtt; charset=utf-8" hreflang="en"/>
</item></channel></rss>"""


class FeedTranscripts(unittest.TestCase):
    def test_formats_and_speakers(self):
        self.assertEqual(parse_payload(SRT, "application/srt"), WORDS.strip())
        self.assertEqual(parse_payload(VTT, "text/vtt"), "Host: " + WORDS.strip())
        self.assertEqual(
            parse_payload("00:00:10\n" + WORDS, "text/plain"), WORDS.strip()
        )
        segments = [{"body": WORDS, "speaker": "Host", "endTime": 296.8}]
        text = parse_payload(
            json.dumps({"segments": segments}), "application/json", duration=300
        )
        self.assertEqual(text, "Host: " + WORDS.strip())

    def test_disallow_bad_payloads(self):
        for raw, mime in [
            ("<html>" + WORDS, "text/plain"),
            ("missing", "text/plain"),
            (WORDS, "text/vtt"),
            ("{}", "application/json"),
            (VTT.replace("0:04:53", "0:00:50"), "text/vtt"),
        ]:
            with self.subTest(mime=mime), self.assertRaises(ValueError):
                parse_payload(raw, mime, duration=300)

    def test_exact_https_domain_only(self):
        hosts = {"example.org"}
        check_url("https://example.org/data", hosts)
        for url in [
            "http://example.org",
            "https://127.0.0.1/a",
            "https://example.org.evil/",
            "https://user@example.org/",
            "https://example.org:8443/",
            "file:///tmp/example",
        ]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                check_url(url, hosts)

    def test_per_episode_links_survive_feed_refresh(self):
        with tempfile.TemporaryDirectory() as root:
            db = connect(Path(root) / "state.sqlite3")
            for result, tail in [(1, "v"), (0, "new")]:
                xml = FEED.replace('org/v"', f'org/{tail}"')
                seed = RSSHTMLAdapter().discover(SOURCE, xml)[0]
                self.assertEqual(len(seed.feed_transcripts), 3)
                self.assertEqual(upsert_episode(db, seed), result)
                urls = [r[0] for r in db.execute("select url from feed_transcripts")]
                self.assertIn("https://text.example.org/" + tail, urls)
                self.assertEqual(len(urls), 3)
            other = RSSHTMLAdapter().discover(dict(SOURCE, slug="other"), FEED)[0]
            with self.assertRaises(ValueError):
                upsert_episode(db, other)
            self.assertEqual(
                db.execute("select podcast_slug from episodes").fetchone()[0], "study"
            )
            db.close()

    def test_language_filter_then_failover_and_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            pipe = PodcastPipeline({"sources": [SOURCE]}, Path(root))
            with patch.object(pipe, "fetch_text", return_value=FEED):
                self.assertEqual(pipe.discover()["discovered"], 1)
            with patch(
                "loracast.ingest.syndicated.fetch_link",
                side_effect=["<html>login</html>", VTT],
            ) as get:
                self.assertEqual(pipe.acquire()["transcript_ready"], 1)
                self.assertEqual(
                    [c.args[0] for c in get.call_args_list],
                    ["https://text.example.org/s", "https://text.example.org/v"],
                )
            with connect(pipe.db_path) as db:
                row = db.execute("select * from episode_transcripts").fetchone()
                self.assertEqual(row["transcript_source_type"], "rss_transcript")
                self.assertEqual(Path(row["artifact_path"]).read_text(), VTT)
                self.assertEqual(
                    Path(row["transcript_path"]).read_text().strip(),
                    "Host: " + WORDS.strip(),
                )
                self.assertEqual(
                    [
                        r[0]
                        for r in db.execute(
                            "select outcome from transcript_attempts order by id"
                        )
                    ],
                    ["error", "success"],
                )

    def test_missing_transcript_queues_audio(self):
        with tempfile.TemporaryDirectory() as root:
            pipe = PodcastPipeline({"sources": [SOURCE]}, Path(root))
            with patch.object(pipe, "fetch_text", return_value=FEED):
                pipe.discover()
            with patch(
                "loracast.ingest.syndicated.fetch_link",
                side_effect=ValueError("bad file"),
            ):
                self.assertEqual(pipe.acquire()["asr_pending"], 1)

    def test_refuse_corrupted_times_and_lengths(self):
        for raw, mime in [
            ("00:00:01.900 --> 00:00:01.000\n" + WORDS, "text/vtt"),
            ("00:00:01.000 --> \n" + WORDS, "text/vtt"),
            ("00:00:01.000 --> 00:03:91.000\n" + WORDS, "text/vtt"),
            (
                json.dumps({"segments": [{"body": WORDS, "endTime": "NaN"}]}),
                "application/json",
            ),
            (
                json.dumps(
                    {"segments": [{"body": WORDS, "startTime": 400, "endTime": 298}]}
                ),
                "application/json",
            ),
            (WORDS * 15, "text/plain"),
        ]:
            with self.subTest(mime=mime), self.assertRaises(ValueError):
                parse_payload(raw, mime, duration=300)

    def test_redirect_stays_on_configured_hosts(self):
        from loracast.ingest.syndicated import fetch_link

        with patch("loracast.ingest.syndicated.build_opener") as opener:

            def open_redirect(*args, **kwargs):
                opener.call_args.args[0].redirect_request(
                    None, None, 302, "", {}, "https://other.example.org/bad"
                )

            opener.return_value.open.side_effect = open_redirect
            with self.assertRaisesRegex(ValueError, "outside configured"):
                fetch_link("https://text.example.org/transcript", {"text.example.org"})

    def test_policy_excludes_feed_text_and_queues_audio(self):
        with tempfile.TemporaryDirectory() as root:
            pipe = PodcastPipeline(
                {"sources": [dict(SOURCE, forbidden_terms=["Supply constraint"])]},
                Path(root),
            )
            with patch.object(pipe, "fetch_text", return_value=FEED):
                pipe.discover()
            with patch("loracast.ingest.syndicated.fetch_link", return_value=SRT):
                self.assertEqual(pipe.acquire()["asr_pending"], 1)
