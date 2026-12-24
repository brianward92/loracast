import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from loracast.ingest.embedded import embedded_text, from_page
from loracast.ingest.pipeline import PodcastPipeline

URL = "https://example.org/ep"
TEXT = "Buyer: A supplier has to justify the change. " * 40
DATA = {"@type": "PodcastEpisode", "url": URL, "transcript": TEXT}


def script(obj):
    return '<script type="application/ld+json">' + json.dumps(obj) + "</script>"


class EmbeddedTranscriptTests(unittest.TestCase):
    def test_requires_marked_speech(self):
        self.assertIsNone(embedded_text(f"<p>{TEXT}</p>", URL))
        page = f'<nav>Links</nav><section itemprop="transcript"><p>{TEXT}</p><footer>Promo</footer></section>'
        self.assertEqual(embedded_text(page, URL), TEXT.strip())

    def test_selects_same_episode_and_rejects_ambiguity(self):
        other = dict(DATA, url=URL + "-other", transcript=TEXT + "wrong")
        self.assertEqual(
            embedded_text(script({"@graph": [DATA, other]}), URL), TEXT.strip()
        )
        self.assertIsNone(embedded_text(script(other), URL))
        self.assertIsNone(
            embedded_text(
                script([DATA, dict(DATA, transcript=TEXT + "different")]), URL
            )
        )
        self.assertIsNone(
            embedded_text(script(dict(DATA, **{"@type": "Product"})), URL)
        )

    def test_refuses_teasers_or_malformed_markup(self):
        self.assertIsNone(embedded_text(script(DATA), URL, 3600))
        self.assertIsNone(
            embedded_text('<script type="application/ld+json">broken</script>', URL)
        )

    def test_never_fetch_homepage_or_unapproved_domain(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe = PodcastPipeline({"sources": []}, Path(tmp))
            config = {"allowed_domains": ["example.org"], "homepage_url": URL}
            with patch.object(pipe, "fetch_text") as fetch:
                self.assertIsNone(from_page(pipe, None, config, {"episode_url": URL}))
                with self.assertRaises(ValueError):
                    from_page(
                        pipe,
                        None,
                        config,
                        {"episode_url": "https://other.example.org/ep"},
                    )
                fetch.assert_not_called()

    def test_inline_in_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = {
                "slug": "example",
                "name": "Example",
                "adapter": "rss_html",
                "strategy_order": ["official_inline", "asr"],
                "feed_url": "https://example.org/feed",
                "allowed_domains": ["example.org"],
            }
            pipe = PodcastPipeline({"sources": [source]}, Path(tmp))
            with patch.object(
                pipe,
                "fetch_text",
                return_value="<rss><channel><item><title>Example</title><guid>key</guid><link>"
                + URL
                + "</link></item></channel></rss>",
            ):
                pipe.discover()
            with patch(
                "loracast.ingest.embedded.fetch_link", return_value=script(DATA)
            ):
                self.assertEqual(pipe.acquire()["transcript_ready"], 1)
