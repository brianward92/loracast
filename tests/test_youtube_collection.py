import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from loracast.ingest import official_video as video
from loracast.ingest.db import connect
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.strategies import run_strategy

SOURCE = {"slug": "show", "youtube_channel_handle": "@ExampleShow"}
EP = {
    "episode_id": "example",
    "title": "Unexpected changes in shipping costs",
    "duration_seconds": 2500,
}
ENTRY = {
    "webpage_url": "https://www.youtube.com/watch?v=test",
    "duration": 2510,
    "title": EP["title"],
    "_official_source": True,
}


class YouTubeCollection(unittest.TestCase):
    def test_refuse_clips_and_compilations(self):
        with patch.object(video, "_search_channel_entries", return_value=[]):
            for duration in (50, 819, 5100):
                self.assertIsNone(
                    video._find_best_video_match(
                        None,
                        SOURCE,
                        EP["title"],
                        [dict(ENTRY, duration=duration)],
                        2500,
                    )
                )
            self.assertEqual(
                video._find_best_video_match(None, SOURCE, EP["title"], [ENTRY], 2500)[
                    "title"
                ],
                EP["title"],
            )

    def test_source_is_not_a_substring(self):
        for channel in (
            "Example Show",
            "@ExampleShow",
            "https://www.youtube.com/@ExampleShow",
        ):
            self.assertTrue(
                video._matches_official_source(
                    {"channel": channel}, "exampleshow", None
                )
            )
        for channel in (
            "ExampleShowClips",
            "@RealExampleShow",
            "https://fake.example.org/@ExampleShow",
        ):
            self.assertFalse(
                video._matches_official_source(
                    {"channel_url": channel}, "exampleshow", None
                )
            )
        self.assertFalse(
            video._matches_official_source(
                {}, "", "https://www.youtube.com/playlist?list=P"
            )
        )

    def test_no_caption_requests_for_unconfigured_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe = PodcastPipeline({"sources": []}, Path(tmp))
            with patch(
                "loracast.ingest.strategies.list_official_youtube_entries"
            ) as listing:
                self.assertIsNone(
                    run_strategy(pipe, None, {"slug": "show"}, EP, "official_youtube")
                )
                listing.assert_not_called()

    def test_stop_after_429_and_resume_next_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipe = PodcastPipeline({"sources": [SOURCE]}, Path(tmp))
            db = connect(pipe.db_path)
            with (
                patch.object(video, "_load_yt_dlp", return_value=object()),
                patch(
                    "loracast.ingest.strategies.list_official_youtube_entries",
                    return_value=[ENTRY],
                ),
                patch.object(video, "_search_channel_entries", return_value=[]),
                patch.object(
                    video,
                    "_download_caption_text",
                    side_effect=Exception("HTTP Error 429"),
                ) as fetch,
            ):
                for index in range(2):
                    self.assertIsNone(
                        run_strategy(pipe, db, SOURCE, EP, "official_youtube")
                    )
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(
                    db.execute(
                        "SELECT count(*) FROM transcript_attempts WHERE error LIKE '%429%'"
                    ).fetchone()[0],
                    1,
                )
                self.assertTrue(pipe.youtube_rate_limited)
                self.assertIsNone(
                    run_strategy(
                        PodcastPipeline(pipe.config, Path(tmp)),
                        db,
                        SOURCE,
                        EP,
                        "official_youtube",
                    )
                )
                self.assertEqual(fetch.call_count, 2)
            db.close()

    def test_short_captions_rejected(self):
        with (
            patch.object(video, "_load_yt_dlp", return_value=object()),
            patch.object(video, "_search_channel_entries", return_value=[]),
            patch.object(
                video, "_download_caption_text", return_value="An introduction only."
            ),
        ):
            self.assertIsNone(
                video.find_official_youtube_caption(SOURCE, EP["title"], [ENTRY], 2500)
            )
