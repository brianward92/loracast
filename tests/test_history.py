import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from loracast.extract.run import extract_one, iter_pending, load_spec
from loracast.ingest.adapters import RSSHTMLAdapter
from loracast.ingest.db import connect
from loracast.ingest.pipeline import PodcastPipeline
from loracast.ingest.registry import load_registry
from loracast.ingest.store import record_attempt, upsert_episode, write_raw_artifact
from ops.history_promote import run
from ops.history_verify import verify


class Model:
    name = "cli"
    model = "claude-opus-5-6"
    effort = "xhigh"

    def complete_with_meta(self, prompt, timeout):
        return json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Why did prices rise?"},
                    {
                        "role": "assistant",
                        "content": "Demand grew while supply was fixed.",
                    },
                ]
            }
        ), {
            "resolved_models": [self.model],
            "usage": {"input_tokens": 350, "output_tokens": 23},
        }


REGISTRY = """[[sources]]
slug = "new-show"
name = "New Show"
adapter = "rss_html"
feed_url = "https://example.org/new-show"
strategy_order = ["rss_transcript","asr"]
"""
FEED = """<rss xmlns:podcast="https://podcastindex.org/namespace/1.0"><channel>
<item><pubDate>Mon, 01 Jan 2024 00:00:00 GMT</pubDate><guid>article</guid><title>Trade</title><link>https://example.org/ep-1</link>
<podcast:transcript type="text/plain" url="https://example.org/tr"/></item>
<item><pubDate>Mon, 01 Jan 2024 00:00:00 GMT</pubDate><guid>audio</guid><title>Markets</title><link>https://example.org/ep-2</link>
<enclosure url="https://example.org/ep-2.mp3"/></item></channel></rss>"""
TEXT = (
    "Inventory fell during the storm and customers had to wait longer for deliveries. "
    * 8
)


class StagedHistory(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.live = Path(self.scratch.name) / "live"
        self.work = self.live / "ops" / "batch"
        self.stage = self.work / "history"
        self.root = self.stage / "podcasts"
        (self.work / "feeds").mkdir(parents=True)
        self.stage.mkdir()
        (self.stage / "registry.toml").write_text(REGISTRY)
        (self.work / "feeds/new-show.xml").write_text(FEED)
        (self.live / "registry.toml").write_text(
            REGISTRY.replace("new-show", "existing")
        )
        self.db = self.live / "podcasts/state.sqlite3"
        with closing(connect(self.db)) as db, db:
            db.execute("ALTER TABLE episodes ADD COLUMN legacy TEXT DEFAULT 'ok'")
            db.execute(
                "INSERT INTO episodes(episode_id,podcast_slug,title,episode_url) VALUES('old','existing','kept','https://example.org')"
            )
            record_attempt(db, "old", "test", "https://example.org", "success")
        cfg = load_registry(self.stage / "registry.toml")
        pipe = PodcastPipeline(cfg, self.root)
        seeds = RSSHTMLAdapter().discover(cfg["sources"][0], FEED)
        self.audio_id = seeds[1].episode_id
        with closing(connect(pipe.db_path)) as db, db:
            for seed in seeds:
                upsert_episode(db, seed)
                ep = dict(
                    db.execute(
                        "SELECT * FROM episodes WHERE episode_id=?", (seed.episode_id,)
                    ).fetchone()
                )
                if not seed.audio_url:
                    artifact = write_raw_artifact(
                        pipe.artifact_dir, ep, ".txt", TEXT.strip(), namespace="feed"
                    )
                    result = {
                        "source_type": "rss_transcript",
                        "source_url": "https://example.org/tr",
                        "artifact_path": str(artifact),
                        "audio_path": None,
                    }
                    pipe._store_result(db, ep, "rss_transcript", result, TEXT.strip())
                else:
                    self.audio = (
                        self.root
                        / "audio"
                        / seed.podcast_slug
                        / (seed.episode_id + ".mp3")
                    )
                    self.audio.parent.mkdir(parents=True)
                    self.audio.write_bytes(b"synthetic audio fixture")
                    digest = hashlib.sha256(self.audio.read_bytes()).hexdigest()
                    from ops.history_gpu import reserve, save

                    db.execute(
                        "UPDATE episodes SET pull_status='asr_pending' WHERE episode_id=?",
                        (self.audio_id,),
                    )
                    db.commit()
                    _, self.audio = reserve(self.root, ep)
                    save(
                        pipe,
                        db,
                        ep,
                        self.audio,
                        {"sha256": digest},
                        [{"text": TEXT.strip()}],
                        TEXT.strip(),
                    )
        for ep in iter_pending(
            pipe.db_path, self.root / "training_examples", None, None
        ):
            extract_one(Model(), load_spec(), ep, 30, "test-history")

    def register_with_current_episode(self):
        reg = self.live / "registry.toml"
        reg.write_text(
            reg.read_text()
            + "\n"
            + REGISTRY
            + 'published_since = "2025-01-01T00:00:00Z"\n'
        )
        result = self.live / "podcasts/training_examples/new-show/live.jsonl"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text("keep this file")
        with closing(connect(self.db)) as db, db:
            db.execute(
                "INSERT INTO episodes(episode_id,podcast_slug,published_at,title,episode_url) "
                "VALUES('live','new-show','2024-12-31T19:00:00-05:00','keep','https://example.org/current')"
            )
        return reg, result

    def test_registered_import_preserves_scheduled_entries_and_registry(self):
        reg, result = self.register_with_current_episode()
        original = reg.read_bytes()
        registry_file = reg.stat().st_ino
        preview = run(self.work, self.live, registered=True)
        self.assertFalse(preview["applied"])
        self.assertTrue(preview["complete"])
        self.assertEqual(list(result.parent.iterdir()), [result])
        receipt = run(self.work, self.live, apply=True, registered=True)
        self.assertEqual(receipt["totals"]["ok"], 2)
        self.assertEqual(reg.read_bytes(), original)
        self.assertEqual(reg.stat().st_ino, registry_file)
        self.assertEqual(result.read_text(), "keep this file")
        with closing(connect(self.db)) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM episodes").fetchone()[0], 4
            )
            self.assertEqual(
                db.execute(
                    "SELECT title FROM episodes WHERE episode_id='live'"
                ).fetchone()[0],
                "keep",
            )
        self.assertTrue(
            verify(
                self.work, self.live / "podcasts", registered=True, check_audio=True
            )["complete"]
        )
        with self.assertRaisesRegex(ValueError, "destination collision"):
            run(self.work, self.live, registered=True)

    def test_skipped_episode_does_not_hold_back_the_rest(self):
        self.register_with_current_episode()
        for path in (self.root / "training_examples/new-show").glob(self.audio_id + "*"):
            path.rename(self.work / path.name)
        with closing(connect(self.root / "state.sqlite3")) as db, db:
            db.execute(
                "UPDATE episodes SET pull_status='asr_pending' WHERE episode_id=?",
                (self.audio_id,),
            )
        with self.assertRaisesRegex(ValueError, "incomplete"):
            run(self.work, self.live, registered=True)
        (self.work / "skipped.json").write_text(json.dumps({self.audio_id: "gone"}))
        receipt = run(self.work, self.live, apply=True, registered=True)
        self.assertEqual((receipt["totals"]["ok"], receipt["totals"]["skipped"]), (1, 1))
        with closing(connect(self.db)) as db:
            self.assertIsNone(
                db.execute(
                    "SELECT 1 FROM episodes WHERE episode_id=?", (self.audio_id,)
                ).fetchone()
            )

    def test_registered_selection_must_match_every_retrospective_release(self):
        reg, _ = self.register_with_current_episode()
        original = reg.read_text()
        for config, message in [
            (original.replace("2025-01-01", "2024-01-01"), "registered selection"),
            (
                original.replace(
                    "https://example.org/new-show", "https://example.org/different"
                ),
                "source mismatch",
            ),
            (
                original + 'exclude_title_prefixes = ["Markets"]\n',
                "registered selection",
            ),
            (
                original + 'exclude_episode_ids = ["' + self.audio_id + '"]\n',
                "registered selection",
            ),
            (original.split("published_since")[0], "lacks a cutoff"),
        ]:
            with self.subTest(config=config):
                reg.write_text(config)
                with self.assertRaisesRegex(ValueError, message):
                    run(self.work, self.live, registered=True)
        reg.write_text(original + 'exclude_duplicates_from = ["existing"]\n')
        with self.assertRaises(FileNotFoundError):
            run(self.work, self.live, registered=True)
        (self.work / "feeds/existing.xml").write_text(FEED)
        with self.assertRaisesRegex(ValueError, "registered selection"):
            run(self.work, self.live, registered=True)

    def test_registered_alternate_marker_blocks_preview_and_application(self):
        _, result = self.register_with_current_episode()
        collision = result.with_name(self.audio_id + ".empty.json")
        collision.write_text("preserve")
        for apply in (False, True):
            with self.assertRaisesRegex(ValueError, "other extraction"):
                run(self.work, self.live, registered=True, apply=apply)
            self.assertEqual(collision.read_text(), "preserve")
            self.assertFalse((self.live / "podcasts/audio/new-show").exists())

    def test_registered_race_never_overwrites_a_concurrent_file(self):
        import os

        _, result = self.register_with_current_episode()
        foreign = result.parent / (self.audio_id + ".jsonl")
        real_link = os.link

        def racing_link(source, destination):
            if Path(destination) == foreign.resolve():
                foreign.write_text("written outside the importer")
            return real_link(source, destination)

        with (
            patch("ops.history_promote.os.link", side_effect=racing_link),
            self.assertRaises(FileExistsError),
        ):
            run(self.work, self.live, registered=True, apply=True)
        self.assertEqual(foreign.read_text(), "written outside the importer")
        self.assertEqual(result.read_text(), "keep this file")
        self.assertFalse(
            (self.live / "podcasts/audio/new-show" / self.audio.name).exists()
        )
        with closing(connect(self.db)) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM episodes").fetchone()[0], 2
            )

    def test_registered_source_refuses_a_symlinked_parent(self):
        _, result = self.register_with_current_episode()
        parent = self.live / "podcasts/audio"
        parent.mkdir(exist_ok=True)
        (parent / "new-show").symlink_to(result.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            run(self.work, self.live, registered=True, apply=True)
        self.assertEqual(list(result.parent.iterdir()), [result])

    def test_registered_bad_live_row_rolls_back_files_and_rows(self):
        reg, result = self.register_with_current_episode()
        original = reg.read_bytes()
        with closing(connect(self.db)) as db, db:
            db.execute(
                "UPDATE episodes SET published_at='2024-11-01T00:00:00Z' WHERE episode_id='live'"
            )
        with self.assertRaisesRegex(ValueError, "unexpected historical row"):
            run(self.work, self.live, registered=True, apply=True)
        self.assertEqual(reg.read_bytes(), original)
        self.assertEqual(list(result.parent.iterdir()), [result])
        self.assertEqual(result.read_text(), "keep this file")
        self.assertFalse(
            (self.live / "podcasts/audio/new-show" / self.audio.name).exists()
        )
        with closing(connect(self.db)) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM episodes").fetchone()[0], 2
            )
        self.assertTrue(verify(self.work)["complete"])

    def test_normalize_only_audio_reservation_directories(self):
        from ops.history_promote import destination_path

        for name in ("accelerated", "offload"):
            self.assertEqual(
                destination_path(Path("audio") / name / "new-show/1.opus"),
                Path("audio/new-show/1.opus"),
            )
            ordinary = Path("audio") / name / "2.opus"
            self.assertEqual(destination_path(ordinary), ordinary)

    def test_explicit_transcript_language_is_stored_and_checked(self):
        cfg = load_registry(self.stage / "registry.toml")
        pipe = PodcastPipeline(cfg, self.root)
        with closing(connect(pipe.db_path)) as db, db:
            episode = dict(
                db.execute(
                    "SELECT * FROM episodes WHERE episode_id=?", (self.audio_id,)
                ).fetchone()
            )
            raw = Path(episode["raw_path"])
            info = json.loads(raw.read_text())
            info["language"] = "fr"
            raw.write_text(json.dumps(info))
            result = {
                "language": "fr",
                "source_type": episode["transcript_source_type"],
                "source_url": episode["transcript_source_url"],
                "artifact_path": str(raw),
                "audio_path": episode["audio_path"],
                "is_machine_generated": True,
            }
            pipe._store_result(db, episode, "asr", result, TEXT.strip())
            observed = db.execute(
                "SELECT language FROM episode_transcripts WHERE episode_id=?",
                (self.audio_id,),
            ).fetchone()[0]
            self.assertEqual(observed, "fr")
        metadata = json.loads(Path(episode["transcript_metadata_path"]).read_text())
        self.assertEqual(metadata["language"], "fr")
        self.assertTrue(verify(self.work)["complete"])
        info["language"] = "en"
        raw.write_text(json.dumps(info))
        report = verify(self.work)
        self.assertFalse(report["complete"])
        self.assertEqual(report["errors"][0]["error"], "speech language mismatch")

    def test_rehearsal_and_merge(self):
        original = (self.live / "registry.toml").read_bytes()
        preview = run(self.work, self.live)
        self.assertFalse(preview["applied"])
        self.assertEqual((self.live / "registry.toml").read_bytes(), original)
        self.assertFalse((self.live / "podcasts/audio/new-show").exists())
        with closing(connect(self.db)) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM episodes").fetchone()[0], 1
            )
        applied = run(self.work, self.live, apply=True)
        self.assertEqual(applied["totals"]["ok"], 2)
        installed = self.live / "podcasts/audio/new-show" / self.audio.name
        self.assertTrue(installed.samefile(self.audio))
        self.assertFalse((self.live / "podcasts/audio/accelerated").exists())
        with closing(connect(self.db)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT audio_path FROM episodes WHERE episode_id=?",
                    (self.audio_id,),
                ).fetchone()[0],
                str(installed.resolve()),
            )
            self.assertEqual(
                db.execute(
                    "SELECT DISTINCT audio_path FROM transcript_attempts WHERE audio_path IS NOT NULL"
                ).fetchall()[0][0],
                str(installed.resolve()),
            )
        self.assertTrue(
            verify(self.work, self.live / "podcasts", check_audio=True)["complete"]
        )
        self.assertTrue(verify(self.work)["complete"])
        self.assertTrue((Path(applied["receipt"]) / "state.before.sqlite3").is_file())
        with closing(connect(self.db)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM episodes WHERE legacy='ok'"
                ).fetchone()[0],
                3,
            )
            self.assertEqual(
                db.execute(
                    "SELECT episode_id FROM transcript_attempts WHERE id=1"
                ).fetchone()[0],
                "old",
            )
            self.assertEqual(
                db.execute("SELECT count(*) FROM feed_transcripts").fetchone()[0], 1
            )
            self.assertEqual(
                db.execute("SELECT count(*) FROM transcript_attempts").fetchone()[0], 4
            )
        with self.assertRaises(ValueError):
            run(self.work, self.live, apply=True)

    def test_wrong_model_cannot_be_promoted(self):
        path = next((self.root / "training_examples/new-show").glob("*.jsonl"))
        output = json.loads(path.read_text())
        output["source"]["resolved_models"] = ["unexpected"]
        path.write_text(json.dumps(output) + "\n")
        self.assertFalse(verify(self.work)["complete"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            run(self.work, self.live, apply=True)

    def test_empty_requires_review(self):
        path = next((self.root / "training_examples/new-show").glob("*.jsonl"))
        source = json.loads(path.read_text())["source"]
        path.rename(self.work / "fixture.original")
        marker = path.with_suffix(".empty.json")
        marker.write_text(json.dumps({**source, "response_head": "[]"}))
        self.assertFalse(verify(self.work)["complete"])
        entry = {
            "sha256": hashlib.sha256(marker.read_bytes()).hexdigest(),
            "note": "Trailer without a lesson",
        }
        (self.work / "empty-review.json").write_text(
            json.dumps({source["episode_id"]: entry})
        )
        self.assertEqual(verify(self.work)["totals"]["empty"], 1)
        marker.write_text(marker.read_text() + "\n")
        self.assertFalse(verify(self.work)["complete"])

    def test_wrong_speech_model_blocks_promotion(self):
        with closing(connect(self.root / "state.sqlite3")) as db:
            raw = Path(
                db.execute(
                    "SELECT artifact_path FROM episode_transcripts WHERE episode_id=?",
                    (self.audio_id,),
                ).fetchone()[0]
            )
        data = json.loads(raw.read_text())
        data["revision"] = "unexpected"
        raw.write_text(json.dumps(data))
        result = verify(self.work)
        self.assertFalse(result["complete"])
        self.assertIn("unexpected local speech model", result["errors"][0]["error"])

    def test_damaged_audio_blocks_promotion(self):
        self.audio.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            run(self.work, self.live, apply=True)

    def test_rollback_on_registry_write_failure(self):
        original = (self.live / "registry.toml").read_bytes()
        with (
            patch.object(
                Path, "replace", side_effect=OSError("registry write failure")
            ),
            self.assertRaisesRegex(OSError, "registry write failure"),
        ):
            run(self.work, self.live, apply=True)
        self.assertEqual((self.live / "registry.toml").read_bytes(), original)
        self.assertFalse((self.live / "podcasts/transcripts/new-show").exists())
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM episodes").fetchone()[0], 1
            )
        self.assertTrue(verify(self.work)["complete"])

    def test_existing_episode_collision_fails_without_overwrite(self):
        with closing(connect(self.db)) as db, db:
            db.execute(
                "INSERT INTO episodes(episode_id,podcast_slug,title,episode_url) VALUES(?,'existing','protected','https://example.org')",
                (self.audio_id,),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            run(self.work, self.live, apply=True)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT title FROM episodes WHERE episode_id=?", (self.audio_id,)
                ).fetchone()[0],
                "protected",
            )
        self.assertFalse((self.live / "podcasts/transcripts/new-show").exists())

    def test_missing_feed_text_is_sent_to_audio_queue(self):
        from ops.history_download import listing
        from ops.history_sources import run as fetch_feed

        other = self.work / "fresh"
        (other / "history").mkdir(parents=True)
        (other / "feeds").mkdir()
        (other / "history/registry.toml").write_text(REGISTRY)
        (other / "feeds/new-show.xml").write_text(
            FEED.replace(
                "<podcast:transcript",
                '<enclosure url="https://example.org/ep-1.mp3"/><podcast:transcript',
            )
        )
        with (
            patch(
                "loracast.ingest.syndicated.fetch_link",
                return_value="<html>Login</html>",
            ),
            patch("ops.history_sources.time.sleep"),
        ):
            self.assertEqual(fetch_feed(other), 0)
        self.assertEqual(len(list(listing(other))), 2)
        with (
            patch("loracast.ingest.syndicated.fetch_link", return_value=TEXT),
            patch("ops.history_sources.time.sleep"),
        ):
            self.assertEqual(fetch_feed(other), 0)
        self.assertEqual([ep.episode_id for ep in listing(other)], [self.audio_id])

    def test_running_workers_block_merge(self):
        import fcntl

        for name in (
            "history-extract",
            "history-retry",
            "history-asr",
            "history-gpu",
            "history-aux",
            "audio-download",
            "history-sources",
        ):
            with (
                self.subTest(worker=name),
                (self.work / (name + ".lock")).open("a") as handle,
            ):
                fcntl.flock(handle, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    run(self.work, self.live, apply=True)
        self.assertFalse((self.live / "podcasts/transcripts/new-show").exists())

    def test_rejected_audio_never_reaches_worker(self):
        from unittest.mock import MagicMock

        from ops.history_download import fetch

        seed = RSSHTMLAdapter().discover({"slug": "new-show"}, FEED)[1]
        response = MagicMock()
        response.status = 200
        response.headers.get_content_type.return_value = "audio/mpeg"
        response.headers.get.return_value = "512"
        response.read.side_effect = [b"partial", b""]
        other = self.work / "incomplete"
        with patch("ops.history_download.urlopen") as call:
            call.return_value.__enter__.return_value = response
            result = fetch((other, seed))
        self.assertEqual(result["state"], "error")
        self.assertIn("incomplete response", result["reason"])
        self.assertFalse(
            (other / "audio" / "new-show" / (seed.episode_id + ".mp3")).exists()
        )

    def test_capture_preserves_snapshot_and_rejects_pagination(self):
        from ops.history_sources import capture
        from ops.history_verify import snapshot

        with patch("ops.history_sources.fetch_text") as fetch:
            capture(self.work)
            fetch.assert_not_called()
        page = FEED.replace(
            "<channel>",
            '<channel xmlns:atom="http://www.w3.org/2005/Atom"><atom:link rel="next" href="https://example.org/next"/>',
        )
        (self.work / "feeds/new-show.xml").write_text(page)
        with self.assertRaisesRegex(ValueError, "paginated"):
            snapshot(self.work)
