import itertools
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from loracast.ingest.db import connect
from loracast.ingest.registry import load_registry
from ops import history_add as add
from ops.history_download import dispatch, fetch, shortest_allowed
from ops.history_sources import read_snapshot
from ops.history_verify import snapshot

EXISTING = """[[sources]]
slug = "existing"
name = "Existing"
adapter = "rss_html"
feed_url = "https://example.org/existing"
"""


def feed(title="New Show", count=3, extra=""):
    items = "".join(
        f"<item><title>Part {i}</title><guid>g{i}</guid><link>https://example.org/{i}</link>"
        f"<pubDate>Mon, 0{i + 1} Jan 2024 00:00:00 GMT</pubDate>"
        f'<enclosure url="https://example.org/{i}.mp3"/></item>'
        for i in range(count)
    )
    head = f"<title>{title}</title><language>en-us</language>"
    return f"<rss><channel>{head}{items}{extra}</channel></rss>"


FUTURE = (
    "<item><title>Later</title><guid>later</guid><link>https://example.org/later</link>"
    "<pubDate>Fri, 01 Jan 2100 00:00:00 GMT</pubDate></item>"
)


class AddPodcasts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / "ops").mkdir()
        self.registry = self.root / "registry.toml"
        self.registry.write_text(EXISTING)

    def enroll(self, xml, *names):
        with patch.object(add, "fetch_text", return_value=xml), patch.object(add, "say"):
            return add.enroll(self.root, names or ("https://example.org/new",))

    def batch(self, count=3):
        work = self.enroll(feed(count=count))
        _, db = read_snapshot(work)
        db.close()
        return add.Batch(self.root, work, 2)

    def test_history_and_new_releases_divide_at_the_cutoff(self):
        work = self.enroll(feed(extra=FUTURE))
        sources = load_registry(self.registry)["sources"]
        self.assertEqual([s["slug"] for s in sources], ["existing", "new-show"])
        self.assertIn("published_since", sources[1])
        self.assertEqual(len(snapshot(work, registered=self.registry)), 3)
        self.assertEqual(add.unfinished(self.root), [work])
        (work / "done").touch()
        self.assertEqual(add.unfinished(self.root), [])

    def test_rejected_feed_leaves_the_registry_alone(self):
        for xml in (
            "<html>", "<rss/>", feed(title=""), feed(title="Existing"),
            feed(count=0, extra=FUTURE), feed().replace("en-us", "fr"),
        ):
            with self.subTest(xml=xml[:60]), self.assertRaises(ValueError):
                self.enroll(xml)
            self.assertEqual(self.registry.read_text(), EXISTING)
            self.assertEqual(list((self.root / "ops").iterdir()), [])

    def test_repeated_show_is_not_added_twice(self):
        self.assertIsNone(self.enroll(feed(), "https://example.org/existing"))
        self.assertEqual(self.registry.read_text(), EXISTING)

    def test_name_needs_one_exact_match(self):
        def rows(*names):
            found = [
                {"collectionName": n, "feedUrl": f"https://example.org/{i}"}
                for i, n in enumerate(names)
            ]
            return json.dumps({"results": found})

        with patch.object(add, "fetch_text", return_value=rows("Other", "The Show!")):
            self.assertEqual(add.find_feed("the show"), "https://example.org/1")
        for names in (("Other",), ("The Show", "The Show")):
            with (
                patch.object(add, "fetch_text", return_value=rows(*names)),
                self.assertRaisesRegex(SystemExit, "No single match"),
            ):
                add.find_feed("The Show")

    def complete(self, batch, missing):
        folder = batch.podcasts / "training_examples/new-show"
        folder.mkdir(parents=True)
        with closing(connect(batch.podcasts / "state.sqlite3")) as db, db:
            keys = [r[0] for r in db.execute("SELECT episode_id FROM episodes ORDER BY 1")]
            for key in keys[missing:]:
                db.execute(
                    "UPDATE episodes SET pull_status='transcript_ready' WHERE episode_id=?",
                    (key,),
                )
                (folder / f"{key}.jsonl").write_text("{}")
        return keys

    def test_one_unavailable_episode_is_skipped_with_its_reason(self):
        batch = self.batch()
        key = self.complete(batch, 1)[0]
        (batch.work / "downloads.jsonl").write_text(
            json.dumps({"id": key, "state": "error", "reason": "HTTP Error 403"}) + "\n"
        )
        self.assertEqual(batch.settle_missing()[key]["reason"], "HTTP Error 403")
        saved = json.loads((batch.work / "skipped.json").read_text())
        self.assertEqual(list(saved), [key])

    def test_widespread_failure_is_reported_not_skipped(self):
        batch = self.batch(count=6)
        self.complete(batch, 4)
        with self.assertRaisesRegex(ValueError, "4 of 6"):
            batch.settle_missing()
        self.assertFalse((batch.work / "skipped.json").exists())

    def test_long_empty_episode_gets_one_retry(self):
        batch = self.batch()
        keys = self.complete(batch, 0)
        folder = batch.podcasts / "training_examples/new-show"
        with closing(connect(batch.podcasts / "state.sqlite3")) as db, db:
            for key, length in zip(keys, (60, 999), strict=False):
                db.execute(
                    "UPDATE episodes SET duration_seconds=? WHERE episode_id=?", (length, key)
                )
        for key in keys[:2]:
            (folder / f"{key}.jsonl").unlink()
            (folder / f"{key}.empty.json").write_text("{}")
        calls = []

        def extract():
            calls.append(sorted(p.name for p in folder.glob("*.empty.json")))
            (folder / f"{keys[1]}.empty.json").write_text("{}")

        with patch.object(batch, "finish_extraction", side_effect=extract):
            batch.settle_empty()
            batch.settle_empty()
        self.assertEqual(calls, [[f"{keys[0]}.empty.json"]])
        notes = json.loads((batch.work / "empty-review.json").read_text())
        self.assertEqual(notes.keys(), set(keys[:2]))
        self.assertIn("two attempts", notes[keys[1]]["note"])

    def test_api_key_never_reaches_workers(self):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "disabled"}):
            batch = add.Batch(self.root, self.root, 1)
        self.assertNotIn("ANTHROPIC_API_KEY", batch.env)


class Downloads(unittest.TestCase):
    def test_allowance_for_missing_ads(self):
        self.assertLess(shortest_allowed(804), 624)
        self.assertEqual(shortest_allowed(None), 12)
        self.assertEqual(shortest_allowed(300), 150)
        self.assertEqual(shortest_allowed(7200), 7200 * 0.78)

    def test_plain_http_enclosure_is_requested_over_https(self):
        with tempfile.TemporaryDirectory() as temp:
            seed = SimpleNamespace(
                podcast_slug="show", episode_id="1", duration_seconds=20,
                audio_url="http://example.org/a.mp3",
            )
            with patch(
                "ops.history_download.urlopen", side_effect=OSError("offline")
            ) as call:
                self.assertEqual(fetch((Path(temp), seed))["state"], "error")
            self.assertEqual(call.call_args.args[0].full_url, "https://example.org/a.mp3")

    def test_low_disk_waits_and_keeps_every_result(self):
        space = itertools.chain([False, True, True, True], itertools.repeat(False))
        with (
            tempfile.TemporaryDirectory() as temp,
            ThreadPoolExecutor(1) as pool,
            patch("ops.history_download.low_disk", side_effect=lambda _: next(space)),
            patch("ops.history_download.time.sleep"),
            patch("ops.history_download.fetch", side_effect=lambda job, ffmpeg: job[1]),
        ):
            jobs = [(Path(temp), 1), (Path(temp), 2)]
            rows = [row for _, row in dispatch(pool, jobs, 2, None, Path(temp))]
        self.assertEqual(rows, [1, 2])


if __name__ == "__main__":
    unittest.main()
