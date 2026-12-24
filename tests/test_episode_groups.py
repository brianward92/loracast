import hashlib
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from loracast.ingest.db import connect
from loracast.train.build_dataset import SPLITS, assign_split, build, load_jsonl
from loracast.train.group_episodes import groups


def body(prefix):
    return " ".join(f"{prefix}{index}" for index in range(2200))


class EpisodeGrouping(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.examples = self.root / "training_examples"
        self.shows = self.examples / "example"
        self.shows.mkdir(parents=True)
        ad = body("advert").split()[:240]
        self.insert("a", " ".join(ad) + " " + body("talk"), "What is an auction?")
        self.insert(
            "b",
            "A new introduction. " + body("talk") + " Thanks for listening.",
            "Why pay more?",
        )
        self.insert("c", " ".join(ad) + " " + body("separate"), "  WHY   pay more? ")
        self.insert(
            "d", " ".join(ad) + " " + body("independent"), "When can a market close?"
        )
        self.insert(
            "e",
            " ".join(ad) + " " + body("independent"),
            "Why did an exchange change tactics?",
        )
        self.map = groups(self.root)
        self.frozen = self.root / "groups.json"
        self.frozen.write_text(json.dumps(self.map, sort_keys=True))

    def insert(self, key, text, question):
        path = self.root / (key + ".txt")
        path.write_text(text + "\n")
        with closing(connect(self.root / "state.sqlite3")) as db, db:
            db.execute(
                "INSERT INTO episodes(episode_id,podcast_slug,title,episode_url,pull_status,transcript_path) "
                "VALUES(?,'example',?,'https://example.org','transcript_ready',?)",
                (key, key, str(path)),
            )
        with (self.shows / f"{key}.jsonl").open("w") as output:
            for q in [question, "Different question " + key]:
                print(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": q},
                                {"role": "assistant", "content": "Answer."},
                            ]
                        }
                    ),
                    file=output,
                )

    def test_transitive_related_episodes_and_shared_advert(self):
        result = self.map
        self.assertEqual(result, groups(self.root))
        self.assertEqual(result["groups"], 2)
        self.assertEqual(
            result["links"],
            {"same_question": 1, "repeated_passages": 1, "same_text": 1},
        )
        for key in ("a", "b", "c"):
            self.assertEqual(
                result["episodes"]["podcast:example:" + key], "podcast:example:a"
            )
        self.assertEqual(result["episodes"]["podcast:example:e"], "podcast:example:d")

    def test_grouped_build_keeps_rows_and_identifiers(self):
        out = self.root / "grouped"
        old = self.root / "standard"
        self.assertEqual(
            sum(build(self.examples, out, episode_groups=self.frozen).values()), 10
        )
        build(self.examples, old)
        frozen_ids = set()
        old_ids = set()
        for split in SPLITS:
            for row in load_jsonl(out / (split + ".jsonl")):
                source = row["source"]
                key = "podcast:example:" + source["episode_id"]
                expected = assign_split(self.map["episodes"][key], 42, 0.7, 0.2)
                self.assertEqual(split, expected)
                frozen_ids.add(source["example_id"])
            for row in load_jsonl(old / (split + ".jsonl")):
                source = row["source"]
                self.assertEqual(
                    split, assign_split(source["example_id"], 42, 0.7, 0.2)
                )
                old_ids.add(source["example_id"])
        self.assertEqual(frozen_ids, old_ids)
        policy = json.loads((out / "build_manifest.json").read_text())["split_policy"]
        self.assertEqual(
            policy["groups_sha256"],
            hashlib.sha256(self.frozen.read_bytes()).hexdigest(),
        )

    def test_unmapped_episodes_require_a_new_snapshot(self):
        self.insert("f", "New episode", "Is this new?")
        with self.assertRaisesRegex(ValueError, "absent"):
            build(self.examples, self.root / "new", episode_groups=self.frozen)

    def test_bad_representative(self):
        self.map["episodes"]["podcast:example:a"] = "missing"
        self.frozen.write_text(json.dumps(self.map))
        with self.assertRaisesRegex(ValueError, "representative"):
            build(self.examples, self.root / "new", episode_groups=self.frozen)
