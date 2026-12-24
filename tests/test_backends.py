from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from loracast.extract import run
from loracast.extract.backends import ClaudeCLIBackend, get_backend
from loracast.ingest.db import connect


class FakeBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def complete(self, prompt: str, timeout_s: int) -> str:
        self.prompts.append(prompt)
        return self.response


def _pair_line(question: str = "Why X?", answer: str = "Because Y, so Z.") -> str:
    return json.dumps(
        {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        }
    )


class ParsePairsTests(unittest.TestCase):
    def test_keeps_valid_pairs_and_drops_noise(self) -> None:
        text = "\n".join(
            [
                "Here are the pairs:",
                "```jsonl",
                _pair_line("Why does A cause B?"),
                '{"messages": "not-a-list"}',
                "not json {",
                _pair_line("How does C work?"),
                "```",
            ]
        )
        pairs = run.parse_pairs(text)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["messages"][0]["content"], "Why does A cause B?")

    def test_rejects_empty_content_and_wrong_roles(self) -> None:
        bad = [
            json.dumps(
                {
                    "messages": [
                        {"role": "assistant", "content": "A"},
                        {"role": "user", "content": "Q"},
                    ]
                }
            ),
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "  "},
                        {"role": "assistant", "content": "A"},
                    ]
                }
            ),
        ]
        self.assertEqual(run.parse_pairs("\n".join(bad)), [])

    def test_repairs_only_missing_final_messages_bracket(self) -> None:
        line = _pair_line("Why?")
        broken = line[:-2] + "}"
        self.assertEqual(run.parse_pairs(broken), [json.loads(line)])
        self.assertEqual(run.parse_pairs(line[:-3]), [])
        self.assertEqual(run.parse_pairs(broken.replace("assistant", "user")), [])
        self.assertEqual(run.parse_pairs('{"messages": [null, null}}'), [])
        self.assertEqual(run.parse_pairs('{"messages": [1, 2, 3}}'), [])

    def test_repeated_questions_do_not_use_up_the_limit(self) -> None:
        first = _pair_line("Why this?", "First answer.")
        repeated = _pair_line("  WHY   this?  ", "Second answer.")
        lines = [first] + [repeated] * run.MAX_PAIRS_PER_EPISODE + [_pair_line()]
        self.assertEqual(
            run.parse_pairs("\n".join(lines)),
            [json.loads(first), json.loads(_pair_line())],
        )

    def test_caps_pairs_per_episode(self) -> None:
        text = "\n".join(_pair_line(f"Why {i}?") for i in range(20))
        self.assertEqual(len(run.parse_pairs(text)), run.MAX_PAIRS_PER_EPISODE)


class PromptTests(unittest.TestCase):
    def test_local_prompt_replaces_the_packaged_one(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"LORACAST_DATA": tmp}),
        ):
            self.assertIn("Extraction Spec", run.load_spec())
            (Path(tmp) / "prompt.md").write_text("Local prompt")
            self.assertEqual(run.load_spec(), "Local prompt")


class ExtractRunTests(unittest.TestCase):
    def _seed_episode(self, root: Path, episode_id: str = "ep1") -> Path:
        transcript = root / f"{episode_id}.txt"
        transcript.write_text("A substantive discussion of markets.\n")
        db_path = root / "state.sqlite3"
        with connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, podcast_slug, title, episode_url,
                    published_at, pull_status, transcript_path
                ) VALUES (?, 'test-pod', 'Ep', 'https://example.com/ep',
                          '2026-08-01T00:00:00+00:00', 'transcript_ready', ?)
                """,
                (episode_id, str(transcript)),
            )
        return db_path

    def test_extracts_writes_jsonl_with_source_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = self._seed_episode(root)
            out_root = root / "out"
            backend = FakeBackend(_pair_line())

            stats = run.run_extract(backend, db_path, out_root, parallel=1)
            self.assertEqual(stats["ok"], 1)
            self.assertEqual(stats["pairs"], 1)
            # Spec and transcript both reach the model.
            self.assertIn(run.load_spec(), backend.prompts[0])
            self.assertIn("substantive discussion", backend.prompts[0])

            record = json.loads(
                (out_root / "test-pod" / "ep1.jsonl").read_text().strip()
            )
            self.assertEqual(record["source"]["episode_id"], "ep1")
            self.assertEqual(record["source"]["model"], "fake-model")

    def test_idempotent_skips_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = self._seed_episode(root)
            out_root = root / "out"
            out_path = run.output_path_for(out_root, "test-pod", "ep1")
            out_path.parent.mkdir(parents=True)
            out_path.write_text("")

            backend = FakeBackend(_pair_line())
            stats = run.run_extract(backend, db_path, out_root, parallel=1)
            self.assertEqual(stats["episodes"], 0)
            self.assertEqual(backend.prompts, [])

    def test_invalid_pair_can_retry_without_an_empty_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = self._seed_episode(root)
            out_root = root / "out"
            reply = '{"messages":[{"role":"user","content":"Why?"},"assistant":{"role":"assistant","content":""}}]}'
            stats = run.run_extract(FakeBackend(reply), db_path, out_root, parallel=1)
            self.assertEqual((stats["failed"], stats["empty"]), (1, 0))
            self.assertFalse(run.empty_marker_for(out_root, "test-pod", "ep1").exists())
            stats = run.run_extract(FakeBackend(_pair_line()), db_path, out_root, parallel=1)
            self.assertEqual((stats["ok"], stats["pairs"]), (1, 1))

    def test_empty_response_writes_marker_not_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = self._seed_episode(root)
            out_root = root / "out"
            reply = "Sorry, I cannot help with that."
            stats = run.run_extract(FakeBackend(reply), db_path, out_root, parallel=1)
            self.assertEqual((stats["ok"], stats["empty"], stats["pairs"]), (0, 1, 0))
            self.assertFalse(run.output_path_for(out_root, "test-pod", "ep1").exists())
            marker = run.empty_marker_for(out_root, "test-pod", "ep1")
            record = json.loads(marker.read_text())
            self.assertEqual(record["episode_id"], "ep1")
            self.assertEqual(record["response_head"], reply)
            self.assertEqual(record["model"], "fake-model")
            self.assertIn("run_id", record)

    def test_policy_refusal_is_recorded_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = self._seed_episode(root)
            out_root = root / "out"
            backend = FakeBackend("")
            marker = run.empty_marker_for(out_root, "test-pod", "ep1")
            for error, counts in (
                ("claude exited 1: usage limit", (1, 0)),
                ("declined, see https://www.anthropic.com/legal/aup", (0, 1)),
            ):
                with patch.object(backend, "complete", side_effect=RuntimeError(error)):
                    stats = run.run_extract(backend, db_path, out_root, parallel=1)
                self.assertEqual((stats["failed"], stats["empty"]), counts)
                self.assertEqual(marker.exists(), counts == (0, 1))
            self.assertIn("legal/aup", json.loads(marker.read_text())["response_head"])
            stats = run.run_extract(backend, db_path, out_root, parallel=1)
            self.assertEqual(stats["episodes"], 0)

    def test_marked_empty_episode_is_skipped_until_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = self._seed_episode(root)
            out_root = root / "out"
            run.run_extract(FakeBackend(""), db_path, out_root, parallel=1)

            backend = FakeBackend(_pair_line())
            stats = run.run_extract(backend, db_path, out_root, parallel=1)
            self.assertEqual(stats["episodes"], 0, "marked episode must be skipped")
            self.assertEqual(backend.prompts, [])

            stats = run.run_extract(
                backend, db_path, out_root, parallel=1, retry_empty=True
            )
            self.assertEqual((stats["episodes"], stats["ok"]), (1, 1))
            self.assertTrue(run.output_path_for(out_root, "test-pod", "ep1").exists())
            self.assertFalse(
                run.empty_marker_for(out_root, "test-pod", "ep1").exists(),
                "a successful retry must remove the marker",
            )

    def test_jsonl_is_written_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = self._seed_episode(root)
            out_root = root / "out"
            run.run_extract(FakeBackend(_pair_line()), db_path, out_root, parallel=1)
            leftovers = list((out_root / "test-pod").glob("*.tmp"))
            self.assertEqual(leftovers, [])


class BackendTests(unittest.TestCase):
    def test_cli_backend_requires_claude_on_path(self) -> None:
        with patch("loracast.extract.backends.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                ClaudeCLIBackend()

    def test_cli_backend_invokes_claude_print_mode(self) -> None:
        with patch(
            "loracast.extract.backends.shutil.which", return_value="/usr/bin/claude"
        ):
            backend = ClaudeCLIBackend(model="sonnet")

        completed = unittest.mock.Mock(returncode=0, stdout=_pair_line(), stderr="")
        with patch(
            "loracast.extract.backends.subprocess.run", return_value=completed
        ) as run_mock:
            out = backend.complete("prompt text", timeout_s=5)
        self.assertEqual(out, _pair_line())
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[:2], ["/usr/bin/claude", "-p"])
        self.assertNotIn("prompt text", cmd)
        self.assertEqual(run_mock.call_args.kwargs["input"], "prompt text")
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertIn("--no-session-persistence", cmd)
        self.assertIn("sonnet", cmd)

    @patch("loracast.extract.backends.shutil.which", return_value="/bin/claude")
    def test_default_and_explicit_cli_configurations(self, _which) -> None:
        default = ClaudeCLIBackend()
        self.assertEqual((default.model, default.effort), ("claude-opus-5-6", "xhigh"))
        other = ClaudeCLIBackend(model="claude-fable-5-2", effort="high")
        self.assertEqual(other.effort, "high")
        self.assertIsNone(ClaudeCLIBackend(model="sonnet").effort)

    @patch("loracast.extract.backends.shutil.which", return_value="/bin/claude")
    def test_no_silent_production_model_fallback(self, _which) -> None:
        for names in ((), ("claude-opus-5-5",), ("claude-opus-5-6", "claude-opus-5-5")):
            with self.subTest(names=names):
                envelope = {"result": "ok", "modelUsage": {m: {} for m in names}}
                completed = unittest.mock.Mock(returncode=0, stdout=json.dumps(envelope))
                with patch(
                    "loracast.extract.backends.subprocess.run", return_value=completed
                ):
                    with self.assertRaisesRegex(RuntimeError, "Expected claude-opus-5-6"):
                        ClaudeCLIBackend().complete("example", timeout_s=2)

    @patch("loracast.extract.backends.shutil.which", return_value="/bin/claude")
    def test_production_model_accepts_context_suffix(self, _which) -> None:
        usage = {"claude-opus-5-6[1m]": {}, "claude-opus-5-6": {}}
        envelope = {"result": "ok", "modelUsage": usage}
        completed = unittest.mock.Mock(returncode=0, stdout=json.dumps(envelope))
        with patch("loracast.extract.backends.subprocess.run", return_value=completed):
            self.assertEqual(ClaudeCLIBackend().complete("example", timeout_s=2), "ok")

    @patch("loracast.extract.backends.shutil.which", return_value="/bin/claude")
    def test_interrupted_reply_keeps_completed_pairs(self, _which) -> None:
        def message(text):
            block = {"type": "text", "text": text}
            return {"type": "assistant", "message": {"content": [block]}}

        note = "The reply stopped early. Discard the last line."
        events = [
            {"type": "system"},
            message(_pair_line() + "\n" + _pair_line("Why Z?")[:40]),
            message(note),
            {"type": "result", "result": note, "modelUsage": {"claude-opus-5-6": {}}},
        ]
        stream = "\n".join(json.dumps(e) for e in events)
        completed = unittest.mock.Mock(returncode=0, stdout=stream)
        with patch("loracast.extract.backends.subprocess.run", return_value=completed):
            reply = ClaudeCLIBackend().complete("example", timeout_s=2)
        self.assertEqual(run.parse_pairs(reply), [json.loads(_pair_line())])
        completed.stdout = "\n".join(json.dumps(e) for e in events[:-1])
        with (
            patch("loracast.extract.backends.subprocess.run", return_value=completed),
            self.assertRaisesRegex(RuntimeError, "before its result"),
        ):
            ClaudeCLIBackend().complete("example", timeout_s=2)

    @patch("loracast.extract.backends.shutil.which", return_value="/bin/claude")
    def test_usage_limit_is_still_reported(self, _which) -> None:
        events = (
            {"type": "system"},
            {"type": "result", "is_error": True, "result": "You've hit your weekly limit"},
        )
        stream = "\n".join(json.dumps(e) for e in events)
        completed = unittest.mock.Mock(returncode=1, stdout=stream, stderr="")
        with (
            patch("loracast.extract.backends.subprocess.run", return_value=completed),
            self.assertRaisesRegex(RuntimeError, "weekly limit"),
        ):
            ClaudeCLIBackend().complete("example", timeout_s=2)

    def test_get_backend_rejects_unknown(self) -> None:
        with self.assertRaises(ValueError):
            get_backend("nope")


if __name__ == "__main__":
    unittest.main()
