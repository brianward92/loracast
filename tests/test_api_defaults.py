import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from loracast.catalog import target_key
from loracast.extract.backends import get_backend


class OptionalApiTests(unittest.TestCase):
    def setUp(self):
        fake = Mock()
        self.create = fake.Anthropic.return_value.messages.create
        self.create.return_value = SimpleNamespace(
            model="claude-opus-5-6",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=18, output_tokens=12),
            content=[SimpleNamespace(type="text", text="response")],
        )
        ctx = patch.dict("sys.modules", {"anthropic": fake})
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_defaults_and_provenance(self):
        api = get_backend("api")
        text, meta = api.complete_with_meta("sample", 40)
        opts = self.create.call_args.kwargs
        self.assertEqual(opts["model"], "claude-opus-5-6")
        self.assertEqual(opts["output_config"], {"effort": "xhigh"})
        self.assertEqual((api.effort, text), ("xhigh", "response"))
        self.assertEqual(meta["resolved_models"], ["claude-opus-5-6"])
        self.assertEqual(meta["usage"]["output_tokens"], 12)
        self.assertEqual(target_key(api.model, "api", None)[3], "xhigh")

    def test_explicit_overrides(self):
        get_backend("api", effort="medium").complete("example", 30)
        self.assertEqual(
            self.create.call_args.kwargs["output_config"], {"effort": "medium"}
        )
        self.create.return_value.model = "other"
        get_backend("api", model="other").complete("example", 30)
        self.assertNotIn("output_config", self.create.call_args.kwargs)

    def test_refuse_truncation_or_wrong_model(self):
        self.create.return_value.stop_reason = "max_tokens"
        with self.assertRaisesRegex(RuntimeError, "Truncated"):
            get_backend("api").complete("example", 30)
        self.create.return_value.stop_reason = "end_turn"
        self.create.return_value.model = "other"
        with self.assertRaisesRegex(RuntimeError, "Expected"):
            get_backend("api").complete("example", 30)
