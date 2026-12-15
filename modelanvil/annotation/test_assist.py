"""Tests for model-assisted draft labelling (no network, no real CLI calls)."""
import json
import subprocess

from django.test import SimpleTestCase

from modelanvil.annotation.assist import (
    ADAPTERS,
    adapter,
    build_prompt,
    cli_adapters,
    draft_label,
    drafter,
    parse_reply,
)

CLASSES = ["positive", "negative"]
GOOD_REPLY = json.dumps(
    {"label": "positive", "confidence": 0.91, "rationale": "The text sounds happy."}
)


class ParseReplyTests(SimpleTestCase):
    def test_accepts_plain_json(self):
        result = parse_reply(GOOD_REPLY, CLASSES)
        self.assertEqual(result["label"], "positive")
        self.assertAlmostEqual(result["confidence"], 0.91)
        self.assertEqual(result["rationale"], "The text sounds happy.")

    def test_accepts_fenced_json(self):
        reply = f"```json\n{GOOD_REPLY}\n```"
        self.assertEqual(parse_reply(reply, CLASSES)["label"], "positive")

    def test_accepts_prose_around_json(self):
        reply = f"Sure, here is my answer:\n{GOOD_REPLY}\nHope that helps!"
        self.assertEqual(parse_reply(reply, CLASSES)["label"], "positive")

    def test_ignores_braces_inside_strings(self):
        reply = '{"label": "negative", "confidence": 0.5, "rationale": "Contains } and { chars."}'
        result = parse_reply(reply, CLASSES)
        self.assertEqual(result["label"], "negative")
        self.assertIn("}", result["rationale"])

    def test_rejects_label_outside_classes(self):
        reply = json.dumps({"label": "maybe", "confidence": 0.4, "rationale": "Unsure."})
        with self.assertRaisesRegex(ValueError, "not one of"):
            parse_reply(reply, CLASSES)

    def test_rejects_garbage(self):
        with self.assertRaisesRegex(ValueError, "No JSON object"):
            parse_reply("I cannot answer that.", CLASSES)
        with self.assertRaisesRegex(ValueError, "invalid"):
            parse_reply("```json\n{not json}\n```", CLASSES)

    def test_clamps_confidence_and_truncates_rationale(self):
        reply = json.dumps(
            {"label": "positive", "confidence": 1.7, "rationale": "x" * 900}
        )
        result = parse_reply(reply, CLASSES)
        self.assertEqual(result["confidence"], 1.0)
        self.assertEqual(len(result["rationale"]), 500)

        low = parse_reply(json.dumps({"label": "negative", "confidence": -3}), CLASSES)
        self.assertEqual(low["confidence"], 0.0)

    def test_rejects_non_numeric_confidence(self):
        reply = json.dumps({"label": "positive", "confidence": "high", "rationale": "x"})
        with self.assertRaisesRegex(ValueError, "confidence must be a number"):
            parse_reply(reply, CLASSES)


class DraftLabelTests(SimpleTestCase):
    def runner(self, returncode=0, stdout=GOOD_REPLY, stderr=""):
        calls = []

        def run(argv, **kwargs):
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr=stderr)

        run.calls = calls
        return run

    def test_builds_opencode_argv_and_parses_reply(self):
        run = self.runner()
        result = draft_label("great sample", CLASSES, runner=run)

        argv, kwargs = run.calls[0]
        self.assertEqual(argv[:2], ["opencode", "run"])
        self.assertIn("--model", argv)
        self.assertEqual(
            argv[argv.index("--model") + 1], "opencode-go/subq-savant-1.4-free"
        )
        self.assertEqual(argv[-2], "--archived")
        self.assertIn("great sample", argv[-1])
        self.assertTrue(kwargs["capture_output"])
        self.assertTrue(kwargs["text"])
        self.assertEqual(kwargs["timeout"], 120)

        self.assertEqual(result["label"], "positive")
        self.assertEqual(result["adapter"], "opencode")
        self.assertEqual(result["model"], "opencode-go/subq-savant-1.4-free")

    def test_explicit_model_overrides_the_default(self):
        run = self.runner()
        draft_label("sample", CLASSES, model="custom/model", runner=run)
        argv = run.calls[0][0]
        self.assertEqual(argv[argv.index("--model") + 1], "custom/model")

    def test_placeholder_adapter_appends_bare_prompt(self):
        run = self.runner()
        draft_label("sample", CLASSES, adapter_name="claude", runner=run)
        argv = run.calls[0][0]
        self.assertEqual(argv[:2], ["claude", "-p"])
        self.assertNotIn("--model", argv)
        self.assertNotIn("--archived", argv)
        self.assertIn("sample", argv[-1])

    def test_raises_on_non_zero_exit_with_stderr_tail(self):
        run = self.runner(returncode=2, stdout="", stderr="boom: bad flag\n")
        with self.assertRaisesRegex(ValueError, "exited with status 2.*boom: bad flag"):
            draft_label("sample", CLASSES, runner=run)


class DrafterTests(SimpleTestCase):
    def test_returns_error_prediction_on_timeout(self):
        def runner(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout"))

        predict = drafter(CLASSES, runner=runner)
        result = predict({"text": "slow sample"})
        self.assertEqual(result["predicted_label"], None)
        self.assertIn("assist failed", result["error"])
        self.assertIn("timed out", result["error"])

    def test_returns_error_prediction_on_unexpected_error(self):
        def runner(argv, **kwargs):
            raise RuntimeError("cli exploded")

        result = drafter(CLASSES, runner=runner)({"text": "sample"})
        self.assertEqual(result, {"error": "assist failed: cli exploded", "predicted_label": None})

    def test_maps_successful_reply_to_a_prediction(self):
        def runner(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 0, stdout=GOOD_REPLY, stderr="")

        result = drafter(CLASSES, runner=runner)({"text": "happy sample"})
        self.assertEqual(result["predicted_label"], "positive")
        self.assertAlmostEqual(result["confidence"], 0.91)
        self.assertIsNone(result.get("error"))


class AdapterRegistryTests(SimpleTestCase):
    def test_registry_includes_opencode(self):
        names = [entry["name"] for entry in ADAPTERS]
        self.assertEqual(names[0], "opencode")
        self.assertIn("claude", names)
        self.assertIn("codex", names)
        self.assertEqual(adapter("opencode")["label"], "OpenCode")

    def test_unknown_adapter_raises_listing_known_names(self):
        with self.assertRaisesRegex(ValueError, "opencode"):
            adapter("nope")

    def test_cli_adapters_are_json_safe(self):
        entries = cli_adapters()
        json.dumps(entries)  # must not contain callables
        by_name = {entry["name"]: entry for entry in entries}
        self.assertIsInstance(by_name["opencode"]["available"], bool)
        self.assertEqual(
            by_name["opencode"]["model"], "opencode-go/subq-savant-1.4-free"
        )

    def test_build_prompt_names_classes_and_demands_json(self):
        prompt = build_prompt("some text", CLASSES, instructions="Be terse.")
        self.assertIn("positive, negative", prompt)
        self.assertIn("some text", prompt)
        self.assertIn("Be terse.", prompt)
        self.assertIn("JSON only", prompt)
