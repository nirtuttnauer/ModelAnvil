"""CLI checks that need no server: commands from the catalog, flag parsing, output and the stdio bridge."""
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from modelanvil_cli import bridge, catalog, config, main as cli  # noqa: E402
from modelanvil_cli.client import CliError, Credentials, McpClient, ToolFailed  # noqa: E402


class Isolated(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        patcher = mock.patch.dict(os.environ, {"MODELANVIL_CLI_CONFIG": os.path.join(self.home.name, "cli.json")})
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("MODELANVIL_URL", "MODELANVIL_API_KEY", "MODELANVIL_TOKEN", "MODELANVIL_PROJECT"):
            os.environ.pop(name, None)

    def run_cli(self, *argv, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err), \
                mock.patch.object(sys, "stdin", io.StringIO(stdin)):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()


class VersionTests(Isolated):
    def test_version_needs_no_network(self):
        with mock.patch.object(cli, "http", side_effect=AssertionError("no network")):
            code, out, _ = self.run_cli("--json", "version")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), {"cli": cli.__version__})

    def test_check_reports_a_newer_release(self):
        reply = (200, {}, {"tag_name": "v99.0.0", "html_url": "https://example.invalid/r"})
        with mock.patch.object(cli, "http", return_value=reply):
            code, out, _ = self.run_cli("--json", "version", "--check")
        result = json.loads(out)
        self.assertEqual((code, result["latest"], result["update_available"]), (0, "99.0.0", True))
        reply = (200, {}, {"tag_name": "v" + cli.__version__})
        with mock.patch.object(cli, "http", return_value=reply):
            _, out, _ = self.run_cli("--json", "version", "--check")
        self.assertFalse(json.loads(out)["update_available"])

    def test_check_is_off_offline_and_survives_no_network(self):
        with mock.patch.dict(os.environ, {"MODELANVIL_OFFLINE": "1"}), \
                mock.patch.object(cli, "http", side_effect=AssertionError("no network")):
            _, out, _ = self.run_cli("--json", "version", "--check")
        self.assertEqual(json.loads(out)["update_check"], "off")
        with mock.patch.object(cli, "http", side_effect=CliError("down", code=4)):
            code, out, _ = self.run_cli("--json", "version", "--check")
        self.assertEqual((code, json.loads(out)["update_check"]), (0, "unreachable"))

    def test_prereleases_sort_before_their_release(self):
        self.assertLess(cli.version_key("1.2.0-rc.1"), cli.version_key("1.2.0"))
        self.assertLess(cli.version_key("1.2.0"), cli.version_key("1.10.0"))
        self.assertIsNone(cli.version_key("main"))


class CatalogTests(Isolated):
    def test_every_bundled_tool_is_a_command_with_help(self):
        tools = catalog.load()
        self.assertGreaterEqual(len(tools), 39)
        parser = cli.build_parser(tools)
        names = set(parser._subparsers._group_actions[0].choices)  # noqa: SLF001 - argparse has no public listing
        for tool in tools:
            self.assertIn(cli.command_name(tool["name"]), names)
        for journey in ("upload-dataset", "start-fine-tune", "get-training-report", "evaluate-training-run",
                        "compare-run-to-base", "chat-with-model", "deploy-model", "publish-to-hub"):
            self.assertIn(journey, names)

    def test_cached_server_list_wins_over_the_bundled_one(self):
        catalog.save_cache([{"name": "brand_new_tool", "inputSchema": {"type": "object", "properties": {}}}], "http://x")
        self.assertEqual([t["name"] for t in catalog.load()], ["brand_new_tool"])

    def test_takes_project_reads_the_schema(self):
        tools = catalog.by_name()
        self.assertFalse(catalog.takes_project(tools["list_projects"]))
        self.assertTrue(catalog.takes_project(tools["list_datasets"]))


class ArgumentTests(Isolated):
    def parse(self, *argv):
        args = cli.build_parser().parse_args(list(argv))
        return cli.tool_arguments(args, catalog.by_name()[args.tool])

    def test_flags_follow_the_schema_types(self):
        self.assertEqual(self.parse("start-fine-tune", "--dataset-revision", "12", "--steps", "40"),
                         {"dataset_revision": 12, "steps": 40})
        self.assertEqual(self.parse("compare-models", "--models", "a", "--models", "b", "--prompt", "Hi"),
                         {"models": ["a", "b"], "prompt": "Hi"})
        self.assertEqual(self.parse("mix-datasets", "--components", '[{"dataset_revision": 1, "weight": 2}]', "--confirm"),
                         {"components": [{"dataset_revision": 1, "weight": 2}], "confirm": True})
        self.assertEqual(self.parse("publish-to-hub", "--run-id", "r", "--repo-id", "me/x", "--no-private"),
                         {"run_id": "r", "repo_id": "me/x", "private": False})

    def test_files_are_read_and_the_format_follows_the_extension(self):
        path = Path(self.home.name) / "rows.csv"
        path.write_text("prompt,response\nHi,Hello\n", encoding="utf-8")
        args = self.parse("upload-dataset", "--name", "x", "--content", f"@{path}")
        self.assertEqual(args, {"name": "x", "content": "prompt,response\nHi,Hello\n", "format": "csv"})
        self.assertEqual(self.parse("upload-dataset", "--name", "x", "--content", "\\@literal")["content"], "@literal")

    def test_missing_file_is_a_usage_error(self):
        with self.assertRaises(CliError) as caught:
            self.parse("upload-dataset", "--name", "x", "--content", "@/no/such/file.jsonl")
        self.assertEqual(caught.exception.code, 2)

    def test_key_value_pairs_parse_json_when_they_can(self):
        self.assertEqual(cli.pair_arguments(["steps=4", "name=hello", "flags=[1,2]"]), {"steps": 4, "name": "hello", "flags": [1, 2]})


class OutputTests(Isolated):
    def test_human_output_is_readable(self):
        text = cli.render({"run": {"status": "completed", "steps": 4}, "ok": True, "items": [{"a": 1}, 2], "none": None})
        self.assertIn("run:\n  status: completed", text)
        self.assertIn("ok: yes", text)
        self.assertIn("- a: 1", text)
        self.assertIn("none: -", text)

    def test_not_signed_in_is_exit_3_with_json_error(self):
        code, out, _ = self.run_cli("--json", "list-datasets")
        self.assertEqual(code, 3)
        self.assertIn("anvil login", json.loads(out)["error"])

    def test_unreachable_server_is_exit_4(self):
        code, out, _ = self.run_cli("--json", "--url", "http://127.0.0.1:9", "--api-key", "k", "list-datasets")
        self.assertEqual(code, 4)
        self.assertIn("Cannot reach ModelAnvil", json.loads(out)["error"])

    def test_use_and_status_config_never_print_secrets(self):
        config.update(url="http://127.0.0.1:9", auth={"type": "api_key", "key": "mkv_secret_value"})
        self.run_cli("use", "proj-1")
        self.assertEqual(config.project(), "proj-1")
        self.assertNotIn("mkv_secret_value", json.dumps(config.describe()))
        if os.name == "posix":
            self.assertEqual(os.stat(config.config_path()).st_mode & 0o777, 0o600)

    def test_setup_prints_claude_commands(self):
        code, out, _ = self.run_cli("--json", "--url", "http://localhost:8000", "setup", "claude-code")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["command"], "claude mcp add --transport http --scope user modelanvil http://localhost:8000/mcp")
        code, out, _ = self.run_cli("--json", "setup", "claude-code", "--stdio")
        self.assertIn("-- ", json.loads(out)["command"])
        self.assertTrue(json.loads(out)["command"].endswith(" mcp"))
        desktop = Path(self.home.name) / "claude_desktop_config.json"
        desktop.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}), encoding="utf-8")
        with mock.patch.object(cli, "desktop_config_path", return_value=desktop):
            code, out, _ = self.run_cli("--json", "setup", "claude-desktop", "--write")
        self.assertEqual(code, 0)
        written = json.loads(desktop.read_text(encoding="utf-8"))
        self.assertEqual(set(written["mcpServers"]), {"other", "modelanvil"})
        self.assertEqual(written["mcpServers"]["modelanvil"]["args"][-1], "mcp")

    def test_skill_installs_into_a_project(self):
        code, out, _ = self.run_cli("--json", "setup", "skill", "--dir", self.home.name)
        self.assertEqual(code, 0)
        skill = Path(json.loads(out)["installed"]).read_text(encoding="utf-8")
        self.assertTrue(skill.startswith("---\nname: modelanvil"))


class ConfigFileTests(Isolated):
    def test_a_failed_write_never_destroys_the_previous_config(self):
        previous = {"url": "http://old", "project": "p1", "auth": {"type": "api_key", "key": "mkv_secret"}}
        config.save(previous)

        def half_write(value, handle, **kwargs):
            handle.write('{"url": "http://new')  # what a crash mid-write would leave behind
            raise OSError("disk full")

        with mock.patch.object(config.json, "dump", side_effect=half_write):
            with self.assertRaises(OSError):
                config.update(url="http://new")
        self.assertEqual(config.load(), previous)
        self.assertEqual(json.loads(config.config_path().read_text(encoding="utf-8")), previous)
        self.assertEqual([p.name for p in Path(self.home.name).iterdir() if p.name.endswith(".tmp")], [])

    def test_concurrent_updates_keep_both_changes(self):
        config.save({"base": True})
        real_load = config.load
        first_loaded = threading.Event()
        calls = []

        def slow_load():
            data = real_load()
            calls.append(data)
            if len(calls) == 1:  # hold the first reader inside its read-modify-write
                first_loaded.set()
                time.sleep(0.5)
            return data

        errors = []

        def worker(key):
            try:
                config.update(**{key: key})
            except Exception as error:  # noqa: BLE001 - reported below
                errors.append(error)

        with mock.patch.object(config, "load", slow_load):
            first = threading.Thread(target=worker, args=("one",))
            second = threading.Thread(target=worker, args=("two",))
            first.start()
            self.assertTrue(first_loaded.wait(5))
            second.start()
            first.join()
            second.join()
        self.assertEqual(errors, [])
        self.assertEqual(config.load(), {"base": True, "one": "one", "two": "two"})


class FakeClient(McpClient):
    def __init__(self, replies):
        super().__init__("http://fake", Credentials("http://fake", "key"), project="p1")
        self.replies, self.sent = list(replies), []

    def post(self, message):
        self.sent.append(message)
        return self.replies.pop(0)


class ClientAndBridgeTests(Isolated):
    def test_tool_errors_raise_with_details(self):
        client = FakeClient([(200, {}, {"jsonrpc": "2.0", "id": 1, "result": {
            "isError": True, "content": [{"type": "text", "text": "Starting failed\n{\"why\": \"no compute\"}"}]}})])
        with self.assertRaises(ToolFailed) as caught:
            client.call("start_fine_tune", {"dataset_revision": 1})
        self.assertEqual((caught.exception.message, caught.exception.data), ("Starting failed", {"why": "no compute"}))
        self.assertEqual(client.sent[0]["params"]["arguments"]["project_id"], "p1")

    def test_project_is_not_added_to_tools_without_it(self):
        client = FakeClient([(200, {}, {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"items": []}}})])
        client.call("list_projects", {}, takes_project=False)
        self.assertNotIn("project_id", client.sent[0]["params"]["arguments"])

    def test_bridge_forwards_requests_and_skips_notification_replies(self):
        client = FakeClient([(200, {}, {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-11-25"}}),
                             (202, {}, None),
                             (200, {}, {"jsonrpc": "2.0", "id": 2, "result": {"content": []}})])
        stdin = io.StringIO("\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_datasets", "arguments": {}}}),
            "not json"]) + "\n")
        out = io.StringIO()
        bridge.serve(client, stdin, out)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r.get("id") for r in replies], [1, 2, None])
        self.assertEqual(replies[2]["error"]["code"], -32700)
        self.assertEqual(client.sent[2]["params"]["arguments"]["project_id"], "p1")


def tool_reply(content):
    return (200, {}, {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": content}})


class GateTests(Isolated):
    def gate(self, replies, *argv):
        client = FakeClient(replies)
        with mock.patch.object(cli, "client_for", return_value=client), mock.patch.object(cli.time, "sleep"):
            code, out, _ = self.run_cli("--json", "gate", *argv)
        return code, json.loads(out), client

    def test_training_run_is_evaluated_waited_on_and_passes(self):
        code, result, client = self.gate([
            tool_reply({"evaluation": {"run_id": "e1", "status": "pending"}}),
            tool_reply({"evaluation": {"run_id": "e1", "status": "completed"}}),
            tool_reply({"outcome": "pass", "reason": "Better."}),
        ], "--training-run", "t1", "--suite-version", "s1")
        self.assertEqual((code, result["outcome"], result["timed_out"]), (0, "pass", False))
        sent = [(m["params"]["name"], m["params"]["arguments"]) for m in client.sent]
        self.assertEqual(sent[0], ("evaluate_training_run", {"run_id": "t1", "suite_version": "s1", "project_id": "p1"}))
        self.assertEqual([name for name, _ in sent[1:]], ["get_evaluation", "check_regression_gate"])
        self.assertEqual(sent[2][1]["run_id"], "e1")

    def test_regression_and_incomplete_have_their_own_exit_codes(self):
        done = tool_reply({"evaluation": {"run_id": "e1", "status": "completed"}})
        code, result, _ = self.gate([done, tool_reply({"outcome": "regression"})], "--evaluation", "e1")
        self.assertEqual((code, result["exit_code"]), (5, 5))
        failed = tool_reply({"evaluation": {"run_id": "e1", "status": "failed"}})
        code, _, _ = self.gate([failed, tool_reply({"outcome": "incomplete"})], "--evaluation", "e1")
        self.assertEqual(code, 6)

    def test_timeout_stops_waiting_and_is_incomplete(self):
        running = tool_reply({"evaluation": {"run_id": "e1", "status": "running"}})
        code, result, client = self.gate([running, tool_reply({"outcome": "incomplete"})],
                                         "--evaluation", "e1", "--max-wait", "0")
        self.assertEqual((code, result["timed_out"]), (6, True))
        self.assertEqual(client.sent[0]["params"]["arguments"]["wait_seconds"], 0)

    def test_an_unknown_outcome_never_passes(self):
        done = tool_reply({"evaluation": {"run_id": "e1", "status": "completed"}})
        code, result, _ = self.gate([done, tool_reply({"outcome": "maybe"})], "--evaluation", "e1")
        self.assertEqual(code, 1)
        self.assertIn("no gate outcome", result["error"])

    def test_permission_refusal_keeps_exit_3(self):
        refused = (403, {}, {"jsonrpc": "2.0", "id": 1, "error": {"code": -32001, "message": "Missing scope evals:write"}})
        code, result, _ = self.gate([refused], "--training-run", "t1")
        self.assertEqual(code, 3)

    def test_suite_version_needs_a_training_run(self):
        code, _, _ = self.gate([], "--evaluation", "e1", "--suite-version", "s1")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
