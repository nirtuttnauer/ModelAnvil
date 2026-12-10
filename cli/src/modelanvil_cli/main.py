"""`anvil`: drive ModelAnvil from a terminal or an AI agent.

Every ModelAnvil MCP tool is also a command here (``start_fine_tune`` is
``anvil start-fine-tune``), with flags built from the tool's input schema.
Results print as JSON when piped or with ``--json``; exit codes are
0 ok, 1 the action failed, 2 bad input, 3 sign-in needed, 4 server unreachable.
`anvil gate` adds 5 regression and 6 incomplete (see GATE_EXIT).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from modelanvil_cli import __version__, bridge, catalog, config, login as login_flow
from modelanvil_cli.client import CliError, Credentials, McpClient, http

SKILL = Path(__file__).with_name("skill") / "SKILL.md"
WAITABLE = {"start_fine_tune": "training", "start_training_run": "training", "evaluate_training_run": "evaluation",
            "get_training_run": "training", "get_evaluation": "evaluation"}
TERMINAL = ("completed", "failed", "cancelled")
EXTENSION_FORMATS = {".jsonl": "jsonl", ".ndjson": "jsonl", ".json": "json", ".csv": "csv"}
BUILTINS = {"login", "logout", "status", "use", "tools", "call", "chat", "mcp", "setup", "version", "gate"}
# `anvil gate` exit codes. Sign-in/permission (3), unreachable server (4) and a
# failed tool call (1) keep their usual codes, so CI can tell them apart.
GATE_EXIT = {"pass": 0, "regression": 5, "incomplete": 6}


def command_name(tool: str) -> str:
    return tool.replace("_", "-")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser(tools: Optional[List[dict]] = None) -> argparse.ArgumentParser:
    tools = catalog.load() if tools is None else tools
    parser = argparse.ArgumentParser(
        prog="anvil", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Drive ModelAnvil: upload data, train small language models, read the verdict, evaluate, chat, deploy.",
        epilog="Typical loop:\n"
               "  anvil login\n  anvil upload-dataset --name support --content @examples.jsonl\n"
               "  anvil start-fine-tune --dataset-revision 12 --wait\n  anvil get-training-report --run-id <run>\n"
               "  anvil evaluate-training-run --run-id <run> --wait\n  anvil chat <model> \"How do I reset my password?\"\n"
               "  anvil deploy-model --name support-bot --model-version <model>\n\n"
               "String flags accept @path to read a file (@- reads stdin). Run `anvil tools` to list every action.")
    parser.add_argument("--url", help="ModelAnvil address (default: MODELANVIL_URL, saved login, or http://127.0.0.1:8000)")
    parser.add_argument("--api-key", help="API key to use for this command (default: MODELANVIL_API_KEY or saved login)")
    parser.add_argument("--project", help="Project id to work in (default: MODELANVIL_PROJECT or `anvil use`)")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON (the default when output is piped)")
    parser.add_argument("--timeout", type=float, default=120.0, help="Seconds to wait for each server answer")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    p = sub.add_parser("login", help="Sign in through the browser, or save an API key")
    p.add_argument("--api-key", dest="login_key", metavar="KEY", help="Save this API key instead of signing in through the browser")
    p.add_argument("--api-key-stdin", action="store_true", help="Read the API key from stdin")
    p.add_argument("--scope", default="", help="Space-separated scopes to ask for (default: all; narrow them on the consent screen)")
    p.add_argument("--no-browser", action="store_true", help="Print the sign-in link instead of opening a browser")
    sub.add_parser("logout", help="Forget saved credentials and end the browser sign-in")
    sub.add_parser("status", help="Show the server, sign-in, default project and whether the server answers")
    p = sub.add_parser("use", help="Set the default project for later commands")
    p.add_argument("project_id", help="Project id from `anvil list-projects` (or 'none' to clear)")
    p = sub.add_parser("tools", help="List every action ModelAnvil offers")
    p.add_argument("--refresh", action="store_true", help="Fetch the list from the server and cache it")
    p = sub.add_parser("call", help="Run any tool by name with JSON arguments")
    p.add_argument("tool", help="Tool name, for example start_fine_tune")
    p.add_argument("pairs", nargs="*", metavar="key=value", help="Arguments; values are parsed as JSON when they can be")
    p.add_argument("--args", dest="json_args", default=None, help="Arguments as a JSON object (or @file.json)")
    p.add_argument("--wait", action="store_true", help="For training and evaluation, wait until the run finishes")
    p = sub.add_parser("chat", help="Ask a model one question")
    p.add_argument("model", help="Model id from `anvil list-chat-models`")
    p.add_argument("prompt", help="What to ask (or @file)")
    p.add_argument("--system", help="System prompt")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    sub.add_parser("mcp", help="Run a local stdio MCP server that forwards to ModelAnvil (for Claude desktop and other apps)")
    p = sub.add_parser("setup", help="Connect Claude Code or Claude desktop, or install the Claude skill")
    p.add_argument("target", choices=["claude-code", "claude-desktop", "skill"])
    p.add_argument("--run", action="store_true", help="claude-code: run the `claude mcp add` command for you")
    p.add_argument("--stdio", action="store_true", help="claude-code: use the local `anvil mcp` bridge instead of HTTP")
    p.add_argument("--write", action="store_true", help="claude-desktop: add ModelAnvil to Claude desktop's config file")
    p.add_argument("--dir", help="skill: install into this project's .claude/skills instead of ~/.claude/skills")
    p = sub.add_parser("gate", help="CI regression gate: exit 0 pass, 5 regression, 6 incomplete",
                       description="Evaluate a training run against its base model (or read an existing evaluation), wait "
                                   "a bounded time, and exit 0 on a decisive pass, 5 on a regression, 6 when the evaluation "
                                   "is unfinished, failed or too small to call. 3 means sign-in or permission, 4 the server "
                                   "is unreachable, 1 another failure. Re-running reuses the same evaluation.")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--training-run", metavar="RUN_ID", help="Evaluate this completed training run (reuses an existing evaluation)")
    target.add_argument("--evaluation", metavar="EVAL_ID", help="Gate on this evaluation run instead")
    p.add_argument("--suite-version", help="With --training-run: the protected evaluation suite version to use")
    p.add_argument("--max-wait", type=float, default=1800.0, metavar="SECONDS",
                   help="Stop waiting after this many seconds and exit 6 (default 1800)")
    p = sub.add_parser("version", help="Print the CLI version")
    p.add_argument("--check", action="store_true", help="Also ask GitHub whether a newer ModelAnvil release is out")

    for tool in tools:
        name = tool["name"]
        if command_name(name) in BUILTINS:
            continue
        schema = tool.get("inputSchema") or {}
        required = set(schema.get("required") or [])
        description = tool.get("description") or ""
        p = sub.add_parser(command_name(name), help=(tool.get("title") or name), description=description)
        for prop, spec in (schema.get("properties") or {}).items():
            add_flag(p, prop, spec or {}, prop in required)
        p.add_argument("--args", dest="json_args", default=None, help="Extra arguments as a JSON object (or @file.json)")
        if name in WAITABLE:
            p.add_argument("--wait", action="store_true", help="Wait until the run finishes, printing progress to stderr")
        p.set_defaults(tool=name)
    return parser


def add_flag(parser: argparse.ArgumentParser, prop: str, spec: dict, required: bool) -> None:
    flag = "--" + prop.replace("_", "-")
    kind = spec.get("type")
    note = (spec.get("description") or "").strip()
    bits = [note] if note else []
    if required:
        bits.append("(required)")
    if "default" in spec:
        bits.append(f"(default {json.dumps(spec['default'])})")
    help_text = " ".join(bits) or None
    if kind == "boolean":
        parser.add_argument(flag, dest=prop, action="store_true", default=None, help=help_text)
        parser.add_argument("--no-" + prop.replace("_", "-"), dest=prop, action="store_false", help=argparse.SUPPRESS)
    elif kind == "integer":
        parser.add_argument(flag, dest=prop, type=int, default=None, help=help_text, metavar="N")
    elif kind == "number":
        parser.add_argument(flag, dest=prop, type=float, default=None, help=help_text, metavar="X")
    elif kind == "array" and (spec.get("items") or {}).get("type") == "string":
        parser.add_argument(flag, dest=prop, action="append", default=None, help=(help_text or "") + " (repeat for more)",
                            metavar="VALUE")
    elif kind in ("array", "object"):
        parser.add_argument(flag, dest=prop, default=None, help=(help_text or "") + " (JSON, or @file.json)", metavar="JSON")
        parser.set_defaults(**{"_json_" + prop: True})
    else:
        choices = spec.get("enum")
        parser.add_argument(flag, dest=prop, default=None, choices=choices, help=help_text,
                            metavar=None if choices else "TEXT")


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------
def read_value(value: str) -> str:
    """`@path` reads a file, `@-` reads stdin, `\\@x` is a literal '@x'."""
    if value.startswith("\\@"):
        return value[1:]
    if value.startswith("@") and len(value) > 1:
        source = value[1:]
        if source == "-":
            return sys.stdin.read()
        try:
            return Path(source).expanduser().read_text(encoding="utf-8")
        except OSError as exc:
            raise CliError(f"Cannot read {source}: {exc.strerror or exc}", code=2) from None
    return value


def parse_json(value: str, what: str) -> Any:
    try:
        return json.loads(read_value(value))
    except ValueError as exc:
        raise CliError(f"{what} must be JSON: {exc}", code=2) from None


def tool_arguments(args: argparse.Namespace, tool: dict) -> Dict[str, Any]:
    properties = ((tool.get("inputSchema") or {}).get("properties") or {})
    out: Dict[str, Any] = {}
    if getattr(args, "json_args", None):
        extra = parse_json(args.json_args, "--args")
        if not isinstance(extra, dict):
            raise CliError("--args must be a JSON object.", code=2)
        out.update(extra)
    for prop, spec in properties.items():
        value = getattr(args, prop, None)
        if value is None:
            continue
        kind = (spec or {}).get("type")
        if kind in ("array", "object") and isinstance(value, str):
            value = parse_json(value, "--" + prop.replace("_", "-"))
        elif kind == "string" and isinstance(value, str):
            value = read_value(value)
        elif kind == "array" and isinstance(value, list):
            value = [read_value(item) if isinstance(item, str) else item for item in value]
        out[prop] = value
    if tool["name"] == "upload_dataset" and "format" not in out:
        source = getattr(args, "content", None) or ""
        if source.startswith("@"):
            fmt = EXTENSION_FORMATS.get(Path(source[1:]).suffix.lower())
            if fmt:
                out["format"] = fmt
    return out


def pair_arguments(pairs: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key:
            raise CliError(f"Expected key=value, got {pair!r}.", code=2)
        raw = read_value(raw)
        try:
            out[key] = json.loads(raw)
        except ValueError:
            out[key] = raw
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def emit(value: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(value, indent=2, default=str))
    else:
        print(render(value).rstrip())


def render(value: Any, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return pad + "{}\n"
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}{key}:\n{render(item, indent + 1)}")
            else:
                lines.append(f"{pad}{key}: {scalar(item)}\n")
        return "".join(lines)
    if isinstance(value, list):
        if not value:
            return pad + "[]\n"
        lines = []
        for item in value:
            if isinstance(item, dict) and item:
                body = render(item, indent + 1)
                lines.append(pad + "- " + body.lstrip())
            else:
                lines.append(f"{pad}- {scalar(item)}\n")
        return "".join(lines)
    return pad + scalar(value) + "\n"


def scalar(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def progress(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def client_for(args: argparse.Namespace) -> McpClient:
    url = config.server_url(args.url)
    return McpClient(url, Credentials(url, args.api_key), project=config.project(args.project), timeout=args.timeout)


def run_id_of(kind: str, result: Any) -> Optional[str]:
    if not isinstance(result, dict):
        return None
    if kind == "training":
        run = result.get("run") if isinstance(result.get("run"), dict) else result
        return run.get("run_id") or (run.get("run") or {}).get("run_id") if isinstance(run, dict) else None
    evaluation = result.get("evaluation") if isinstance(result.get("evaluation"), dict) else result
    return evaluation.get("run_id")


def status_of(kind: str, result: dict) -> Optional[str]:
    if kind == "evaluation":
        return (result.get("evaluation") or {}).get("status")
    return result.get("status") or (result.get("run") or {}).get("status")


def wait_for(client: McpClient, kind: str, run_id: str, tools: Dict[str, dict]) -> dict:
    tool = "get_training_run" if kind == "training" else "get_evaluation"
    last = None
    while True:
        result = client.call(tool, {"run_id": run_id, "wait_seconds": 50}, takes_project=catalog.takes_project(tools.get(tool)))
        status = status_of(kind, result)
        line = describe_progress(kind, result)
        if line != last:
            progress(line)
            last = line
        if status in TERMINAL or status is None:
            return result
        time.sleep(1)


def describe_progress(kind: str, result: dict) -> str:
    if kind == "evaluation":
        return f"evaluation: {status_of(kind, result)}"
    run = result.get("run") if isinstance(result.get("run"), dict) else result
    step, total = run.get("current_step") or run.get("progress_step"), run.get("total_steps")
    loss = run.get("latest_loss")
    text = f"training: {status_of(kind, result)}"
    if step is not None and total:
        text += f" · step {step}/{total}"
    if isinstance(loss, (int, float)):
        text += f" · loss {loss:.4f}"
    return text


def run_tool(args, client: McpClient, name: str, arguments: dict, tools: Dict[str, dict]) -> Any:
    tool = tools.get(name)
    result = client.call(name, arguments, takes_project=catalog.takes_project(tool))
    kind = WAITABLE.get(name)
    if getattr(args, "wait", False) and kind:
        run_id = arguments.get("run_id") if name.startswith("get_") else run_id_of(kind, result)
        if not run_id:
            raise CliError("Started, but the answer had no run id to wait on.", data=result)
        progress(f"Waiting for {kind} run {run_id} …")
        finished = wait_for(client, kind, run_id, tools)
        result = finished if name.startswith("get_") else {"started": result, "finished": finished}
        if kind == "training" and status_of(kind, finished) == "completed":
            report = client.call("get_training_report", {"run_id": run_id},
                                 takes_project=catalog.takes_project(tools.get("get_training_report")))
            result["report"] = report
    return result


def cmd_login(args) -> Any:
    url = config.server_url(args.url)
    key = args.login_key or (sys.stdin.readline().strip() if args.api_key_stdin else None)
    if key:
        auth = {"type": "api_key", "key": key}
    else:
        auth = login_flow.browser_login(url, scope=args.scope, open_browser=not args.no_browser, announce=progress)
    previous = config.load()
    if previous.get("auth", {}).get("type") == "oauth" and previous.get("url", url) == url:
        login_flow.revoke(previous["auth"])
    client = McpClient(url, Credentials(url, key), timeout=args.timeout)
    if not key:
        client.credentials.stored = auth
    projects = client.call("list_projects", {}, takes_project=False)
    changes: Dict[str, Any] = {"url": url, "auth": auth}
    items = projects.get("items") or []
    current = config.load().get("project")
    if len(items) == 1 and not current:
        changes["project"] = items[0].get("project_id") or items[0].get("id")
    config.update(**changes)
    return {"signed_in": True, "url": url, "auth": auth["type"], "scopes": auth.get("scope"),
            "projects": [{"id": p.get("project_id") or p.get("id"), "name": p.get("name")} for p in items],
            "default_project": changes.get("project") or current}


def cmd_logout(args) -> Any:
    stored = config.load()
    auth = stored.get("auth") or {}
    login_flow.revoke(auth)
    config.update(auth=None)
    return {"signed_out": True, "was": auth.get("type")}


def cmd_status(args) -> Any:
    url = config.server_url(args.url)
    info = {"cli": __version__, "url": url, **{k: v for k, v in config.describe().items() if k != "url"}}
    info["project"] = config.project(args.project)
    status, _, health = http("GET", url + "/api/v1/health/", timeout=10)
    info["server"] = health if status == 200 else {"status": "unhealthy", "http": status}
    credentials = Credentials(url, args.api_key)
    info["auth"] = credentials.kind
    if credentials.kind:
        client = McpClient(url, credentials, timeout=args.timeout)
        tools = client.list_tools()
        info["tools_available"] = len(tools)
        info["projects"] = [{"id": p.get("project_id") or p.get("id"), "name": p.get("name")}
                            for p in client.call("list_projects", {}, takes_project=False).get("items", [])]
    else:
        info["hint"] = "Run `anvil login` or set MODELANVIL_API_KEY."
    return info


RELEASE_FEED = "https://api.github.com/repos/nirtuttnauer/ModelAnvil/releases/latest"
RELEASES_PAGE = "https://github.com/nirtuttnauer/ModelAnvil/releases"


def version_key(value: str):
    """A sortable key for 1.2.3 or 1.2.3-rc.1 (pre-releases sort first), or None."""
    core, _, pre = str(value or "").strip().lstrip("v").partition("+")[0].partition("-")
    parts = core.split(".")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        return None
    pre_key = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre.split(".")) if pre else None
    return tuple(int(part) for part in parts) + ((0, pre_key) if pre_key else (1, ()),)


def cmd_version(args) -> Any:
    result: Dict[str, Any] = {"cli": __version__}
    if not getattr(args, "check", False):
        return result
    if os.environ.get("MODELANVIL_OFFLINE") == "1" or os.environ.get("MODELANVIL_UPDATE_CHECK") == "0":
        return {**result, "update_check": "off"}
    try:
        status, _, body = http("GET", os.environ.get("MODELANVIL_UPDATE_FEED") or RELEASE_FEED, timeout=10)
    except CliError:
        return {**result, "update_check": "unreachable", "releases": RELEASES_PAGE}
    tag = str((body or {}).get("tag_name") or "") if status == 200 and isinstance(body, dict) else ""
    latest = tag[len("desktop-v"):] if tag.startswith("desktop-v") else tag.lstrip("v")
    if not version_key(latest):
        return {**result, "update_check": "unreachable", "releases": RELEASES_PAGE}
    newer = bool(version_key(__version__)) and version_key(latest) > version_key(__version__)
    result.update(latest=latest, update_available=newer, release=(body or {}).get("html_url") or RELEASES_PAGE)
    if newer:
        result["upgrade"] = "Download the new release, or run `pip install --upgrade ./cli` from an updated ModelAnvil checkout."
    return result


def cmd_tools(args) -> Any:
    tools = catalog.load()
    if args.refresh:
        url = config.server_url(args.url)
        tools = client_for(args).list_tools()
        catalog.save_cache(tools, url)
    return {"tools": [{"command": "anvil " + command_name(t["name"]), "tool": t["name"], "title": t.get("title"),
                       "read_only": (t.get("annotations") or {}).get("readOnlyHint", False)} for t in tools]}


def cmd_chat(args, client: McpClient, tools) -> Any:
    messages = ([{"role": "system", "content": read_value(args.system)}] if args.system else []) + [
        {"role": "user", "content": read_value(args.prompt)}]
    return client.call("chat_with_model", {"model": args.model, "messages": messages, "max_tokens": args.max_tokens,
                                           "temperature": args.temperature},
                       takes_project=catalog.takes_project(tools.get("chat_with_model")))


def cmd_gate(args, client: McpClient, tools) -> Any:
    takes = lambda name: catalog.takes_project(tools.get(name))  # noqa: E731
    if args.suite_version and not args.training_run:
        raise CliError("--suite-version only applies with --training-run.", code=2)
    evaluation_id = args.evaluation
    if args.training_run:
        arguments = {"run_id": args.training_run}
        if args.suite_version:
            arguments["suite_version"] = args.suite_version
        started = client.call("evaluate_training_run", arguments, takes_project=takes("evaluate_training_run"))
        evaluation_id = run_id_of("evaluation", started)
        if not evaluation_id:
            raise CliError("The evaluation started, but the answer had no evaluation id.", data=started)
    deadline = time.monotonic() + max(0.0, args.max_wait)
    status, last = None, None
    while True:
        remaining = deadline - time.monotonic()
        wait = int(max(0, min(50, remaining)))
        current = client.call("get_evaluation", {"run_id": evaluation_id, "cases": 0, "wait_seconds": wait},
                              takes_project=takes("get_evaluation"))
        status = status_of("evaluation", current)
        if status != last:
            progress(f"evaluation {evaluation_id}: {status}")
            last = status
        if status in TERMINAL or status is None or deadline - time.monotonic() <= 0:
            break
        time.sleep(1)
    gate = client.call("check_regression_gate", {"run_id": evaluation_id}, takes_project=takes("check_regression_gate"))
    if not isinstance(gate, dict) or gate.get("outcome") not in GATE_EXIT:
        raise CliError("The server gave no gate outcome. Update ModelAnvil, or run `anvil tools --refresh`.", data=gate)
    gate["timed_out"] = status not in TERMINAL
    gate["exit_code"] = GATE_EXIT[gate["outcome"]]
    return gate


def anvil_command() -> List[str]:
    found = shutil.which("anvil")
    return [found] if found else [sys.executable, "-m", "modelanvil_cli"]


def desktop_config_path() -> Path:
    system = platform.system()
    if system == "Darwin":
        return Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
    if system == "Windows":
        return Path(os.environ.get("APPDATA", str(Path.home()))) / "Claude" / "claude_desktop_config.json"
    return Path.home() / ".config/Claude/claude_desktop_config.json"


def cmd_setup(args) -> Any:
    url = config.server_url(args.url)
    if args.target == "claude-code":
        if args.stdio:
            command = ["claude", "mcp", "add", "--scope", "user", "modelanvil", "--", *anvil_command(), "mcp"]
        else:
            command = ["claude", "mcp", "add", "--transport", "http", "--scope", "user", "modelanvil", url + "/mcp"]
        result = {"command": shlex.join(command),
                  "next": "In Claude Code, run /mcp and choose modelanvil to sign in." if not args.stdio else
                          "The bridge uses your `anvil login` credentials."}
        if args.run:
            if not shutil.which("claude"):
                raise CliError("The `claude` command is not on PATH. Install Claude Code, or run the printed command later.")
            done = subprocess.run(command, capture_output=True, text=True)  # noqa: S603 - fixed argv
            result.update(ran=True, exit_code=done.returncode, output=(done.stdout + done.stderr).strip()[-2000:])
            if done.returncode:
                raise CliError("`claude mcp add` failed: " + result["output"], data=result)
        return result
    if args.target == "claude-desktop":
        entry = {"command": anvil_command()[0], "args": [*anvil_command()[1:], "mcp"]}
        if config.server_url(None) != url:
            entry["env"] = {"MODELANVIL_URL": url}
        path = desktop_config_path()
        result = {"config_file": str(path), "add": {"mcpServers": {"modelanvil": entry}},
                  "next": "Restart Claude desktop. ModelAnvil's tools appear under the tools menu."}
        if args.write:
            try:
                current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            except ValueError:
                raise CliError(f"{path} is not valid JSON; fix it or add the entry by hand.", code=2) from None
            if path.exists():
                shutil.copyfile(path, str(path) + ".bak")
            current.setdefault("mcpServers", {})["modelanvil"] = entry
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(current, indent=2), encoding="utf-8")
            result["written"] = True
        return result
    base = Path(args.dir).expanduser() / ".claude" / "skills" if args.dir else Path.home() / ".claude" / "skills"
    target = base / "modelanvil" / "SKILL.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SKILL, target)
    return {"installed": str(target), "next": "Claude Code loads it in new sessions; ask it to train or evaluate a model."}


def main(argv: Optional[List[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    tools_list = catalog.load()
    parser = build_parser(tools_list)
    args = parser.parse_args(raw)
    as_json = args.json or not sys.stdout.isatty()
    tools = catalog.by_name(tools_list)
    try:
        if args.command == "version":
            result: Any = cmd_version(args)
        elif args.command == "login":
            result = cmd_login(args)
        elif args.command == "logout":
            result = cmd_logout(args)
        elif args.command == "status":
            result = cmd_status(args)
        elif args.command == "use":
            chosen = None if args.project_id.lower() == "none" else args.project_id
            config.update(project=chosen)
            result = {"default_project": chosen}
        elif args.command == "tools":
            result = cmd_tools(args)
        elif args.command == "mcp":
            return bridge.serve(client_for(args))
        elif args.command == "setup":
            result = cmd_setup(args)
        elif args.command == "chat":
            result = cmd_chat(args, client_for(args), tools)
        elif args.command == "gate":
            result = cmd_gate(args, client_for(args), tools)
            emit(result, as_json)
            return result["exit_code"]
        elif args.command == "call":
            arguments = parse_json(args.json_args, "--args") if args.json_args else {}
            if not isinstance(arguments, dict):
                raise CliError("--args must be a JSON object.", code=2)
            arguments.update(pair_arguments(args.pairs))
            result = run_tool(args, client_for(args), args.tool, arguments, tools)
        else:
            tool = tools[args.tool]
            result = run_tool(args, client_for(args), args.tool, tool_arguments(args, tool), tools)
    except CliError as exc:
        if as_json:
            print(json.dumps({"error": exc.message, "exit_code": exc.code, "details": exc.data}, indent=2, default=str))
        else:
            sys.stderr.write(f"Error: {exc.message}\n")
            if exc.data:
                sys.stderr.write(json.dumps(exc.data, indent=2, default=str)[:4000] + "\n")
        return exc.code
    except KeyboardInterrupt:
        return 130
    emit(result, as_json)
    if isinstance(result, dict) and isinstance(result.get("finished"), dict):
        final = status_of(WAITABLE.get(getattr(args, "tool", "") or "", "training"), result["finished"])
        if final in ("failed", "cancelled"):
            return 1
    return 0


def entry() -> None:
    sys.exit(main())


if __name__ == "__main__":
    entry()
