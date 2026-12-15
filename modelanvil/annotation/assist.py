"""Model-assisted draft labelling for annotation campaigns.

Asks a local coding-agent CLI for a draft label on a single annotation
sample and parses its answer into a small, validated prediction dict.

The free default is OpenCode running the SubQ Savant model::

    opencode run --model opencode-go/subq-savant-1.4-free --archived "<prompt>"

Adapter registry
----------------
``ADAPTERS`` is an ordered registry so more CLIs can be added later.

* ``opencode`` -- VERIFIED on this machine (opencode 2.5.1).
* ``claude``   -- PLACEHOLDER, UNTESTED. The argv shape is a best guess and no
  model id has been verified.
* ``codex``    -- PLACEHOLDER, UNTESTED. Same caveat as ``claude``.

Everything here is best-effort: model output is untrusted text, so replies are
parsed defensively and ``drafter`` never raises into an annotation batch.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Any, Callable, Optional

MAX_RATIONALE_CHARS = 500
_STDERR_TAIL_CHARS = 1000


def _available(executable: str) -> Callable[[], bool]:
    """Return a zero-argument callable reporting whether ``executable`` is on PATH."""

    def available() -> bool:
        return shutil.which(executable) is not None

    return available


#: Ordered adapter registry. Each entry has ``name``, ``label``, ``command``
#: (argv prefix), optional default ``model`` and an ``available()`` probe.
ADAPTERS: list[dict[str, Any]] = [
    {
        "name": "opencode",
        "label": "OpenCode",
        "command": ["opencode", "run"],
        "model": "opencode-go/subq-savant-1.4-free",
        "available": _available("opencode"),
    },
    {
        # UNTESTED placeholder: argv shape and model id are unverified.
        "name": "claude",
        "label": "Claude Code",
        "command": ["claude", "-p"],
        "model": None,
        "available": _available("claude"),
    },
    {
        # UNTESTED placeholder: argv shape and model id are unverified.
        "name": "codex",
        "label": "Codex",
        "command": ["codex", "exec"],
        "model": None,
        "available": _available("codex"),
    },
]


def adapter(name: str) -> dict[str, Any]:
    """Return the registry entry called ``name`` or raise ``ValueError``."""
    for entry in ADAPTERS:
        if entry["name"] == name:
            return entry
    known = ", ".join(entry["name"] for entry in ADAPTERS)
    raise ValueError(f"Unknown assist adapter {name!r}. Known adapters: {known}.")


def cli_adapters() -> list[dict[str, Any]]:
    """Return the registry as JSON-safe dicts for API/UI use."""
    return [
        {
            "name": entry["name"],
            "label": entry["label"],
            "command": list(entry["command"]),
            "model": entry.get("model"),
            "available": bool(entry["available"]()),
        }
        for entry in ADAPTERS
    ]


def _fence_for(text: str) -> str:
    """Pick a backtick fence that cannot be closed by the sample text itself."""
    fence = "```"
    while fence in text:
        fence += "`"
    return fence


def build_prompt(text: str, classes: list[str], instructions: str = "") -> str:
    """Build a prompt asking for one label as a strict JSON object."""
    labels = ", ".join(str(label) for label in classes)
    fence = _fence_for(text)
    parts = [
        "You are labelling a single annotation sample.",
        f"Choose exactly one label from this list: {labels}.",
    ]
    if instructions:
        parts.append(f"Additional instructions: {instructions}")
    parts.append(f"Sample text:\n{fence}\n{text}\n{fence}")
    parts.append(
        "Answer with JSON only: no prose, no explanation outside the JSON, no code fences. "
        'Use exactly this shape: {"label": "<one of the labels>", '
        '"confidence": <number between 0 and 1>, "rationale": "<one sentence>"}'
    )
    return "\n\n".join(parts)


def _strip_code_fences(reply: str) -> str:
    return re.sub(r"```[a-zA-Z0-9_-]*", "", reply)


def _first_json_object(text: str) -> Optional[str]:
    """Return the first balanced ``{...}`` object, ignoring braces inside strings."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index + 1]
        start = text.find("{", start + 1)
    return None


def _confidence(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"confidence must be a number, got {value!r}")
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"confidence must be a number, got {value!r}") from None
    if confidence != confidence:  # NaN
        raise ValueError("confidence must be a number, got NaN")
    return min(1.0, max(0.0, confidence))


def parse_reply(reply: str, classes: list[str]) -> dict[str, Any]:
    """Parse a CLI reply into ``{label, confidence, rationale}``.

    Accepts plain JSON, fenced JSON and prose wrapped around a JSON object.
    Raises ``ValueError`` with a useful message on unparsable or invalid output.
    """
    labels = list(classes)
    if not labels:
        raise ValueError("classes must not be empty.")

    cleaned = _strip_code_fences(str(reply or ""))
    payload = _first_json_object(cleaned)
    if payload is None:
        raise ValueError(f"No JSON object found in reply: {cleaned[:200]!r}")

    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Reply JSON is invalid ({exc}): {payload[:200]!r}") from None

    if not isinstance(data, dict):
        raise ValueError(f"Reply JSON must be an object, got {type(data).__name__}.")

    label = data.get("label")
    if not isinstance(label, str) or label not in labels:
        raise ValueError(f"Label {label!r} is not one of {labels}.")

    rationale = data.get("rationale", "")
    if not isinstance(rationale, str):
        rationale = str(rationale)

    return {
        "label": label,
        "confidence": _confidence(data.get("confidence", 0.0)),
        "rationale": rationale.strip()[:MAX_RATIONALE_CHARS],
    }


def draft_label(
    text: str,
    classes: list[str],
    *,
    adapter_name: str = "opencode",
    model: Optional[str] = None,
    instructions: str = "",
    timeout: int = 120,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> dict[str, Any]:
    """Ask a local coding-agent CLI for a draft label and parse its reply.

    ``runner`` defaults to :func:`subprocess.run` and exists so tests can avoid
    touching a real CLI.
    """
    entry = adapter(adapter_name)
    chosen_model = model if model is not None else entry.get("model")
    prompt = build_prompt(text, classes, instructions)

    argv = list(entry["command"])
    if chosen_model:
        argv += ["--model", chosen_model]
    if adapter_name == "opencode":
        argv += ["--archived", prompt]
    else:
        argv.append(prompt)

    run = runner or subprocess.run
    completed = run(argv, capture_output=True, text=True, timeout=timeout)

    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        tail = stderr[-_STDERR_TAIL_CHARS:] or "no stderr output"
        raise ValueError(
            f"{adapter_name} exited with status {completed.returncode}: {tail}"
        )

    result = parse_reply(completed.stdout or "", classes)
    result["adapter"] = adapter_name
    result["model"] = chosen_model
    return result


def drafter(classes: list[str], **options: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a ``content -> prediction`` callable for ``generate_drafts``.

    Any failure becomes an error prediction instead of an exception so an
    annotation batch never dies because one CLI call failed.
    """

    def draft(content: dict[str, Any]) -> dict[str, Any]:
        text = str(content.get("text", "")) if isinstance(content, dict) else str(content)
        try:
            result = draft_label(text, classes, **options)
        except Exception as exc:  # noqa: BLE001 - deliberately never raises
            return {"error": f"assist failed: {exc}", "predicted_label": None}
        return {
            "predicted_label": result["label"],
            "label": result["label"],
            "confidence": result["confidence"],
            "rationale": result["rationale"],
            "adapter": result.get("adapter"),
            "model": result.get("model"),
        }

    return draft
