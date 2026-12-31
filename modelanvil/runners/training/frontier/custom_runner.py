"""Validation and rendering for custom runners on a cluster the owner operates.

Secrets never live in the database or a bundle. A runner lists the names of secret
environment variables in ``secret_env``; their values come from the server's
gitignored ``.env`` (or its process environment) on the machine that runs the job.
"""
from __future__ import annotations

import re
import string
from typing import Any

from modelanvil.runners.training.frontier.catalog import CUSTOM_RUNNER_KINDS, MAX_RUNNER_TEMPLATE, RUNNER_PLACEHOLDERS

_ENV_KEY = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
_JOB_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
# A literal variable whose name looks like a credential is refused; put its name in secret_env instead.
_SECRETISH = re.compile(r"(SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE|API_?KEY|AUTH|_KEY$|^KEY$)")
MAX_SECRET_ENV = 16


def _clean_names(value: Any, field: str, limit: int) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > limit or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of at most {limit} variable names.")
    clean: list[str] = []
    for item in value:
        if not _ENV_KEY.match(item):
            raise ValueError(f"{field} names use uppercase letters, digits and underscore.")
        if item not in clean:
            clean.append(item)
    return clean


def validate_runner_input(*, name: Any, kind: Any, command_template: Any, environment: Any = None,
                          secret_env: Any = None, notes: Any = "") -> dict[str, Any]:
    """Return a clean runner definition or raise ValueError with words for the person."""
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120 or any(ord(c) < 32 for c in name):
        raise ValueError("Runner name must be 1-120 printable characters.")
    if kind not in CUSTOM_RUNNER_KINDS:
        raise ValueError(f"Runner kind must be one of: {', '.join(CUSTOM_RUNNER_KINDS)}.")
    if not isinstance(command_template, str) or not command_template.strip() or len(command_template) > MAX_RUNNER_TEMPLATE or "\x00" in command_template:
        raise ValueError(f"command_template must be 1-{MAX_RUNNER_TEMPLATE} characters.")
    seen_fields = set()
    try:
        pieces = list(string.Formatter().parse(command_template))
    except ValueError as exc:
        raise ValueError(f"command_template has misplaced braces: {exc}") from None
    for _, field, spec, conversion in pieces:
        if field is None:
            continue
        if field not in RUNNER_PLACEHOLDERS:
            raise ValueError(f"Unknown placeholder '{{{field}}}'. Allowed: {', '.join('{' + p + '}' for p in RUNNER_PLACEHOLDERS)}.")
        if spec or conversion:
            raise ValueError("Placeholders cannot carry format specs or conversions.")
        seen_fields.add(field)
    if environment is None:
        environment = {}
    if not isinstance(environment, dict) or len(environment) > 32:
        raise ValueError("environment must be an object of at most 32 literal variables.")
    clean_env: dict[str, str] = {}
    for key, value in environment.items():
        if not isinstance(key, str) or not _ENV_KEY.match(key):
            raise ValueError("Environment variable names use uppercase letters, digits and underscore.")
        if _SECRETISH.search(key):
            raise ValueError(f"'{key}' looks like a secret. Name it in secret_env and keep its value in the server's gitignored .env, not in a runner.")
        if not isinstance(value, str) or len(value) > 2000 or "\x00" in value:
            raise ValueError(f"Environment value for {key} must be a string of at most 2,000 characters.")
        clean_env[key] = value
    secrets = _clean_names(secret_env, "secret_env", MAX_SECRET_ENV)
    overlap = set(clean_env) & set(secrets)
    if overlap:
        raise ValueError(f"{', '.join(sorted(overlap))} cannot be both a literal variable and a secret_env name.")
    if not isinstance(notes, str) or len(notes) > 2000:
        raise ValueError("notes must be at most 2,000 characters.")
    return {"name": name.strip(), "kind": kind, "command_template": command_template, "environment": clean_env,
            "secret_env": secrets, "notes": notes, "placeholders": sorted(seen_fields)}


def render_runner_command(runner: dict[str, Any], plan: dict[str, Any], *, bundle_dir: str = "./frontier-run",
                          job_name: str = "frontier-run") -> str:
    """Fill a validated template from a plan. Values interpolated here are numbers or a safe slug."""
    if not isinstance(runner, dict) or runner.get("kind") not in CUSTOM_RUNNER_KINDS:
        raise ValueError("Runner definition is invalid.")
    if not isinstance(job_name, str) or not _JOB_NAME.match(job_name):
        raise ValueError("job_name must be a lowercase slug of letters, digits and dashes.")
    parallel = plan.get("parallel") or {}
    cluster = plan.get("cluster") or {}
    values = {
        "bundle_dir": bundle_dir,
        "nodes": int(cluster.get("nodes") or 0),
        "gpus_per_node": int(cluster.get("gpus_per_node") or 0),
        "world_size": int(cluster.get("total_gpus") or cluster.get("world_size") or 0),
        "tensor": int(parallel.get("tensor") or 1),
        "pipeline": int(parallel.get("pipeline") or 1),
        "expert": int(parallel.get("expert") or 1),
        "context": int(parallel.get("context") or 1),
        "data": int(parallel.get("data") or 1),
        "job_name": job_name,
    }
    # Validate again on render so a stored template from an older schema cannot leak fields.
    validate_runner_input(name=runner.get("name", "runner"), kind=runner["kind"],
                          command_template=runner.get("command_template", ""),
                          environment=runner.get("environment") or {},
                          secret_env=runner.get("secret_env") or [])
    return runner["command_template"].format(**values)


def runner_environment_lines(environment: dict[str, str], secret_env: list[str] | None = None) -> list[str]:
    """Deterministic shell exports for a bundle script. Secret values are required, never embedded."""
    lines = []
    for key in sorted(environment or {}):
        value = environment[key].replace("'", "'\\''")
        lines.append(f"export {key}='{value}'")
    for key in sorted(secret_env or []):
        lines.append(f": \"${{{key}:?Set {key} in your .env or execution environment before running this script}}\"")
        lines.append(f"export {key}")
    return lines


__all__ = ["render_runner_command", "runner_environment_lines", "validate_runner_input"]
