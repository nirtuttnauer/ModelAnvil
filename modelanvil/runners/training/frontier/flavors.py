"""Flavored frontier configuration from ``frontier.toml``.

The file holds named flavors (profiles) for runtimes, accelerators, cluster sizes and
model tiers. It never holds secrets: a flavor names secret environment variables in
``secret_env`` and their values come from the gitignored ``.env`` or the server's
process environment. ``MODELANVIL_FRONTIER_CONFIG`` points at another file.
"""
from __future__ import annotations

import math
import os
import re
import tomllib
from pathlib import Path
from typing import Any

from modelanvil.runners.training.frontier import catalog
from modelanvil.runners.training.frontier.planner import TRAINING_KEYS
from modelanvil.runners.training.frontier.spec import TIERS

SCHEMA = "modelanvil.frontier-flavors.v1"
ROOT = Path(__file__).resolve().parents[4]
DEFAULT_FILE = ROOT / "frontier.toml"
FLAVOR_KEYS = {"label", "description", "runtime", "accelerator", "nodes", "gpus_per_node",
               "rack_nodes", "hourly_rate_per_gpu", "tier", "training", "secret_env"}
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_ENV = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
MAX_NODES = 4096


def config_path() -> Path:
    override = os.environ.get("MODELANVIL_FRONTIER_CONFIG")
    return Path(override) if override else DEFAULT_FILE


def _int(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def load_flavors(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Read and validate the flavored config. Raises ValueError for any problem."""
    target = Path(path) if path is not None else config_path()
    try:
        raw = tomllib.loads(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read frontier config {target}: {exc.strerror or exc}.") from None
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Frontier config is not valid TOML: {exc}.") from None
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"Frontier config schema must be '{SCHEMA}'.")
    unknown = set(raw) - {"schema", "as_of", "flavors"}
    if unknown:
        raise ValueError(f"Unknown frontier config sections: {', '.join(sorted(unknown))}.")
    table = raw.get("flavors")
    if not isinstance(table, dict) or not table:
        raise ValueError("Frontier config needs at least one [flavors.<id>] entry.")
    clean: dict[str, dict[str, Any]] = {}
    for flavor_id, body in table.items():
        if not isinstance(flavor_id, str) or not _ID.match(flavor_id):
            raise ValueError(f"Flavor id '{flavor_id}' must be a lowercase slug of up to 40 characters.")
        if not isinstance(body, dict):
            raise ValueError(f"Flavor '{flavor_id}' must be a table.")
        extra = set(body) - FLAVOR_KEYS
        if extra:
            raise ValueError(f"Flavor '{flavor_id}' has unknown fields: {', '.join(sorted(extra))}.")
        for required in ("runtime", "accelerator", "nodes", "gpus_per_node", "tier"):
            if required not in body:
                raise ValueError(f"Flavor '{flavor_id}' is missing '{required}'.")
        runtime = catalog.get_runtime(body["runtime"])
        if not runtime["can_train"]:
            raise ValueError(f"Flavor '{flavor_id}': runtime '{runtime['id']}' is not a GPU training runtime.")
        accelerator = catalog.get_accelerator(body["accelerator"])
        if accelerator["id"] not in runtime["gpu_classes"]:
            raise ValueError(
                f"Flavor '{flavor_id}': accelerator '{accelerator['id']}' is not supported by runtime "
                f"'{runtime['id']}'.")
        nodes = _int(body["nodes"], f"{flavor_id}.nodes", 1, MAX_NODES)
        gpus = _int(body["gpus_per_node"], f"{flavor_id}.gpus_per_node", 1, runtime["max_gpus_per_node"])
        if nodes * gpus > 65536:
            raise ValueError(f"Flavor '{flavor_id}' asks for more than 65,536 GPUs.")
        if body["tier"] not in TIERS:
            raise ValueError(f"Flavor '{flavor_id}': unknown tier '{body['tier']}'.")
        entry: dict[str, Any] = {
            "id": flavor_id,
            "label": str(body.get("label") or flavor_id)[:120],
            "description": str(body.get("description") or "")[:500],
            "runtime": runtime["id"],
            "accelerator": accelerator["id"],
            "nodes": nodes,
            "gpus_per_node": gpus,
            "tier": body["tier"],
            "training": {},
            "secret_env": [],
            "flavor_file": str(target),
        }
        if "rack_nodes" in body:
            entry["rack_nodes"] = _int(body["rack_nodes"], f"{flavor_id}.rack_nodes", 1, MAX_NODES)
        if "hourly_rate_per_gpu" in body:
            rate = body["hourly_rate_per_gpu"]
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 100_000:
                raise ValueError(f"Flavor '{flavor_id}': hourly_rate_per_gpu must be 0-100000.")
            entry["hourly_rate_per_gpu"] = float(rate)
        training = body.get("training", {})
        if not isinstance(training, dict):
            raise ValueError(f"Flavor '{flavor_id}': training must be a table.")
        extra = set(training) - TRAINING_KEYS
        if extra:
            raise ValueError(f"Flavor '{flavor_id}' has unknown training fields: {', '.join(sorted(extra))}.")
        entry["training"] = dict(training)
        names = body.get("secret_env", [])
        if not isinstance(names, list) or len(names) > 32:
            raise ValueError(f"Flavor '{flavor_id}': secret_env must be a list of at most 32 variable names.")
        for name in names:
            if not isinstance(name, str) or not _ENV.match(name):
                raise ValueError(f"Flavor '{flavor_id}': secret_env names use uppercase letters, digits and underscore.")
            if name not in entry["secret_env"]:
                entry["secret_env"].append(name)
        clean[flavor_id] = entry
    return clean


def flavor_rows() -> list[dict[str, Any]]:
    """Flavors for the catalog. Says whether each named variable is set, never its value."""
    rows = []
    for entry in load_flavors().values():
        rows.append({
            **entry,
            "secrets_ready": {name: bool(os.environ.get(name)) for name in entry["secret_env"]},
            "secrets_note": "Values are read from the server's gitignored .env or process environment and are never returned.",
        })
    return rows


def resolve_flavor(flavor_id: Any, *, model: Any = None, training: dict[str, Any] | None = None,
                   cluster: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge a flavor with explicit request values; explicit values win."""
    if not isinstance(flavor_id, str) or not _ID.match(flavor_id):
        raise ValueError("flavor must be a flavor id from frontier.toml.")
    flavors = load_flavors()
    if flavor_id not in flavors:
        raise ValueError(f"Unknown flavor '{flavor_id}'. Choose one of: {', '.join(flavors)}.")
    if training is not None and not isinstance(training, dict):
        raise ValueError("training must be an object.")
    if cluster is not None and not isinstance(cluster, dict):
        raise ValueError("cluster must be an object.")
    entry = flavors[flavor_id]
    merged_cluster: dict[str, Any] = {
        "runtime": entry["runtime"], "accelerator": entry["accelerator"],
        "nodes": entry["nodes"], "gpus_per_node": entry["gpus_per_node"],
    }
    if "rack_nodes" in entry:
        merged_cluster["rack_nodes"] = entry["rack_nodes"]
    if "hourly_rate_per_gpu" in entry:
        merged_cluster["hourly_rate_per_gpu"] = entry["hourly_rate_per_gpu"]
    merged_cluster.update(cluster or {})
    return {
        "flavor": flavor_id,
        "model": model if model is not None else entry["tier"],
        "training": {**entry["training"], **(training or {})},
        "cluster": merged_cluster,
        "secret_env": list(entry["secret_env"]),
    }


__all__ = ["DEFAULT_FILE", "FLAVOR_KEYS", "SCHEMA", "config_path", "flavor_rows", "load_flavors", "resolve_flavor"]
