"""Where the CLI keeps its server address, default project and credentials.

Settings come from, in order: command flags, environment variables
(MODELANVIL_URL, MODELANVIL_API_KEY, MODELANVIL_PROJECT), then the config file
(MODELANVIL_CLI_CONFIG, default ~/.config/modelanvil/cli.json, owner-only).
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

DEFAULT_URL = "http://127.0.0.1:8000"


def config_path() -> Path:
    custom = os.environ.get("MODELANVIL_CLI_CONFIG")
    if custom:
        return Path(custom).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "modelanvil" / "cli.json"


def load() -> Dict[str, Any]:
    path = config_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold an exclusive lock so concurrent CLI runs cannot lose each other's changes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path) + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)  # closing releases the lock on every platform


def _write(path: Path, data: Dict[str, Any]) -> None:
    """Write the JSON beside the config, fsync it and rename it into place.

    A crash mid-write leaves the previous file untouched instead of a truncated one.
    """
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name == "posix":
            os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        if os.name == "posix":
            folder = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(folder)  # make the rename itself survive a power loss
            finally:
                os.close(folder)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def save(data: Dict[str, Any]) -> None:
    path = config_path()
    with _locked(path):
        _write(path, data)


def update(**changes: Any) -> Dict[str, Any]:
    path = config_path()
    with _locked(path):
        data = load()
        for key, value in changes.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
        _write(path, data)
    return data


def server_url(flag: Optional[str] = None) -> str:
    return (flag or os.environ.get("MODELANVIL_URL") or load().get("url") or DEFAULT_URL).rstrip("/")


def project(flag: Optional[str] = None) -> Optional[str]:
    return flag or os.environ.get("MODELANVIL_PROJECT") or load().get("project") or None


def env_api_key() -> Optional[str]:
    return os.environ.get("MODELANVIL_API_KEY") or os.environ.get("MODELANVIL_TOKEN") or None


def describe(data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The config with secrets removed, for `anvil status`."""
    data = load() if data is None else data
    auth = data.get("auth") or {}
    return {"url": data.get("url"), "project": data.get("project"), "auth": auth.get("type"),
            "scopes": auth.get("scope"), "config_file": str(config_path())}
