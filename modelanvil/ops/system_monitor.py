"""Live host resource sample for the app's system monitor.

Reports what the API host can observe right now: CPU use, memory, artifact
disk and GPU memory. It uses the standard library plus vendor command-line
tools that are already on the host (``nvidia-smi``, ``rocm-smi``). It never
imports a tensor framework and never allocates device memory. Values that
cannot be observed are ``None``; nothing is estimated.

Samples are cached briefly so several open browser tabs cost one probe.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

CACHE_SECONDS = 2.0
CPU_SAMPLE_SECONDS = 0.1
TOOL_TIMEOUT_SECONDS = 2.0

_lock = threading.Lock()
_cache: dict[str, Any] = {"at": 0.0, "value": None}


def _run(command: list[str]) -> Optional[str]:
    if not shutil.which(command[0]):
        return None
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=TOOL_TIMEOUT_SECONDS, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _proc_stat() -> Optional[tuple[int, int]]:
    """Return (idle, total) jiffies from /proc/stat, or None off Linux."""
    try:
        line = Path("/proc/stat").read_text(encoding="ascii", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    parts = line.split()
    if not parts or parts[0] != "cpu":
        return None
    try:
        values = [int(value) for value in parts[1:]]
    except ValueError:
        return None
    if len(values) < 4:
        return None
    idle = values[3] + (values[4] if len(values) > 4 else 0)  # idle + iowait
    return idle, sum(values[:8])


def cpu_sample() -> dict[str, Any]:
    cores = os.cpu_count()
    try:
        load = [round(value, 2) for value in os.getloadavg()]
    except (AttributeError, OSError):
        load = None
    percent = None
    first = _proc_stat()
    if first is not None:
        time.sleep(CPU_SAMPLE_SECONDS)
        second = _proc_stat()
        if second is not None and second[1] > first[1]:
            busy = (second[1] - first[1]) - (second[0] - first[0])
            percent = round(max(0.0, min(100.0, 100.0 * busy / (second[1] - first[1]))), 1)
    elif sys.platform == "darwin":
        output = _run(["ps", "-A", "-o", "%cpu="])
        if output is not None and cores:
            try:
                total = sum(float(value) for value in output.split())
            except ValueError:
                total = None
            if total is not None:
                percent = round(max(0.0, min(100.0, total / cores)), 1)
    return {"percent": percent, "logical_cores": cores, "load_average": load}


def memory_sample() -> dict[str, Any]:
    total = available = None
    if sys.platform == "darwin":
        size = _run(["sysctl", "-n", "hw.memsize"])
        try:
            total = int(size.strip()) if size else None
        except ValueError:
            total = None
        stats = _run(["vm_stat"])
        if stats:
            page = re.search(r"page size of (\d+) bytes", stats)
            pages = {key: int(value) for key, value in re.findall(r"^Pages (\w[\w ]*?):\s+(\d+)\.", stats, re.MULTILINE)}
            if page and pages:
                free = sum(pages.get(key, 0) for key in ("free", "inactive", "speculative", "purgeable"))
                available = free * int(page.group(1))
    else:
        try:
            text = Path("/proc/meminfo").read_text(encoding="ascii", errors="replace")
        except OSError:
            text = ""
        values = {key: int(value) * 1024 for key, value in re.findall(r"^(\w+):\s+(\d+)\s*kB$", text, re.MULTILINE)}
        total = values.get("MemTotal")
        available = values.get("MemAvailable")
    used = total - available if total is not None and available is not None else None
    return {"total_bytes": total, "available_bytes": available, "used_bytes": used,
            "percent": round(100.0 * used / total, 1) if used is not None and total else None}


def disk_sample(path: str) -> dict[str, Any]:
    target = Path(path)
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        usage = shutil.disk_usage(target)
    except OSError:
        return {"label": "Artifact storage", "total_bytes": None, "used_bytes": None,
                "free_bytes": None, "percent": None}
    return {"label": "Artifact storage", "total_bytes": usage.total, "used_bytes": usage.used,
            "free_bytes": usage.free,
            "percent": round(100.0 * usage.used / usage.total, 1) if usage.total else None}


def _number(value: str) -> Optional[float]:
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return None


def nvidia_gpus() -> list[dict[str, Any]]:
    output = _run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                   "--format=csv,noheader,nounits"])
    devices = []
    for line in (output or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        used, total, util = _number(parts[2]), _number(parts[3]), _number(parts[4])
        devices.append({"id": f"cuda:{parts[0]}", "vendor": "NVIDIA", "name": parts[1][:120],
                        "memory_used_bytes": int(used * 1024 ** 2) if used is not None else None,
                        "memory_total_bytes": int(total * 1024 ** 2) if total is not None else None,
                        "utilization_percent": util, "memory_scope": "device"})
    return devices


def amd_gpus() -> list[dict[str, Any]]:
    output = _run(["rocm-smi", "--showmeminfo", "vram", "--showuse", "--json"])
    try:
        data = json.loads(output) if output else {}
    except ValueError:
        return []
    devices = []
    for key, entry in sorted(data.items()) if isinstance(data, dict) else []:
        if not (isinstance(entry, dict) and key.startswith("card")):
            continue
        total = _number(str(entry.get("VRAM Total Memory (B)", "")))
        used = _number(str(entry.get("VRAM Total Used Memory (B)", "")))
        util = _number(str(entry.get("GPU use (%)", "")))
        devices.append({"id": f"rocm:{key[4:]}", "vendor": "AMD", "name": f"AMD GPU {key[4:]}",
                        "memory_used_bytes": int(used) if used is not None else None,
                        "memory_total_bytes": int(total) if total is not None else None,
                        "utilization_percent": util, "memory_scope": "device"})
    return devices


def gpu_sample(memory: dict[str, Any]) -> list[dict[str, Any]]:
    devices = nvidia_gpus() or amd_gpus()
    if not devices and sys.platform == "darwin" and platform.machine() == "arm64":
        # Apple silicon GPUs share system memory; report that pool instead of inventing VRAM.
        devices = [{"id": "mps:0", "vendor": "Apple", "name": "Apple silicon GPU",
                    "memory_used_bytes": memory["used_bytes"], "memory_total_bytes": memory["total_bytes"],
                    "utilization_percent": None, "memory_scope": "shared_unified"}]
    for device in devices:
        used, total = device["memory_used_bytes"], device["memory_total_bytes"]
        device["memory_percent"] = round(100.0 * used / total, 1) if used is not None and total else None
    return devices


def sample(disk_path: str) -> dict[str, Any]:
    memory = memory_sample()
    return {"schema_version": 1, "sampled_at": time.time(),
            "cpu": cpu_sample(), "memory": memory, "disk": disk_sample(disk_path),
            "gpus": gpu_sample(memory)}


def cached_sample(disk_path: str) -> dict[str, Any]:
    with _lock:
        now = time.monotonic()
        if _cache["value"] is None or now - _cache["at"] >= CACHE_SECONDS:
            _cache["value"] = sample(disk_path)
            _cache["at"] = time.monotonic()
        return _cache["value"]
