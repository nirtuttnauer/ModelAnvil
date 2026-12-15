"""Preflight and evidence checks for the first CUDA training qualification (#288).

This module never touches a GPU itself. ``scripts/qualify_cuda.py`` supplies a
probe from the installed PyTorch, runs the existing bounded qualification on an
NVIDIA host, then hands the recorded artifacts back here for validation and
optional registration in ``docs/engineering/supported-capabilities.json``.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

EVIDENCE_SCHEMA = "modelanvil.cuda-qualification/v1"
CAPABILITY_AREA = "Post-training on CUDA, ROCm and XPU"
MIN_STEPS = 3
_SHA256 = "0123456789abcdef"


class CudaUnavailable(RuntimeError):
    """The host cannot produce CUDA evidence; the message names what is missing."""


def environment_problems(info: Any) -> list[str]:
    """Static reasons a probe cannot start a CUDA qualification, most specific first."""
    if not isinstance(info, dict):
        return ["The CUDA probe returned no data."]
    if not info.get("available"):
        return [
            "CUDA is unavailable: PyTorch reports no usable GPU. Run this on an NVIDIA host with a "
            "CUDA PyTorch build (https://pytorch.org/get-started/locally/) and a current driver."
        ]
    count = info.get("device_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return ["CUDA reports no devices; check the driver and `nvidia-smi` on this host."]
    if not str(info.get("device_name") or "").strip():
        return ["The CUDA device has no name; a real GPU SKU is required in the evidence."]
    if not str(info.get("cuda_version") or "").strip():
        return ["This PyTorch build has no CUDA version (a CPU-only wheel?). Install a CUDA build of torch."]
    if not str(info.get("torch_version") or "").strip():
        return ["The PyTorch version is unknown; reinstall the pinned GPU environment."]
    return []


def environment(info: dict[str, Any]) -> dict[str, Any]:
    """Validate a probe mapping and return the normalized, recorded environment."""
    problems = environment_problems(info)
    if problems:
        raise CudaUnavailable(" ".join(problems))
    index = info.get("device_index", 0)
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < info["device_count"]:
        raise CudaUnavailable(f"Device index {index!r} is outside the {info['device_count']} visible CUDA devices.")
    return {
        "device": f"cuda:{index}",
        "gpu_sku": str(info["device_name"]).strip(),
        "cuda_version": str(info["cuda_version"]),
        "torch_version": str(info["torch_version"]),
        "driver_version": str(info.get("driver_version") or "unknown"),
        "device_count": info["device_count"],
    }


def probe(torch_module: Any, index: int = 0) -> dict[str, Any]:
    """Read the CUDA identity from an imported torch module (a fake in tests)."""
    count = int(torch_module.cuda.device_count())
    return {
        "available": bool(torch_module.cuda.is_available()),
        "device_count": count,
        "device_index": index,
        "device_name": torch_module.cuda.get_device_name(index) if count else "",
        "cuda_version": torch_module.version.cuda,
        "torch_version": torch_module.__version__,
    }


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in _SHA256 for char in value)


def evidence_problems(report: Any) -> list[str]:
    """Everything the recorded CUDA report must contain before it can be registered."""
    if not isinstance(report, dict):
        return ["The CUDA evidence is not a JSON object."]
    problems = []
    if report.get("schema") != EVIDENCE_SCHEMA:
        problems.append(f"schema must be {EVIDENCE_SCHEMA}.")
    if not str(report.get("device") or "").startswith("cuda:"):
        problems.append("device must be an explicit cuda:N.")
    for key in ("gpu_sku", "cuda_version", "torch_version", "driver_version"):
        if not isinstance(report.get(key), str) or not report[key].strip():
            problems.append(f"{key} must be recorded.")
    for key in ("contract_digest", "build_digest"):
        if not _is_digest(report.get(key)):
            problems.append(f"{key} must be a SHA-256 digest.")
    steps = report.get("steps")
    if not isinstance(steps, list) or len(steps) < MIN_STEPS:
        problems.append(f"at least {MIN_STEPS} measured steps are required.")
    else:
        seen = set()
        for item in steps:
            if not isinstance(item, dict):
                problems.append("each step must be an object.")
                continue
            number = item.get("step")
            if isinstance(number, bool) or not isinstance(number, int) or number < 1 or number in seen:
                problems.append(f"step number {number!r} is missing, duplicated or invalid.")
                continue
            seen.add(number)
            loss = item.get("loss")
            if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
                problems.append(f"step {number} has no finite measured loss.")
            elapsed = item.get("elapsed_seconds")
            if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or elapsed <= 0:
                problems.append(f"step {number} has no positive measured duration.")
            if not _is_digest(item.get("checkpoint_sha256")):
                problems.append(f"step {number} has no checkpoint hash.")
    if report.get("recovery_identical") is not True:
        problems.append("recovery must be recorded as producing identical weights.")
    if report.get("usage_settled_steps") != MIN_STEPS:
        problems.append(f"exactly {MIN_STEPS} training steps must be settled in accounting.")
    if not _is_digest(report.get("candidate_sha256")):
        problems.append("the final candidate weight hash must be recorded.")
    return problems


def evidence_from_pilot(pilot: dict[str, Any], *, hardware: dict[str, Any], contract_digest: str,
                        build_digest: str, recovery_identical: bool | None = None) -> dict[str, Any]:
    """Shape the existing GPU pilot report into the CUDA evidence record."""
    metrics = pilot.get("metrics") or []
    checkpoints = {item["step"]: item for item in pilot.get("checkpoints") or []}
    steps = [{
        "step": item["step"],
        "loss": item["loss"],
        "elapsed_seconds": item.get("engine_wall_seconds") or item.get("cpu_seconds"),
        "checkpoint_sha256": (checkpoints.get(item["step"]) or {}).get("weights_sha256"),
    } for item in metrics]
    candidate = (pilot.get("checkpoints") or [{}])[-1].get("weights_sha256")
    if pilot.get("budget"):
        settled = float((pilot["budget"][0] or {}).get("settled") or 0)
    else:
        settled = sum(float(item.get("quantity") or 0) for item in pilot.get("usage") or [])
    recovered = pilot.get("recovery_identical") if recovery_identical is None else recovery_identical
    return {
        "schema": EVIDENCE_SCHEMA,
        "device": hardware["device"],
        "gpu_sku": hardware["gpu_sku"],
        "cuda_version": hardware["cuda_version"],
        "torch_version": hardware["torch_version"],
        "driver_version": hardware["driver_version"],
        "contract_digest": contract_digest,
        "build_digest": build_digest,
        "steps": steps,
        "recovery_identical": bool(recovered),
        "usage_settled_steps": int(settled),
        "candidate_sha256": candidate,
        "run_id": pilot.get("run_id"),
        "scope": pilot.get("scope"),
    }


def capability_entry(report: dict[str, Any], evidence_path: str) -> dict[str, Any]:
    """The registry row this evidence supports: CUDA qualified, other vendors still open."""
    return {
        "area": CAPABILITY_AREA,
        "level": "hardware_qualified",
        "basis": (
            f"CUDA training qualified on {report['gpu_sku']} with CUDA {report['cuda_version']} and "
            f"PyTorch {report['torch_version']}: three measured steps, checkpoint recovery and settled "
            "accounting. ROCm and XPU remain configuration only."
        ),
        "evidence": [{"path": evidence_path, "sha256": hashlib.sha256(
            json.dumps(report, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}],
    }


def merge_capability(manifest: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """Replace the matching registry row, refusing an unknown area."""
    rows = manifest.get("readme_rows")
    if not isinstance(rows, list):
        raise ValueError("Capability manifest has no readme_rows list.")
    for index, row in enumerate(rows):
        if isinstance(row, dict) and row.get("area") == entry["area"]:
            rows[index] = entry
            return manifest
    raise ValueError(f"No capability row named {entry['area']!r}.")


def write_evidence(directory: Path, report: dict[str, Any]) -> Path:
    path = directory / "cuda-qualification.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return path
