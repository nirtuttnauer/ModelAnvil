"""Outbound HTTP worker. No Django, database or broker initialization."""
from __future__ import annotations

import json
import ipaddress
import argparse
import importlib
import hashlib
import math
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

from modelanvil.compute.remote_gpu import (
    ColdPullScope,
    RemoteGPUAdapter,
    RemoteGPUConfig,
    RemoteGPUError,
    validate_cold_pull_estimate,
)


class WorkerProtocolError(RuntimeError):
    """Sanitized transport/protocol failure; never includes server bodies or tokens."""


def _canonical_uuid(value):
    return isinstance(value, str) and re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value,
    ) is not None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RemoteExecutionContext:
    def __init__(self, agent, descriptor):
        self.agent = agent
        self.descriptor = descriptor
        self.lease_lost = False
        self.cancel_requested = False
        self._lock = threading.Lock()
        self.result_egress = descriptor.get("result_egress", "envelope")
        self.remote_gpu_evidence = None
        if self.result_egress not in {"envelope", "metadata_only"}:
            raise WorkerProtocolError("Unknown result-egress policy.")
        if agent.result_egress == "metadata_only":
            self.result_egress = "metadata_only"

    def identity(self):
        return {"worker_id": self.agent.worker_id, "attempt_id": self.descriptor["attempt_id"],
                "fencing_token": self.descriptor["fencing_token"]}

    def heartbeat(self, progress=None):
        with self._lock:
            if self.cancel_requested or self.lease_lost:
                return False
            payload = self.identity()
            if progress is not None:
                payload["progress"] = progress
            try:
                response = self.agent._post("heartbeat/", payload)
                if response.get("ok") is not True:
                    raise WorkerProtocolError("Lease renewal was not acknowledged.")
                mode = response.get("result_egress", self.result_egress)
                if mode not in {"envelope", "metadata_only"}:
                    raise WorkerProtocolError("Unknown result-egress policy.")
                if mode == "metadata_only":
                    self.result_egress = mode
                self.descriptor["lease_expires_at"] = response["lease_expires_at"]
                self.cancel_requested = response.get("desired_action") == "cancel"
            except (WorkerProtocolError, KeyError):
                self.lease_lost = True
            return not self.cancel_requested and not self.lease_lost

    def remaining_lease(self):
        try:
            expiry = datetime.fromisoformat(self.descriptor["lease_expires_at"])
            remaining = (expiry - datetime.now(timezone.utc)).total_seconds()
            if remaining <= 0:
                self.lease_lost = True
            return remaining
        except (KeyError, TypeError, ValueError):
            self.lease_lost = True
            return 0

    @contextmanager
    def cold_pull(self, *, estimated_seconds: int, estimated_bytes: int):
        """Authorize before heavy sync and append one idempotent usage measurement."""
        if self.agent.remote_gpu is None:
            raise WorkerProtocolError("Cold-pull accounting requires a remote GPU allocation.")
        try:
            validate_cold_pull_estimate(self.agent.remote_gpu, estimated_seconds, estimated_bytes)
        except RemoteGPUError:
            raise WorkerProtocolError("Cold-pull estimate exceeds the configured budget.") from None
        if self.cancel_requested or self.lease_lost or self.remaining_lease() <= 0:
            raise WorkerProtocolError("Cold-pull access is no longer active.")
        response = self.agent._post("cold-pull/", {
            **self.identity(), "phase": "authorize",
            "estimated_seconds": estimated_seconds, "estimated_bytes": estimated_bytes,
        })
        if response.get("ok") is not True:
            raise WorkerProtocolError("Cold-pull authorization was not acknowledged.")
        scope = ColdPullScope(estimated_seconds=estimated_seconds, estimated_bytes=estimated_bytes,
                              started_at=time.monotonic())
        try:
            yield scope
        finally:
            actual_seconds = round(max(0.0, time.monotonic() - scope.started_at), 6)
            try:
                response = self.agent._post("cold-pull/", {
                    **self.identity(), "phase": "record", "actual_seconds": actual_seconds,
                    "bytes_transferred": scope.bytes_transferred,
                })
            except WorkerProtocolError:
                # Never silently treat an unrecorded cold pull as free.  The
                # executor fails closed and the durable job is not rerun here.
                raise
            if response.get("ok") is not True:
                raise WorkerProtocolError("Cold-pull usage was not acknowledged.")

    def download_artifact(self, grant_id, *, sha256, byte_size):
        """Return verified input bytes, never a partial or unverified stream."""
        return self.agent._download_artifact(grant_id, sha256=sha256, byte_size=byte_size, context=self)

    def discover_artifacts(self, *, cursor=None):
        """Fetch one page of existing input authority, never issue or download it."""
        if cursor is not None and not _canonical_uuid(cursor):
            raise WorkerProtocolError("Invalid artifact discovery cursor.")
        if self.cancel_requested or self.lease_lost or self.remaining_lease() <= 0:
            raise WorkerProtocolError("Artifact access is no longer active.")
        payload = self.identity()
        if cursor is not None:
            payload["cursor"] = cursor
        response = self.agent._post("artifact-grants/discover/", payload)
        try:
            if (not isinstance(response, dict) or set(response) != {"attempt_id", "grants", "next_cursor"}
                    or response["attempt_id"] != self.descriptor["attempt_id"]
                    or not isinstance(response["grants"], list) or len(response["grants"]) > 32):
                raise ValueError
            next_cursor = response["next_cursor"]
            if next_cursor is not None and not _canonical_uuid(next_cursor):
                raise ValueError
            previous = cursor or ""
            for reference in response["grants"]:
                if (not isinstance(reference, dict)
                        or set(reference) != {"grant_id", "artifact_id", "sha256", "byte_size", "expires_at"}
                        or not _canonical_uuid(reference["grant_id"])
                        or not _canonical_uuid(reference["artifact_id"])
                        or reference["grant_id"] <= previous
                        or not isinstance(reference["sha256"], str)
                        or not re.fullmatch(r"[0-9a-f]{64}", reference["sha256"])
                        or isinstance(reference["byte_size"], bool)
                        or not isinstance(reference["byte_size"], int) or reference["byte_size"] < 0):
                    raise ValueError
                expiry = datetime.fromisoformat(reference["expires_at"])
                if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc):
                    raise ValueError
                previous = reference["grant_id"]
            if next_cursor is not None and (next_cursor < previous or next_cursor <= (cursor or "")):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise WorkerProtocolError("Invalid artifact discovery response.") from None
        if self.cancel_requested or self.lease_lost or self.remaining_lease() <= 0:
            raise WorkerProtocolError("Artifact access is no longer active.")
        return response


class RemoteWorkerAgent:
    def __init__(self, *, endpoint_url, worker_token, worker_id, pool,
                 timeout=10.0, heartbeat_interval=10.0, allow_loopback_http=False,
                 result_egress="envelope", artifact_max_bytes=16 * 1024 * 1024,
                 remote_gpu=None, gpu_probe=None, metadata_probe=None):
        try:
            parsed = urlsplit(endpoint_url)
            _ = parsed.port  # Validate a supplied port without including its value in errors.
            invalid = (
                not parsed.hostname or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment or "?" in endpoint_url or "#" in endpoint_url
                or "\\" in endpoint_url or any(ord(c) <= 32 or ord(c) == 127 for c in endpoint_url)
                or parsed.path.rstrip("/") != "/api/v1/workers"
            )
            if parsed.scheme == "http" and allow_loopback_http:
                invalid = invalid or not ipaddress.ip_address(parsed.hostname or "").is_loopback
            elif parsed.scheme != "https":
                invalid = True
            if invalid:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError("Worker endpoint must be HTTPS; HTTP is limited to explicit numeric loopback opt-in.") from None
        if not isinstance(worker_token, str) or not re.fullmatch(r"mkw_[A-Za-z0-9_-]{43}", worker_token):
            raise ValueError("A scoped worker credential is required.")
        if isinstance(worker_id, bool) or not isinstance(worker_id, int) or worker_id <= 0:
            raise ValueError("A positive integer worker ID is required.")
        if not isinstance(pool, str) or not pool:
            raise ValueError("A pool name is required.")
        if not math.isfinite(timeout) or not 0 < timeout <= 300:
            raise ValueError("Request timeout must be finite and between zero and 300 seconds.")
        if not math.isfinite(heartbeat_interval) or heartbeat_interval <= 0:
            raise ValueError("Heartbeat interval must be positive and finite.")
        self.endpoint_url = endpoint_url.rstrip("/") + "/"
        self._worker_token = worker_token
        self.worker_id = worker_id
        self.pool = pool
        self.timeout = timeout
        self.heartbeat_interval = heartbeat_interval
        if result_egress not in {"envelope", "metadata_only"}:
            raise ValueError("Unknown result-egress policy.")
        self.result_egress = result_egress
        if (isinstance(artifact_max_bytes, bool) or not isinstance(artifact_max_bytes, int)
                or not 0 < artifact_max_bytes <= 64 * 1024 * 1024):
            raise ValueError("Artifact byte cap must be an integer from 1 through 64 MiB.")
        self.artifact_max_bytes = artifact_max_bytes
        if isinstance(remote_gpu, RemoteGPUConfig):
            self.remote_gpu = remote_gpu
        elif isinstance(remote_gpu, str):
            self.remote_gpu = RemoteGPUConfig.from_json(remote_gpu)
        elif remote_gpu is None:
            self.remote_gpu = None
        else:
            self.remote_gpu = RemoteGPUConfig.from_mapping(remote_gpu)
        self.gpu_probe = gpu_probe
        self.metadata_probe = metadata_probe
        self._opener = build_opener(ProxyHandler({}), _NoRedirect(),
                                    HTTPSHandler(context=ssl.create_default_context()))

    def _post(self, operation, payload):
        if operation not in {"claim/", "heartbeat/", "result/", "cold-pull/", "artifact-grants/discover/"}:
            raise WorkerProtocolError("Unknown worker operation.")
        try:
            body = json.dumps(payload, allow_nan=False).encode()
            if len(body) > 1024 * 1024:
                raise WorkerProtocolError("Worker request exceeds the one MiB limit.")
            request = Request(
                self.endpoint_url + operation, method="POST", data=body,
                headers={"Authorization": f"Bearer {self._worker_token}", "Content-Type": "application/json"},
            )
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    raise WorkerProtocolError("Worker response exceeds the one MiB limit.")
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise WorkerProtocolError("Worker response must be a JSON object.")
                return data
        except HTTPError as exc:
            code = exc.code
            exc.close()
            raise WorkerProtocolError(f"Worker endpoint returned HTTP {code}.") from None
        except (URLError, OSError, ValueError, TypeError):
            raise WorkerProtocolError("Worker transport or JSON encoding failed.") from None

    def _keep_alive(self, context, stop):
        while not stop.is_set():
            remaining = context.remaining_lease()
            if remaining <= 0:
                context.lease_lost = True
                return
            if stop.wait(min(self.heartbeat_interval, remaining / 3)):
                return
            if not context.heartbeat():
                return

    def _download_artifact(self, grant_id, *, sha256, byte_size, context):
        if (not _canonical_uuid(grant_id)
                or not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256)
                or isinstance(byte_size, bool) or not isinstance(byte_size, int)
                or not 0 <= byte_size <= self.artifact_max_bytes):
            raise WorkerProtocolError("Invalid artifact grant, digest, or bounded size.")

        deadline = time.monotonic() + self.timeout

        def check_access():
            if (context.cancel_requested or context.lease_lost or context.remaining_lease() <= 0
                    or time.monotonic() >= deadline):
                raise WorkerProtocolError("Artifact access is no longer active.")

        check_access()
        request = Request(
            self.endpoint_url + f"artifact-grants/{grant_id}/download/", method="GET",
            headers={"Authorization": f"Bearer {self._worker_token}", "Accept-Encoding": "identity"},
        )
        try:
            with self._opener.open(request, timeout=min(self.timeout, context.remaining_lease())) as response:
                if (response.status != 200 or response.headers.get("Content-Length") != str(byte_size)
                        or len(response.headers.get_all("Content-Length", [])) != 1
                        or len(response.headers.get_all("X-ModelAnvil-Attempt-ID", [])) != 1
                        or len(response.headers.get_all("Content-Encoding", [])) > 1
                        or response.headers.get("X-ModelAnvil-Attempt-ID") != context.descriptor["attempt_id"]
                        or response.headers.get("Content-Encoding", "identity") != "identity"
                        or response.headers.get("Transfer-Encoding") is not None):
                    raise WorkerProtocolError("Artifact response framing is invalid.")
                content = bytearray()
                digest = hashlib.sha256()
                while True:
                    check_access()
                    chunk = response.read1(min(64 * 1024, byte_size + 1 - len(content)))
                    check_access()
                    if not chunk:
                        break
                    content.extend(chunk)
                    if len(content) > byte_size:
                        raise WorkerProtocolError("Artifact response exceeds the expected size.")
                    digest.update(chunk)
                if len(content) != byte_size or digest.hexdigest() != sha256:
                    raise WorkerProtocolError("Artifact integrity verification failed.")
                return bytes(content)
        except HTTPError as exc:
            code = exc.code
            exc.close()
            raise WorkerProtocolError(f"Worker artifact endpoint returned HTTP {code}.") from None
        except (HTTPException, URLError, OSError, ValueError, TypeError):
            raise WorkerProtocolError("Artifact transport failed.") from None

    def run_once(self, executor):
        descriptor = self._post("claim/", {"worker_id": self.worker_id, "pool": self.pool})
        if descriptor.get("claimed") is False:
            return {"claimed": False}
        if descriptor.get("claimed") is not True or not all(
            descriptor.get(key) for key in ("attempt_id", "fencing_token", "lease_expires_at")
        ):
            raise WorkerProtocolError("Invalid claim descriptor.")
        context = RemoteExecutionContext(self, descriptor)
        stop = threading.Event()
        keep_alive = threading.Thread(target=self._keep_alive, args=(context, stop), daemon=True)
        result, error, status = None, "", "succeeded"
        # Check ownership and cancellation before invoking operator-installed code.
        if context.remaining_lease() > 0 and context.heartbeat():
            keep_alive.start()
            try:
                if self.remote_gpu is not None:
                    executor = RemoteGPUAdapter(
                        executor, self.remote_gpu, nvidia_smi=self.gpu_probe, metadata=self.metadata_probe,
                    )
                # Pass a copy so executor code cannot accidentally mutate fencing identity.
                result = executor(dict(descriptor), context)
                if result is not None:
                    from contracts import validate_envelope
                    validate_envelope(result)
            except Exception as exc:
                result = None
                error = exc.code if isinstance(exc, RemoteGPUError) else "Remote executor failed or returned an invalid envelope."
                status = "failed"
            finally:
                stop.set()
                keep_alive.join(self.timeout + 1)
                if keep_alive.is_alive():
                    context.lease_lost = True
            # Final renewal catches cancellation/fence changes after the last periodic heartbeat.
            context.heartbeat()
        if context.lease_lost:
            return {"claimed": True, "committed": False, "status": "lease_lost"}
        if context.cancel_requested:
            result, error, status = None, "", "interrupted"
        if context.result_egress == "metadata_only":
            if result is not None:
                status = "failed"
            result, error = None, ""
        payload = {**context.identity(), "status": status}
        if result is not None:
            payload["result_envelope"] = result
        if error:
            payload["error"] = error
        try:
            response = self._post("result/", payload)
        except WorkerProtocolError:
            # A lost response may already have committed: do not rerun or blindly retry it.
            return {"claimed": True, "committed": False, "status": "commit_unconfirmed"}
        return {"claimed": True, "committed": response.get("ok") is True,
                "status": response.get("status", "commit_unconfirmed")}


def load_executor(spec):
    """Only operator-provided installed Python code; never use a job-supplied name."""
    try:
        module_name, attribute = spec.split(":")
        if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module_name):
            raise ValueError
        if not re.fullmatch(r"[A-Za-z_]\w*", attribute):
            raise ValueError
        executor = getattr(importlib.import_module(module_name), attribute)
        if not callable(executor):
            raise ValueError
        return executor
    except Exception:
        raise ValueError("Executor must name a trusted installed module:callable.") from None


def _read_cgroup_value(path):
    try:
        with open(path, encoding="ascii") as handle:
            return handle.read().strip()
    except (OSError, UnicodeError):
        return ""


def _cgroup_ancestors(membership, cgroup_root):
    """Return the joined cgroup and its ancestors, without escaping the mount."""
    relative = membership.strip().lstrip("/")
    root = os.path.abspath(cgroup_root)
    paths = []
    while True:
        candidate = os.path.abspath(os.path.join(root, relative))
        if os.path.commonpath([root, candidate]) != root:
            break
        paths.append(candidate)
        if candidate == root:
            break
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        relative = os.path.relpath(parent, root)
    return paths


def _cgroup_limits(*, cgroup_root="/sys/fs/cgroup", proc_root="/proc"):
    """Read effective v2/v1 CPU and memory ceilings, including nested parents."""
    memberships = {}
    for line in _read_cgroup_value(os.path.join(proc_root, "self", "cgroup")).splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3:
            memberships[parts[1]] = parts[2]
    limits = {}
    v2_paths = _cgroup_ancestors(memberships.get("", ""), cgroup_root) if "" in memberships else []
    for path in v2_paths:
        cpu = _read_cgroup_value(os.path.join(path, "cpu.max")).split()
        memory = _read_cgroup_value(os.path.join(path, "memory.max"))
        if len(cpu) == 2 and cpu[0] != "max":
            try:
                quota, period = int(cpu[0]), int(cpu[1])
                if quota > 0 and period > 0:
                    effective = quota / period
                    limits["cpu"] = min(limits.get("cpu", effective), effective)
            except ValueError:
                pass
        if memory != "max":
            try:
                value = int(memory)
                if value > 0:
                    limits["memory_bytes"] = min(limits.get("memory_bytes", value), value)
            except ValueError:
                pass
    # v1 mounts each controller separately (commonly cpu,cpuacct and memory).
    for controller, prefix in (("cpu", "cpu"), ("memory", "memory")):
        paths = []
        for name, membership in memberships.items():
            if controller in name.split(","):
                paths.extend(_cgroup_ancestors(membership, os.path.join(cgroup_root, prefix)))
        for path in paths:
            if controller == "cpu":
                quota = _read_cgroup_value(os.path.join(path, "cpu.cfs_quota_us"))
                period = _read_cgroup_value(os.path.join(path, "cpu.cfs_period_us"))
                try:
                    quota, period = int(quota), int(period)
                    if quota > 0 and period > 0:
                        effective = quota / period
                    limits["cpu"] = min(limits.get("cpu", effective), effective)
                except ValueError:
                    pass
            else:
                memory = _read_cgroup_value(os.path.join(path, "memory.limit_in_bytes"))
                try:
                    value = int(memory)
                    # v1 uses a huge sentinel for unlimited memory.
                    if 0 < value < 2 ** 60:
                        limits["memory_bytes"] = min(limits.get("memory_bytes", value), value)
                except ValueError:
                    pass
    return limits


def detect_hardware_capabilities(*, cgroup_root="/sys/fs/cgroup", proc_root="/proc"):
    """Diagnostic host/container inventory; never registers or schedules capacity."""
    host_cpus = os.cpu_count() or 1
    caps = {
        "diagnostic_only": True,
        "schedulable_capacity": False,
        "registration": "manual",
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "host_cpu_count": host_cpus,
        "cpu_count": host_cpus,
        "accelerators": [],
    }
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        try:
            host_memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            caps["host_memory_bytes"] = host_memory
            caps["memory_bytes"] = host_memory
        except (ValueError, OSError):
            pass
    try:
        limits = _cgroup_limits(cgroup_root=cgroup_root, proc_root=proc_root)
    except (OSError, ValueError):
        limits = {}
    caps["cgroup_limits"] = limits
    caps["limit_source"] = "cgroup" if limits else "host"
    if "cpu" in limits:
        # Round down: a fractional CPU allowance is not another schedulable core.
        caps["cpu_count"] = max(1, min(host_cpus, int(limits["cpu"])))
    if "memory_bytes" in limits and "memory_bytes" in caps:
        caps["memory_bytes"] = min(caps["memory_bytes"], limits["memory_bytes"])
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True, timeout=5, stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0]:
                    entry = {"type": "cuda", "name": parts[0]}
                    if parts[1].isdigit():
                        entry["memory_mb"] = int(parts[1])
                    caps["accelerators"].append(entry)
        except (OSError, subprocess.SubprocessError):
            pass
    if not caps["accelerators"]:
        try:
            import torch
            if torch.cuda.is_available():
                for idx in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(idx)
                    caps["accelerators"].append({
                        "type": "cuda",
                        "name": props.name,
                        "memory_mb": int(props.total_memory // (1024 * 1024)),
                    })
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                caps["accelerators"].append({"type": "mps", "name": "Apple Silicon GPU"})
        except Exception:
            pass
    return caps


def _normalize_worker_endpoint(value):
    value = (value or "").strip()
    if not value:
        return ""
    if value.endswith("/api/v1/workers/"):
        return value
    if value.endswith("/api/v1/workers"):
        return value + "/"
    return value.rstrip("/") + "/api/v1/workers/"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detect-hardware", action="store_true",
                        help="Print detected hardware capabilities as JSON and exit")
    parser.add_argument("--endpoint",
                        default=os.environ.get("MODELANVIL_ENDPOINT") or os.environ.get("MODELANVIL_URL") or "",
                        help="HTTPS URL ending in /api/v1/workers/ (or env MODELANVIL_ENDPOINT / MODELANVIL_URL)")
    parser.add_argument("--worker-id", type=int,
                        default=int(os.environ["MODELANVIL_WORKER_ID"]) if os.environ.get("MODELANVIL_WORKER_ID", "").isdigit() else None)
    parser.add_argument("--pool", default=os.environ.get("MODELANVIL_POOL", ""))
    parser.add_argument("--executor",
                        default=os.environ.get("MODELANVIL_EXECUTOR", ""),
                        help="Required trusted operator-installed module:callable (or env MODELANVIL_EXECUTOR)")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--allow-loopback-http", action="store_true",
                        default=os.environ.get("MODELANVIL_ALLOW_LOOPBACK_HTTP", "").lower() in {"1", "true", "yes"},
                        help="Local development only")
    parser.add_argument("--request-timeout", type=float, default=10.0)
    parser.add_argument("--heartbeat-seconds", type=float,
                        default=float(os.environ.get("MODELANVIL_HEARTBEAT_SECONDS", "10.0")))
    parser.add_argument("--poll-seconds", type=float,
                        default=float(os.environ.get("MODELANVIL_POLL_SECONDS", "2.0")))
    parser.add_argument("--artifact-max-bytes", type=int, default=16 * 1024 * 1024,
                        help="Verified input byte cap (1 byte through 64 MiB; default 16 MiB)")
    parser.add_argument("--result-egress", choices=["envelope", "metadata_only"],
                        default=os.environ.get("MODELANVIL_RESULT_EGRESS", "envelope"),
                        help="Local result boundary; a stricter pool policy also applies")
    args = parser.parse_args(argv)
    if args.detect_hardware:
        print(json.dumps(detect_hardware_capabilities(), indent=2))
        return 0
    endpoint = _normalize_worker_endpoint(args.endpoint)
    if not endpoint:
        parser.error("--endpoint (or MODELANVIL_ENDPOINT / MODELANVIL_URL) is required.")
    if args.worker_id is None:
        parser.error("--worker-id (or MODELANVIL_WORKER_ID) is required.")
    if not args.pool:
        parser.error("--pool (or MODELANVIL_POOL) is required.")
    if not args.executor:
        parser.error("--executor (or MODELANVIL_EXECUTOR) is required; no executor is installed by default.")
    try:
        if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
            raise ValueError("Polling delay must be positive and finite.")
        executor = load_executor(args.executor)
        remote_gpu = os.environ.get("MODELANVIL_REMOTE_GPU", "")
        agent = RemoteWorkerAgent(
            endpoint_url=endpoint, worker_token=os.environ.get("MODELANVIL_WORKER_TOKEN", ""),
            worker_id=args.worker_id, pool=args.pool, timeout=args.request_timeout,
            heartbeat_interval=args.heartbeat_seconds, allow_loopback_http=args.allow_loopback_http,
            result_egress=args.result_egress,
            artifact_max_bytes=args.artifact_max_bytes,
            remote_gpu=RemoteGPUConfig.from_json(remote_gpu) if remote_gpu else None,
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        while True:
            outcome = agent.run_once(executor)
            print(json.dumps(outcome), flush=True)
            if outcome.get("claimed") and not outcome.get("committed"):
                return 2
            if args.once:
                return 0
            time.sleep(args.poll_seconds)
    except WorkerProtocolError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # Do not claim cancellation/remote-backend termination on process shutdown.
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
