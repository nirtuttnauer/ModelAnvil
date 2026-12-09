"""This-machine connector (experimental): runs each allocation's worker as a separate local process.

It follows the same allocation path as the cluster connectors (scoped worker, bootstrap
environment, status, logs, cancel), so a workstation's own GPU can be driven exactly the
way a cluster node would be. Used by scripts/cluster_worker_training_check.py.
"""
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

from modelanvil.compute.cluster_http import require_enabled, tail
from modelanvil.compute.plugins import ProviderError

_ID = re.compile(r"local-[0-9]{1,10}")
SPEC_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["gpu_count"],
               "properties": {"gpu_count": {"type": "integer", "minimum": 0, "maximum": 8}}}


class LocalProcessProvider:
    def __init__(self, credential, *, state_dir, container_runtime="none", python=""):
        require_enabled()
        if not credential:
            raise ValueError("Invalid credential.")
        self.state = Path(state_dir)
        self.state.mkdir(parents=True, exist_ok=True)
        self.python = python or sys.executable

    def _record(self, resource_id):
        if not _ID.fullmatch(resource_id or ""):
            raise ProviderError("provider_invalid_identity", uncertain=False)
        path = self.state / f"{resource_id}.json"
        return json.loads(path.read_text()) if path.exists() else None

    @staticmethod
    def _alive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        try:  # Reap our own finished children so they don't count as alive.
            return os.waitpid(pid, os.WNOHANG) == (0, 0)
        except ChildProcessError:
            return True

    def _status(self, record):
        exit_file = Path(record["exit_file"])
        if exit_file.exists():
            return "TERMINATED" if exit_file.read_text().strip() in ("0", "143", "-15") else "FAILED"
        return "RUNNING" if self._alive(record["pid"]) else "TERMINATED"

    def catalog(self):
        from modelanvil.accelerators import inventory
        backends = inventory().get("backends", {})
        return [{"id": name, "name": name.upper(), "availability": row.get("status", "")} for name, row in backends.items()]

    def create(self, name, spec, bootstrap):
        log = self.state / f"{name}.log"
        exit_file = self.state / f"{name}.exit"
        env = {**os.environ, **{k: str(v) for k, v in bootstrap["env"].items()}}
        command = f'"{self.python}" -m modelanvil.compute.worker; echo $? > "{exit_file}"'
        with open(log, "ab") as handle:
            process = subprocess.Popen(["/bin/sh", "-c", command], env=env, stdout=handle, stderr=subprocess.STDOUT,
                                       cwd=str(Path(__file__).resolve().parents[2]), start_new_session=True)
        resource_id = f"local-{process.pid}"
        (self.state / f"{resource_id}.json").write_text(json.dumps(
            {"pid": process.pid, "name": name, "log": str(log), "exit_file": str(exit_file)}))
        return {"id": resource_id, "name": name, "status": "RUNNING"}

    def inspect(self, resource_id):
        record = self._record(resource_id)
        return None if record is None else {"id": resource_id, "name": record["name"], "status": self._status(record)}

    def find(self, name):
        found = []
        for path in self.state.glob("local-*.json"):
            record = json.loads(path.read_text())
            if record["name"] == name:
                found.append({"id": path.stem, "name": name, "status": self._status(record)})
        return found

    def release(self, resource_id):
        record = self._record(resource_id)
        if record and self._alive(record["pid"]):
            try:
                os.killpg(record["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass

    def logs(self, resource_id, lines=200):
        record = self._record(resource_id)
        if record is None or not Path(record["log"]).exists():
            return {"available": False, "text": "", "truncated": False, "reason": "No output yet."}
        return tail(Path(record["log"]).read_text(errors="replace")[-262144:], lines)
