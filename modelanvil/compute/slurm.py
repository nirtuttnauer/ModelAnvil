"""Slurm connector (experimental): one ModelAnvil worker per allocation, submitted as a batch job.

Two ways to reach a cluster:

* ``rest``: slurmrestd with a JWT (``X-SLURM-USER-TOKEN``).
* ``ssh``: OpenSSH to a login node, running sbatch, squeue, sacct, scancel and tail.
  Host keys are always checked against an operator-provided known_hosts file.

The worker credential reaches the job through a 0600 file (ssh) or the job
environment (rest). Database and storage settings come from an operator-managed
``env_file`` on the cluster; this code never reads them.
"""
import os
import re
import shlex
import subprocess
import tempfile

from modelanvil.compute.cluster_http import ClusterHTTP, redact, require_enabled, require_origin, tail
from modelanvil.compute.plugins import ProviderError

_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_JOB_ID = re.compile(r"[0-9]{1,12}")
_SAFE = re.compile(r"[A-Za-z0-9._,:=/@+-]{1,200}")
_PATH = re.compile(r"/[A-Za-z0-9._/@+-]{0,250}")

SPEC_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["gpu_count"],
    "properties": {
        "gpu_count": {"type": "integer", "minimum": 0, "maximum": 8},
        "gpu_type": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,40}$"},
        "partition": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,64}$"},
        "cpus": {"type": "integer", "minimum": 1, "maximum": 256},
        "memory_gib": {"type": "integer", "minimum": 1, "maximum": 4096},
    },
}

STATES = {
    "PENDING": "PROVISIONING", "CONFIGURING": "PROVISIONING", "REQUEUED": "PROVISIONING", "RESIZING": "PROVISIONING",
    "SUSPENDED": "PROVISIONING", "RUNNING": "RUNNING", "COMPLETING": "TERMINATING", "STOPPED": "TERMINATING",
    "COMPLETED": "TERMINATED", "CANCELLED": "TERMINATED", "TIMEOUT": "TERMINATED", "PREEMPTED": "TERMINATED",
    "REVOKED": "TERMINATED", "FAILED": "FAILED", "NODE_FAIL": "FAILED", "OUT_OF_MEMORY": "FAILED",
    "BOOT_FAIL": "FAILED", "DEADLINE": "FAILED",
}


def slurm_status(state):
    word = (state or "").split()[0].rstrip("+").upper() if state else ""
    if word not in STATES:
        raise ProviderError("provider_invalid_response")
    return STATES[word]


class SlurmProvider:
    def __init__(self, credential, *, transport, log_dir, partition="", account="", env_file="",
                 container_runtime="apptainer", python="python3", api_url="", api_version="v0.0.40", user_name="",
                 ca_file="", host="", user="", port=22, known_hosts_file="", work_dir=""):
        require_enabled()
        if not isinstance(credential, str) or not credential:
            raise ValueError("Invalid cluster credential.")
        if transport not in ("rest", "ssh"):
            raise ValueError("transport must be rest or ssh.")
        if container_runtime not in ("apptainer", "pyxis", "none"):
            raise ValueError("container_runtime must be apptainer, pyxis or none.")
        for path in (log_dir, env_file, work_dir) + ((python,) if container_runtime == "none" and python.startswith("/") else ()):
            if path and not _PATH.fullmatch(path):
                raise ValueError("Cluster paths must be absolute and use plain characters.")
        if not log_dir:
            raise ValueError("log_dir is required so worker output can be read.")
        for value in (partition, account):
            if value and not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value):
                raise ValueError("Partition and account names use letters, digits, dot, dash and underscore.")
        if not re.fullmatch(r"[A-Za-z0-9_./-]{1,200}", python):
            raise ValueError("python must be a command name or absolute path.")
        self.transport, self.log_dir, self.partition, self.account = transport, log_dir.rstrip("/"), partition, account
        self.env_file, self.container_runtime, self.python = env_file, container_runtime, python
        self.work_dir = (work_dir or log_dir).rstrip("/")
        if transport == "rest":
            if not re.fullmatch(r"v0\.0\.[0-9]{2}", api_version) or not re.fullmatch(r"[a-z_][a-z0-9_.-]{0,31}", user_name or ""):
                raise ValueError("slurmrestd needs api_version like v0.0.40 and the Slurm user_name.")
            self.base = f"/slurm/{api_version}"
            self.user_name = user_name
            self.http = ClusterHTTP(require_origin(api_url), {"X-SLURM-USER-NAME": user_name, "X-SLURM-USER-TOKEN": credential}, ca_file)
        else:
            if not re.fullmatch(r"[A-Za-z0-9.-]{1,253}", host or "") or not re.fullmatch(r"[a-z_][a-z0-9_.-]{0,31}", user or ""):
                raise ValueError("ssh transport needs host and user.")
            if not isinstance(port, int) or not 1 <= port <= 65535:
                raise ValueError("ssh port must be 1-65535.")
            if not known_hosts_file or not os.path.isfile(known_hosts_file):
                raise ValueError("ssh transport needs a known_hosts_file so the cluster's host key is checked.")
            if "PRIVATE KEY" not in credential:
                raise ValueError("ssh credential must be a private key.")
            self.host, self.user, self.port, self.known_hosts = host, user, port, known_hosts_file
            self._key = credential if credential.endswith("\n") else credential + "\n"

    # Shared -----------------------------------------------------------------
    def _log_path(self, job_id):
        return f"{self.log_dir}/modelanvil-{job_id}.out"

    def _launch_line(self, image):
        if self.container_runtime == "apptainer":
            return f"apptainer exec --nv docker://{shlex.quote(image)} python -m modelanvil.compute.worker"
        if self.container_runtime == "pyxis":
            return f"srun --container-image={shlex.quote(image)} python -m modelanvil.compute.worker"
        return f"{shlex.quote(self.python)} -m modelanvil.compute.worker"

    def script(self, image, credential_file=""):
        lines = ["#!/bin/bash", "set -euo pipefail", "umask 077"]
        if credential_file:
            lines += [f"set -a; . {shlex.quote(credential_file)}; set +a", f"rm -f {shlex.quote(credential_file)}"]
        if self.env_file:
            lines += [f"set -a; . {shlex.quote(self.env_file)}; set +a"]
        lines += [f"cd {shlex.quote(self.work_dir)}", "exec " + self._launch_line(image), ""]
        return "\n".join(lines)

    def _directives(self, name, spec, lifetime_seconds):
        minutes = max(1, (int(lifetime_seconds or 86400) + 59) // 60)
        options = {"job-name": name, "time": str(minutes), "output": f"{self.log_dir}/modelanvil-%j.out",
                   "comment": name}
        partition = spec.get("partition") or self.partition
        if partition:
            options["partition"] = partition
        if self.account:
            options["account"] = self.account
        if spec.get("gpu_count"):
            options["gres"] = f"gpu:{spec['gpu_type']}:{spec['gpu_count']}" if spec.get("gpu_type") else f"gpu:{spec['gpu_count']}"
        if spec.get("cpus"):
            options["cpus-per-task"] = str(spec["cpus"])
        if spec.get("memory_gib"):
            options["mem"] = f"{spec['memory_gib']}G"
        for value in options.values():
            if not _SAFE.fullmatch(value.replace("%", "")):
                raise ProviderError("provider_request_rejected", uncertain=False)
        return options

    @staticmethod
    def _check_id(resource_id):
        if not isinstance(resource_id, str) or not _JOB_ID.fullmatch(resource_id):
            raise ProviderError("provider_invalid_identity", uncertain=False)

    # SSH transport ------------------------------------------------------------
    def _ssh(self, command, stdin=""):
        with tempfile.TemporaryDirectory() as folder:
            key = os.path.join(folder, "key")
            with open(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
                handle.write(self._key)
            argv = ["ssh", "-i", key, "-p", str(self.port), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                    "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={self.known_hosts}",
                    "-o", "ConnectTimeout=15", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes",
                    f"{self.user}@{self.host}", "--", command]
            try:
                done = subprocess.run(argv, input=stdin.encode(), capture_output=True, timeout=60, check=False)
            except (OSError, subprocess.TimeoutExpired):
                raise ProviderError("provider_transport_uncertain") from None
        if done.returncode == 255:
            raise ProviderError("provider_transport_uncertain")
        return done.returncode, done.stdout[:4 * 1024 * 1024].decode("utf-8", "replace")

    # REST transport -----------------------------------------------------------
    def _job_rows(self, data):
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
            raise ProviderError("provider_invalid_response")
        return data["jobs"]

    @staticmethod
    def _rest_state(row):
        state = row.get("job_state")
        if isinstance(state, list):
            state = state[0] if state else ""
        return slurm_status(str(state))

    def _rest_resource(self, row):
        job_id = str(row.get("job_id", ""))
        if not _JOB_ID.fullmatch(job_id) or not isinstance(row.get("name"), str):
            raise ProviderError("provider_invalid_response")
        return {"id": job_id, "name": row["name"], "status": self._rest_state(row)}

    # Contract -----------------------------------------------------------------
    def catalog(self):
        if self.transport == "rest":
            data = self.http.request("GET", f"{self.base}/partitions")
            rows = (data or {}).get("partitions") or []
            result = []
            for row in rows[:200]:
                if not isinstance(row, dict):
                    continue
                state = (row.get("partition") or {}).get("state", "")
                state = state[0] if isinstance(state, list) and state else state
                result.append({"id": str(row.get("name", ""))[:64], "name": str(row.get("name", ""))[:64],
                               "availability": str(state).lower()[:32], "nodes": str((row.get("nodes") or {}).get("total", ""))[:16]})
            return result
        code, out = self._ssh("sinfo -h -o '%P|%a|%D|%G'")
        if code != 0:
            raise ProviderError("provider_unavailable")
        rows = []
        for line in out.splitlines()[:200]:
            parts = line.split("|")
            if len(parts) == 4:
                rows.append({"id": parts[0].rstrip("*")[:64], "name": parts[0][:64], "availability": parts[1][:32],
                             "nodes": parts[2][:16], "gres": parts[3][:200]})
        return rows

    def create(self, name, spec, bootstrap):
        if not _NAME.fullmatch(name):
            raise ProviderError("provider_invalid_identity", uncertain=False)
        options = self._directives(name, spec, bootstrap.get("lifetime_seconds"))
        if self.transport == "rest":
            job = {"name": name, "comment": name, "current_working_directory": self.work_dir,
                   "standard_output": options["output"], "standard_error": options["output"],
                   "time_limit": {"set": True, "number": int(options["time"])},
                   "environment": ["PATH=/usr/local/bin:/usr/bin:/bin", *[f"{k}={v}" for k, v in bootstrap["env"].items()]]}
            if "partition" in options:
                job["partition"] = options["partition"]
            if "account" in options:
                job["account"] = options["account"]
            if "gres" in options:
                job["tres_per_node"] = "gres/" + options["gres"]
            if "cpus-per-task" in options:
                job["cpus_per_task"] = int(options["cpus-per-task"])
            if "mem" in options:
                job["memory_per_node"] = {"set": True, "number": spec["memory_gib"] * 1024}
            data = self.http.request("POST", f"{self.base}/job/submit", {"job": job, "script": self.script(bootstrap["image"])})
            job_id = str((data or {}).get("job_id", ""))
            if not _JOB_ID.fullmatch(job_id):
                raise ProviderError("provider_invalid_response")
            return {"id": job_id, "name": name, "status": "PROVISIONING"}
        credential_file = f"{self.work_dir}/.{name}.env"
        env = "".join(f"{k}={shlex.quote(str(v))}\n" for k, v in bootstrap["env"].items())
        code, _ = self._ssh(f"umask 077 && mkdir -p {shlex.quote(self.work_dir)} {shlex.quote(self.log_dir)} && cat > {shlex.quote(credential_file)}", env)
        if code != 0:
            raise ProviderError("provider_request_rejected", uncertain=False)
        flags = " ".join(shlex.quote(f"--{k}={v}") for k, v in options.items())
        code, out = self._ssh(f"sbatch --parsable {flags}", self.script(bootstrap["image"], credential_file))
        job_id = out.strip().split(";")[0]
        if code != 0 or not _JOB_ID.fullmatch(job_id):
            self._ssh(f"rm -f {shlex.quote(credential_file)}")
            raise ProviderError("provider_request_rejected", uncertain=False)
        return {"id": job_id, "name": name, "status": "PROVISIONING"}

    def inspect(self, resource_id):
        self._check_id(resource_id)
        if self.transport == "rest":
            data = self.http.request("GET", f"{self.base}/job/{resource_id}")
            rows = [] if data is None else self._job_rows(data)
            return self._rest_resource(rows[0]) if rows else None
        code, out = self._ssh(f"squeue -h -j {resource_id} -o '%j|%T' 2>/dev/null; sacct -n -X -P -j {resource_id} -o JobName,State 2>/dev/null")
        for line in out.splitlines():
            parts = line.strip().split("|")
            if len(parts) == 2 and parts[1]:
                return {"id": resource_id, "name": parts[0], "status": slurm_status(parts[1])}
        return None

    def find(self, name):
        if not _NAME.fullmatch(name):
            raise ProviderError("provider_invalid_identity", uncertain=False)
        if self.transport == "rest":
            return [self._rest_resource(row) for row in self._job_rows(self.http.request("GET", f"{self.base}/jobs"))
                    if isinstance(row, dict) and row.get("name") == name]
        code, out = self._ssh(f"squeue -h --name={shlex.quote(name)} -o '%i|%T'")
        if code != 0:
            raise ProviderError("provider_unavailable")
        found = []
        for line in out.splitlines():
            parts = line.strip().split("|")
            if len(parts) == 2 and _JOB_ID.fullmatch(parts[0]):
                found.append({"id": parts[0], "name": name, "status": slurm_status(parts[1])})
        return found

    def release(self, resource_id):
        self._check_id(resource_id)
        if self.transport == "rest":
            self.http.request("DELETE", f"{self.base}/job/{resource_id}")
            return
        code, _ = self._ssh(f"scancel {resource_id}")
        if code != 0:
            raise ProviderError("provider_unavailable")

    def logs(self, resource_id, lines=200):
        self._check_id(resource_id)
        path = self._log_path(resource_id)
        if self.transport == "ssh":
            code, out = self._ssh(f"tail -n {int(lines)} {shlex.quote(path)}")
            if code != 0:
                return {"available": False, "text": "", "truncated": False, "reason": "The job has not written output yet."}
            return tail(out, lines)
        # slurmrestd has no log API. Logs are readable when the cluster's log folder is mounted on this server.
        try:
            with open(path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                handle.seek(max(0, handle.tell() - 262144))
                return tail(handle.read().decode("utf-8", "replace"), lines)
        except OSError:
            return {"available": False, "text": "", "truncated": False,
                    "reason": redact(f"Mount the cluster's log folder ({self.log_dir}) on the ModelAnvil server to read job output.")}
