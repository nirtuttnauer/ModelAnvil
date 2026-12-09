"""Kubernetes connector (experimental): one ModelAnvil worker per allocation, run as a batch/v1 Job.

The allocation's worker credential goes into a Secret owned by the Job, so deleting
the Job removes it. Database and storage settings for training workers come from
an operator-created Secret named in the plugin options; this code never reads them.
"""
import re
from urllib.parse import quote, urlencode

from modelanvil.compute.cluster_http import ClusterHTTP, require_enabled, tail
from modelanvil.compute.plugins import ProviderError

LABEL = "modelanvil.io/allocation"
_DNS = re.compile(r"[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?")
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")

SPEC_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["gpu_count"],
    "properties": {
        "gpu_count": {"type": "integer", "minimum": 0, "maximum": 8},
        "cpu": {"type": "string", "pattern": "^[0-9]{1,3}(\\.[0-9]{1,3}|m)?$"},
        "memory_gib": {"type": "integer", "minimum": 1, "maximum": 2048},
        "node_selector": {"type": "object", "maxProperties": 8,
                          "propertyNames": {"pattern": "^[A-Za-z0-9./_-]{1,253}$"},
                          "additionalProperties": {"type": "string", "pattern": "^[A-Za-z0-9._-]{0,63}$"}},
    },
}


def job_status(job):
    """Map a Job object to one connector status word."""
    meta, status = job.get("metadata", {}), job.get("status", {}) or {}
    if meta.get("deletionTimestamp"):
        return "TERMINATING"
    for condition in status.get("conditions") or []:
        if condition.get("status") == "True" and condition.get("type") == "Complete":
            return "TERMINATED"
        if condition.get("status") == "True" and condition.get("type") == "Failed":
            return "FAILED"
    if status.get("active"):
        return "RUNNING" if status.get("ready") else "STARTING"
    return "PROVISIONING"


class KubernetesProvider:
    """Create, inspect, find, release and read logs of worker Jobs in one namespace."""

    def __init__(self, token, *, api_server, namespace, ca_file="", gpu_resource="nvidia.com/gpu",
                 env_secret="", service_account="", image_pull_secret="", tolerations=None, run_as_user=None):
        require_enabled()
        if not isinstance(token, str) or not token or any(ord(c) < 33 or ord(c) > 126 for c in token):
            raise ValueError("Invalid cluster credential.")
        for value in (namespace, env_secret, service_account, image_pull_secret):
            if value and not _DNS.fullmatch(value):
                raise ValueError("Kubernetes names must be lowercase DNS labels.")
        if not namespace:
            raise ValueError("A namespace is required.")
        if not re.fullmatch(r"[a-z0-9.-]{1,200}/[a-z0-9.-]{1,60}", gpu_resource):
            raise ValueError("GPU resource must look like vendor.com/gpu.")
        self.namespace, self.gpu_resource = namespace, gpu_resource
        self.env_secret, self.service_account, self.image_pull_secret = env_secret, service_account, image_pull_secret
        self.tolerations = list(tolerations or [])[:8]
        if run_as_user is not None and (not isinstance(run_as_user, int) or not 1 <= run_as_user <= 2**31 - 1):
            raise ValueError("run_as_user must be a non-root user id.")
        self.run_as_user = run_as_user
        self.http = ClusterHTTP(api_server, {"Authorization": "Bearer " + token}, ca_file)

    # Paths -----------------------------------------------------------------
    def _jobs(self, name=""):
        return f"/apis/batch/v1/namespaces/{quote(self.namespace)}/jobs" + (f"/{quote(name)}" if name else "")

    def _core(self, kind, name=""):
        return f"/api/v1/namespaces/{quote(self.namespace)}/{kind}" + (f"/{quote(name)}" if name else "")

    @staticmethod
    def _check_id(resource_id):
        if not isinstance(resource_id, str) or not _ID.fullmatch(resource_id) or not _DNS.fullmatch(resource_id):
            raise ProviderError("provider_invalid_identity", uncertain=False)

    @staticmethod
    def _resource(job):
        name = (job or {}).get("metadata", {}).get("name")
        if not isinstance(name, str) or not _DNS.fullmatch(name):
            raise ProviderError("provider_invalid_response")
        return {"id": name, "name": job["metadata"].get("labels", {}).get(LABEL, name), "status": job_status(job)}

    # Contract --------------------------------------------------------------
    def catalog(self):
        """Nodes with this GPU resource. A namespaced credential that cannot list nodes sees an empty list."""
        try:
            data = self.http.request("GET", "/api/v1/nodes")
        except ProviderError as exc:
            if exc.code == "provider_forbidden":
                return []
            raise
        rows = []
        for node in (data or {}).get("items", [])[:500]:
            meta, status = node.get("metadata", {}), node.get("status", {})
            try:
                count = int(str(status.get("allocatable", {}).get(self.gpu_resource, "0")))
            except ValueError:
                count = 0
            ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in status.get("conditions") or [])
            labels = meta.get("labels", {})
            rows.append({"id": str(meta.get("name", ""))[:253], "name": str(labels.get("nvidia.com/gpu.product") or meta.get("name", ""))[:120],
                         "maxCount": count, "availability": "ready" if ready else "not_ready"})
        return rows

    def create(self, name, spec, bootstrap):
        if not _DNS.fullmatch(name):
            raise ProviderError("provider_invalid_identity", uncertain=False)
        labels = {LABEL: name, "app.kubernetes.io/managed-by": "modelanvil"}
        self.http.request("POST", self._core("secrets"), {
            "apiVersion": "v1", "kind": "Secret", "metadata": {"name": name, "labels": labels},
            "type": "Opaque", "stringData": {k: str(v) for k, v in bootstrap["env"].items()}})
        limits, requests = {}, {}
        if spec.get("gpu_count"):
            limits[self.gpu_resource] = str(spec["gpu_count"])
        if spec.get("cpu"):
            requests["cpu"] = limits["cpu"] = spec["cpu"]
        if spec.get("memory_gib"):
            requests["memory"] = limits["memory"] = f"{spec['memory_gib']}Gi"
        env_from = [{"secretRef": {"name": name}}]
        if self.env_secret:
            env_from.append({"secretRef": {"name": self.env_secret}})
        pod = {"restartPolicy": "Never", "automountServiceAccountToken": False,
               "containers": [{"name": "worker", "image": bootstrap["image"],
                               "command": ["python", "-m", "modelanvil.compute.worker"],
                               "envFrom": env_from, "resources": {"limits": limits, "requests": requests},
                               "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]},
                                                   **({"runAsNonRoot": True, "runAsUser": self.run_as_user} if self.run_as_user else {})}}]}
        if spec.get("node_selector"):
            pod["nodeSelector"] = dict(spec["node_selector"])
        if self.service_account:
            pod["serviceAccountName"] = self.service_account
        if self.image_pull_secret:
            pod["imagePullSecrets"] = [{"name": self.image_pull_secret}]
        if self.tolerations:
            pod["tolerations"] = self.tolerations
        job = {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name, "labels": labels},
               "spec": {"backoffLimit": 0, "ttlSecondsAfterFinished": 3600,
                        "activeDeadlineSeconds": int(bootstrap.get("lifetime_seconds") or 86400),
                        "template": {"metadata": {"labels": labels}, "spec": pod}}}
        try:
            created = self.http.request("POST", self._jobs(), job)
        except ProviderError:
            self.http.request("DELETE", self._core("secrets", name))
            raise
        uid = (created or {}).get("metadata", {}).get("uid")
        if isinstance(uid, str) and uid:
            # The Job owns its credential Secret, so deleting the Job deletes it too.
            self.http.request("PATCH", self._core("secrets", name), {"metadata": {"ownerReferences": [
                {"apiVersion": "batch/v1", "kind": "Job", "name": name, "uid": uid}]}},
                content_type="application/merge-patch+json")
        return self._resource(created)

    def inspect(self, resource_id):
        self._check_id(resource_id)
        job = self.http.request("GET", self._jobs(resource_id))
        return None if job is None else self._resource(job)

    def find(self, name):
        if not _DNS.fullmatch(name):
            raise ProviderError("provider_invalid_identity", uncertain=False)
        data = self.http.request("GET", self._jobs() + "?" + urlencode({"labelSelector": f"{LABEL}={name}"}))
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise ProviderError("provider_invalid_response")
        return [self._resource(job) for job in data["items"]]

    def release(self, resource_id):
        self._check_id(resource_id)
        self.http.request("DELETE", self._jobs(resource_id), {"propagationPolicy": "Background"})
        self.http.request("DELETE", self._core("secrets", resource_id))

    def logs(self, resource_id, lines=200):
        self._check_id(resource_id)
        pods = self.http.request("GET", self._core("pods") + "?" + urlencode({"labelSelector": f"job-name={resource_id}"}))
        items = (pods or {}).get("items") or []
        if not items:
            return {"available": False, "text": "", "truncated": False, "reason": "The worker pod has not started yet."}
        pod = sorted(items, key=lambda p: p.get("metadata", {}).get("creationTimestamp", ""))[-1]["metadata"]["name"]
        if not _DNS.fullmatch(pod):
            raise ProviderError("provider_invalid_response")
        text = self.http.request("GET", self._core("pods", pod) + "/log?" + urlencode(
            {"container": "worker", "tailLines": lines, "limitBytes": 262144}), raw=True)
        if text is None:
            return {"available": False, "text": "", "truncated": False, "reason": "The worker pod is gone."}
        return tail(text, lines)
