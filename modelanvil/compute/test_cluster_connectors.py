"""Kubernetes and Slurm connectors driven end to end against fake cluster APIs over real HTTPS.

The fake servers keep state the way the real control planes do (a Job owns pods,
slurmrestd assigns job ids), so these tests exercise the actual request paths,
JSON shapes, TLS verification and the allocation lifecycle through the API.
"""
import datetime
import json
import os
import ssl
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.budgets.models import BudgetPolicy
from modelanvil.compute import kubernetes, slurm, worker as worker_entry
from modelanvil.compute.models import ComputeAllocation
from modelanvil.compute.plugins import PluginError, compute_provider
from modelanvil.identity.models import ApiKey, Role, Tenant, generate_api_key
from modelanvil.jobs.models import WorkerCredential, WorkerPool

IMAGE = "registry.example/modelanvil@sha256:" + "b" * 64
CLUSTER_TOKEN = "cluster-service-account-token"


def tls_files(folder):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.timezone.utc)
    import ipaddress
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    cert_path, key_path = os.path.join(folder, "cert.pem"), os.path.join(folder, "key.pem")
    with open(cert_path, "wb") as handle:
        handle.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(key_path, "wb") as handle:
        handle.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return cert_path, key_path


class FakeCluster:
    """A tiny HTTPS server; subclasses implement route(method, path, query, body, headers)."""

    def __init__(self, folder):
        self.cert, key = tls_files(folder)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self):
                parts = urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                owner.requests.append((self.command, parts.path, body, dict(self.headers)))
                status, payload = owner.route(self.command, parts.path, parse_qs(parts.query), body, self.headers)
                data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "text/plain" if isinstance(payload, str) else "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = do_PATCH = _serve

        self.requests = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self.cert, key)
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.url = f"https://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class FakeKubernetes(FakeCluster):
    def __init__(self, folder):
        self.jobs, self.secrets, self.pods, self.log_text = {}, {}, {}, ""
        super().__init__(folder)

    def route(self, method, path, query, body, headers):
        if headers.get("Authorization") != "Bearer " + CLUSTER_TOKEN:
            return 401, {"kind": "Status"}
        prefix = "/api/v1/namespaces/training/"
        jobs = "/apis/batch/v1/namespaces/training/jobs"
        if method == "GET" and path == "/api/v1/nodes":
            return 200, {"items": [{"metadata": {"name": "gpu-node-1", "labels": {"nvidia.com/gpu.product": "NVIDIA-L4"}},
                                    "status": {"allocatable": {"nvidia.com/gpu": "4"}, "conditions": [{"type": "Ready", "status": "True"}]}}]}
        if method == "POST" and path == prefix + "secrets":
            self.secrets[body["metadata"]["name"]] = body
            return 201, body
        if method == "PATCH" and path.startswith(prefix + "secrets/"):
            self.secrets[path.rsplit("/", 1)[1]]["metadata"].update(body["metadata"])
            return 200, {}
        if method == "DELETE" and path.startswith(prefix + "secrets/"):
            return (200, {}) if self.secrets.pop(path.rsplit("/", 1)[1], None) else (404, {})
        if method == "POST" and path == jobs:
            name = body["metadata"]["name"]
            body["metadata"]["uid"] = str(uuid.uuid4())
            body["status"] = {}
            self.jobs[name] = body
            self.pods[name] = {"metadata": {"name": name + "-abcde", "labels": {"job-name": name}, "creationTimestamp": "2026-12-09T00:00:00Z"}}
            return 201, body
        if method == "GET" and path == jobs:
            selector = query.get("labelSelector", [""])[0]
            key, _, value = selector.partition("=")
            return 200, {"items": [j for j in self.jobs.values() if j["metadata"]["labels"].get(key) == value]}
        if path.startswith(jobs + "/"):
            name = path.rsplit("/", 1)[1]
            if method == "GET":
                return (200, self.jobs[name]) if name in self.jobs else (404, {})
            if method == "DELETE":
                self.pods.pop(name, None)
                for secret in list(self.secrets.values()):
                    if any(ref["name"] == name for ref in secret["metadata"].get("ownerReferences", [])):
                        self.secrets.pop(secret["metadata"]["name"])
                return (200, {}) if self.jobs.pop(name, None) else (404, {})
        if method == "GET" and path == prefix + "pods":
            job = query.get("labelSelector", [""])[0].partition("=")[2]
            return 200, {"items": [self.pods[job]] if job in self.pods else []}
        if method == "GET" and path.startswith(prefix + "pods/") and path.endswith("/log"):
            assert query["container"] == ["worker"]
            return 200, self.log_text
        return 404, {}


@override_settings(ALLOWED_HOSTS=["testserver"], MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS=True)
class KubernetesConnectorTests(TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.cluster = FakeKubernetes(self.folder.name); self.addCleanup(self.cluster.close)
        self.tenant = Tenant.objects.create(name="Cluster", slug="cluster")
        self.pool = WorkerPool.all_objects.create(tenant_id=self.tenant.tenant_id, name="gpu")
        self.policy = BudgetPolicy.all_objects.create(tenant_id=self.tenant.tenant_id, name="allocations", unit="allocation_seconds",
                                                     period="lifetime", limit_amount=86400)
        self.entry = {"contract_version": "1.0", "kind": "compute", "name": "Team GPU cluster",
                      "tenant_ids": [str(self.tenant.tenant_id)], "factory": "modelanvil.compute.kubernetes:KubernetesProvider",
                      "credential_env": "TEST_KUBE_TOKEN", "configuration_schema": kubernetes.SPEC_SCHEMA,
                      "image": IMAGE, "worker_endpoint": "https://control.example/api/v1/workers/",
                      "worker_executor": "modelanvil.runners.training.executor.training_worker_executor",
                      "worker_mode": "database", "worker_profile": "any-model",
                      "worker_capabilities": {"setup_profile": "any-model"},
                      "options": {"api_server": self.cluster.url, "namespace": "training", "ca_file": self.cluster.cert,
                                  "env_secret": "modelanvil-worker-env"}}
        settings_patch = override_settings(MODELANVIL_PLUGINS={"gpu-cluster": self.entry})
        settings_patch.enable(); self.addCleanup(settings_patch.disable)
        env = patch.dict(os.environ, {"TEST_KUBE_TOKEN": CLUSTER_TOKEN}); env.start(); self.addCleanup(env.stop)
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name="admin", role=Role.OWNER, secret_hash=digest)
        self.client = APIClient(); self.client.credentials(HTTP_AUTHORIZATION="Bearer " + secret)

    def allocate(self, **spec):
        return self.client.post("/api/v1/compute-allocations/", {
            "request_id": str(uuid.uuid4()), "plugin_id": "gpu-cluster", "pool": self.pool.pk,
            "policy_id": str(self.policy.policy_id), "lifetime_seconds": 3600,
            "spec": {"gpu_count": 2, "memory_gib": 64, "node_selector": {"nvidia.com/gpu.product": "NVIDIA-L4"}, **spec}}, format="json")

    def test_allocation_runs_a_worker_job_reads_logs_and_cancels(self):
        response = self.allocate()
        self.assertEqual(response.status_code, 201, response.content)
        body = response.json()
        self.assertEqual((body["state"], body["provider_status"]), ("active", "PROVISIONING"))
        job = self.cluster.jobs[body["provider_resource_id"]]
        container = job["spec"]["template"]["spec"]["containers"][0]
        self.assertEqual(container["image"], IMAGE)
        self.assertEqual(container["resources"]["limits"]["nvidia.com/gpu"], "2")
        self.assertEqual(container["resources"]["limits"]["memory"], "64Gi")
        self.assertEqual([e["secretRef"]["name"] for e in container["envFrom"]], [job["metadata"]["name"], "modelanvil-worker-env"])
        self.assertEqual(job["spec"]["activeDeadlineSeconds"], 3600)
        self.assertEqual(job["spec"]["backoffLimit"], 0)
        self.assertFalse(job["spec"]["template"]["spec"]["automountServiceAccountToken"])
        # The worker credential lives only in the Secret, which the Job owns.
        secret = self.cluster.secrets[job["metadata"]["name"]]
        token = secret["stringData"]["MODELANVIL_WORKER_TOKEN"]
        self.assertTrue(token.startswith("mkw_"))
        self.assertNotIn(token, json.dumps(job))
        self.assertEqual(secret["stringData"]["MODELANVIL_WORKER_MODE"], "database")
        self.assertEqual(secret["stringData"]["MODELANVIL_WORKER_PROFILE"], "any-model")
        self.assertEqual(secret["metadata"]["ownerReferences"][0]["uid"], job["metadata"]["uid"])
        allocation_id = body["allocation_id"]

        job["status"] = {"active": 1, "ready": 1}
        refreshed = self.client.post(f"/api/v1/compute-allocations/{allocation_id}/refresh/").json()
        self.assertEqual(refreshed["provider_status"], "RUNNING")

        self.cluster.log_text = f"loading model\nworker token {token}\nstep 1 loss 2.31\nstep 2 loss 1.97"
        logs = self.client.get(f"/api/v1/compute-allocations/{allocation_id}/logs/?lines=3").json()
        self.assertTrue(logs["available"])
        self.assertEqual(logs["text"].splitlines()[-1], "step 2 loss 1.97")
        self.assertNotIn(token, logs["text"])
        self.assertIn("[redacted]", logs["text"])

        released = self.client.post(f"/api/v1/compute-allocations/{allocation_id}/release/").json()
        self.assertEqual(released["state"], "released")
        self.assertEqual(self.cluster.jobs, {})
        self.assertEqual(self.cluster.secrets, {})
        self.assertIsNotNone(WorkerCredential.all_objects.get().revoked_at)

    def test_failed_job_frees_the_allocation_and_keeps_an_error(self):
        allocation_id = self.allocate().json()["allocation_id"]
        job = next(iter(self.cluster.jobs.values()))
        job["status"] = {"failed": 1, "conditions": [{"type": "Failed", "status": "True"}]}
        refreshed = self.client.post(f"/api/v1/compute-allocations/{allocation_id}/refresh/").json()
        self.assertEqual((refreshed["state"], refreshed["error_code"]), ("released", "provider_job_failed"))

    def test_catalog_lists_gpu_nodes(self):
        rows = self.client.get("/api/v1/compute-plugins/gpu-cluster/catalog/").json()["results"]
        self.assertEqual(rows, [{"id": "gpu-node-1", "name": "NVIDIA-L4", "maxCount": 4, "availability": "ready"}])
        listed = self.client.get("/api/v1/compute-plugins/").json()["results"][0]
        self.assertEqual(listed["connector"], "kubernetes")

    def test_logs_are_for_organization_admins_only(self):
        allocation_id = self.allocate().json()["allocation_id"]
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name="engineer", role=Role.ENGINEER, secret_hash=digest)
        engineer = APIClient(); engineer.credentials(HTTP_AUTHORIZATION="Bearer " + secret)
        self.assertEqual(engineer.get(f"/api/v1/compute-allocations/{allocation_id}/logs/").status_code, 403)

    def test_untrusted_certificate_is_refused(self):
        self.entry["options"] = {**self.entry["options"], "ca_file": ""}
        response = self.allocate()
        self.assertEqual(response.json()["state"], "uncertain")
        self.assertEqual(self.cluster.jobs, {})

    def test_connector_is_off_unless_the_experimental_flag_is_set(self):
        with override_settings(MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS=False):
            with self.assertRaises(PluginError):
                compute_provider("gpu-cluster", self.tenant.tenant_id)
            self.assertEqual(self.allocate().status_code, 400)
        self.assertFalse(ComputeAllocation.all_objects.exists())


class FakeSlurmREST(FakeCluster):
    def __init__(self, folder):
        self.jobs, self.next_id = {}, 4100
        super().__init__(folder)

    def route(self, method, path, query, body, headers):
        if headers.get("X-SLURM-USER-TOKEN") != "slurm-jwt" or headers.get("X-SLURM-USER-NAME") != "mluser":
            return 401, {}
        base = "/slurm/v0.0.40"
        if method == "POST" and path == base + "/job/submit":
            self.next_id += 1
            self.jobs[str(self.next_id)] = {"job_id": self.next_id, "name": body["job"]["name"], "job_state": ["PENDING"],
                                            "submitted": body}
            return 200, {"job_id": self.next_id, "step_id": "batch"}
        if method == "GET" and path == base + "/jobs":
            return 200, {"jobs": list(self.jobs.values())}
        if path.startswith(base + "/job/"):
            job_id = path.rsplit("/", 1)[1]
            if method == "GET":
                return (200, {"jobs": [self.jobs[job_id]]}) if job_id in self.jobs else (404, {"errors": []})
            if method == "DELETE":
                if job_id in self.jobs:
                    self.jobs[job_id]["job_state"] = ["CANCELLED"]
                    return 200, {}
                return 404, {}
        if method == "GET" and path == base + "/partitions":
            return 200, {"partitions": [{"name": "gpu", "partition": {"state": ["UP"]}, "nodes": {"total": 8}}]}
        return 404, {}


@override_settings(MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS=True)
class SlurmRestConnectorTests(SimpleTestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.cluster = FakeSlurmREST(self.folder.name); self.addCleanup(self.cluster.close)
        self.logs = os.path.join(self.folder.name, "logs"); os.mkdir(self.logs)
        self.provider = slurm.SlurmProvider("slurm-jwt", transport="rest", api_url=self.cluster.url, user_name="mluser",
                                            ca_file=self.cluster.cert, log_dir=self.logs, partition="gpu", account="ml",
                                            env_file="/shared/modelanvil/worker.env")

    def test_submit_inspect_find_logs_and_cancel(self):
        bootstrap = {"image": IMAGE, "lifetime_seconds": 7200, "env": {"MODELANVIL_WORKER_TOKEN": "mkw_" + "x" * 20, "MODELANVIL_WORKER_ID": "7"}}
        resource = self.provider.create("modelanvil-0193-test", {"gpu_count": 2, "gpu_type": "a100", "cpus": 8, "memory_gib": 64}, bootstrap)
        self.assertEqual(resource, {"id": "4101", "name": "modelanvil-0193-test", "status": "PROVISIONING"})
        submitted = self.cluster.jobs["4101"]["submitted"]
        self.assertEqual(submitted["job"]["tres_per_node"], "gres/gpu:a100:2")
        self.assertEqual(submitted["job"]["time_limit"], {"set": True, "number": 120})
        self.assertEqual((submitted["job"]["partition"], submitted["job"]["account"]), ("gpu", "ml"))
        self.assertIn(f"apptainer exec --nv docker://{IMAGE} python -m modelanvil.compute.worker", submitted["script"])
        self.assertIn(". /shared/modelanvil/worker.env", submitted["script"])
        self.assertNotIn("mkw_", submitted["script"])
        self.assertIn("MODELANVIL_WORKER_TOKEN=mkw_" + "x" * 20, submitted["job"]["environment"])
        self.cluster.jobs["4101"]["job_state"] = ["RUNNING"]
        self.assertEqual(self.provider.inspect("4101")["status"], "RUNNING")
        self.assertEqual([r["id"] for r in self.provider.find("modelanvil-0193-test")], ["4101"])
        self.assertFalse(self.provider.logs("4101")["available"])
        with open(os.path.join(self.logs, "modelanvil-4101.out"), "w") as handle:
            handle.write("step 1 loss 2.0\nstep 2 loss 1.5\n")
        self.assertEqual(self.provider.logs("4101", 1)["text"], "step 2 loss 1.5")
        self.provider.release("4101")
        self.assertEqual(self.provider.inspect("4101")["status"], "TERMINATED")
        self.assertIsNone(self.provider.inspect("9999"))
        self.assertEqual(self.provider.catalog()[0]["id"], "gpu")

    def test_wrong_token_is_reported_without_details(self):
        provider = slurm.SlurmProvider("wrong", transport="rest", api_url=self.cluster.url, user_name="mluser",
                                       ca_file=self.cluster.cert, log_dir=self.logs)
        with self.assertRaises(slurm.ProviderError) as caught:
            provider.find("modelanvil-x")
        self.assertEqual(caught.exception.code, "provider_auth_failed")


@override_settings(MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS=True)
class SlurmSshConnectorTests(SimpleTestCase):
    KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nfake\n-----END OPENSSH PRIVATE KEY-----"

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.known_hosts = os.path.join(self.folder.name, "known_hosts")
        open(self.known_hosts, "w").close()
        self.calls = []
        self.provider = slurm.SlurmProvider(self.KEY, transport="ssh", host="login.cluster.example", user="mluser",
                                            known_hosts_file=self.known_hosts, log_dir="/scratch/mluser/modelanvil/logs",
                                            work_dir="/scratch/mluser/modelanvil", container_runtime="none",
                                            python="/scratch/mluser/venv/bin/python")

    def fake_run(self, argv, input=b"", **kwargs):
        key_file = argv[argv.index("-i") + 1]
        self.calls.append({"argv": argv, "stdin": input.decode(), "key_mode": oct(os.stat(key_file).st_mode & 0o777)})
        command = argv[-1]
        output = {"sbatch": "5512\n", "squeue -h -j": "modelanvil-a|RUNNING\n", "scancel": "", "tail": "epoch 1 done\n"}
        for prefix, text in output.items():
            if command.startswith(prefix):
                return type("Done", (), {"returncode": 0, "stdout": text.encode()})()
        return type("Done", (), {"returncode": 0, "stdout": b""})()

    def test_ssh_submits_with_checked_host_keys_and_keeps_the_token_out_of_commands(self):
        with patch("modelanvil.compute.slurm.subprocess.run", side_effect=self.fake_run):
            resource = self.provider.create("modelanvil-a", {"gpu_count": 1}, {"image": "", "lifetime_seconds": 600,
                                            "env": {"MODELANVIL_WORKER_TOKEN": "mkw_secretsecretsecret"}})
            self.assertEqual(resource["id"], "5512")
            self.assertEqual(self.provider.inspect("5512")["status"], "RUNNING")
            self.assertEqual(self.provider.logs("5512")["text"], "epoch 1 done")
            self.provider.release("5512")
        for call in self.calls:
            self.assertIn("StrictHostKeyChecking=yes", call["argv"])
            self.assertIn(f"UserKnownHostsFile={self.known_hosts}", call["argv"])
            self.assertEqual(call["key_mode"], "0o600")
            self.assertNotIn("mkw_secretsecretsecret", " ".join(call["argv"]))
        write, submit = self.calls[0], self.calls[1]
        self.assertIn("mkw_secretsecretsecret", write["stdin"])
        self.assertIn("umask 077", write["argv"][-1])
        self.assertIn("--gres=gpu:1", submit["argv"][-1])
        self.assertIn("--time=10", submit["argv"][-1])
        self.assertIn("exec /scratch/mluser/venv/bin/python -m modelanvil.compute.worker", submit["stdin"])
        self.assertIn("rm -f /scratch/mluser/modelanvil/.modelanvil-a.env", submit["stdin"])
        self.assertTrue(self.calls[-1]["argv"][-1].startswith("scancel 5512"))

    def test_ssh_requires_a_known_hosts_file(self):
        with self.assertRaises(ValueError):
            slurm.SlurmProvider(self.KEY, transport="ssh", host="login", user="mluser", known_hosts_file="",
                                log_dir="/scratch/logs")

    def test_ids_and_names_cannot_inject_shell(self):
        with self.assertRaises(slurm.ProviderError):
            self.provider.inspect("1; rm -rf /")
        with self.assertRaises(slurm.ProviderError):
            self.provider.find("x'; id")


class WorkerEntrypointTests(SimpleTestCase):
    def test_database_mode_runs_the_trained_worker_profile(self):
        env = {"MODELANVIL_WORKER_MODE": "database", "MODELANVIL_WORKER_ID": "9", "MODELANVIL_WORKER_PROFILE": "any-model"}
        self.assertEqual(worker_entry.command(env), ["manage.py", "run_worker", "--worker-id", "9", "--profile", "any-model"])

    def test_agent_mode_stays_the_default(self):
        env = {"MODELANVIL_WORKER_ENDPOINT": "https://x/api/v1/workers/", "MODELANVIL_WORKER_ID": "1",
               "MODELANVIL_WORKER_POOL": "gpu", "MODELANVIL_WORKER_EXECUTOR": "a.b:c", "MODELANVIL_RESULT_EGRESS": "envelope"}
        self.assertEqual(worker_entry.command(env)[0], "--endpoint")

    def test_status_words_cover_cluster_states(self):
        self.assertEqual(slurm.slurm_status("CANCELLED by 1000"), "TERMINATED")
        self.assertEqual(slurm.slurm_status("OUT_OF_MEMORY"), "FAILED")
        self.assertEqual(kubernetes.job_status({"metadata": {}, "status": {"active": 1}}), "STARTING")
