"""Real training through the compute-connector path, on this machine's GPU.

Starts a fresh ModelAnvil installation in <work dir>, imports a local Hugging Face model,
allocates a worker through the experimental this-machine connector (a separate worker
process started the same way a Kubernetes Job or Slurm job starts one), launches a LoRA run
through the API, waits for it to finish, reads the worker's logs, releases the allocation
and writes <work dir>/results.json.

Usage (in a venv with requirements.txt and requirements.gpu.txt):
    python scripts/cluster_worker_training_check.py <hugging face model dir> <new work dir> [steps]
"""
import hashlib
import io
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path

MODEL, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 40
if WORK.exists() and any(WORK.iterdir()):
    raise SystemExit("Use a new, empty work directory.")
WORK.mkdir(parents=True, exist_ok=True)
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
TENANT = uuid.uuid4()
PLUGIN = {"this-machine": {
    "contract_version": "1.0", "kind": "compute", "name": "This machine", "tenant_ids": [str(TENANT)],
    "factory": "modelanvil.compute.local_process:LocalProcessProvider", "credential_env": "MODELANVIL_LOCAL_CONNECTOR",
    "configuration_schema": {"type": "object", "additionalProperties": False, "required": ["gpu_count"],
                             "properties": {"gpu_count": {"type": "integer", "minimum": 0, "maximum": 8}}},
    "worker_endpoint": "https://localhost/api/v1/workers/",
    "worker_executor": "modelanvil.runners.training.executor.training_worker_executor",
    "worker_mode": "database", "worker_profile": "any-model", "worker_capabilities": {"setup_profile": "any-model"},
    "options": {"state_dir": str(WORK / "connector"), "container_runtime": "none"}}}
os.environ.update(MODELANVIL_HOME=str(WORK), DJANGO_SETTINGS_MODULE="modelanvil.settings", HF_HUB_OFFLINE="1",
                  MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS="1", MODELANVIL_EXPERIMENTAL_SCALE_TRAINING="1",
                  MODELANVIL_PLUGINS=json.dumps(PLUGIN), MODELANVIL_LOCAL_CONNECTOR="local")

import django  # noqa: E402
django.setup()
from django.conf import settings  # noqa: E402
from django.core.management import call_command  # noqa: E402

settings.ALLOWED_HOSTS = [*settings.ALLOWED_HOSTS, "testserver"]
call_command("migrate", verbosity=0)

from rest_framework.test import APIClient  # noqa: E402
from modelanvil.artifacts.models import Artifact, Dataset  # noqa: E402
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact  # noqa: E402
from modelanvil.budgets.models import BudgetPolicy  # noqa: E402
from modelanvil.compute.service import allocate, reconcile  # noqa: E402
from modelanvil.core.tenancy import set_active_project, set_active_tenant  # noqa: E402
from modelanvil.data.publication import publish_prepared_dataset  # noqa: E402
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key  # noqa: E402
from modelanvil.jobs.models import Worker, WorkerPool  # noqa: E402
from modelanvil.runners.model_catalog import publish_files  # noqa: E402
from modelanvil.runners.models import RunnerManifest, TrainingRun  # noqa: E402
from modelanvil.runners.training import scale_runtime  # noqa: E402


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


tenant = Tenant.objects.create(tenant_id=TENANT, slug="cluster-check", name="Cluster check")
set_active_tenant(tenant.pk)
team = Team.objects.create(tenant_id=tenant.pk, name="Team", slug="team")
project = Project.objects.create(tenant_id=tenant.pk, team=team, name="Remote worker check", slug="check")
set_active_project(project.pk)
secret, hashed = generate_api_key()
ApiKey.objects.create(tenant=tenant, name="admin", role=Role.ADMIN, secret_hash=hashed)
client = APIClient()
client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}", HTTP_X_PROJECT_ID=str(project.pk))


def store(raw, media="application/octet-stream", reference=True):
    artifact = Artifact.objects.create(tenant_id=tenant.pk, project_id=project.pk, storage_location_id="local",
                                       object_key=f"check/{uuid.uuid4()}", sha256=hashlib.sha256(raw).hexdigest(),
                                       byte_size=len(raw), media_type=media)
    upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
    return {"artifact_id": str(artifact.artifact_id), "sha256": artifact.sha256, "byte_size": artifact.byte_size} if reference else artifact


log(f"Importing {MODEL.name}")
from modelanvil.runners.model_catalog import filename_allowed  # noqa: E402
# Hub downloads keep only model files; a local folder can also hold training reports (trainer_state.json and so on).
files = {p.name: store(p.read_bytes()) for p in MODEL.iterdir() if p.is_file() and filename_allowed(p.name)}
base = publish_files(files, tenant=tenant.pk, project=project.pk, name=MODEL.name, source={"repo_id": f"local/{MODEL.name}", "revision": "local"},
                     format="safetensors", license_expression="apache-2.0")

rng = random.Random(7)
rows = []
for i in range(400):
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    question, answer = f"What is {a} plus {b}?", f"{a} plus {b} is {a + b}."
    rows.append({"schema_version": "1.0", "sample_id": str(uuid.uuid4()), "source_group_id": str(i),
                 "blocks": [{"block_id": "u", "type": "text", "role": "user", "text": question},
                            {"block_id": "a", "type": "text", "role": "assistant", "text": answer}],
                 "provenance": {"source_snapshot_ref": "check", "source_record_key": str(i),
                                "content_sha256": hashlib.sha256((question + answer).encode()).hexdigest()}})
source = store(b"".join(json.dumps(r).encode() + b"\n" for r in rows), "application/x-ndjson", reference=False)
dataset = publish_prepared_dataset(Dataset.objects.create(tenant_id=tenant.pk, project_id=project.pk, name="addition"), source,
                                   validation_percent=10, test_percent=5)
manifest = scale_runtime.runner_manifest()
runner = RunnerManifest.objects.create(tenant_id=tenant.pk, name="any model", version="1", manifest=manifest,
                                       digest=scale_runtime.digest(manifest), compatibility={"contract_digest": scale_runtime.CONTRACT_DIGEST})
pool = WorkerPool.objects.create(tenant_id=tenant.pk, name="cluster", queue_name="cluster", status="active")
steps_policy = BudgetPolicy.objects.create(tenant_id=tenant.pk, name="steps", period="lifetime", unit="training_steps", limit_amount=10000)
seconds_policy = BudgetPolicy.objects.create(tenant_id=tenant.pk, name="allocation", period="lifetime", unit="allocation_seconds",
                                             limit_amount=7200, currency="")

log("Allocating a worker through the this-machine connector")
started = time.time()
allocation = allocate(tenant_id=tenant.pk, request_id=uuid.uuid4(), plugin_id="this-machine", pool=pool, spec={"gpu_count": 1},
                      lifetime_seconds=3600, policy_id=seconds_policy.policy_id)
log(f"Allocation {allocation.allocation_id}: {allocation.state} / {allocation.provider_status} ({allocation.provider_resource_id})")
worker = Worker.all_objects.get(pk=allocation.worker_id)
for _ in range(180):
    worker.refresh_from_db()
    if worker.capabilities.get("training_runtime"):
        break
    allocation = reconcile(allocation)
    if allocation.state == "released":
        raise SystemExit("Worker exited before it registered. See its output in " + str(WORK / "connector"))
    time.sleep(1)
else:
    raise SystemExit("Worker did not register within 3 minutes.")
log(f"Worker registered: {worker.capabilities.get('gpu_backend')} {worker.capabilities.get('gpu_device')}, "
    f"{worker.capabilities.get('gpu_memory_bytes', 0) / 1024**3:.1f} GiB")

payload = {"recipe_type": "lora_adapter", "tokenizer_version": base.tokenizer_id, "base_model_version": base.pk,
           "dataset_revision": dataset.pk, "runner_manifest": runner.pk, "pool": pool.pk,
           "budget_policy_id": str(steps_policy.policy_id), "total_steps": STEPS, "execution_mode": "worker",
           "hyperparameters": {"training": {"micro_batch_size": 4, "gradient_accumulation_steps": 2, "sequence_length": 128,
                                            "packing": True, "checkpoint_every": max(1, STEPS // 2), "learning_rate": 2e-4,
                                            "lora": {"r": 16, "alpha": 32, "dropout": 0.0, "target_modules": "all-linear"}}}}
preflight = client.post("/api/v1/training-runs/preflight/", payload, format="json")
if preflight.status_code != 200 or preflight.data.get("status") != "approved":
    raise SystemExit(f"Preflight refused: {json.dumps(preflight.data, default=str)[:4000]}")
launch = client.post("/api/v1/training-runs/", {**payload, "preflight_token": preflight.data["preflight_token"]},
                     format="json", HTTP_IDEMPOTENCY_KEY=str(uuid.uuid4()))
if launch.status_code != 201:
    raise SystemExit(f"Launch refused: {json.dumps(launch.data, default=str)[:4000]}")
run = TrainingRun.all_objects.get(run_id=launch.data["run_id"])
log(f"Run {run.run_id} launched for {STEPS} steps")
seen = 0
for _ in range(3600):
    run.refresh_from_db()
    for metric in (run.metrics_log or [])[seen:]:
        log(f"step {metric.get('step')} loss {metric.get('loss', metric.get('training_loss'))}")
    seen = len(run.metrics_log or [])
    if run.status in ("completed", "failed", "cancelled"):
        break
    time.sleep(1)
finished = time.time()
org_client = APIClient()  # Compute management is organization-scoped: no project header.
org_client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
worker_logs = org_client.get(f"/api/v1/compute-allocations/{allocation.allocation_id}/logs/?lines=40")
released = reconcile(allocation, release=True)
for _ in range(30):
    if released.state == "released":
        break
    time.sleep(1)
    released = reconcile(released)
metrics = run.metrics_log or []
checkpoints = [{"step": c.step, "validation_loss": c.metrics.get("validation_loss")} for c in run.checkpoints.order_by("step")]
result = {
    "run_id": str(run.run_id), "status": run.status, "steps": STEPS, "model": MODEL.name,
    "worker": {k: worker.capabilities.get(k) for k in ("gpu_backend", "gpu_device", "gpu_count", "gpu_memory_bytes", "accelerator")},
    "connector": "this-machine (modelanvil.compute.local_process)", "allocation_state_after_release": released.state,
    "first_loss": metrics[0] if metrics else None, "last_loss": metrics[-1] if metrics else None, "checkpoints": checkpoints,
    "output_model_version": str(run.output_model_version_id) if run.output_model_version_id else None,
    "wall_seconds": round(finished - started, 1), "worker_log_tail": worker_logs.data.get("text", "") if worker_logs.status_code == 200 else None,
    "error": getattr(run, "error", "") or "",
}
(WORK / "results.json").write_text(json.dumps(result, indent=2, default=str))
log(f"Run {run.status}. Results in {WORK / 'results.json'}")
print(json.dumps(result, indent=2, default=str))
raise SystemExit(0 if run.status == "completed" else 1)
